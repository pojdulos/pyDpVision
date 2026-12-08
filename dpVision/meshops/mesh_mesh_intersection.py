"""Read-only float64 intersections between two triangulated mesh surfaces."""

from dataclasses import dataclass
from numbers import Real
from time import perf_counter

import numpy as np

from dpVision.mesh import Mesh
from .intersection import IntersectionContour, IntersectionGraph, _trace
from .spatial import _as_matrix


@dataclass(frozen=True)
class MeshTriangleContact:
	"""Contact between one derived triangle pair, with pair-local barycentrics."""

	triangle_id_a: int
	triangle_id_b: int
	polygon_id_a: int
	polygon_id_b: int
	kind: str
	point_ids: tuple
	segment_ids: tuple
	area: float
	endpoint_barycentrics: tuple


@dataclass(frozen=True)
class MeshIntersectionSegment:
	"""A transverse graph edge and its complete source-pair provenance."""

	vertex_ids: tuple
	triangle_pairs: tuple
	polygon_pairs: tuple
	canonical_barycentric_pair: tuple
	barycentric_a: tuple
	barycentric_b: tuple
	pair_barycentrics: tuple


@dataclass(frozen=True)
class MeshIntersectionStatistics:
	"""Input sizes, candidate counts, and operation phase timings in seconds."""

	triangle_count_a: int
	triangle_count_b: int
	theoretical_pair_count: int
	broad_phase_candidate_count: int
	tested_candidate_count: int
	detected_contact_count: int
	broad_phase_seconds: float
	narrow_phase_seconds: float
	graph_assembly_seconds: float
	total_seconds: float


@dataclass(frozen=True)
class MeshMeshIntersectionResult:
	"""Immutable mesh contacts, transverse graph, contours, and diagnostics."""

	contacts: tuple
	points: np.ndarray
	segments: tuple
	graph: IntersectionGraph
	contours: tuple
	point_contacts: tuple
	coplanar_contacts: tuple
	ambiguous_pairs: tuple
	ambiguous_endpoint_associations: tuple
	unresolved_graph_configurations: tuple
	contours_complete: bool
	degenerate_triangle_ids_a: tuple
	degenerate_triangle_ids_b: tuple
	tolerance: float
	angular_tolerance: float
	statistics: MeshIntersectionStatistics


def _readonly(array):
	array.flags.writeable = False
	return array


def _prepare_mesh(mesh, transform, name):
	"""Validate geometric inputs and return transformed triangles and mappings."""
	if not isinstance(mesh, Mesh):
		raise TypeError(f"{name} must be a dpVision Mesh")
	vertices = np.asarray(mesh.m_vertices)
	faces = np.asarray(mesh.getTriangles())
	if (vertices.ndim != 2 or vertices.shape[1] != 3
			or vertices.dtype.kind not in "iuf" or not np.all(np.isfinite(vertices))):
		raise ValueError(f"{name} vertices must be finite real coordinates of shape (N, 3)")
	if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
		raise ValueError(f"{name} triangles must have integer connectivity of shape (T, 3)")
	if faces.size and (np.any(faces < 0) or np.any(faces >= len(vertices))):
		raise ValueError(f"{name} connectivity contains an out-of-range index")

	matrix = _as_matrix(transform)
	world = np.asarray(vertices, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
	if not np.all(np.isfinite(world)):
		raise ValueError(f"{name} transformed coordinates must be finite")
	triangles = world[faces]
	area2 = np.linalg.norm(np.cross(
		triangles[:, 1] - triangles[:, 0],
		triangles[:, 2] - triangles[:, 0]), axis=1)
	degenerate = tuple(int(i) for i in np.flatnonzero((area2 == 0) | ~np.isfinite(area2)))
	mapping = mesh.getTriangleToPolygon()
	if mapping is None:
		polygon_ids = np.arange(len(faces), dtype=np.int64)
	else:
		polygon_ids = np.asarray(mapping, dtype=np.int64)
	if (polygon_ids.shape != (len(faces),) or np.any(polygon_ids < 0)
			or np.any(polygon_ids >= mesh.polygonCount())):
		raise ValueError(f"{name} triangle-to-polygon mapping is invalid")
	return world, np.asarray(faces, dtype=np.int64), triangles, polygon_ids, degenerate


def _barycentric(point, triangle):
	"""Compute barycentrics from the dominant projected oriented area.

	The dominant-axis projection retains the largest component of the triangle
	area vector and avoids subtracting nearly equal Gram products for elongated
	triangles. A nondegenerate triangle that cannot produce finite ratios raises
	``FloatingPointError`` instead of returning unusable provenance.
	"""
	a, b, c = triangle
	u, v, w = b - a, c - a, np.asarray(point, dtype=np.float64) - a
	area_vector = np.cross(u, v)
	if not np.all(np.isfinite(area_vector)) or not np.any(area_vector):
		raise FloatingPointError("triangle has no finite nonzero area vector")
	dropped_axis = int(np.argmax(np.abs(area_vector)))
	kept_axes = [axis for axis in range(3) if axis != dropped_axis]
	u2, v2, w2 = u[kept_axes], v[kept_axes], w[kept_axes]
	denominator = _cross2(u2, v2)
	if denominator == 0 or not np.isfinite(denominator):
		raise FloatingPointError("dominant projected triangle area is not representable")
	beta = _cross2(w2, v2) / denominator
	gamma = _cross2(u2, w2) / denominator
	result = (float(1 - beta - gamma), float(beta), float(gamma))
	if not np.all(np.isfinite(result)):
		raise FloatingPointError("barycentric coordinates are nonfinite")
	return result


def _edge_lengths(triangle):
	return np.array([
		np.linalg.norm(triangle[1] - triangle[2]),
		np.linalg.norm(triangle[2] - triangle[0]),
		np.linalg.norm(triangle[0] - triangle[1]),
	], dtype=np.float64)


def _inside_triangle(point, triangle, unit_normal, tolerance):
	"""Use distance units for plane and edge tests, including thin triangles."""
	bary = _barycentric(point, triangle)
	if not np.all(np.isfinite(bary)):
		return False
	lengths = _edge_lengths(triangle)
	area2 = np.linalg.norm(np.cross(
		triangle[1] - triangle[0], triangle[2] - triangle[0]))
	if area2 == 0:
		return False
	altitudes = area2 / np.maximum(lengths, np.finfo(np.float64).tiny)
	return (
		abs(np.dot(point - triangle[0], unit_normal)) <= tolerance
		and np.all(bary * altitudes >= -tolerance)
	)


def _feature_key(triangle_id, vertex_ids, barycentric, triangle, tolerance):
	"""Classify a point by physical distance to source vertices and edges."""
	area2 = np.linalg.norm(np.cross(
		triangle[1] - triangle[0], triangle[2] - triangle[0]))
	if area2 <= 0:
		return ("triangle", int(triangle_id))
	lengths = _edge_lengths(triangle)
	altitudes = area2 / np.maximum(lengths, np.finfo(np.float64).tiny)
	distances = np.abs(np.asarray(barycentric) * altitudes)
	near = np.flatnonzero(distances <= tolerance)
	if len(near) >= 2:
		vertex = int(np.argmax(barycentric))
		return ("vertex", int(vertex_ids[vertex]))
	if len(near) == 1:
		opposite = int(near[0])
		return ("edge",) + tuple(sorted((
			int(vertex_ids[(opposite + 1) % 3]),
			int(vertex_ids[(opposite + 2) % 3]),
		)))
	return ("triangle", int(triangle_id))


def _cross2(a, b):
	return float(a[0] * b[1] - a[1] * b[0])


def _clip_coplanar_triangles(triangle_a, triangle_b, normal):
	"""Clip in a local 2D frame without expanding or snapping triangle edges."""
	dropped_axis = int(np.argmax(np.abs(normal)))
	kept_axes = [axis for axis in range(3) if axis != dropped_axis]
	return _clip_coplanar_local(
		triangle_a, triangle_b, normal, dropped_axis, kept_axes)


def _clip_coplanar_local(triangle_a, triangle_b, normal, dropped_axis, kept_axes):
	"""Clip exact projected half-planes with bounded segment interpolation."""
	origin = triangle_a[0, kept_axes]
	subject = [point[kept_axes] - origin for point in triangle_a]
	clip = triangle_b[:, kept_axes] - origin
	orientation = sum(
		_cross2(clip[(i + 1) % 3] - clip[i], clip[(i + 2) % 3] - clip[(i + 1) % 3])
		for i in range(3)
	)
	if orientation == 0:
		return []
	sign = 1.0 if orientation > 0 else -1.0
	points = subject
	for edge_index in range(3):
		start = clip[edge_index]
		end = clip[(edge_index + 1) % 3]
		edge = end - start
		output = []
		for current_index, current in enumerate(points):
			previous = points[current_index - 1]
			current_side = sign * _cross2(edge, current - start)
			previous_side = sign * _cross2(edge, previous - start)
			current_inside = current_side >= 0.0
			previous_inside = previous_side >= 0.0
			if current_inside != previous_inside:
				denominator = previous_side - current_side
				if denominator == 0 or not np.isfinite(denominator):
					raise FloatingPointError("coplanar clip crossing is not representable")
				fraction = previous_side / denominator
				if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
					raise FloatingPointError("coplanar clip interpolation left its edge segment")
				if 0.0 < fraction < 1.0:
					output.append(previous + fraction * (current - previous))
			if current_inside:
				output.append(current)
		if len(output) > 1 and np.array_equal(output[0], output[-1]):
			output.pop()
		points = output
		if not points:
			return []

	result = []
	for local_point in points:
		point = np.empty(3, dtype=np.float64)
		point[kept_axes] = origin + local_point
		point[dropped_axis] = triangle_a[0, dropped_axis] - np.dot(
			normal[kept_axes], local_point) / normal[dropped_axis]
		if not any(np.array_equal(point, existing) for existing in result):
			result.append(point)
	return result


def _polygon_area(points, unit_normal):
	"""Compute polygon area after translating to a local origin."""
	local = points - points[0]
	return abs(float(sum(
		np.dot(np.cross(local[i], local[(i + 1) % len(local)]), unit_normal) * 0.5
		for i in range(len(local))
	)))


def _pair_intersection_core(triangle_a, triangle_b, tolerance, angular_tolerance):
	"""Classify one pair and return points in the shared calculation frame."""
	normal_a = np.cross(
		triangle_a[1] - triangle_a[0], triangle_a[2] - triangle_a[0])
	normal_b = np.cross(
		triangle_b[1] - triangle_b[0], triangle_b[2] - triangle_b[0])
	length_a = float(np.linalg.norm(normal_a))
	length_b = float(np.linalg.norm(normal_b))
	if length_a == 0 or length_b == 0:
		return "degenerate", [], 0.0, True
	unit_a = normal_a / length_a
	unit_b = normal_b / length_b
	angular_gap = float(np.linalg.norm(np.cross(unit_a, unit_b)))
	parallel = angular_gap <= angular_tolerance
	near_parallel = angular_gap <= 10 * angular_tolerance
	distance_b_to_a = (triangle_b - triangle_a[0]) @ unit_a
	if parallel and np.max(np.abs(distance_b_to_a)) <= tolerance:
		coordinate_scale = max(float(np.max(np.abs(triangle_a))),
			float(np.max(np.abs(triangle_b))), 1.0)
		roundoff = 32 * np.finfo(np.float64).eps * coordinate_scale
		ambiguous_plane = (angular_gap > 0 or
			float(np.max(np.abs(distance_b_to_a))) > roundoff)
		points = _clip_coplanar_triangles(triangle_a, triangle_b, normal_a)
		if not points:
			return "none", [], 0.0, ambiguous_plane
		if len(points) == 1:
			return "coplanar_point", points, 0.0, ambiguous_plane
		area = _polygon_area(np.asarray(points), unit_a)
		if area > tolerance * tolerance:
			return "coplanar_area", points, area, ambiguous_plane
		first, second = max(
			((i, j) for i in range(len(points)) for j in range(i + 1, len(points))),
			key=lambda pair: np.linalg.norm(points[pair[0]] - points[pair[1]]),
		)
		if np.linalg.norm(points[first] - points[second]) <= tolerance:
			return "coplanar_point", [points[first]], 0.0, ambiguous_plane
		return "coplanar_edge", [points[first], points[second]], 0.0, ambiguous_plane
	if parallel:
		near = bool(np.min(np.abs(distance_b_to_a)) <= 8 * tolerance)
		return "none", [], 0.0, near or near_parallel

	points = []
	for source, target, target_normal in (
		(triangle_a, triangle_b, unit_b),
		(triangle_b, triangle_a, unit_a),
	):
		signed_distances = (source - target[0]) @ target_normal
		for edge_index in range(3):
			next_index = (edge_index + 1) % 3
			d0 = signed_distances[edge_index]
			d1 = signed_distances[next_index]
			if abs(d0) <= tolerance and _inside_triangle(
				source[edge_index], target, target_normal, tolerance):
				points.append(source[edge_index].copy())
			if (d0 < -tolerance and d1 > tolerance) or (d0 > tolerance and d1 < -tolerance):
				fraction = d0 / (d0 - d1)
				point = source[edge_index] + fraction * (
					source[next_index] - source[edge_index])
				if _inside_triangle(point, target, target_normal, tolerance):
					points.append(point)

	unique = []
	for point in points:
		if not any(np.linalg.norm(point - old) <= tolerance for old in unique):
			unique.append(point)
	if not unique:
		return "none", [], 0.0, False
	if len(unique) == 1:
		return "point", unique, 0.0, near_parallel
	first, second = max(
		((i, j) for i in range(len(unique)) for j in range(i + 1, len(unique))),
		key=lambda pair: np.linalg.norm(unique[pair[0]] - unique[pair[1]]),
	)
	if np.linalg.norm(unique[first] - unique[second]) <= tolerance:
		return "point", [unique[first]], 0.0, near_parallel
	return "segment", [unique[first], unique[second]], 0.0, near_parallel


def _point_to_triangle_surface_residual(point, triangle):
	"""Return the maximum plane or in-plane edge violation for a point."""
	normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
	normal_length = float(np.linalg.norm(normal))
	if normal_length == 0 or not np.isfinite(normal_length):
		return float("inf")
	barycentric = _barycentric(point, triangle)
	area2 = normal_length
	altitudes = area2 / np.maximum(_edge_lengths(triangle), np.finfo(np.float64).tiny)
	plane_residual = abs(float(np.dot(point - triangle[0], normal / normal_length)))
	edge_residual = float(np.max(np.maximum(-np.asarray(barycentric), 0.0) * altitudes))
	return max(plane_residual, edge_residual)


def _pair_intersection(triangle_a, triangle_b, tolerance, angular_tolerance):
	"""Classify a pair and flag contacts outside exact source surfaces."""
	kind, points, area, ambiguous = _pair_intersection_core(
		triangle_a, triangle_b, tolerance, angular_tolerance)
	if not points:
		return kind, points, area, ambiguous
	coordinate_scale = max(
		float(np.max(np.abs(triangle_a))),
		float(np.max(np.abs(triangle_b))),
		1.0)
	roundoff = 32 * np.finfo(np.float64).eps * coordinate_scale
	for point in points:
		if (max(
				_point_to_triangle_surface_residual(point, triangle_a),
				_point_to_triangle_surface_residual(point, triangle_b))
				> roundoff):
			ambiguous = True
			break
	return kind, points, area, ambiguous


def _broad_phase(triangles_a, triangles_b, tolerance):
	"""Use a conservative cKDTree sphere query, then exact expanded AABB checks."""
	if not len(triangles_a) or not len(triangles_b):
		return ()
	from scipy.spatial import cKDTree

	centers_a = np.mean(triangles_a, axis=1)
	centers_b = np.mean(triangles_b, axis=1)
	radii_a = np.max(np.linalg.norm(triangles_a - centers_a[:, None, :], axis=2), axis=1)
	radii_b = np.max(np.linalg.norm(triangles_b - centers_b[:, None, :], axis=2), axis=1)
	# Radius buckets avoid using one very large triangle to inflate every query.
	positive_radii = np.maximum(radii_b, np.finfo(np.float64).tiny)
	radius_buckets = np.floor(np.log2(positive_radii)).astype(np.int64)
	bucket_ids = np.unique(radius_buckets)
	if len(bucket_ids) > 32:
		quantiles = np.quantile(radius_buckets, np.linspace(0, 1, 33))
		radius_buckets = np.digitize(radius_buckets, quantiles[1:-1], right=True)
		bucket_ids = np.unique(radius_buckets)
	minimum_a = np.min(triangles_a, axis=1) - tolerance
	maximum_a = np.max(triangles_a, axis=1) + tolerance
	minimum_b = np.min(triangles_b, axis=1) - tolerance
	maximum_b = np.max(triangles_b, axis=1) + tolerance
	pairs = set()
	for bucket_id in bucket_ids:
		indices = np.flatnonzero(radius_buckets == bucket_id)
		bucket_max_radius = float(np.max(radii_b[indices]))
		tree = cKDTree(centers_b[indices])
		candidate_rows = tree.query_ball_point(
			centers_a, radii_a + bucket_max_radius + tolerance)
		for triangle_id_a, row in enumerate(candidate_rows):
			for local_triangle_id_b in sorted(row):
				triangle_id_b = int(indices[local_triangle_id_b])
				if (np.all(minimum_b[triangle_id_b] <= maximum_a[triangle_id_a])
						and np.all(maximum_b[triangle_id_b] >= minimum_a[triangle_id_a])):
					pairs.add((triangle_id_a, triangle_id_b))
	return tuple(sorted(pairs))


def _find_partial_overlaps(segment_records, points, tolerance):
	"""Report raw collinear overlaps that the graph does not split or reconcile."""
	unresolved = []
	# Only segments that share at least one source polygon pair can represent a
	# duplicated subdivision. Group first so disjoint source pairs stay linear.
	segments_by_polygon_pair = {}
	for segment_id, segment in enumerate(segment_records):
		for polygon_pair in segment.polygon_pairs:
			segments_by_polygon_pair.setdefault(polygon_pair, []).append(segment_id)
	candidate_pairs = set()
	for segment_ids in segments_by_polygon_pair.values():
		for local_index, first_id in enumerate(segment_ids):
			for second_id in segment_ids[local_index + 1:]:
				candidate_pairs.add((first_id, second_id))
	for first_id, second_id in sorted(candidate_pairs):
		first, second = segment_records[first_id], segment_records[second_id]
		if set(first.vertex_ids) == set(second.vertex_ids):
			continue
		p0, p1 = points[list(first.vertex_ids)]
		vector = p1 - p0
		length = float(np.linalg.norm(vector))
		if length <= tolerance:
			continue
		unit = vector / length
		q0, q1 = points[list(second.vertex_ids)]
		line_distance = max(
			np.linalg.norm(np.cross(unit, q0 - p0)),
			np.linalg.norm(np.cross(unit, q1 - p0)))
		if line_distance > tolerance:
			continue
		second_range = sorted((float(np.dot(q0 - p0, unit)), float(np.dot(q1 - p0, unit))))
		overlap = min(length, second_range[1]) - max(0.0, second_range[0])
		if overlap > tolerance:
			unresolved.append((first_id, second_id, float(overlap), "partial_collinear_overlap"))
	return tuple(unresolved)


def intersect_meshes(mesh_a, mesh_b, *, transform_a=None, transform_b=None, tolerance=None):
	"""Intersect two derived triangle surfaces in a common float64 frame.

	Transforms map mesh-local coordinates to the calculation frame. Parent
	transforms are never inspected. Default distance tolerance is 1e-12 times
	the larger input bounding-box diagonal (with scale floor one); explicit
	tolerance is absolute. Angular parallelism uses a separate 1e-12 sine
	threshold. The broad phase uses scipy's cKDTree and conservative triangle
	circumspheres followed by expanded AABBs. Degenerate triangles are reported
	and skipped. Numerical barycentric failures raise ``FloatingPointError``
	with the derived pair IDs. Tolerance-band contacts off either exact source
	surface are marked in ``ambiguous_pairs``. Graph diagnostics report detected
	assembly problems; ``contours_complete`` does not certify geometric
	completeness. Partial-overlap checks are limited to segments sharing source
	polygon-pair provenance.
	"""
	start_time = perf_counter()
	world_a, faces_a, triangles_a, polygons_a, degenerate_a = _prepare_mesh(
		mesh_a, transform_a, "mesh_a")
	world_b, faces_b, triangles_b, polygons_b, degenerate_b = _prepare_mesh(
		mesh_b, transform_b, "mesh_b")
	degenerate_set_a = set(degenerate_a)
	degenerate_set_b = set(degenerate_b)
	extent_a = float(np.linalg.norm(np.ptp(world_a, axis=0))) if len(world_a) else 0.0
	extent_b = float(np.linalg.norm(np.ptp(world_b, axis=0))) if len(world_b) else 0.0
	if tolerance is None:
		distance_tolerance = max(extent_a, extent_b, 1.0) * 1e-12
	else:
		if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
			raise TypeError("tolerance must be a finite nonnegative real number")
		distance_tolerance = float(tolerance)
		if not np.isfinite(distance_tolerance) or distance_tolerance < 0:
			raise ValueError("tolerance must be finite and nonnegative")
	angular_tolerance = 1e-12
	usable_a = np.array([i for i in range(len(triangles_a)) if i not in degenerate_set_a], dtype=np.int64)
	usable_b = np.array([i for i in range(len(triangles_b)) if i not in degenerate_set_b], dtype=np.int64)

	broad_start = perf_counter()
	local_pairs = _broad_phase(
		triangles_a[usable_a], triangles_b[usable_b], distance_tolerance)
	pairs = tuple((int(usable_a[i]), int(usable_b[j])) for i, j in local_pairs)
	broad_seconds = perf_counter() - broad_start

	contacts = []
	point_coordinates = {}
	segments_by_key = {}
	ambiguous_pairs = []
	ambiguous_endpoints = []
	isolated_keys = []
	coplanar_contact_ids = []
	narrow_start = perf_counter()
	for triangle_id_a, triangle_id_b in pairs:
		try:
			kind, hit_points, overlap_area, ambiguous = _pair_intersection(
				triangles_a[triangle_id_a], triangles_b[triangle_id_b],
				distance_tolerance, angular_tolerance)
		except FloatingPointError as error:
			raise FloatingPointError(
				f"Numerical failure for triangle pair ({triangle_id_a}, "
				f"{triangle_id_b}): {error}") from error
		if ambiguous:
			ambiguous_pairs.append((triangle_id_a, triangle_id_b))
		if kind in ("none", "degenerate"):
			continue

		pair = (triangle_id_a, triangle_id_b)
		point_keys = []
		endpoint_data = {}
		for endpoint_index, point in enumerate(hit_points):
			try:
				bary_a = _barycentric(point, triangles_a[triangle_id_a])
				bary_b = _barycentric(point, triangles_b[triangle_id_b])
			except FloatingPointError as error:
				raise FloatingPointError(
					f"Numerical failure computing endpoint {endpoint_index} "
					f"for triangle pair ({triangle_id_a}, {triangle_id_b}): "
					f"{error}") from error
			feature_a = _feature_key(
				triangle_id_a, faces_a[triangle_id_a], bary_a,
				triangles_a[triangle_id_a], distance_tolerance)
			feature_b = _feature_key(
				triangle_id_b, faces_b[triangle_id_b], bary_b,
				triangles_b[triangle_id_b], distance_tolerance)
			base_key = (feature_a, feature_b)
			key = base_key
			if key in point_coordinates:
				discrepancy = float(np.linalg.norm(point - point_coordinates[key]))
				if discrepancy > distance_tolerance:
					ambiguous_endpoints.append((base_key, pair, endpoint_index, discrepancy))
					key = ("unresolved", base_key, pair, endpoint_index)
			if key not in point_coordinates:
				point_coordinates[key] = np.array(point, dtype=np.float64, copy=True)
			point_keys.append(key)
			endpoint_data[key] = (bary_a, bary_b)

		segment_keys = ()
		if kind == "segment" and len(point_keys) == 2 and point_keys[0] != point_keys[1]:
			segment_key = tuple(sorted(point_keys, key=repr))
			segments_by_key.setdefault(segment_key, {})[pair] = tuple(
				endpoint_data[key] for key in segment_key)
			segment_keys = (segment_key,)
		contact = (
			triangle_id_a, triangle_id_b,
			int(polygons_a[triangle_id_a]), int(polygons_b[triangle_id_b]),
			kind, tuple(point_keys), segment_keys,
			tuple(endpoint_data[key] for key in point_keys), float(overlap_area),
		)
		contacts.append(contact)
		if kind in ("point", "coplanar_point"):
			isolated_keys.extend(point_keys)
		if kind.startswith("coplanar"):
			coplanar_contact_ids.append(len(contacts) - 1)
	narrow_seconds = perf_counter() - narrow_start

	graph_start = perf_counter()
	point_keys_sorted = sorted(point_coordinates, key=repr)
	point_id = {key: index for index, key in enumerate(point_keys_sorted)}
	points = _readonly(np.asarray(
		[point_coordinates[key] for key in point_keys_sorted], dtype=np.float64).reshape(-1, 3))
	segment_records = []
	segment_key_to_id = {}
	for segment_key in sorted(segments_by_key, key=repr):
		pair_map = segments_by_key[segment_key]
		triangle_pairs = tuple(sorted(pair_map))
		polygon_pairs = tuple(sorted({
			(int(polygons_a[a]), int(polygons_b[b])) for a, b in triangle_pairs
		}))
		canonical_pair = triangle_pairs[0]
		canonical_bary = pair_map[canonical_pair]
		pair_bary = tuple(
			(pair, pair_map[pair][0][0], pair_map[pair][0][1],
				pair_map[pair][1][0], pair_map[pair][1][1])
			for pair in triangle_pairs
		)
		segment_key_to_id[segment_key] = len(segment_records)
		segment_records.append(MeshIntersectionSegment(
			tuple(point_id[key] for key in segment_key), triangle_pairs,
			polygon_pairs, canonical_pair,
			(canonical_bary[0][0], canonical_bary[1][0]),
			(canonical_bary[0][1], canonical_bary[1][1]), pair_bary))

	graph_point_keys = sorted({key for segment_key in segments_by_key for key in segment_key}, key=repr)
	graph_point_id = {key: index for index, key in enumerate(graph_point_keys)}
	graph_vertices = _readonly(np.asarray(
		[point_coordinates[key] for key in graph_point_keys], dtype=np.float64).reshape(-1, 3))
	graph_edges = tuple(sorted({
		tuple(sorted(graph_point_id[key] for key in segment_key))
		for segment_key in segments_by_key
	}))
	paths, adjacency = _trace(graph_vertices, graph_edges)
	contours = tuple(
		IntersectionContour(_readonly(graph_vertices[list(ids)].copy()), ids, closed)
		for ids, closed in paths
	)
	components = []
	seen_vertices = set()
	for root in range(len(adjacency)):
		if root in seen_vertices:
			continue
		stack = [root]
		seen_vertices.add(root)
		component = []
		while stack:
			vertex = stack.pop()
			component.append(vertex)
			for neighbor in adjacency[vertex]:
				if neighbor not in seen_vertices:
					seen_vertices.add(neighbor)
					stack.append(neighbor)
		components.append(tuple(sorted(component)))
	graph_edge_to_segment = {
		tuple(sorted(graph_point_id[key] for key in segment_key)): segment_id
		for segment_id, segment_key in enumerate(sorted(segments_by_key, key=repr))
	}
	graph_provenance = tuple(
		segment_records[graph_edge_to_segment[edge]].triangle_pairs for edge in graph_edges
	)
	graph = IntersectionGraph(
		graph_vertices, graph_edges, tuple(map(len, adjacency)), tuple(components),
		tuple(index for index, row in enumerate(adjacency) if len(row) > 2),
		graph_provenance)

	unresolved_overlaps = _find_partial_overlaps(
		segment_records, points, distance_tolerance)
	result_contacts = tuple(MeshTriangleContact(
		triangle_a, triangle_b, polygon_a, polygon_b, kind,
		tuple(point_id[key] for key in keys),
		tuple(segment_key_to_id[segment_key] for segment_key in segment_keys),
		area, endpoint_bcs)
		for triangle_a, triangle_b, polygon_a, polygon_b, kind, keys,
			segment_keys, endpoint_bcs, area in contacts)
	graph_seconds = perf_counter() - graph_start
	statistics = MeshIntersectionStatistics(
		len(triangles_a), len(triangles_b), len(triangles_a) * len(triangles_b),
		len(pairs), len(pairs), len(contacts), broad_seconds, narrow_seconds,
		graph_seconds, perf_counter() - start_time)
	return MeshMeshIntersectionResult(
		result_contacts, points, tuple(segment_records), graph, contours,
		tuple(sorted({point_id[key] for key in isolated_keys})),
		tuple(coplanar_contact_ids), tuple(sorted(set(ambiguous_pairs))),
		tuple(ambiguous_endpoints), unresolved_overlaps,
		not ambiguous_endpoints and not unresolved_overlaps,
		degenerate_a, degenerate_b, distance_tolerance, angular_tolerance,
		statistics)
