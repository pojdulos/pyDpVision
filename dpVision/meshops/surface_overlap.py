"""Finite-sample estimates of proximity and normal agreement between surfaces."""

from dataclasses import dataclass
from math import ceil
from numbers import Integral, Real
from time import perf_counter

import numpy as np

from .spatial import ClosestPointResult, MeshSpatialIndex, _as_matrix


@dataclass(frozen=True)
class SurfaceOverlapDirection:
	"""Weighted classification and correspondence details for one direction."""

	total_area: float
	accepted_area: float
	distance_only_area: float
	normal_rejected_area: float
	overlap_fraction: float
	sample_count: int
	distance_accepted_sample_count: int
	normal_rejected_sample_count: int
	accepted_sample_count: int
	sample_positions: np.ndarray
	sample_barycentric: np.ndarray
	sample_triangle_ids: np.ndarray
	sample_polygon_ids: np.ndarray
	sample_area_weights: np.ndarray
	closest_points: np.ndarray
	distances: np.ndarray
	target_triangle_ids: np.ndarray
	target_polygon_ids: np.ndarray
	target_barycentric: np.ndarray
	angles_deg: np.ndarray
	distance_accepted: np.ndarray
	normal_accepted: np.ndarray
	accepted: np.ndarray
	triangle_accepted_area: np.ndarray
	triangle_coverage: np.ndarray
	polygon_accepted_area: np.ndarray
	polygon_coverage: np.ndarray
	participating_source_polygon_ids: tuple
	participating_target_polygon_ids: tuple
	distance_statistics: tuple
	angle_statistics: tuple


@dataclass(frozen=True)
class SurfaceOverlapResult:
	"""Directional finite-sampling estimates and measured phase timings."""

	a_to_b: SurfaceOverlapDirection
	b_to_a: SurfaceOverlapDirection
	distance_tolerance: float
	normal_angle_tolerance_deg: float
	sample_spacing: float
	normal_mode: str
	precision_warning: str
	effective_sample_spacings: tuple
	timings: tuple
	triangle_counts: tuple


def _readonly(array):
	array.flags.writeable = False
	return array


def _validate_mesh(mesh, name):
	from dpVision.mesh import Mesh
	if not isinstance(mesh, Mesh):
		raise TypeError(f"{name} must be a dpVision Mesh")


def _positive_real(value, name):
	if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
		raise TypeError(f"{name} must be a finite positive real number")
	value = float(value)
	if not np.isfinite(value) or value <= 0:
		raise ValueError(f"{name} must be finite and positive")
	return value


def _prepare(mesh, transform, name):
	_validate_mesh(mesh, name)
	vertices_source = np.asarray(mesh.m_vertices)
	if vertices_source.dtype.kind not in "iuf":
		raise ValueError(f"{name} vertices must contain real numeric coordinates")
	vertices = np.asarray(vertices_source, dtype=np.float64)
	faces = np.asarray(mesh.m_faces)
	if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not np.all(np.isfinite(vertices)):
		raise ValueError(f"{name} vertices must be finite with shape (N, 3)")
	if faces.ndim != 2 or faces.shape[1:] != (3,):
		raise ValueError(f"{name} derived triangles must have shape (T, 3)")
	if faces.dtype.kind not in "iu" or (faces.dtype.kind == "i" and np.any(faces < 0)) or np.any(faces >= len(vertices)):
		raise ValueError(f"{name} triangle connectivity is invalid")
	matrix = _as_matrix(transform)
	world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
	if not np.all(np.isfinite(world)):
		raise ValueError(f"{name} transforms to non-finite coordinates")
	triangles = world[faces]
	areas2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
	if not np.all(np.isfinite(areas2)):
		raise ValueError(f"{name} transformed triangle geometry is non-finite")
	return world, faces.astype(np.int64, copy=False), triangles, areas2 * 0.5, np.asarray(mesh.getTriangleToPolygon() if mesh.hasPolygonTopology() else np.arange(len(faces)), dtype=np.int64), mesh.polygonCount()


def _sample(triangles, areas, polygons, spacing, max_samples, name):
	valid = np.flatnonzero(areas > 0)
	steps = {}
	count = 0
	effective_spacing = 0.0
	for tid in valid:
		triangle = triangles[tid]
		longest = max(float(np.linalg.norm(triangle[1] - triangle[0])),
			float(np.linalg.norm(triangle[2] - triangle[1])),
			float(np.linalg.norm(triangle[0] - triangle[2])))
		ratio = longest / spacing
		if not np.isfinite(ratio):
			raise MemoryError(
				f"{name} requested sampling exceeds max_samples={max_samples} "
				f"at derived triangle {tid}; increase sample_spacing explicitly")
		n = max(1, ceil(ratio))
		required = n * n
		if count + required > max_samples:
			raise MemoryError(
				f"{name} requested sampling exceeds max_samples={max_samples} "
				f"at derived triangle {tid}; increase sample_spacing explicitly")
		steps[int(tid)] = n
		count += required
		effective_spacing = max(effective_spacing, longest / n)
	positions = np.empty((count, 3), dtype=np.float64)
	bary = np.empty((count, 3), dtype=np.float64)
	tri_ids = np.empty(count, dtype=np.int64)
	weights = np.empty(count, dtype=np.float64)
	polygon_ids = np.empty(count, dtype=np.int64)
	cursor = 0
	for tid in valid:
		n = steps[int(tid)]
		up_row, up_col = np.triu_indices(n)
		up_count = len(up_row)
		up_section = slice(cursor, cursor + up_count)
		bary[up_section, 1] = (up_row + 1 / 3) / n
		bary[up_section, 2] = (up_col - up_row + 1 / 3) / n
		bary[up_section, 0] = 1.0 - bary[up_section, 1] - bary[up_section, 2]
		positions[up_section] = bary[up_section] @ triangles[tid]
		if n > 1:
			down_row, down_col = np.triu_indices(n - 1)
			down_count = len(down_row)
			down_section = slice(cursor + up_count, cursor + up_count + down_count)
			bary[down_section, 1] = (down_row + 2 / 3) / n
			bary[down_section, 2] = (down_col - down_row + 2 / 3) / n
			bary[down_section, 0] = 1.0 - bary[down_section, 1] - bary[down_section, 2]
			positions[down_section] = bary[down_section] @ triangles[tid]
		next_cursor = cursor + n * n
		section = slice(cursor, next_cursor)
		tri_ids[section] = tid
		weights[section] = areas[tid] / (n * n)
		polygon_ids[section] = polygons[tid]
		cursor = next_cursor
	return positions, bary, tri_ids, weights, polygon_ids, effective_spacing


def _stats(values, weights, mask):
	if not np.any(mask):
		return (0, float("nan"), float("nan"), float("nan"))
	v, w = values[mask], weights[mask]
	order = np.argsort(v, kind="stable")
	v, w = v[order], w[order]
	cumulative = np.cumsum(w) / np.sum(w)
	return (int(len(v)), float(np.min(v)), float(np.average(v, weights=w)), float(v[np.searchsorted(cumulative, 0.95)]))


def analyze_surface_overlap(mesh_a, mesh_b, *, distance_tolerance, normal_angle_tolerance_deg,
		sample_spacing, normal_mode="unoriented", transform_a=None, transform_b=None,
		max_samples=2_000_000):
	"""Estimate directional surface proximity and face-normal agreement.

	Sampling uses centroids of both orientations in a regular triangular
	subdivision, producing ``n*n`` samples for ``n = ceil(longest_edge /
	sample_spacing)``. Equal weights conserve each derived triangle's area.
	``max_samples`` is a hard per-direction limit checked before sample array
	allocation; exceeding it raises MemoryError without coarsening. Both input
	meshes must satisfy ``MeshSpatialIndex`` target validation because the
	analysis queries in both directions.
	"""
	total_start = perf_counter()
	distance_tolerance = _positive_real(distance_tolerance, "distance_tolerance")
	spacing = _positive_real(sample_spacing, "sample_spacing")
	if isinstance(normal_angle_tolerance_deg, (bool, np.bool_)) or not isinstance(normal_angle_tolerance_deg, Real):
		raise TypeError("normal_angle_tolerance_deg must be a finite real number")
	angle_tolerance = float(normal_angle_tolerance_deg)
	if not np.isfinite(angle_tolerance) or not 0 <= angle_tolerance <= 180:
		raise ValueError("normal_angle_tolerance_deg must lie in [0, 180]")
	if not isinstance(normal_mode, str) or normal_mode not in ("unoriented", "oriented"):
		raise ValueError("normal_mode must be 'unoriented' or 'oriented'")
	if isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples <= 0:
		raise ValueError("max_samples must be a positive integer")
	prep_start = perf_counter()
	prepared = []
	for mesh, transform, name in ((mesh_a, transform_a, "mesh_a"), (mesh_b, transform_b, "mesh_b")):
		world, faces, tris, areas, polygons, polygon_count = _prepare(mesh, transform, name)
		prepared.append((world, faces, tris, areas, polygons, _as_matrix(transform), polygon_count))
	prep_time = perf_counter() - prep_start
	# MeshSpatialIndex rounds shifted coordinates to float32. Below this scale a
	# tolerance can be smaller than the backend's representable coordinate steps.
	scale = max(*(float(np.max(np.ptp(row[0], axis=0))) if len(row[0]) else 0.0 for row in prepared), 1.0)
	precision_floor = 8 * np.finfo(np.float32).eps * scale
	warning = "" if distance_tolerance >= precision_floor else f"distance_tolerance={distance_tolerance:g} is below estimated Open3D float32 precision scale {precision_floor:g}; small distances are not reliable"
	index_start = perf_counter()
	# Construct once per target and retain the actual index construction timings.
	index_a = MeshSpatialIndex(mesh_a, transform=transform_a) if len(prepared[0][2]) else None
	index_b = MeshSpatialIndex(mesh_b, transform=transform_b) if len(prepared[1][2]) else None
	index_time = perf_counter() - index_start
	# Direction helper accepts prepared indices to avoid rebuilding target BVHs.
	def direction(src, tgt, smesh, index, name):
		begin = perf_counter()
		triangles, areas, polygons = src[2], src[3], src[4]
		sampling_start = perf_counter()
		pos, bary, tids, weights, pids, effective_spacing = _sample(
			triangles, areas, polygons, spacing, int(max_samples), name)
		sampling_time = perf_counter() - sampling_start
		query_start = perf_counter()
		if index is None:
			cp = ClosestPointResult(_readonly(np.full((len(pos), 3), np.nan)),
				_readonly(np.full(len(pos), np.inf)), _readonly(np.full(len(pos), -1, dtype=np.int64)),
				_readonly(np.full(len(pos), -1, dtype=np.int64)), _readonly(np.full((len(pos), 3), np.nan)))
		else:
			cp = index.closest_points(pos)
		query_time = perf_counter() - query_start
		sn = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
		sl = np.linalg.norm(sn, axis=1); sn = np.divide(sn, sl[:, None], out=np.zeros_like(sn), where=sl[:, None] > 0)
		tn = np.cross(tgt[2][:, 1] - tgt[2][:, 0], tgt[2][:, 2] - tgt[2][:, 0])
		tl = np.linalg.norm(tn, axis=1); tn = np.divide(tn, tl[:, None], out=np.zeros_like(tn), where=tl[:, None] > 0)
		hit = (cp.triangle_ids >= 0) & (cp.triangle_ids < len(tn))
		angle = np.full(len(weights), np.nan)
		if np.any(hit):
			source_n = sn[tids[hit]]
			target_n = tn[cp.triangle_ids[hit]]
			dot = np.sum(source_n * target_n, axis=1)
			cross_components = np.cross(source_n, target_n)
			cross_length = np.linalg.norm(cross_components, axis=1)
			angle_dot = np.abs(dot) if normal_mode == "unoriented" else dot
			angles = np.degrees(np.arctan2(cross_length, angle_dot))
			if angle_tolerance == 0:
				# This is a floating-point error bound for the cross-product
				# determinant, not a geometric angular tolerance.
				products = np.stack((
					(np.abs(source_n[:, 1] * target_n[:, 2]) + np.abs(source_n[:, 2] * target_n[:, 1])),
					(np.abs(source_n[:, 2] * target_n[:, 0]) + np.abs(source_n[:, 0] * target_n[:, 2])),
					(np.abs(source_n[:, 0] * target_n[:, 1]) + np.abs(source_n[:, 1] * target_n[:, 0])),
				), axis=1)
				parallel_roundoff = np.all(np.abs(cross_components) <= 4 * np.finfo(np.float64).eps * products, axis=1)
				if normal_mode == "oriented":
					parallel_roundoff &= dot > 0
				angles[parallel_roundoff] = 0.0
			angle[hit] = angles
		dist_ok = hit & (cp.distances <= distance_tolerance)
		norm_ok = hit & (angle <= angle_tolerance)
		accepted = dist_ok & norm_ok
		distance_only_area = float(np.sum(weights[dist_ok]))
		normal_rejected = dist_ok & ~norm_ok
		normal_rejected_area = float(np.sum(weights[normal_rejected]))
		ta = np.bincount(tids[accepted], weights=weights[accepted], minlength=len(areas))
		tc = np.clip(np.divide(ta, areas, out=np.zeros_like(areas), where=areas > 0), 0.0, 1.0)
		pa = np.bincount(polygons[tids[accepted]], weights=weights[accepted], minlength=smesh.polygonCount()).astype(np.float64)
		pt = np.bincount(polygons, weights=areas, minlength=smesh.polygonCount()).astype(np.float64)
		pc = np.clip(np.divide(pa, pt, out=np.zeros_like(pa), where=pt > 0), 0.0, 1.0)
		total = float(np.sum(areas)); accepted_area = min(float(np.sum(weights[accepted])), total)
		result = SurfaceOverlapDirection(total, accepted_area, distance_only_area, normal_rejected_area,
			min(accepted_area / total, 1.0) if total else 0., len(weights), int(np.count_nonzero(dist_ok)),
			int(np.count_nonzero(normal_rejected)), int(np.count_nonzero(accepted)),
			_readonly(pos), _readonly(bary), _readonly(tids), _readonly(pids), _readonly(weights), cp.points, cp.distances,
			cp.triangle_ids, cp.source_polygon_ids, cp.barycentric, _readonly(angle), _readonly(dist_ok), _readonly(norm_ok),
			_readonly(accepted), _readonly(ta), _readonly(tc), _readonly(pa), _readonly(pc), tuple(np.flatnonzero(pa > 0)),
			tuple(np.unique(cp.source_polygon_ids[accepted]).tolist()), _stats(cp.distances, weights, hit), _stats(angle, weights, hit))
		return result, effective_spacing, sampling_time, query_time, perf_counter() - begin - sampling_time - query_time
	res_ab, eff_ab, s_ab, q_ab, agg_ab = direction(prepared[0], prepared[1], mesh_a, index_b, "mesh_a")
	res_ba, eff_ba, s_ba, q_ba, agg_ba = direction(prepared[1], prepared[0], mesh_b, index_a, "mesh_b")
	return SurfaceOverlapResult(res_ab, res_ba, distance_tolerance, angle_tolerance, spacing, normal_mode, warning,
		(eff_ab, eff_ba),
		(("preparation", prep_time), ("spatial_index_construction", index_time),
		 ("sampling", s_ab + s_ba), ("classification_aggregation", agg_ab + agg_ba), ("closest_point_queries", q_ab + q_ba),
		 ("total", perf_counter() - total_start)), (len(prepared[0][2]), len(prepared[1][2])))
