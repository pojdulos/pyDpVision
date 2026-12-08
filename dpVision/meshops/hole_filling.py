"""Constrained planar filling for explicitly selected mesh domains."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from dpVision.mesh import Mesh
from .operations import _validate_input_mesh
from .topology import analyze_topology


class UnsupportedFillingError(NotImplementedError):
	"""A valid filling request outside the supported planar implementation."""


@dataclass(frozen=True)
class PlanarFillingDomain:
	"""Explicit outer boundary and optional preserved-island boundary loops.

	Loops contain source vertex IDs and omit the repeated closing ID. The outer
	loop is CCW and each hole loop CW in the inferred 2D parameterization.
	"""

	outer: tuple
	holes: tuple = ()

	def __post_init__(self):
		object.__setattr__(self, "outer", tuple(self.outer))
		object.__setattr__(self, "holes", tuple(tuple(loop) for loop in self.holes))


@dataclass(frozen=True)
class PlanarHoleFillResult:
	"""Detached patch and combined mesh retaining source vertex identities."""

	patch: Mesh
	combined: Mesh
	boundary_edges: tuple
	triangles: tuple
	planarity_error: float
	tolerance: float
	backend: str


def fill_planar_hole(mesh, domain, *, tolerance=None):
	"""Fill one explicit planar domain using constrained Delaunay triangulation.

	Shapely 2.1+ / GEOS 3.10+ is loaded on demand. The backend adds no Steiner
	vertices for polygon inputs; output connectivity references source vertex
	IDs. Face-indexed data and texture layouts are rejected because they cannot
	be transferred to generated faces without an explicit mapping policy.
	"""
	if type(mesh) is not Mesh:
		raise TypeError("mesh must be a base dpVision Mesh")
	if not isinstance(domain, PlanarFillingDomain):
		raise TypeError("domain must be a PlanarFillingDomain")
	try:
		import shapely
		from shapely.geometry import LineString, Point, Polygon
	except ImportError as exc:
		raise RuntimeError("planar hole filling requires Shapely 2.1 or newer") from exc
	if not hasattr(shapely, "constrained_delaunay_triangles"):
		raise RuntimeError("planar hole filling requires Shapely 2.1 or newer")
	vertices, _ = _validate_input_mesh(mesh)
	vertices = np.asarray(vertices, dtype=np.float64)
	if not np.all(np.isfinite(vertices)):
		raise ValueError("mesh vertices must be finite")
	if len(domain.outer) < 3:
		raise ValueError("outer boundary must contain at least three vertex IDs")
	loops = (domain.outer,) + domain.holes
	for loop_index, loop in enumerate(loops):
		if len(loop) < 3:
			raise ValueError(f"boundary loop {loop_index} must contain at least three IDs")
		if any(isinstance(i, bool) or not isinstance(i, Integral) for i in loop):
			raise TypeError(f"boundary loop {loop_index} IDs must be integers")
		if len(set(loop)) != len(loop):
			raise ValueError(f"boundary loop {loop_index} repeats a vertex ID")
		if any(i < 0 or i >= len(vertices) for i in loop):
			raise ValueError(f"boundary loop {loop_index} has an invalid vertex ID")
	all_edges = [(int(a), int(b)) for loop in loops
		for a, b in zip(loop, loop[1:] + loop[:1])]
	normalized = [tuple(sorted(edge)) for edge in all_edges]
	if len(set(normalized)) != len(normalized):
		raise ValueError("boundary loops contain repeated or shared edges")
	if len(set(i for loop in loops for i in loop)) != sum(map(len, loops)):
		raise ValueError("boundary loops share vertices; touching domains are ambiguous")
	topology = analyze_topology(mesh)
	if topology.non_manifold_edges or topology.malformed_polygon_edges:
		raise ValueError("source mesh has incompatible non-manifold or malformed topology")
	incidence = {edge: incident for edge, incident in zip(topology.edges, topology.edge_to_polygons)}
	orientations = {edge: directions for edge, directions in zip(topology.edges, topology.edge_orientations)}
	for edge in normalized:
		if edge not in incidence or len(incidence[edge]) != 1:
			raise ValueError(f"requested edge {edge} is not a source boundary edge")
		if orientations[edge][0] == 0:
			raise ValueError(f"requested edge {edge} has ambiguous source winding")
	boundary_degree = {}
	for a, b in topology.boundary_edges:
		boundary_degree[a] = boundary_degree.get(a, 0) + 1
		boundary_degree[b] = boundary_degree.get(b, 0) + 1
	if any(boundary_degree.get(int(i), 0) != 2 for loop in loops for i in loop):
		raise ValueError("requested boundary contains an open or branched boundary chain")
	if tolerance is None:
		extent = float(np.linalg.norm(np.ptp(vertices[[i for loop in loops for i in loop]], axis=0)))
		tol = max(extent, 1.0) * 1e-9
	else:
		if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
			raise TypeError("tolerance must be a real number")
		tol = float(tolerance)
		if not np.isfinite(tol) or tol <= 0:
			raise ValueError("tolerance must be finite and positive")
	ids = np.asarray([i for loop in loops for i in loop], dtype=np.int64)
	points = vertices[ids]
	center = points.mean(axis=0)
	_, singular, basis = np.linalg.svd(points - center, full_matrices=False)
	if singular[1] <= max(singular[0], 1.0) * np.finfo(float).eps * 32:
		raise ValueError("boundary domain is degenerate or numerically unresolved")
	normal = basis[-1]
	outer3 = vertices[np.asarray(domain.outer, dtype=np.int64)]
	newell = np.sum(np.cross(outer3, np.roll(outer3, -1, axis=0)), axis=0)
	if np.linalg.norm(newell) <= np.finfo(float).eps * max(singular[0] ** 2, 1.0) * 32:
		raise ValueError("outer boundary has numerically zero area")
	if np.dot(normal, newell) < 0:
		normal = -normal
	axis_x = outer3[1] - outer3[0]
	axis_x -= np.dot(axis_x, normal) * normal
	axis_x /= np.linalg.norm(axis_x)
	axis_y = np.cross(normal, axis_x)
	frame = np.column_stack((axis_x, axis_y))
	projected = (points - center) @ frame
	projected_by_id = {int(i): projected[k] for k, i in enumerate(ids)}
	planarity_error = float(np.max(np.abs((points - center) @ normal)))
	if planarity_error > tol:
		raise UnsupportedFillingError(
			f"boundary is not sufficiently planar (deviation {planarity_error:g})")
	rings = [np.asarray([projected_by_id[int(i)] for i in loop]) for loop in loops]
	areas = [0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1)
		- r[:, 1] * np.roll(r[:, 0], -1))) for r in rings]
	if areas[0] <= 0 or any(area >= 0 for area in areas[1:]):
		raise ValueError("outer loop must be CCW and hole loops clockwise")
	poly = Polygon(rings[0], rings[1:])
	if not poly.is_valid:
		raise ValueError("contours intersect, touch, or have invalid nesting")
	if poly.is_empty or poly.area <= tol * tol:
		raise ValueError("filling domain has degenerate area")
	if poly.minimum_clearance <= tol:
		raise UnsupportedFillingError("domain contains a numerically unresolved narrow passage")
	# The patch edge direction must oppose the existing oriented surface edge.
	for (a, b), edge in zip(all_edges, normalized):
		direction = orientations[edge][0]
		loop_direction = 1 if (a, b) == edge else -1
		if direction == loop_direction:
			raise ValueError(f"boundary loop orientation conflicts with source winding at edge {edge}")
	coord_to_id = {}
	for i in set(int(x) for loop in loops for x in loop):
		key = tuple((vertices[i] - center) @ frame)
		if key in coord_to_id and coord_to_id[key] != i:
			raise ValueError("distinct source vertices coincide in parameter space")
		coord_to_id[key] = i
	triangulation = shapely.constrained_delaunay_triangles(poly)
	triangles = []
	for tri in triangulation.geoms:
		coords = list(tri.exterior.coords)[:-1]
		if len(coords) != 3:
			raise RuntimeError("constrained backend returned a non-triangle")
		face = []
		for xy in coords:
			key = (float(xy[0]), float(xy[1]))
			if key not in coord_to_id:
				raise RuntimeError("backend introduced an unsupported Steiner vertex")
			face.append(coord_to_id[key])
		if len(set(face)) != 3:
			raise ValueError("triangulation produced repeated vertex IDs")
		q = vertices[np.asarray(face)]
		if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), normal) < 0:
			face[1], face[2] = face[2], face[1]
		triangles.append(tuple(face))
	if not triangles:
		raise ValueError("constrained triangulation produced no faces")
	expected_triangles = sum(map(len, loops)) + 2 * len(domain.holes) - 2
	if len(triangles) != expected_triangles:
		raise RuntimeError(
			"constrained triangulation is not minimal for the supplied boundary vertices")
	patch_edges = {}
	for face in triangles:
		q = vertices[np.asarray(face)].astype(np.float32)
		if (not np.all(np.isfinite(q)) or
				np.linalg.norm(np.cross(q[1]-q[0], q[2]-q[0])) == 0):
			raise ValueError("triangulation has a float32-degenerate triangle")
		for a, b in zip(face, face[1:] + face[:1]):
			e = tuple(sorted((a, b)))
			patch_edges[e] = patch_edges.get(e, 0) + 1
	boundary_set = set(normalized)
	if any(patch_edges.get(e) != 1 for e in boundary_set):
		raise RuntimeError("constrained triangulation failed to preserve a boundary edge")
	if any(n != (1 if edge in boundary_set else 2) for edge, n in patch_edges.items()):
		raise RuntimeError("constrained triangulation has invalid edge incidence")
	# Constrained Delaunay output must cover the domain exactly once.
	triangle_area = sum(float(t.area) for t in triangulation.geoms)
	if abs(triangle_area - poly.area) > max(tol * poly.length, poly.area * 1e-12):
		raise RuntimeError("triangulation does not cover the validated domain exactly")
	# Bounded intersection check against source triangles not incident to a domain edge.
	derived = np.asarray(mesh.getTriangles(), dtype=np.int64)
	for face in derived:
		face_edges = {tuple(sorted((int(a), int(b))))
			for a, b in zip(face, np.roll(face, -1))}
		p3 = vertices[face]
		d = (p3 - center) @ normal
		if np.all(np.abs(d) <= tol):
			xy = (p3 - center) @ frame
			if Polygon(xy).intersection(poly).area > tol * tol:
				raise ValueError("patch would overlap a coplanar source face")
			continue
		if face_edges & boundary_set:
			continue
		crossings = [p3[i] for i in range(3) if abs(d[i]) <= tol]
		for a, b in ((0, 1), (1, 2), (2, 0)):
			if (d[a] < -tol and d[b] > tol) or (d[b] < -tol and d[a] > tol):
				t = d[a] / (d[a] - d[b])
				crossings.append(p3[a] + t * (p3[b] - p3[a]))
		unique_crossings = []
		for point in crossings:
			if not any(np.linalg.norm(point - previous) <= tol for previous in unique_crossings):
				unique_crossings.append(point)
		if len(unique_crossings) >= 2:
			xy = (np.asarray(unique_crossings) - center) @ frame
			if LineString(xy).intersection(poly).length > tol:
				raise ValueError("patch would intersect a non-coplanar source face")
		elif len(unique_crossings) == 1:
			xy = (unique_crossings[0] - center) @ frame
			if poly.contains(Point(xy)):
				raise ValueError("patch would touch a source face inside the filled domain")
	for name in ("m_fcolors", "m_fnormals"):
		if np.asarray(getattr(mesh, name)).size:
			raise UnsupportedFillingError(f"populated {name} are unsupported")
	if np.asarray(mesh.m_tcoords).size or np.asarray(mesh.m_tindices).size:
		raise UnsupportedFillingError("populated texture coordinates/indices are unsupported")
	patch = mesh.deep_copy()
	if patch.hasPolygonTopology():
		patch.discardPolygonTopology()
	patch.m_faces = np.asarray(triangles, dtype=np.uint32)
	patch.m_fcolors = np.empty((0, 4), dtype=np.ubyte)
	patch.m_fnormals = np.empty((0, 3), dtype=np.float32)
	patch.m_tcoords = np.empty((0, 2), dtype=np.float32)
	patch.m_tindices = np.empty((0, 3), dtype=np.uint32)
	patch._invalidate_render_cache()
	combined = mesh.deep_copy()
	if combined.hasPolygonTopology():
		combined.setPolygons(list(combined.getPolygons()) + [list(face) for face in triangles])
		for name in ("m_vcolors", "m_vnormals"):
			setattr(combined, name, np.array(getattr(mesh, name), copy=True))
	else:
		combined.m_faces = np.vstack((combined.m_faces, np.asarray(triangles, dtype=np.uint32)))
	# Every filled boundary vertex must have one closed, connected vertex link.
	all_polygons = combined.getPolygons()
	for vertex_id in set(int(i) for loop in loops for i in loop):
		link = {}
		for face in all_polygons:
			row = [int(i) for i in face]
			if vertex_id not in row:
				continue
			k = row.index(vertex_id)
			a, b = row[k - 1], row[(k + 1) % len(row)]
			link.setdefault(a, []).append(b)
			link.setdefault(b, []).append(a)
		if not link or any(len(neighbors) != 2 for neighbors in link.values()):
			raise ValueError(f"filled vertex {vertex_id} has a non-manifold link")
		seen = set()
		stack = [next(iter(link))]
		while stack:
			current = stack.pop()
			if current in seen:
				continue
			seen.add(current)
			stack.extend(neighbor for neighbor in link[current] if neighbor not in seen)
		if len(seen) != len(link):
			raise ValueError(f"filled vertex {vertex_id} has a disconnected link")
	combined_topology = analyze_topology(combined)
	combined_incidence = {edge: incident for edge, incident in
		zip(combined_topology.edges, combined_topology.edge_to_polygons)}
	if any(len(combined_incidence.get(edge, ())) != 2 for edge in boundary_set):
		raise ValueError("integration did not produce two incident faces on every filled boundary edge")
	combined._invalidate_render_cache()
	combined.invalidate_bb()
	return PlanarHoleFillResult(patch, combined, tuple(normalized), tuple(triangles),
		planarity_error, tol,
		f"Shapely {shapely.__version__} / GEOS {shapely.geos_version_string} constrained Delaunay")
