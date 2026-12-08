"""Float64 mesh-plane intersection graphs and deterministic contour paths."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from dpVision.mesh import Mesh


@dataclass(frozen=True)
class IntersectionContour:
	"""Ordered contour points; closed contours omit a repeated endpoint."""

	points: np.ndarray
	vertex_ids: tuple
	closed: bool

	@property
	def length(self):
		"""Return the polyline length in the coordinate frame's units."""
		if len(self.points) < 2:
			return 0.0
		segments = np.diff(self.points, axis=0)
		length = float(np.linalg.norm(segments, axis=1).sum())
		if self.closed:
			length += float(np.linalg.norm(self.points[0] - self.points[-1]))
		return length


@dataclass(frozen=True)
class IntersectionGraph:
	"""Unique intersection vertices and undirected edges with degree diagnostics."""

	vertices: np.ndarray
	edges: tuple
	degrees: tuple
	components: tuple
	branch_vertices: tuple
	provenance: tuple


@dataclass(frozen=True)
class PlaneIntersectionResult:
	"""Intersection graph, paths, normalized plane and numerical policy metadata."""

	graph: IntersectionGraph
	contours: tuple
	origin: np.ndarray
	normal: np.ndarray
	tolerance: float
	ambiguous_triangle_ids: tuple


def _points(value, name):
	arr = np.asarray(value)
	if arr.dtype.kind not in "iuf":
		raise TypeError(f"{name} must contain real numeric coordinates")
	arr = np.asarray(arr, dtype=np.float64)
	if arr.shape != (3,) or not np.all(np.isfinite(arr)):
		raise ValueError(f"{name} must be a finite vector with shape (3,)")
	return arr


def _matrix(value):
	if value is None:
		return np.eye(4, dtype=np.float64)
	mat = np.asarray(value, dtype=np.float64)
	if (mat.shape != (4, 4) or not np.all(np.isfinite(mat))
			or not np.allclose(mat[3], (0, 0, 0, 1), rtol=0, atol=1e-12)):
		raise ValueError("transform must be a finite affine 4x4 matrix")
	if np.linalg.slogdet(mat[:3, :3])[0] == 0:
		raise ValueError("transform linear part must be invertible")
	return mat


def _readonly(arr):
	arr.flags.writeable = False
	return arr


def _trace(vertices, edges):
	adj = [[] for _ in vertices]
	for a, b in edges:
		adj[a].append(b)
		adj[b].append(a)
	for row in adj:
		row.sort()
	remaining = set(edges)
	paths = []
	# Start maximal paths at every non-degree-two vertex, stopping at the next one.
	for start in range(len(vertices)):
		if len(adj[start]) == 2:
			continue
		for neighbor in adj[start]:
			e = (min(start, neighbor), max(start, neighbor))
			if e not in remaining:
				continue
			remaining.remove(e)
			ids = [start, neighbor]
			prev, cur = start, neighbor
			while len(adj[cur]) == 2:
				nxt = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
				e = (min(cur, nxt), max(cur, nxt))
				if e not in remaining:
					break
				remaining.remove(e)
				ids.append(nxt)
				prev, cur = cur, nxt
			closed = len(ids) > 2 and ids[-1] == ids[0]
			if closed:
				ids.pop()
			paths.append((tuple(ids), closed))
	# Remaining edges are isolated degree-two cycles.
	while remaining:
		a, b = min(remaining)
		remaining.remove((a, b))
		ids, prev, cur = [a, b], a, b
		while cur != a:
			choices = [n for n in adj[cur] if n != prev and (min(cur, n), max(cur, n)) in remaining]
			if not choices:
				break
			nxt = min(choices)
			remaining.remove((min(cur, nxt), max(cur, nxt)))
			ids.append(nxt)
			prev, cur = cur, nxt
		if ids[-1] == a:
			ids.pop()
			paths.append((tuple(ids), True))
		else:
			paths.append((tuple(ids), False))
	paths.sort(key=lambda item: (item[0], item[1]))
	return tuple(paths), tuple(tuple(row) for row in adj)


def intersect_mesh_plane(mesh, origin, normal, tolerance=None, transform=None):
	"""Intersect derived mesh triangles with a plane, preserving graph topology.

	The plane and output use mesh-local coordinates unless ``transform`` maps
	vertices into an explicit shared frame. Parent transforms are never composed.
	Default tolerance is 1e-12 times the transformed mesh extent (or 1e-12 for
	empty/point-like input); explicit tolerance is an absolute distance. Coplanar
	triangle regions contribute only their boundary edges. Shared original
	vertices/edges are keyed topologically; derived triangulation diagonals may
	appear as graph vertices but are not emitted as coplanar region boundaries.
	"""
	if not isinstance(mesh, Mesh):
		raise TypeError("mesh must be a dpVision Mesh")
	o = _points(origin, "origin")
	n = _points(normal, "normal")
	nlen = float(np.linalg.norm(n))
	if nlen == 0 or not np.isfinite(nlen):
		raise ValueError("normal must be nonzero")
	n = n / nlen
	mat = _matrix(transform)
	verts = np.asarray(mesh.m_vertices)
	faces = np.asarray(mesh.getTriangles())
	if verts.ndim != 2 or verts.shape[1] != 3 or verts.dtype.kind not in "iuf" or not np.all(np.isfinite(verts)):
		raise ValueError("mesh vertices must be finite real coordinates with shape (N, 3)")
	if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
		raise ValueError("derived triangles must have integer shape (T, 3)")
	if faces.size and (np.any(faces < 0) or np.any(faces >= len(verts))):
		raise ValueError("triangle connectivity contains an out-of-range vertex index")
	if faces.size and (np.any(faces[:, 0] == faces[:, 1])
			or np.any(faces[:, 1] == faces[:, 2])
			or np.any(faces[:, 2] == faces[:, 0])):
		raise ValueError("derived triangles with repeated vertex indices are unsupported")
	world = np.asarray(verts, dtype=np.float64) @ mat[:3, :3].T + mat[:3, 3]
	if not np.all(np.isfinite(world)):
		raise ValueError("transformed mesh coordinates are non-finite")
	for start in range(0, len(faces), 262144):
		triangles = world[faces[start:start + 262144]]
		area2 = np.linalg.norm(np.cross(
			triangles[:, 1] - triangles[:, 0],
			triangles[:, 2] - triangles[:, 0]), axis=1)
		if np.any(area2 == 0):
			raise ValueError(f"mesh contains a zero-area derived triangle near ID {start}")
	extent = float(np.linalg.norm(np.ptp(world, axis=0))) if len(world) else 0.0
	if tolerance is None:
		tol = max(extent, 1.0) * 1e-12
	else:
		if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
			raise TypeError("tolerance must be a finite nonnegative real number")
		tol = float(tolerance)
		if not np.isfinite(tol) or tol < 0:
			raise ValueError("tolerance must be finite and nonnegative")
	d = (world - o) @ n
	triangle_distances = d[faces]
	coplanar_triangle_ids = np.flatnonzero(np.all(np.abs(triangle_distances) <= tol, axis=1))
	candidate_triangle_ids = np.flatnonzero(
		(triangle_distances.min(axis=1) <= tol)
		& (triangle_distances.max(axis=1) >= -tol)
		& ~np.all(np.abs(triangle_distances) <= tol, axis=1))
	# Vertex keys distinguish exact topology from geometric proximity.
	points = {}
	segments = set()
	segment_prov = {}
	coplanar_edges = {}
	ambiguity_band = 8 * np.finfo(np.float64).eps * max(extent, 1.0)
	ambiguous = (np.flatnonzero(np.any(
		(np.abs(np.abs(triangle_distances) - tol) <= ambiguity_band), axis=1)).tolist()
		if tol > 0 else [])
	mapping = mesh.getTriangleToPolygon()
	for ti in candidate_triangle_ids:
		tri = faces[ti]
		ids = tuple(int(x) for x in tri)
		s = d[list(ids)]
		on = np.abs(s) <= tol
		if np.all(on):
			for j in range(3):
				a, b = ids[j], ids[(j + 1) % 3]
				key = (min(a, b), max(a, b))
				coplanar_edges.setdefault(key, []).append(ti)
			continue
		hits = {}
		for j in range(3):
			ia, ib = ids[j], ids[(j + 1) % 3]
			sa, sb = s[j], s[(j + 1) % 3]
			if on[j]:
				key = ("v", ia)
				hits[key] = world[ia]
			elif on[(j + 1) % 3]:
				key = ("v", ib)
				hits[key] = world[ib]
			elif (sa < -tol and sb > tol) or (sa > tol and sb < -tol):
				lo, hi = min(ia, ib), max(ia, ib)
				t = d[lo] / (d[lo] - d[hi])
				ekey = ("e", lo, hi)
				hits[ekey] = world[lo] + t * (world[hi] - world[lo])
		if len(hits) == 2:
			keys = sorted(hits, key=repr)
			for key, point in hits.items():
				points.setdefault(key, point)
			a, b = keys
			sa = tuple(sorted((a, b), key=repr))
			if a != b and np.linalg.norm(points[a] - points[b]) > 0:
				segments.add(sa)
				segment_prov.setdefault(sa, set()).add(ti)
		elif len(hits) > 2:
			ambiguous.append(ti)
	for ti in coplanar_triangle_ids:
		tri = faces[ti]
		for j in range(3):
			a, b = int(tri[j]), int(tri[(j + 1) % 3])
			key = (min(a, b), max(a, b))
			coplanar_edges.setdefault(key, []).append(int(ti))
	for (a, b), tris in coplanar_edges.items():
		if len(tris) == 1:
			ka, kb = ("v", a), ("v", b)
			points.setdefault(ka, world[a])
			points.setdefault(kb, world[b])
			seg = tuple(sorted((ka, kb), key=repr))
			segments.add(seg)
			segment_prov.setdefault(seg, set()).update(tris)
	# Deterministic IDs use key order, never a distance-based weld.
	keys = sorted({key for edge in segments for key in edge}, key=repr)
	key_id = {key: i for i, key in enumerate(keys)}
	coords = np.array([points[key] for key in keys], dtype=np.float64).reshape(-1, 3)
	edges = tuple(sorted({tuple(sorted((key_id[a], key_id[b]))) for a, b in segments}))
	prov = tuple(tuple(sorted(segment_prov.get(tuple(sorted((keys[a], keys[b]), key=repr)), ()))) for a, b in edges)
	paths, adj = _trace(coords, edges)
	components = []
	seen = set()
	for start in range(len(coords)):
		if start in seen:
			continue
		stack, comp = [start], []
		seen.add(start)
		while stack:
			v = stack.pop(); comp.append(v)
			for u in adj[v]:
				if u not in seen:
					seen.add(u); stack.append(u)
		components.append(tuple(sorted(comp)))
	contours = tuple(IntersectionContour(_readonly(coords[list(ids)].copy()), ids, closed)
		for ids, closed in paths)
	graph = IntersectionGraph(_readonly(coords), edges, tuple(map(len, adj)),
		tuple(components), tuple(i for i, row in enumerate(adj) if len(row) > 2), prov)
	return PlaneIntersectionResult(graph, contours, _readonly(o.copy()), _readonly(n.copy()),
		tol, tuple(sorted(set(ambiguous))))


def contours_to_annotation_paths(result, parent=None):
	"""Create AnnotationPath scene objects for each extracted contour."""
	from dpVision.annotationPath import AnnotationPath
	return tuple(AnnotationPath(contour.points, parent=parent, closed=contour.closed)
		for contour in result.contours)
