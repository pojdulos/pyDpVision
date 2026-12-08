"""Direct float64 ray intersections against derived Mesh triangles."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from dpVision.mesh import Mesh
from .spatial import RaycastResult, _as_matrix, _queries, _readonly


HIT_EDGE = np.uint8(1)
HIT_VERTEX = np.uint8(2)
CLASSIFICATION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class MeshRayIntersections:
	"""Backend-neutral CSR representation of reported mesh ray intersections.

	The direct NumPy producer returns raw discrete primitive intersections. The
	prepared Open3D producer returns backend-reported representative
	intersections and may omit primitive multiplicity at coincident geometry or
	shared boundaries. Rows sort by ray, parameter, then representative triangle ID.
	"""

	ray_splits: np.ndarray
	t: np.ndarray
	points: np.ndarray
	triangle_ids: np.ndarray
	source_polygon_ids: np.ndarray
	barycentric: np.ndarray
	flags: np.ndarray


def _rays(origins, directions, t_min, t_max):
	o = _queries(origins, "origins")
	d = _queries(directions, "directions")
	if len(o) != len(d):
		raise ValueError("origins and directions must have the same number of rows")
	if np.any(np.all(d == 0., axis=1)):
		raise ValueError("ray directions must be nonzero")
	lo = np.asarray(t_min, dtype=np.float64)
	hi = np.asarray(t_max, dtype=np.float64)
	if lo.ndim == 0: lo = np.full(len(o), lo)
	if hi.ndim == 0: hi = np.full(len(o), hi)
	if lo.shape != (len(o),) or hi.shape != (len(o),):
		raise ValueError("interval bounds must be scalars or have one value per ray")
	if not np.isfinite(lo).all() or np.isnan(hi).any() or np.isneginf(hi).any() or np.any(lo < 0.) or np.any(lo > hi):
		raise ValueError("intervals must satisfy finite 0 <= t_min <= t_max (t_max may be +inf)")
	return o, d, lo, hi


def _mesh_data(mesh, transform):
	if not isinstance(mesh, Mesh):
		raise TypeError("mesh must be a dpVision Mesh")
	v = np.asarray(mesh.m_vertices)
	f = np.asarray(mesh.m_faces)
	if v.ndim != 2 or v.shape[1:] != (3,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
		raise ValueError("mesh vertices must be a finite real array with shape (N, 3)")
	if f.ndim != 2 or f.shape[1:] != (3,) or f.dtype.kind not in "iu":
		raise ValueError("derived triangle connectivity must be an integer array with shape (T, 3)")
	if (f.dtype.kind == "i" and np.any(f < 0)) or np.any(f >= len(v)):
		raise ValueError("triangle connectivity contains an out-of-range vertex index")
	v = np.asarray(v, dtype=np.float64)
	f = np.asarray(f, dtype=np.int64)
	matrix = _as_matrix(transform)
	# Transform rays back to mesh coordinates. Parameter t is invariant because
	# both origin and direction are transformed by the same inverse affine map.
	try:
		inverse = np.linalg.inv(matrix)
	except np.linalg.LinAlgError as exc:
		raise ValueError("transform linear part must be invertible") from exc
	if mesh.hasPolygonTopology():
		polygons = np.asarray(mesh.getTriangleToPolygon())
		if polygons.shape != (len(f),) or polygons.dtype.kind not in "iu":
			raise ValueError("triangle-to-source-polygon mapping is malformed")
		if np.any(polygons < 0) or np.any(polygons >= mesh.polygonCount()):
			raise ValueError("triangle-to-source-polygon mapping contains invalid IDs")
		polygons = np.asarray(polygons, dtype=np.int64)
	else:
		polygons = np.arange(len(f), dtype=np.int64)
	return v, f, polygons, inverse


def _prepared(mesh, origins, directions, transform, t_min, t_max, chunk_size):
	if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size <= 0:
		raise ValueError("chunk_size must be a positive integer")
	o, d, lo, hi = _rays(origins, directions, t_min, t_max)
	v, f, polygons, inverse = _mesh_data(mesh, transform)
	with np.errstate(over="ignore", invalid="ignore"):
		local_o = o @ inverse[:3, :3].T + inverse[:3, 3]
		local_d = d @ inverse[:3, :3].T
	if not np.isfinite(local_o).all() or not np.isfinite(local_d).all() or np.any(np.all(local_d == 0., axis=1)):
		raise ValueError("transformed rays are not finite representable nonzero float64 vectors")
	return o, d, lo, hi, v, f, polygons, local_o, local_d, int(chunk_size)


def _triangle_chunk(vertices, faces, start, end):
	"""Prepare one bounded triangle chunk and validate exact degeneracy once."""
	ids = np.arange(start, end, dtype=np.int64)
	face_chunk = faces[start:end]
	valid_indices = ((face_chunk[:, 0] != face_chunk[:, 1])
		& (face_chunk[:, 1] != face_chunk[:, 2])
		& (face_chunk[:, 2] != face_chunk[:, 0]))
	ids = ids[valid_indices]
	tri = vertices[face_chunk[valid_indices]]
	with np.errstate(over="ignore", invalid="ignore"):
		e1 = tri[:, 1] - tri[:, 0]
		e2 = tri[:, 2] - tri[:, 0]
		area_cross = np.cross(e1, e2)
	if not (np.isfinite(e1).all() and np.isfinite(e2).all()
		and np.isfinite(area_cross).all()):
		raise ValueError(f"triangle geometry overflows float64 near derived triangle {start}")
	nonzero_area = np.any(area_cross != 0., axis=1)
	return ids[nonzero_area], tri[nonzero_area], e1[nonzero_area], e2[nonzero_area]


def _kernel(tri, e1, e2, origin, direction, lower, upper):
	"""Vectorized two-sided Moller-Trumbore; exact-zero determinant policy."""
	with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
		p = np.cross(np.broadcast_to(direction, e2.shape), e2)
		det = np.einsum("ij,ij->i", e1, p)
		candidate = np.isfinite(det) & (det != 0.)
		inv = np.zeros_like(det); inv[candidate] = 1. / det[candidate]
		tv = origin - tri[:, 0]
		u = np.einsum("ij,ij->i", tv, p) * inv
		q = np.cross(tv, e1)
		w = np.einsum("j,ij->i", direction, q) * inv
		t = np.einsum("ij,ij->i", e2, q) * inv
	if not (np.isfinite(p).all() and np.isfinite(det).all() and np.isfinite(tv).all()
		and np.isfinite(q).all() and np.isfinite(u).all() and np.isfinite(w).all()
		and np.isfinite(t).all()):
		raise ValueError("ray-triangle arithmetic overflowed float64")
	valid = candidate & np.isfinite(u) & np.isfinite(w) & np.isfinite(t)
	valid &= (u >= 0.) & (w >= 0.) & (u + w <= 1.) & (t >= lower) & (t <= upper)
	return valid, t, u, w


def _classify_barycentric(barycentric, *, tolerance=CLASSIFICATION_TOLERANCE):
	"""Classify edge proximity, then vertex proximity, from accepted barycentrics."""
	bary = np.asarray(barycentric, dtype=np.float64)
	flags = np.zeros(len(bary), dtype=np.uint8)
	near_zero_count = np.count_nonzero(bary <= tolerance, axis=1)
	flags[near_zero_count >= 1] |= HIT_EDGE
	flags[near_zero_count >= 2] |= HIT_VERTEX
	return flags


def intersect_mesh_rays(mesh, origins, directions, *, t_min=0., t_max=np.inf,
					transform=None, chunk_size=32768):
	"""Return raw discrete primitive hits from the direct NumPy producer.

	Directions are unnormalized and ``t`` is the ray parameter, not distance.
	No geometric deduplication is done; coplanar overlap has no discrete result.
	``transform`` maps mesh-local to
	query coordinates. Classification uses barycentric tolerance 1e-12 and does
	not expand intersection acceptance. Result arrays are owned and read-only.
	"""
	data = _prepared(mesh, origins, directions, transform, t_min, t_max, chunk_size)
	o, d, lo, hi, v, f, source, local_o, local_d, chunk = data
	ray_parts, t_parts, id_parts, u_parts, w_parts = [], [], [], [], []
	for start in range(0, len(f), chunk):
		ids, tri, e1, e2 = _triangle_chunk(v, f, start, min(start + chunk, len(f)))
		if not len(ids): continue
		for ri, (origin, direction) in enumerate(zip(local_o, local_d)):
			ok, times, u, w = _kernel(tri, e1, e2, origin, direction, lo[ri], hi[ri])
			if not np.any(ok): continue
			count = np.count_nonzero(ok)
			ray_parts.append(np.full(count, ri, dtype=np.int64))
			t_parts.append(times[ok].copy())
			id_parts.append(ids[ok].copy())
			u_parts.append(u[ok].copy())
			w_parts.append(w[ok].copy())
	ray_ids = np.concatenate(ray_parts) if ray_parts else np.empty(0, dtype=np.int64)
	t = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.float64)
	ids = np.concatenate(id_parts) if id_parts else np.empty(0, dtype=np.int64)
	u = np.concatenate(u_parts) if u_parts else np.empty(0, dtype=np.float64)
	w = np.concatenate(w_parts) if w_parts else np.empty(0, dtype=np.float64)
	order = np.lexsort((ids, t, ray_ids)) if len(t) else np.empty(0, dtype=np.int64)
	ray_ids, t, ids, u, w = (array[order] for array in (ray_ids, t, ids, u, w))
	counts = np.bincount(ray_ids, minlength=len(o)) if len(t) else np.zeros(len(o), dtype=np.int64)
	splits = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
	bary = np.column_stack((1. - u - w, u, w)) if len(t) else np.empty((0, 3), dtype=np.float64)
	flags = _classify_barycentric(bary)
	points = np.empty((len(t), 3), dtype=np.float64)
	if len(t):
		with np.errstate(over="ignore", invalid="ignore"):
			points = o[ray_ids] + t[:, None] * d[ray_ids]
		if not np.isfinite(points).all():
			raise ValueError("intersection positions overflow float64")
	return MeshRayIntersections(*(_readonly(a) for a in (
		splits, t, points, ids, source[ids], bary, flags)))


def cast_mesh_rays(mesh, origins, directions, *, t_min=0., t_max=np.inf,
				   transform=None, chunk_size=32768):
	"""Return nearest hits with barycentric edge/vertex flags when available.

	Exact parameter ties choose the lowest derived triangle ID. Directions are
	not normalized; ``t`` is not generally a physical distance. ``transform``
	maps mesh-local into query coordinates, and misses use the existing result
	sentinels. Arrays retain a leading ray dimension, including one-ray queries.
	Direct results provide a uint8 ``flags`` array; miss flags are zero. ``None``
	means classification is unavailable from a legacy result producer.
	"""
	data = _prepared(mesh, origins, directions, transform, t_min, t_max, chunk_size)
	o, d, lo, hi, v, f, source, local_o, local_d, chunk = data
	n = len(o)
	hit = np.zeros(n, bool); times = np.full(n, np.inf)
	ids = np.full(n, -1, np.int64); bary = np.full((n, 3), np.nan)
	for start in range(0, len(f), chunk):
		tri_ids, tri, e1, e2 = _triangle_chunk(v, f, start, min(start + chunk, len(f)))
		if not len(tri_ids): continue
		for ri, (origin, direction) in enumerate(zip(local_o, local_d)):
			ok, candidate_t, u, w = _kernel(
				tri, e1, e2, origin, direction, lo[ri], hi[ri])
			if not np.any(ok): continue
			best_t = np.min(candidate_t[ok])
			candidates = np.flatnonzero(ok & (candidate_t == best_t))
			j = candidates[np.argmin(tri_ids[candidates])]
			best_id = int(tri_ids[j])
			if not hit[ri] or best_t < times[ri] or (best_t == times[ri] and best_id < ids[ri]):
				hit[ri] = True; times[ri] = best_t; ids[ri] = best_id
				bary[ri] = (1. - u[j] - w[j], u[j], w[j])
	points = np.full((n, 3), np.nan)
	points[hit] = o[hit] + times[hit, None] * d[hit]
	if not np.isfinite(points[hit]).all():
		raise ValueError("intersection positions overflow float64")
	source_ids = np.full(n, -1, np.int64); source_ids[hit] = source[ids[hit]]
	flags = np.zeros(n, dtype=np.uint8)
	flags[hit] = _classify_barycentric(bary[hit])
	return RaycastResult(*(_readonly(a) for a in (hit, times, points, ids, source_ids, bary, flags)))
