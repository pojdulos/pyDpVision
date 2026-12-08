"""Optional Open3D-backed prepared spatial queries for Mesh surfaces."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from dpVision.mesh import Mesh


@dataclass(frozen=True)
class ClosestPointResult:
	"""Closest surface result arrays; all rows follow the input point order."""

	points: np.ndarray
	distances: np.ndarray
	triangle_ids: np.ndarray
	source_polygon_ids: np.ndarray
	barycentric: np.ndarray


@dataclass(frozen=True)
class RaycastResult:
	"""First-hit rays; optional flags are ``None`` when classification is unavailable.

	The default preserves the six-argument constructor and existing producers.
	Direct MeshOps queries provide per-ray flags; legacy producers may leave them
	unset without implying a classified ordinary hit.
	"""

	hit: np.ndarray
	t: np.ndarray
	points: np.ndarray
	triangle_ids: np.ndarray
	source_polygon_ids: np.ndarray
	barycentric: np.ndarray
	flags: np.ndarray | None = None


def _readonly(array):
	array.flags.writeable = False
	return array


def _queries(value, name):
	array = np.asarray(value)
	if array.dtype.kind not in "iuf":
		raise TypeError(f"{name} must contain real numeric coordinates")
	array = np.asarray(array, dtype=np.float64)
	if array.ndim == 1 and array.shape == (3,):
		array = array.reshape(1, 3)
	if array.ndim != 2 or array.shape[1] != 3:
		raise ValueError(f"{name} must have shape (3,) or (N, 3)")
	if not np.all(np.isfinite(array)):
		raise ValueError(f"{name} contains non-finite values")
	return array


def _as_matrix(transform):
	if transform is None:
		return np.eye(4, dtype=np.float64)
	matrix = np.asarray(transform, dtype=np.float64)
	if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
		raise ValueError("transform must be a finite 4x4 affine matrix")
	if not np.allclose(matrix[3], (0., 0., 0., 1.), rtol=0., atol=1e-12):
		raise ValueError("transform must be affine with last row [0, 0, 0, 1]")
	if np.linalg.slogdet(matrix[:3, :3])[0] == 0:
		raise ValueError("transform linear part must be invertible")
	return np.array(matrix, copy=True)


class MeshSpatialIndex:
	"""Own a snapshot of a Mesh surface and answer batched spatial queries.

	``transform`` maps source local coordinates into the index coordinate frame.
	Pass a mesh world transform to construct a true world-space surface index;
	no scene hierarchy is inspected. Inputs and outputs use that same frame.
	"""

	def __init__(self, mesh: Mesh, *, transform=None, batch_size: int = 65536):
		if not isinstance(mesh, Mesh):
			raise TypeError("mesh must be a dpVision Mesh")
		if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
			raise ValueError("batch_size must be a positive integer")
		self.batch_size = int(batch_size)
		matrix = _as_matrix(transform)
		vertices = np.asarray(mesh.m_vertices)
		faces = np.asarray(mesh.m_faces)
		if vertices.ndim != 2 or vertices.shape[1] != 3:
			raise ValueError("mesh vertices must have shape (N, 3)")
		if faces.ndim != 2 or faces.shape[1] != 3:
			raise ValueError("derived mesh triangles must have shape (T, 3)")
		if not len(vertices) or not len(faces):
			raise ValueError("spatial index requires nonempty vertices and triangles")
		if vertices.dtype.kind not in "iuf" or not np.all(np.isfinite(vertices)):
			raise ValueError("mesh vertices must be finite real coordinates")
		if faces.dtype.kind not in "iu":
			raise ValueError("triangle connectivity must contain integer indices")
		if (faces.dtype.kind == "i" and np.any(faces < 0)) or np.any(faces >= len(vertices)):
			raise ValueError("triangle connectivity contains an out-of-range vertex index")
		if len(faces) > np.iinfo(np.uint32).max or np.max(faces) > np.iinfo(np.uint32).max:
			raise ValueError("mesh connectivity exceeds Open3D UInt32 limits")
		faces32 = np.ascontiguousarray(faces, dtype=np.uint32)
		if np.any(faces32[:, 0] == faces32[:, 1]) or np.any(faces32[:, 1] == faces32[:, 2]) or np.any(faces32[:, 2] == faces32[:, 0]):
			raise ValueError("degenerate triangles with repeated vertex indices are unsupported")
		coordinates = np.asarray(vertices, dtype=np.float64)
		world = coordinates @ matrix[:3, :3].T + matrix[:3, 3]
		if not np.all(np.isfinite(world)):
			raise ValueError("mesh transforms to non-finite coordinates")
		# Bound temporary triangle validation arrays for multi-million-face inputs.
		for start in range(0, len(faces32), 262144):
			triangle = world[faces32[start:start + 262144]]
			area2 = np.linalg.norm(np.cross(
				triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]), axis=1)
			if not np.all(np.isfinite(area2)) or np.any(area2 == 0):
				raise ValueError(
					f"mesh contains non-finite or zero-area triangles in the index frame "
					f"near derived triangle {start}")
		self.triangle_count = len(faces)
		self.vertex_count = len(vertices)
		self.polygon_count = mesh.polygonCount()
		if mesh.hasPolygonTopology():
			mapping = np.asarray(mesh.getTriangleToPolygon())
			if mapping.shape != (len(faces),) or mapping.dtype.kind not in "iu":
				raise ValueError("mesh derived triangle-to-polygon mapping is malformed")
			if np.any(mapping < 0) or np.any(mapping >= mesh.polygonCount()):
				raise ValueError("mesh triangle-to-polygon mapping contains an invalid source polygon ID")
			self.source_polygon_ids = _readonly(np.array(mapping, dtype=np.int64, copy=True))
		else:
			self.source_polygon_ids = _readonly(np.arange(len(faces), dtype=np.int64))
		self.transform = _readonly(matrix)
		# A float64 bbox-center origin reduces float32 conversion loss for offset meshes.
		self._origin = world.min(axis=0) * 0.5 + world.max(axis=0) * 0.5
		shifted = world - self._origin
		f32max = np.finfo(np.float32).max
		if not np.all(np.isfinite(shifted)) or np.max(np.abs(shifted)) > f32max:
			raise ValueError("transformed mesh range cannot be represented by Open3D float32 coordinates")
		self._vertices = np.ascontiguousarray(shifted, dtype=np.float32)
		self._faces = faces32
		for start in range(0, len(faces32), 262144):
			triangle = self._vertices[faces32[start:start + 262144]].astype(np.float64)
			area2 = np.linalg.norm(np.cross(
				triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]), axis=1)
			if np.any(area2 == 0):
				raise ValueError(
					f"float32 precision collapses a triangle near derived triangle {start}")
		try:
			import open3d as o3d
		except ImportError as exc:
			raise ImportError(
				"MeshSpatialIndex requires optional Open3D 0.20.0; install it with "
				"`python -m pip install open3d==0.20.0`") from exc
		try:
			self._o3d = o3d
			self._scene = o3d.t.geometry.RaycastingScene()
			geometry = o3d.t.geometry.TriangleMesh(
				o3d.core.Tensor(self._vertices), o3d.core.Tensor(self._faces))
			self._scene.add_triangles(geometry)
		except (RuntimeError, MemoryError) as exc:
			raise RuntimeError(
				f"Open3D spatial index construction failed for {len(self._vertices)} vertices "
				f"and {len(self._faces)} triangles: {exc}") from exc

	def _batches(self, count):
		for start in range(0, count, self.batch_size):
			yield start, min(start + self.batch_size, count)

	def closest_points(self, points) -> ClosestPointResult:
		"""Return closest points for ``(3,)`` or ``(N,3)`` queries.

		Every result field retains a leading query dimension. Barycentric rows are
		weights for triangle vertices 0, 1, 2 and sum to one.
		"""
		queries = _queries(points, "points")
		count = len(queries)
		locations = np.empty((count, 3), dtype=np.float64)
		distances = np.empty(count, dtype=np.float64)
		triangle_ids = np.empty(count, dtype=np.int64)
		barycentric = np.empty((count, 3), dtype=np.float64)
		for start, end in self._batches(count):
			try:
				shifted = queries[start:end] - self._origin
				if not np.all(np.isfinite(shifted)) or np.max(np.abs(shifted), initial=0.) > np.finfo(np.float32).max:
					raise ValueError("query range cannot be represented by Open3D float32 coordinates")
				q = np.ascontiguousarray(shifted, dtype=np.float32)
				answer = self._scene.compute_closest_points(self._o3d.core.Tensor(q))
			except ValueError:
				raise
			except (RuntimeError, MemoryError) as exc:
				raise RuntimeError(f"closest-point query failed for {end-start} points: {exc}") from exc
			ids = answer["primitive_ids"].numpy().astype(np.int64)
			uv = answer["primitive_uvs"].numpy().astype(np.float64)
			loc = answer["points"].numpy().astype(np.float64) + self._origin
			triangle_ids[start:end] = ids
			locations[start:end] = loc
			barycentric[start:end] = np.column_stack((1. - uv.sum(axis=1), uv))
			distances[start:end] = np.linalg.norm(queries[start:end] - loc, axis=1)
		return ClosestPointResult(*(_readonly(a) for a in (
			locations, distances, triangle_ids,
			self.source_polygon_ids[triangle_ids], barycentric)))

	def _ray_inputs(self, origins, directions, t_min, t_max):
		orig = _queries(origins, "origins")
		dirs = _queries(directions, "directions")
		if len(orig) != len(dirs):
			raise ValueError("origins and directions must have the same number of rows")
		if np.any(np.all(dirs == 0., axis=1)):
			raise ValueError("ray directions must be nonzero")
		lo = np.asarray(t_min, dtype=np.float64)
		hi = np.asarray(t_max, dtype=np.float64)
		if lo.ndim == 0: lo = np.full(len(orig), lo)
		if hi.ndim == 0: hi = np.full(len(orig), hi)
		if lo.shape != (len(orig),) or hi.shape != (len(orig),):
			raise ValueError("interval bounds must be scalars or have one value per ray")
		if (not np.isfinite(lo).all() or np.isnan(hi).any() or np.isneginf(hi).any()
			or np.any(lo < 0.) or np.any(lo > hi)):
			raise ValueError("intervals must satisfy finite 0 <= t_min <= t_max (t_max may be +inf)")
		if np.any(lo > np.finfo(np.float32).max):
			raise ValueError("t_min exceeds the representable Open3D float32 parameter range")
		return orig, dirs, lo, hi

	def _ray_batch(self, origins, directions, lower, start, end):
		# Shifting makes Open3D's first hit the first eligible hit. Float32 conversion
		# means this cannot promise exact endpoint inclusion.
		with np.errstate(over="ignore", invalid="ignore"):
			shifted = (origins[start:end] - self._origin) + lower[start:end, None] * directions[start:end]
			rays = np.column_stack((shifted, directions[start:end]))
		if not np.isfinite(rays).all() or np.max(np.abs(rays), initial=0.) > np.finfo(np.float32).max:
			raise ValueError("ray coordinate range cannot be represented by Open3D float32 values")
		rays = np.ascontiguousarray(rays, dtype=np.float32)
		if np.any(np.all(rays[:, 3:] == 0., axis=1)):
			raise ValueError("ray direction magnitude underflows Open3D float32 precision")
		return np.ascontiguousarray(rays, dtype=np.float32)

	def cast_rays(self, origins, directions, *, t_min=0., t_max=np.inf) -> RaycastResult:
		"""Return first forward ray hit; directions are not normalized implicitly.

		The ray equation is ``origin + t * direction`` for ``t >= 0``. On misses,
		``hit=False``, IDs are -1, ``t=inf``, and points/barycentrics are NaN.
		"""
		from .ray_intersection import _classify_barycentric
		orig, dirs, lower, upper = self._ray_inputs(origins, directions, t_min, t_max)
		count = len(orig)
		hit = np.zeros(count, dtype=bool)
		t = np.full(count, np.inf, dtype=np.float64)
		locations = np.full((count, 3), np.nan, dtype=np.float64)
		ids = np.full(count, -1, dtype=np.int64)
		bary = np.full((count, 3), np.nan, dtype=np.float64)
		for start, end in self._batches(count):
			try:
				rays = self._ray_batch(orig, dirs, lower, start, end)
				answer = self._scene.cast_rays(self._o3d.core.Tensor(rays))
			except ValueError:
				raise
			except (RuntimeError, MemoryError) as exc:
				raise RuntimeError(f"ray-casting query failed for {end-start} rays: {exc}") from exc
			raw_t = answer["t_hit"].numpy().astype(np.float64)
			batch_ids = answer["primitive_ids"].numpy().astype(np.int64)
			uv = answer["primitive_uvs"].numpy().astype(np.float64)
			if (raw_t.shape != (end-start,) or batch_ids.shape != (end-start,)
				or uv.shape != (end-start, 2)):
				raise RuntimeError("Open3D returned inconsistent nearest-hit arrays")
			backend_hit = (batch_ids >= 0) & (batch_ids < self.triangle_count)
			if (np.any(backend_hit & ~np.isfinite(raw_t))
				or np.any(backend_hit[:, None] & ~np.isfinite(uv))
				or np.any(~backend_hit & np.isfinite(raw_t))):
				raise RuntimeError("Open3D returned inconsistent nearest-hit values")
			batch_t = raw_t + lower[start:end]
			valid = (np.isfinite(batch_t) & (batch_t >= lower[start:end])
				& (batch_t <= upper[start:end]) & backend_hit)
			section = slice(start, end)
			hit[section] = valid
			t[section][valid] = batch_t[valid]
			ids[section][valid] = batch_ids[valid]
			bary[section][valid] = np.column_stack((1. - uv[valid].sum(axis=1), uv[valid]))
			locations[section][valid] = orig[start:end][valid] + batch_t[valid, None] * dirs[start:end][valid]
			if not np.isfinite(locations[section][valid]).all():
				raise ValueError("ray hit positions overflow float64")
		source_ids = np.full(count, -1, dtype=np.int64)
		source_ids[hit] = self.source_polygon_ids[ids[hit]]
		flags = np.zeros(count, dtype=np.uint8)
		flags[hit] = _classify_barycentric(bary[hit], tolerance=1e-5)
		return RaycastResult(*(_readonly(a) for a in (
			hit, t, locations, ids, source_ids, bary, flags)))

	def list_intersections(self, origins, directions, *, t_min=0., t_max=np.inf) -> MeshRayIntersections:
		"""Return the Open3D-reported intersections in CSR arrays with read-only fields.

		The backend may suppress coincident primitives and shared boundaries; this
		is not a raw primitive-multiplicity query.
		"""
		from .ray_intersection import MeshRayIntersections, _classify_barycentric
		orig, dirs, lower, upper = self._ray_inputs(origins, directions, t_min, t_max)
		ray_parts, t_parts, id_parts, uv_parts = [], [], [], []
		for start, end in self._batches(len(orig)):
			try:
				rays = self._ray_batch(orig, dirs, lower, start, end)
				answer = self._scene.list_intersections(self._o3d.core.Tensor(rays))
			except (RuntimeError, MemoryError) as exc:
				raise RuntimeError(f"ray-intersection query failed for {end-start} rays: {exc}") from exc
			local_splits = answer["ray_splits"].numpy().astype(np.int64, copy=False)
			local_ids = answer["primitive_ids"].numpy().astype(np.int64, copy=False)
			if (local_splits.shape != (end-start+1,) or local_splits[0] != 0
				or local_splits[-1] != len(local_ids) or np.any(np.diff(local_splits) < 0)):
				raise RuntimeError("Open3D returned inconsistent ray-intersection splits")
			counts = np.diff(local_splits)
			local_t = answer["t_hit"].numpy().astype(np.float64, copy=False) + np.repeat(lower[start:end], counts)
			uv = answer["primitive_uvs"].numpy().astype(np.float64, copy=False)
			local_ray = np.repeat(np.arange(start, end, dtype=np.int64), counts)
			if (len(local_t) != len(local_ids) or uv.shape != (len(local_ids), 2)
				or np.any(local_ids < 0) or np.any(local_ids >= self.triangle_count)
				or not np.isfinite(local_t).all() or not np.isfinite(uv).all()):
				raise RuntimeError("Open3D returned inconsistent ray-intersection arrays")
			keep = (local_t >= lower[local_ray]) & (local_t <= upper[local_ray])
			if np.any(keep):
				ray_parts.append(local_ray[keep]); t_parts.append(local_t[keep])
				id_parts.append(local_ids[keep]); uv_parts.append(uv[keep])
		ray_ids = np.concatenate(ray_parts) if ray_parts else np.empty(0, dtype=np.int64)
		t = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.float64)
		ids = np.concatenate(id_parts) if id_parts else np.empty(0, dtype=np.int64)
		uv = np.concatenate(uv_parts) if uv_parts else np.empty((0, 2), dtype=np.float64)
		order = np.lexsort((ids, t, ray_ids)) if len(t) else np.empty(0, dtype=np.int64)
		ray_ids, t, ids, uv = (a[order] for a in (ray_ids, t, ids, uv))
		counts = np.bincount(ray_ids, minlength=len(orig)) if len(t) else np.zeros(len(orig), dtype=np.int64)
		splits = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
		bary = np.column_stack((1. - uv.sum(axis=1), uv)) if len(t) else np.empty((0, 3), dtype=np.float64)
		flags = _classify_barycentric(bary, tolerance=1e-5)
		points = orig[ray_ids] + t[:, None] * dirs[ray_ids] if len(t) else np.empty((0, 3), dtype=np.float64)
		if not np.isfinite(points).all(): raise ValueError("intersection positions overflow float64")
		return MeshRayIntersections(*(_readonly(a) for a in (
			splits, t, points, ids, self.source_polygon_ids[ids], bary, flags)))
