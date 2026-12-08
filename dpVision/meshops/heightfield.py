"""Optional Open3D-backed projection of Mesh surfaces onto a regular grid."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from dpVision.mesh import Mesh
from .spatial import MeshSpatialIndex, _as_matrix


def _readonly(array):
	result = np.array(array, copy=True)
	result.flags.writeable = False
	return result


def _pair(value, name, *, positive=False):
	array = np.asarray(value)
	if array.dtype.kind not in "iuf":
		raise TypeError(f"{name} must contain real numeric values")
	array = np.asarray(array, dtype=np.float64)
	if array.ndim == 0:
		array = np.repeat(array, 2)
	if array.shape != (2,) or not np.all(np.isfinite(array)):
		raise ValueError(f"{name} must be a finite scalar or pair")
	if positive and np.any(array <= 0):
		raise ValueError(f"{name} must be positive")
	return np.array(array, dtype=np.float64, copy=True)


@dataclass(frozen=True)
class HeightFieldProjection:
	"""Raw samples indexed as ``[row, column]``; misses remain explicitly masked."""

	origin: np.ndarray
	spacing: np.ndarray
	shape: tuple
	direction: np.ndarray
	mask: np.ndarray
	heights: np.ndarray
	points: np.ndarray
	mesh_ids: np.ndarray
	triangle_ids: np.ndarray | None
	source_polygon_ids: np.ndarray | None

	@property
	def x_coordinates(self):
		"""Return the float64 grid X coordinates."""
		return self.origin[0] + np.arange(self.shape[1], dtype=np.float64) * self.spacing[0]

	@property
	def y_coordinates(self):
		"""Return the float64 grid Y coordinates."""
		return self.origin[1] + np.arange(self.shape[0], dtype=np.float64) * self.spacing[1]

	def to_mesh(self, *, quads=True):
		"""Create a detached surface mesh using cells whose four samples are valid."""
		if not isinstance(quads, (bool, np.bool_)):
			raise TypeError("quads must be boolean")
		valid_ids = np.full(self.shape, -1, dtype=np.int64)
		valid_ids[self.mask] = np.arange(np.count_nonzero(self.mask), dtype=np.int64)
		vertices = np.ascontiguousarray(self.points[self.mask], dtype=np.float64)
		vertices32 = vertices.astype(np.float32).astype(np.float64)
		polygons = []
		for row in range(max(0, self.shape[0] - 1)):
			for col in range(max(0, self.shape[1] - 1)):
				if not np.all(self.mask[row:row + 2, col:col + 2]):
					continue
				v00, v01 = valid_ids[row, col], valid_ids[row, col + 1]
				v10, v11 = valid_ids[row + 1, col], valid_ids[row + 1, col + 1]
				triangles = ((v00, v01, v11), (v00, v11, v10))
				if any(np.linalg.norm(np.cross(
					vertices32[b] - vertices32[a], vertices32[c] - vertices32[a])) == 0
					for a, b, c in triangles):
					continue
				polygons.append([v00, v01, v11, v10] if quads else
					triangles)
		if quads:
			return Mesh.createFromPolygons(vertices, polygons)
		return Mesh.create(vertices, np.asarray(
			[triangle for pair in polygons for triangle in pair], dtype=np.uint32).reshape(-1, 3))


def project_meshes_to_height_field(meshes, *, origin, spacing, shape,
		transforms=None, batch_size=65536, margin=None, include_source_ids=True):
	"""Project Mesh surfaces onto an XY grid, selecting the highest Z hit.

	``origin`` is the lower-left sample ``(x, y)`` in the projection frame;
	``spacing`` is ``(dx, dy)`` or a scalar, and ``shape`` is ``(rows, columns)``.
	Each affine transform maps a source mesh's local coordinates into the
	projection frame. Rays start above transformed geometry bounds plus a
	scale-aware margin and always point along local negative Z. Therefore the
	first hit is the highest intersection when the ray covers all relevant
	geometry. Returned valid point XY coordinates equal their grid samples;
	Open3D's float32 ray parameter affects only Z. Open3D uses float32 internally,
	so detail may be lost at large offsets or scales.
	"""
	if isinstance(meshes, Mesh):
		meshes = (meshes,)
	else:
		meshes = tuple(meshes)
	if not meshes or any(not isinstance(mesh, Mesh) for mesh in meshes):
		raise ValueError("meshes must contain one or more dpVision Mesh objects")
	grid_origin = _pair(origin, "origin")
	delta = _pair(spacing, "spacing", positive=True)
	try:
		dimensions = tuple(shape)
	except TypeError as exc:
		raise TypeError("shape must be a (rows, columns) pair") from exc
	if len(dimensions) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in dimensions):
		raise ValueError("shape must contain two positive integers")
	ny, nx = map(int, dimensions)
	direction = np.array([0., 0., -1.], dtype=np.float64)
	if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
		raise ValueError("batch_size must be a positive integer")
	if transforms is None:
		matrices = [np.eye(4, dtype=np.float64) for _ in meshes]
	else:
		if len(meshes) == 1 and np.asarray(transforms).shape == (4, 4):
			transforms = (transforms,)
		else:
			transforms = tuple(transforms)
		if len(transforms) != len(meshes):
			raise ValueError("transforms must provide one matrix per mesh")
		matrices = [_as_matrix(matrix) for matrix in transforms]
	if margin is not None:
		margin = float(margin)
		if not np.isfinite(margin) or margin <= 0:
			raise ValueError("margin must be finite and positive")
	count = nx * ny
	if count > np.iinfo(np.intp).max // 24:
		raise ValueError("grid dimensions exceed addressable result size")
	flat_mask = np.zeros(count, dtype=bool)
	flat_points = np.full((count, 3), np.nan, dtype=np.float64)
	flat_mesh = np.full(count, -1, dtype=np.int64)
	flat_tri = np.full(count, -1, dtype=np.int64) if include_source_ids else None
	flat_poly = np.full(count, -1, dtype=np.int64) if include_source_ids else None
	for mesh_id, (mesh, matrix) in enumerate(zip(meshes, matrices)):
		world = np.asarray(mesh.m_vertices, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
		if not len(world) or not np.all(np.isfinite(world)):
			raise ValueError(f"mesh {mesh_id} must have finite nonempty transformed vertices")
		zlo, zhi = float(world[:, 2].min()), float(world[:, 2].max())
		local_margin = margin if margin is not None else max((zhi - zlo) * 0.01, np.spacing(max(abs(zhi), 1.0)) * 16)
		index = MeshSpatialIndex(mesh, transform=matrix, batch_size=int(batch_size))
		for start in range(0, count, int(batch_size)):
			end = min(start + int(batch_size), count)
			flat_ids = np.arange(start, end, dtype=np.int64)
			rows, cols = np.divmod(flat_ids, nx)
			origins = np.empty((end - start, 3), dtype=np.float64)
			origins[:, 0] = grid_origin[0] + cols * delta[0]
			origins[:, 1] = grid_origin[1] + rows * delta[1]
			origins[:, 2] = zhi + local_margin
			answer = index.cast_rays(origins, np.broadcast_to(direction, origins.shape))
			use = answer.hit & (~flat_mask[start:end] | (answer.points[:, 2] > flat_points[start:end, 2]))
			if np.any(use):
				target = flat_ids[use]
				flat_mask[target] = True
				flat_points[target] = answer.points[use]
				flat_points[target, 0] = origins[use, 0]
				flat_points[target, 1] = origins[use, 1]
				flat_mesh[target] = mesh_id
				if include_source_ids:
					flat_tri[target] = answer.triangle_ids[use]
					flat_poly[target] = answer.source_polygon_ids[use]
	mask, heights = flat_mask.reshape(ny, nx), flat_points[:, 2].reshape(ny, nx)
	points, mesh_ids = flat_points.reshape(ny, nx, 3), flat_mesh.reshape(ny, nx)
	triangle_ids = flat_tri.reshape(ny, nx) if include_source_ids else None
	polygon_ids = flat_poly.reshape(ny, nx) if include_source_ids else None
	return HeightFieldProjection(
		_readonly(grid_origin), _readonly(delta), (ny, nx), _readonly(direction),
		_readonly(mask), _readonly(heights), _readonly(points), _readonly(mesh_ids),
		None if triangle_ids is None else _readonly(triangle_ids),
		None if polygon_ids is None else _readonly(polygon_ids))
