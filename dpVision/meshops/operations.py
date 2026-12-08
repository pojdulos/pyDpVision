"""Detached, topology-changing cleanup operations for Mesh objects."""

from dataclasses import dataclass

import numpy as np
from PyQt5.QtGui import QImage

from dpVision.mesh import Mesh

from .diagnostics import analyze_mesh


@dataclass(frozen=True)
class MeshOperationReport:
	"""Counts and warnings describing one mesh cleanup operation."""

	operation: str
	vertex_count_before: int
	vertex_count_after: int
	polygon_count_before: int
	polygon_count_after: int
	removed_vertex_count: int
	removed_polygon_count: int
	warnings: tuple = ()


@dataclass(frozen=True)
class MeshOperationResult:
	"""Detached output mesh and immutable old/new index maps.

	Each old-to-new tuple is indexed by an input ID and contains the output ID,
	or ``-1`` when that input element was removed. Reverse tuples are indexed by
	output ID and contain the corresponding input ID.
	"""

	mesh: Mesh
	vertex_old_to_new: tuple
	polygon_old_to_new: tuple
	report: MeshOperationReport

	@property
	def vertex_new_to_old(self):
		"""Return input vertex IDs in output vertex order."""
		return tuple(old_id for old_id, new_id in enumerate(self.vertex_old_to_new)
			if new_id >= 0)

	@property
	def polygon_new_to_old(self):
		"""Return source polygon IDs in output polygon order."""
		return tuple(old_id for old_id, new_id in enumerate(self.polygon_old_to_new)
			if new_id >= 0)


_STANDARD_MESH_ATTRIBUTES = frozenset((
	"_cached_bb", "_cached_local_bb", "_cached_midpoint", "_checked",
	"_descr", "_dirty", "_edge_coordinate_key", "_edge_display_mode",
	"_edge_ebo", "_edge_index_uploaded", "_edge_indices", "_edge_mode_gl_render_as",
	"_edge_program", "_edge_topology_key", "_edge_topology_revision", "_edge_uniforms",
	"_edge_vao", "_edge_vbo", "_edge_vertex_uploaded", "_estimated_spacing",
	"_faces", "_gpu_attributes", "_gpu_uploaded", "_label", "_locked", "_modified",
	"_parent", "_pending_texture_release", "_polygon_indices", "_polygon_offsets",
	"_render_layout", "_render_layout_key", "_render_layout_refs", "_source_quad_count",
	"_source_triangle_count", "_texture_uploaded", "_triangle_to_polygon", "_vertices",
	"b_renderSmooth", "b_renderTexture", "cBuf", "c_vbo", "currentMaterial", "ebo",
	"edge_color", "edge_width", "gl_renderAs", "iBuf", "m_data", "m_fcolors",
	"m_fnormals", "m_tcoords", "m_tindices", "m_vcolors", "m_vnormals", "m_showBB",
	"m_showKids", "m_showSelf", "materials", "nBuf", "n_vbo", "point_size",
	"render_mode", "shader_program", "splat_scale", "splat_shader", "tBuf", "t_vbo",
	"texture", "uniform_color", "uniform_locs", "vBuf", "v_vbo", "vao",
	"wboit_shader", "wboit_splat_shader", "wboit_uniform_locs",
))

_MATERIAL_ATTRIBUTES = frozenset((
	"ambient", "diffuse", "specular", "alpha", "shinines", "dTexFileName",
	"dTexImage", "dTexture",
))


def _validate_input_mesh(mesh):
	_validate_mesh_type(mesh)
	vertices = np.asarray(mesh.m_vertices)
	if vertices.ndim != 2 or vertices.shape[1:] != (3,):
		raise ValueError("mesh vertices must have shape (N, 3)")
	unknown = sorted(set(mesh.__dict__) - _STANDARD_MESH_ATTRIBUTES)
	if unknown:
		raise ValueError("cannot safely preserve custom Mesh attributes: " + ", ".join(unknown))
	polygons = []
	for polygon_id, row in enumerate(mesh.getPolygons()):
		polygon = np.asarray(row)
		allowed_lengths = (3, 4) if mesh.hasPolygonTopology() else (3,)
		if polygon.ndim != 1 or len(polygon) not in allowed_lengths:
			raise ValueError(f"source polygon {polygon_id} has an unsupported index shape")
		if polygon.dtype.kind not in "iu":
			raise TypeError(f"source polygon {polygon_id} indices must be integers")
		if polygon.size and (np.any(polygon < 0) or np.any(polygon >= len(vertices))):
			raise ValueError(f"source polygon {polygon_id} references an invalid vertex ID")
		polygons.append(np.array(polygon, copy=True))
	if not mesh.hasPolygonTopology():
		faces = np.asarray(mesh.m_faces)
		if faces.ndim != 2 or faces.shape[1:] != (3,) or len(faces) != len(polygons):
			raise ValueError("legacy triangle connectivity must have shape (N, 3)")
	_validate_attributes(mesh)
	return vertices, tuple(polygons)


def _validate_mesh_type(mesh):
	if not isinstance(mesh, Mesh):
		raise TypeError("mesh must be a dpVision Mesh")
	if type(mesh) is not Mesh:
		raise TypeError("Mesh subclasses are not supported because their state cannot be mapped safely")


def _validate_rows(name, value, row_count, width):
	array = np.asarray(value)
	if array.size == 0:
		return array
	if array.ndim != 2 or array.shape != (row_count, width):
		raise ValueError(
			f"populated {name} must have shape ({row_count}, {width}) to remain aligned")
	return array


def _validate_attributes(mesh):
	vertex_count = len(mesh.m_vertices)
	triangle_count = len(mesh.m_faces)
	_validate_rows("m_vcolors", mesh.m_vcolors, vertex_count, 4)
	_validate_rows("m_vnormals", mesh.m_vnormals, vertex_count, 3)
	_validate_rows("m_fcolors", mesh.m_fcolors, triangle_count, 4)
	_validate_rows("m_fnormals", mesh.m_fnormals, triangle_count, 3)
	coordinates = np.asarray(mesh.m_tcoords)
	indices = np.asarray(mesh.m_tindices)
	if coordinates.size and (coordinates.ndim != 2 or coordinates.shape[1:] != (2,)):
		raise ValueError("populated m_tcoords must have shape (N, 2)")
	if indices.size:
		if indices.dtype.kind not in "iu":
			raise TypeError("populated m_tindices must use an integer dtype")
		if indices.shape != (triangle_count, 3):
			raise ValueError(
				f"populated m_tindices must have shape ({triangle_count}, 3) to remain aligned")
		if not len(coordinates) or np.any(indices < 0) or np.any(indices >= len(coordinates)):
			raise ValueError("m_tindices must reference populated m_tcoords rows")
	for material_name, material in mesh.materials.items():
		if type(material) is not Mesh.Material:
			raise TypeError(f"material {material_name!r} is not a standard Mesh.Material")
		unknown = sorted(set(getattr(material, "__dict__", {})) - _MATERIAL_ATTRIBUTES)
		if unknown:
			raise ValueError(
				f"cannot safely preserve custom fields on material {material_name!r}: "
				+ ", ".join(unknown))
		if getattr(material, "dTexture", None) is not None:
			image = getattr(material, "dTexImage", None)
			if not isinstance(image, QImage) or image.isNull():
				raise ValueError(
					f"material {material_name!r} has a GPU texture without a copyable CPU image")
		elif material.dTexImage is not None and not isinstance(material.dTexImage, QImage):
			raise TypeError(f"material {material_name!r} texture image must be a QImage")


def _triangle_polygon_ids(mesh, polygon_count):
	if mesh.hasPolygonTopology():
		return np.asarray(mesh.getTriangleToPolygon(), dtype=np.int64)
	return np.arange(polygon_count, dtype=np.int64)


def _make_output(mesh, vertices, polygons, vertex_keep, retained_polygon_ids,
				 vertex_old_to_new, polygon_old_to_new, operation):
	"""Deep-copy object settings, then rebuild only its mesh geometry and attributes."""
	vertices = np.array(vertices, copy=True)
	retained_polygon_ids = tuple(int(i) for i in retained_polygon_ids)
	triangle_polygon_ids = _triangle_polygon_ids(mesh, len(polygon_old_to_new))
	retained_triangles = np.flatnonzero(np.isin(triangle_polygon_ids, retained_polygon_ids))
	vertex_keep = np.asarray(vertex_keep, dtype=np.int64)

	output = mesh.deep_copy()
	if output.hasPolygonTopology():
		output.discardPolygonTopology()
	output.m_vertices = vertices
	if mesh.hasPolygonTopology():
		output.setPolygons(polygons)
	else:
		face_dtype = np.asarray(mesh.m_faces).dtype
		faces = np.asarray(polygons, dtype=face_dtype).reshape((-1, 3))
		output.m_faces = np.array(faces, copy=True)

	output.m_vcolors = _copy_vertex_attribute(mesh.m_vcolors, vertex_keep)
	output.m_vnormals = _copy_vertex_attribute(mesh.m_vnormals, vertex_keep)
	output.m_fcolors = _copy_triangle_attribute(mesh.m_fcolors, retained_triangles)
	output.m_fnormals = _copy_triangle_attribute(mesh.m_fnormals, retained_triangles)
	coordinates = np.array(mesh.m_tcoords, copy=True)
	indices = np.asarray(mesh.m_tindices)
	shared_vertex_uvs = (
		indices.shape == np.asarray(mesh.m_faces).shape
		and np.array_equal(indices, mesh.m_faces)
		and len(coordinates) == len(mesh.m_vertices))
	if shared_vertex_uvs and len(vertex_keep) != len(mesh.m_vertices):
		coordinates = np.array(coordinates[vertex_keep], copy=True)
		output.m_tindices = np.array(output.m_faces, copy=True)
	else:
		output.m_tindices = _copy_triangle_attribute(mesh.m_tindices, retained_triangles)
	output.m_tcoords = coordinates
	output._invalidate_render_cache()
	output.invalidate_bb()

	warnings = []
	if any(getattr(material, "dTexture", None) is not None
			for material in mesh.materials.values()):
		warnings.append(
			"Context-bound GPU textures are not copied; copied CPU texture images "
			"remain available for lazy re-upload.")
	return MeshOperationResult(
		mesh=output,
		vertex_old_to_new=tuple(int(value) for value in vertex_old_to_new),
		polygon_old_to_new=tuple(int(value) for value in polygon_old_to_new),
		report=MeshOperationReport(
			operation=operation,
			vertex_count_before=len(mesh.m_vertices),
			vertex_count_after=len(output.m_vertices),
			polygon_count_before=len(polygon_old_to_new),
			polygon_count_after=output.polygonCount(),
			removed_vertex_count=len(mesh.m_vertices) - len(output.m_vertices),
			removed_polygon_count=len(polygon_old_to_new) - output.polygonCount(),
			warnings=tuple(warnings),
		),
	)


def _copy_vertex_attribute(value, indices):
	array = np.asarray(value)
	if array.size == 0:
		return np.array(array, copy=True)
	return np.array(array[indices], copy=True)


def _copy_triangle_attribute(value, indices):
	array = np.asarray(value)
	if array.size == 0:
		return np.array(array, copy=True)
	return np.array(array[indices], copy=True)


def remove_unused_vertices(mesh):
	"""Remove source-unreferenced vertices and return a detached mesh copy.

	Referenced vertices keep original order. Coincident coordinates are not
	welded, and all source polygons are retained with their original ordering.
	"""
	vertices, polygons = _validate_input_mesh(mesh)
	used = np.zeros(len(vertices), dtype=bool)
	for polygon in polygons:
		used[polygon.astype(np.int64, copy=False)] = True
	vertex_keep = np.flatnonzero(used)
	vertex_old_to_new = np.full(len(vertices), -1, dtype=np.int64)
	vertex_old_to_new[vertex_keep] = np.arange(len(vertex_keep), dtype=np.int64)
	remapped = tuple(vertex_old_to_new[polygon].astype(np.uint32 if mesh.hasPolygonTopology()
		else np.asarray(mesh.m_faces).dtype, copy=True) for polygon in polygons)
	polygon_old_to_new = tuple(range(len(polygons)))
	coordinates = vertices[vertex_keep]
	texture_coordinates = np.asarray(mesh.m_tcoords)
	texture_indices = np.asarray(mesh.m_tindices)
	if texture_coordinates.size and not texture_indices.size and len(vertex_keep) != len(vertices):
		if len(texture_coordinates) == len(vertices):
			raise ValueError(
				"cannot compact vertices while populated m_tcoords have no m_tindices; "
				"their vertex-versus-UV indexing is ambiguous")
	return _make_output(mesh, coordinates, remapped, vertex_keep, range(len(polygons)),
		vertex_old_to_new, polygon_old_to_new, "remove_unused_vertices")


def remove_degenerate_polygons(mesh, relative_area_tolerance=1e-12):
	"""Remove source polygons diagnosed as degenerate and return a detached copy."""
	_validate_mesh_type(mesh)
	diagnostics = analyze_mesh(mesh, relative_area_tolerance=relative_area_tolerance)
	vertices, polygons = _validate_input_mesh(mesh)
	removed = set(diagnostics.degenerate_polygon_ids)
	retained = tuple(i for i in range(len(polygons)) if i not in removed)
	polygon_old_to_new = [-1] * len(polygons)
	for new_id, old_id in enumerate(retained):
		polygon_old_to_new[old_id] = new_id
	vertex_map = tuple(range(len(vertices)))
	return _make_output(mesh, vertices, tuple(polygons[i] for i in retained),
		np.arange(len(vertices)), retained, vertex_map, tuple(polygon_old_to_new),
		"remove_degenerate_polygons")
