"""Detached, topology-changing cleanup operations for Mesh objects."""

from dataclasses import dataclass, replace
import time
from numbers import Integral

import numpy as np
from PyQt5.QtGui import QImage

from dpVision.mesh import Mesh

from .diagnostics import analyze_mesh
from .topology import analyze_topology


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
	input_triangle_count: int = 0
	output_triangle_count: int = 0
	duplicate_groups: tuple = ()
	removed_polygon_ids: tuple = ()
	retained_representative_ids: tuple = ()
	duplicate_to_representative: tuple = ()
	remaining_opposite_winding_groups: tuple = ()
	attribute_conflicts: tuple = ()
	policy: str = ""
	orientation_groups: tuple = ()
	orientation_group_barriers: tuple = ()
	reversed_polygon_ids: tuple = ()
	orientation_barrier_edges: tuple = ()
	inconsistent_edges_before: tuple = ()
	inconsistent_edges_after: tuple = ()
	contradictory_edges: tuple = ()
	normal_handling: str = ""
	elapsed_seconds: float = 0.0
	retained_ambiguous_duplicates: tuple = ()
	geometry_changing_removals: tuple = ()
	edge_incidence_changes: tuple = ()
	boundary_edges_before: tuple = ()
	boundary_edges_after: tuple = ()
	nonmanifold_edges_before: tuple = ()
	nonmanifold_edges_after: tuple = ()
	component_count_before: int = 0
	component_count_after: int = 0
	eligible_inconsistent_edges_before: tuple = ()
	eligible_inconsistent_edges_after: tuple = ()
	parity_contradictions_after: tuple = ()
	remaining_barrier_edges: tuple = ()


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
	"_faces", "_gpu_attributes", "_gpu_data_revision", "_gpu_uploaded",
	"_context_vaos", "_edge_context_vaos",
	"_mock_context_resources", "_share_group", "_share_group_is_mock_context",
	"_label", "_locked", "_modified",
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
	"source_path", "source_reference", "_last_is_transparent", "_shader_failed",
	"_frame_count",
))

_SOURCE_REFERENCE_ATTRIBUTES = frozenset(("source_path", "source_reference"))

_MATERIAL_ATTRIBUTES = frozenset((
	"ambient", "diffuse", "specular", "alpha", "shinines", "dTexFileName",
	"dTexImage", "dTexture",
))

_OUTPUT_GEOMETRY_ATTRIBUTES = frozenset((
	"_faces", "_polygon_indices", "_polygon_offsets", "_triangle_to_polygon",
	"_source_quad_count", "_source_triangle_count", "_vertices", "m_vcolors",
	"m_vnormals", "m_fcolors", "m_fnormals", "m_tcoords", "m_tindices",
	"_cached_bb", "_cached_local_bb", "_cached_midpoint", "_dirty",
	"_edge_coordinate_key", "_edge_indices", "_edge_topology_key",
	"_edge_topology_revision", "_edge_vertex_uploaded", "_edge_index_uploaded",
	"_estimated_spacing", "_gpu_attributes", "_gpu_uploaded", "_render_layout",
	"_render_layout_key", "_render_layout_refs", "_texture_uploaded",
))


def _validate_input_mesh(mesh):
	vertices, polygons = _validate_input_geometry(mesh)
	_validate_attributes(mesh)
	return vertices, polygons


def _validate_input_geometry(mesh):
	"""Validate base Mesh identity, vertex storage and source connectivity only."""
	_validate_mesh_type(mesh)
	vertices = np.asarray(mesh.m_vertices)
	if vertices.ndim != 2 or vertices.shape[1:] != (3,):
		raise ValueError("mesh vertices must have shape (N, 3)")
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
	return vertices, tuple(polygons)


def _validate_custom_mesh_attributes(mesh):
	"""Reject dynamic state for which detached output preservation is undefined."""
	_validate_mesh_type(mesh)
	unknown = sorted(set(mesh.__dict__) - _STANDARD_MESH_ATTRIBUTES)
	if unknown:
		raise ValueError("cannot safely preserve custom Mesh attributes: " + ", ".join(unknown))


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


def _copy_mesh_shell(mesh):
	"""Copy standard object state without duplicating full geometry arrays."""
	_validate_custom_mesh_attributes(mesh)
	output = Mesh()
	memo = {}
	has_gpu_state = any(mesh._is_runtime_attribute(name) for name in mesh.__dict__)
	for name, value in mesh.__dict__.items():
		if (name in ("_parent", "m_data", "m_animationTimer")
				or name in _OUTPUT_GEOMETRY_ATTRIBUTES
				or name in _SOURCE_REFERENCE_ATTRIBUTES):
			continue
		if mesh._is_runtime_attribute(name):
			setattr(output, name, mesh._runtime_reset_value(name))
		elif name == "initialized" and has_gpu_state:
			setattr(output, name, False)
		else:
			setattr(output, name, mesh._copy_attribute(name, value, memo))
	output.m_data = []
	output._parent = None
	mesh._reset_nested_runtime_state(output)
	mesh._after_deep_copy(output)
	return output


def _make_output(mesh, vertices, polygons, vertex_keep, retained_polygon_ids,
				 vertex_old_to_new, polygon_old_to_new, operation):
	"""Copy object settings into a detached shell, then attach result geometry."""
	vertices = np.array(vertices, copy=True)
	retained_polygon_ids = tuple(int(i) for i in retained_polygon_ids)
	triangle_polygon_ids = _triangle_polygon_ids(mesh, len(polygon_old_to_new))
	retained_triangles = np.flatnonzero(np.isin(triangle_polygon_ids, retained_polygon_ids))
	vertex_keep = np.asarray(vertex_keep, dtype=np.int64)

	output = _copy_mesh_shell(mesh)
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


def _make_retained_polygon_result(mesh, vertices, polygons, retained_polygon_ids,
								  *, compact_vertices, operation):
	"""Build one mapped output from validated geometry and normalized polygon IDs."""
	retained = tuple(retained_polygon_ids)
	polygon_old_to_new = [-1] * len(polygons)
	for new_id, old_id in enumerate(retained):
		polygon_old_to_new[old_id] = new_id
	if compact_vertices:
		used = np.zeros(len(vertices), dtype=bool)
		for polygon_id in retained:
			used[polygons[polygon_id]] = True
		vertex_keep = np.flatnonzero(used)
	else:
		vertex_keep = np.arange(len(vertices), dtype=np.int64)
	vertex_old_to_new = np.full(len(vertices), -1, dtype=np.int64)
	vertex_old_to_new[vertex_keep] = np.arange(len(vertex_keep), dtype=np.int64)
	if (compact_vertices and np.asarray(mesh.m_tcoords).size
			and not np.asarray(mesh.m_tindices).size
			and len(vertex_keep) != len(vertices)
			and len(mesh.m_tcoords) == len(vertices)):
		raise ValueError(
			"cannot compact vertices while populated m_tcoords have no m_tindices; "
			"their vertex-versus-UV indexing is ambiguous")
	dtype = np.uint32 if mesh.hasPolygonTopology() else np.asarray(mesh.m_faces).dtype
	remapped = tuple(vertex_old_to_new[polygons[i]].astype(dtype, copy=True) for i in retained)
	return _make_output(mesh, vertices[vertex_keep], remapped, vertex_keep, retained,
		vertex_old_to_new, tuple(polygon_old_to_new), operation)


def extract_submesh(mesh, polygon_ids, *, compact_vertices=True):
	"""Extract selected source polygons into a detached mesh.

	IDs refer to authoritative source polygons (not derived rendering triangles).
	Selections are normalized to source order. With ``compact_vertices=False``,
	the complete source vertex array and IDs are retained.
	"""
	if not isinstance(compact_vertices, (bool, np.bool_)):
		raise TypeError("compact_vertices must be a boolean")
	vertices, polygons = _validate_input_mesh(mesh)
	try:
		selection = iter(polygon_ids)
	except TypeError as exc:
		raise TypeError("polygon_ids must be an iterable of source polygon IDs") from exc
	selected = set()
	for polygon_id in selection:
		if isinstance(polygon_id, (bool, np.bool_)) or not isinstance(polygon_id, Integral):
			raise TypeError("polygon IDs must be integers")
		polygon_id = int(polygon_id)
		if polygon_id < 0 or polygon_id >= len(polygons):
			raise ValueError(f"polygon ID {polygon_id} is out of range")
		selected.add(polygon_id)
	retained = tuple(i for i in range(len(polygons)) if i in selected)
	return _make_retained_polygon_result(mesh, vertices, polygons, retained,
		compact_vertices=compact_vertices, operation="extract_submesh")


def split_connected_components(mesh, *, compact_vertices=True):
	"""Return edge-connected polygon components as detached meshes.

	Components sharing only a vertex remain separate; their shared source vertex
	may occur independently in multiple compact outputs. Isolated vertices are
	not components. Disabling compaction retains the full vertex array in every
	output and can multiply memory use by the number of components.
	"""
	if not isinstance(compact_vertices, (bool, np.bool_)):
		raise TypeError("compact_vertices must be a boolean")
	vertices, polygons = _validate_input_mesh(mesh)
	if not polygons:
		return ()
	topology = analyze_topology(mesh)
	results = []
	for component in topology.components:
		results.append(_make_retained_polygon_result(mesh, vertices, polygons, component,
			compact_vertices=compact_vertices, operation="split_connected_components"))
	return tuple(results)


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


def _cyclic_classes(polygons):
	"""Return source polygon groups partitioned by cyclic winding class."""
	from .extended_diagnostics import _canonical_cycle

	groups = {}
	for polygon_id, row in enumerate(polygons):
		ids = tuple(int(value) for value in row)
		forward, reverse = _canonical_cycle(ids)
		key = min(forward, reverse)
		groups.setdefault(key, {"same": [], "opposite": []})[
			"same" if forward == key else "opposite"].append(polygon_id)
	return tuple((key, tuple(value["same"]), tuple(value["opposite"]))
		for key, value in sorted(groups.items())
		if len(value["same"]) + len(value["opposite"]) > 1)


def _triangle_groups(mesh, polygon_count):
	"""Build derived triangle IDs grouped by authoritative source polygon once."""
	groups = [[] for _ in range(polygon_count)]
	for triangle_id, polygon_id in enumerate(_triangle_polygon_ids(mesh, polygon_count)):
		groups[int(polygon_id)].append(triangle_id)
	return tuple(tuple(ids) for ids in groups)


def _same_values(left, right):
	return np.array_equal(left, right, equal_nan=True)


def _polygon_triangle_attributes_match(mesh, left_id, right_id, *, opposite=False,
									   triangle_groups):
	"""Compare face rows by triangle connectivity, correcting opposite normals."""
	left_tris, right_tris = triangle_groups[left_id], triangle_groups[right_id]
	left_faces, right_faces = np.asarray(mesh.m_faces), np.asarray(mesh.m_faces)
	left_by_key = {tuple(sorted(int(v) for v in left_faces[t])): t for t in left_tris}
	right_by_key = {tuple(sorted(int(v) for v in right_faces[t])): t for t in right_tris}
	matched = left_by_key.keys() == right_by_key.keys()
	conflicts = []
	for name in ("m_fcolors", "m_fnormals"):
		array = np.asarray(getattr(mesh, name))
		if not array.size:
			continue
		left_rows = array[list(left_tris)]
		right_rows = array[list(right_tris)]
		if matched:
			for key, left_tid in left_by_key.items():
				right_tid = right_by_key[key]
				candidate = array[right_tid]
				if name == "m_fnormals" and opposite:
					candidate = -candidate
				if not _same_values(array[left_tid], candidate):
					conflicts.append(name)
			continue
		# Different quad diagonals have no one-to-one triangle correspondence.
		# Uniform per-polygon values remain comparable; otherwise reject by default.
		if (len(left_rows) and len(right_rows)
				and all(_same_values(left_rows[0], row) for row in left_rows[1:])
				and all(_same_values(right_rows[0], row) for row in right_rows[1:])):
			right_value = right_rows[0]
			if name == "m_fnormals" and opposite:
				right_value = -right_value
			if _same_values(left_rows[0], right_value):
				continue
		conflicts.append(name)
	return tuple(conflicts)


def _polygon_texture_conflict(mesh, left_id, right_id, triangle_groups,
							  triangle_signatures, polygons):
	"""Compare source-vertex to effective UV associations independent of face order."""
	coordinates = np.asarray(mesh.m_tcoords)
	indices = np.asarray(mesh.m_tindices)
	if not coordinates.size or not indices.size:
		return None
	faces = np.asarray(mesh.m_faces)
	if (len(polygons[left_id]) == 4 and len(polygons[right_id]) == 4
			and triangle_signatures[left_id] != triangle_signatures[right_id]):
		return "m_tindices:alternate_diagonal_interpolation"
	associations = []
	for polygon_id in (left_id, right_id):
		by_vertex = {}
		for triangle_id in triangle_groups[polygon_id]:
			for vertex_id, uv_id in zip(faces[triangle_id], indices[triangle_id]):
				vertex_id, uv_id = int(vertex_id), int(uv_id)
				by_vertex.setdefault(vertex_id, set()).add(uv_id)
		# Every source corner must have one unambiguous UV value across its derived
		# triangles. A seam on the internal quad diagonal is not representable here.
		polygon_vertices = tuple(int(v) for v in polygons[polygon_id])
		if any(vertex not in by_vertex or len(by_vertex[vertex]) != 1
				for vertex in polygon_vertices):
			return "m_tindices"
		associations.append({vertex: coordinates[next(iter(by_vertex[vertex]))]
			for vertex in polygon_vertices})
		if set(associations[-1]) != set(polygon_vertices):
			return "m_tindices"
	if associations[0].keys() != associations[1].keys():
		return "m_tindices"
	if any(not _same_values(associations[0][vertex], associations[1][vertex])
			for vertex in associations[0]):
		return "m_tindices"
	return None


def _is_planar_convex_quad(row, vertices):
	"""Conservatively certify that either quad diagonal covers the same flat disk."""
	p = np.asarray(vertices[np.asarray(row, dtype=np.int64)], dtype=np.float64)
	extent = float(np.max(np.ptp(p, axis=0)))
	if not np.isfinite(extent) or extent <= 0:
		return False
	area_vectors = [np.cross(p[(i + 1) % 4] - p[i], p[(i + 2) % 4] - p[i])
		for i in range(4)]
	area_norms = [float(np.linalg.norm(value)) for value in area_vectors]
	if min(area_norms) <= np.finfo(np.float64).eps * extent * extent * 64:
		return False
	normal = area_vectors[0] / area_norms[0]
	length_tolerance = np.finfo(np.float64).eps * extent * 128
	area_tolerance = np.finfo(np.float64).eps * extent * extent * 128
	if any(abs(float(np.dot(point - p[0], normal))) > length_tolerance for point in p[1:]):
		return False
	signs = [float(np.dot(value, normal)) for value in area_vectors]
	return all(value > area_tolerance for value in signs) or all(value < -area_tolerance for value in signs)


def _duplicate_attribute_conflicts(mesh, removal_map, triangle_groups, opposite_pairs,
								   triangle_signatures, polygons):
	conflicts = []
	opposite = set(opposite_pairs)
	for removed_id, representative_id in sorted(removal_map.items()):
		is_opposite = (removed_id, representative_id) in opposite
		face_conflicts = _polygon_triangle_attributes_match(mesh, representative_id,
			removed_id, opposite=is_opposite, triangle_groups=triangle_groups)
		conflicts.extend(((removed_id, representative_id), name) for name in face_conflicts)
		conflict = _polygon_texture_conflict(mesh, representative_id,
			removed_id, triangle_groups, triangle_signatures, polygons)
		if conflict:
			conflicts.append(((removed_id, representative_id), conflict))
	return tuple(conflicts)


def _polygon_topology_summary(polygons):
	"""Count source-edge incidence/components without expanding high-valence adjacency."""
	parent = list(range(len(polygons)))
	rank = [0] * len(polygons)
	incidence = {}
	def find(value):
		while parent[value] != value:
			parent[value] = parent[parent[value]]
			value = parent[value]
		return value
	def union(left, right):
		left_root, right_root = find(left), find(right)
		if left_root == right_root:
			return
		if rank[left_root] < rank[right_root]:
			left_root, right_root = right_root, left_root
		parent[right_root] = left_root
		if rank[left_root] == rank[right_root]:
			rank[left_root] += 1
	for polygon_id, polygon in enumerate(polygons):
		seen_edges = set()
		for index, a_value in enumerate(polygon):
			a, b = int(a_value), int(polygon[(index + 1) % len(polygon)])
			if a == b:
				continue
			edge = (a, b) if a < b else (b, a)
			if edge in seen_edges:
				continue
			seen_edges.add(edge)
			incident = incidence.setdefault(edge, [])
			if incident:
				union(polygon_id, incident[0])
			incident.append(polygon_id)
	components = len({find(polygon_id) for polygon_id in range(len(polygons))})
	return (incidence, components,
		tuple(sorted(edge for edge, ids in incidence.items() if len(ids) == 1)),
		tuple(sorted(edge for edge, ids in incidence.items() if len(ids) > 2)))


def remove_duplicate_polygons(mesh, *, opposite_winding="preserve",
							  attribute_conflicts="reject",
							  triangulation_conflicts="preserve"):
	"""Remove cyclic duplicate source polygons without welding vertices.

	Same-winding duplicates are reduced to the lowest source ID per safely
	equivalent triangulation subset. By default,
	opposite-winding classes remain separate and are reported; pass
	``opposite_winding="collapse"`` to retain only the lowest ID across both.
	Alternate quad diagonals are removed only when the quads are certified planar
	and convex. Ambiguous/nonplanar alternate diagonals are retained by default;
	``triangulation_conflicts="representative"`` explicitly allows removal using
	the lowest-ID representative's piecewise-planar surface. Conflicting face or
	texture associations reject by default. Explicitly selecting
	``attribute_conflicts="representative"`` keeps the lowest-ID representative's
	rows. Opposite-winding face normals are compared after sign reversal.
	Vertex arrays and unused vertices retain their IDs and order.
	"""
	if opposite_winding not in ("preserve", "collapse"):
		raise ValueError("opposite_winding must be 'preserve' or 'collapse'")
	if attribute_conflicts not in ("reject", "representative"):
		raise ValueError("attribute_conflicts must be 'reject' or 'representative'")
	if triangulation_conflicts not in ("preserve", "representative"):
		raise ValueError("triangulation_conflicts must be 'preserve' or 'representative'")
	started = time.perf_counter()
	vertices, polygons = _validate_input_mesh(mesh)
	classes = _cyclic_classes(polygons)
	triangle_groups = _triangle_groups(mesh, len(polygons))
	triangle_signatures = tuple(frozenset(
		tuple(sorted(int(v) for v in mesh.m_faces[tid]))
		for tid in group) for group in triangle_groups)
	removed_to_rep = {}
	opposite_pairs = set()
	ambiguous = []
	geometry_changes = []
	def signature(polygon_id):
		return triangle_signatures[polygon_id]
	def can_remove(key, polygon_id, representative):
		triangulation_equal = signature(representative) == signature(polygon_id)
		planar_convex_equivalent = (len(polygons[representative]) == 4
			and _is_planar_convex_quad(polygons[representative], vertices)
			and _is_planar_convex_quad(polygons[polygon_id], vertices))
		if (not triangulation_equal and not planar_convex_equivalent
				and triangulation_conflicts == "preserve"):
			ambiguous.append((key, polygon_id, representative, "alternate_quad_diagonal"))
			return False
		if not triangulation_equal and not planar_convex_equivalent:
			geometry_changes.append((polygon_id, representative, "alternate_quad_diagonal"))
		return True

	for key, same, opposite in classes:
		classes_to_process = ((tuple(sorted(same + opposite)),) if
			opposite_winding == "collapse" else (same, opposite))
		opposite_ids = set(opposite)
		for winding_class in classes_to_process:
			if not winding_class:
				continue
			ordered = tuple(sorted(winding_class))
			all_planar_quads = all(len(polygons[pid]) == 4 and
				_is_planar_convex_quad(polygons[pid], vertices) for pid in ordered)
			if (triangulation_conflicts == "representative" or all_planar_quads):
				buckets = (ordered,)
			else:
				by_signature = {}
				for pid in ordered:
					by_signature.setdefault(signature(pid), []).append(pid)
				buckets = tuple(tuple(ids) for ids in by_signature.values())
				if len(buckets) > 1:
					first_representative = ordered[0]
					for bucket in buckets[1:]:
						ambiguous.append((key, bucket[0], first_representative,
							"alternate_quad_diagonal"))
			for bucket in buckets:
				representative = bucket[0]
				for polygon_id in bucket[1:]:
					if not can_remove(key, polygon_id, representative):
						continue
					removed_to_rep[polygon_id] = representative
					if ((polygon_id in opposite_ids) != (representative in opposite_ids)):
						opposite_pairs.add((polygon_id, representative))
	conflicts = _duplicate_attribute_conflicts(mesh, removed_to_rep,
		triangle_groups, opposite_pairs, triangle_signatures, polygons)
	if conflicts and attribute_conflicts == "reject":
		raise ValueError("duplicate polygons have conflicting face/texture attributes: "
			+ repr(conflicts))
	retained = tuple(i for i in range(len(polygons)) if i not in removed_to_rep)
	result = _make_retained_polygon_result(mesh, vertices, polygons, retained,
		compact_vertices=False, operation="remove_duplicate_polygons")
	retained_reps = tuple((key,
		tuple(pid for pid in same if pid not in removed_to_rep),
		tuple(pid for pid in opposite if pid not in removed_to_rep))
		for key, same, opposite in classes)
	remaining = tuple((key, same_reps, opposite_reps)
		for key, same_reps, opposite_reps in retained_reps
		if same_reps and opposite_reps)
	active_representatives = tuple(sorted({pid for _, same_reps, opposite_reps in retained_reps
		for pid in same_reps + opposite_reps}))
	before_incidence, before_components, before_boundary, before_nonmanifold = (
		_polygon_topology_summary(polygons))
	after_incidence, after_components, after_boundary, after_nonmanifold = (
		_polygon_topology_summary(result.mesh.getPolygons()))
	incidence_changes = tuple((edge, len(before_incidence.get(edge, ())),
		len(after_incidence.get(edge, ()))) for edge in sorted(
		set(before_incidence) | set(after_incidence))
		if len(before_incidence.get(edge, ())) != len(after_incidence.get(edge, ())))
	result = replace(result, report=MeshOperationReport(
		operation="remove_duplicate_polygons", vertex_count_before=len(vertices),
		vertex_count_after=len(result.mesh.m_vertices), polygon_count_before=len(polygons),
		polygon_count_after=result.mesh.polygonCount(), removed_vertex_count=0,
		removed_polygon_count=len(removed_to_rep),
		input_triangle_count=len(mesh.m_faces), output_triangle_count=len(result.mesh.m_faces),
		duplicate_groups=classes, removed_polygon_ids=tuple(sorted(removed_to_rep)),
		retained_representative_ids=active_representatives,
		duplicate_to_representative=tuple(sorted(removed_to_rep.items())),
		remaining_opposite_winding_groups=remaining, attribute_conflicts=conflicts,
		policy=f"opposite_winding={opposite_winding}; attribute_conflicts={attribute_conflicts}; triangulation_conflicts={triangulation_conflicts}",
		retained_ambiguous_duplicates=tuple(ambiguous),
		geometry_changing_removals=tuple(geometry_changes),
		edge_incidence_changes=incidence_changes,
		boundary_edges_before=before_boundary,
		boundary_edges_after=after_boundary,
		nonmanifold_edges_before=before_nonmanifold,
		nonmanifold_edges_after=after_nonmanifold,
		component_count_before=before_components,
		component_count_after=after_components,
		warnings=result.report.warnings, elapsed_seconds=time.perf_counter()-started))
	return result


def orient_polygons_consistently(mesh, *, vertex_normals="preserve",
								 face_normals="preserve"):
	"""Return detached polygons with consistent relative winding per eligible group.

	Contradictory parity systems reject the whole operation. Nonmanifold and
	malformed edges remain barriers. Each orientable group chooses the parity
	complement with fewer reversals; ties keep its lowest source polygon ID fixed.
	Quad reversal keeps vertex zero fixed, preserving the host's 0-to-2 fan
	diagonal. ``vertex_normals`` and ``face_normals`` independently accept
	``"preserve"`` (default) or ``"recompute"``. Preserved vertex normals may
	encode external smoothing and can disagree with changed polygon winding;
	``"recompute"`` explicitly generates area-weighted normals with the host's
	``Mesh.calcVN()``. Preserved face normals are remapped to their geometric
	subtriangles and negated for reversed winding; recomputation uses
	``Mesh.calcFN()``. Populated texture associations are rejected because their
	corner remapping is not defined here.
	"""
	from .extended_diagnostics import _orientation_groups

	started = time.perf_counter()
	if vertex_normals not in ("preserve", "recompute"):
		raise ValueError("vertex_normals must be 'preserve' or 'recompute'")
	if face_normals not in ("preserve", "recompute"):
		raise ValueError("face_normals must be 'preserve' or 'recompute'")
	vertices, polygons = _validate_input_geometry(mesh)
	if np.asarray(mesh.m_tcoords).size or np.asarray(mesh.m_tindices).size:
		raise ValueError("orientation does not support populated texture coordinates or indices")
	_validate_attributes(mesh)
	topology = analyze_topology(mesh)
	groups, barriers = _orientation_groups(mesh, topology)
	contradictions = tuple(sorted({edge for group in groups for edge in group.contradictory_edges}))
	if contradictions:
		raise ValueError("orientation parity is contradictory on edges " + repr(contradictions))
	reversed_ids = set()
	group_ids = []
	for group in groups:
		assignment = set(group.reversed_polygon_ids)
		complement = set(group.polygon_ids) - assignment
		if len(complement) < len(assignment):
			assignment = complement
		elif len(complement) == len(assignment) and group.polygon_ids[0] in assignment:
			assignment = complement
		reversed_ids.update(assignment)
		group_ids.append(group.polygon_ids)
	oriented = []
	for polygon_id, polygon in enumerate(polygons):
		ids = np.asarray(polygon)
		if polygon_id in reversed_ids:
			ids = np.concatenate((ids[:1], ids[:0:-1]))
		oriented.append(ids)
	result = _make_retained_polygon_result(mesh, vertices, polygons, range(len(polygons)),
		compact_vertices=False, operation="orient_polygons_consistently")
	if mesh.hasPolygonTopology():
		result.mesh.setPolygons(oriented)
	else:
		result.mesh.m_faces = np.asarray(oriented, dtype=np.asarray(mesh.m_faces).dtype).reshape((-1, 3))
	# Match derived triangles by their undirected vertex set, preserving per-face
	# color association and reversing face-normal direction where needed.
	old_by_poly = _triangle_groups(mesh, len(polygons))
	new_by_poly = _triangle_groups(result.mesh, len(polygons))
	old_faces = np.asarray(mesh.m_faces)
	new_faces = np.asarray(result.mesh.m_faces)
	triangle_map = np.empty(len(old_faces), dtype=np.int64)
	for pid in range(len(polygons)):
		available = set(new_by_poly[pid])
		for old_tid in old_by_poly[pid]:
			key = tuple(sorted(int(v) for v in old_faces[old_tid]))
			match = next(tid for tid in sorted(available)
				if tuple(sorted(int(v) for v in new_faces[tid])) == key)
			available.remove(match)
			triangle_map[old_tid] = match
	if np.asarray(mesh.m_fcolors).size:
		colors = np.empty_like(mesh.m_fcolors)
		colors[triangle_map] = mesh.m_fcolors
		result.mesh.m_fcolors = colors
	if face_normals == "recompute":
		result.mesh.calcFN()
	elif np.asarray(mesh.m_fnormals).size:
		normals = np.empty_like(mesh.m_fnormals)
		for polygon_id, triangle_ids in enumerate(old_by_poly):
			for old_tid in triangle_ids:
				new_tid = int(triangle_map[old_tid])
				normals[new_tid] = (-mesh.m_fnormals[old_tid] if polygon_id in reversed_ids
				else mesh.m_fnormals[old_tid])
		result.mesh.m_fnormals = normals
	if vertex_normals == "recompute":
		result.mesh.calcVN()
	elif np.asarray(mesh.m_vnormals).size:
		result.mesh.m_vnormals = np.array(mesh.m_vnormals, copy=True)
	result.mesh._invalidate_render_cache()
	post = analyze_topology(result.mesh)
	if (topology.edges != post.edges or topology.edge_to_polygons != post.edge_to_polygons
			or topology.components != post.components):
		raise RuntimeError("orientation changed edge incidence or polygon components")
	post_groups, _ = _orientation_groups(result.mesh, post)
	remaining_conflicts = tuple(sorted(edge for group in post_groups
		for edge in group.contradictory_edges))
	barrier_set = set(barriers)
	eligible_before = tuple(edge for edge in topology.inconsistent_orientation_edges
		if edge not in barrier_set)
	actual_after = post.inconsistent_orientation_edges
	eligible_after = tuple(edge for edge in actual_after if edge not in barrier_set)
	result = replace(result, report=MeshOperationReport(
		operation="orient_polygons_consistently", vertex_count_before=len(vertices),
		vertex_count_after=len(vertices), polygon_count_before=len(polygons),
		polygon_count_after=len(polygons), removed_vertex_count=0, removed_polygon_count=0,
		input_triangle_count=len(mesh.m_faces), output_triangle_count=len(result.mesh.m_faces),
		policy="relative orientation; minimum reversals per barrier-separated group; reject contradictions",
		orientation_groups=tuple(group_ids), reversed_polygon_ids=tuple(sorted(reversed_ids)),
		orientation_group_barriers=tuple(group.barrier_edges for group in groups),
		orientation_barrier_edges=barriers,
		inconsistent_edges_before=topology.inconsistent_orientation_edges,
		inconsistent_edges_after=actual_after,
		eligible_inconsistent_edges_before=eligible_before,
		eligible_inconsistent_edges_after=eligible_after,
		parity_contradictions_after=remaining_conflicts,
		remaining_barrier_edges=barriers,
		contradictory_edges=contradictions,
		normal_handling=f"vertex_normals={vertex_normals}; face_normals={face_normals}; preserved face normals remapped by subtriangle connectivity",
		warnings=result.report.warnings, elapsed_seconds=time.perf_counter()-started))
	if eligible_after or remaining_conflicts:
		raise RuntimeError("orientation output retains eligible inconsistent edges "
			+ repr(eligible_after) + "; parity contradictions " + repr(remaining_conflicts))
	return result
