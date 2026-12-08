import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.object import Object
from dpVision.transform import Transform
from dpVision.meshops import (
	extract_submesh, remove_degenerate_polygons, remove_unused_vertices,
	split_connected_components,
)


def _legacy(vertices, faces):
	mesh = Mesh()
	mesh.m_vertices = np.asarray(vertices, dtype=np.float32).reshape((-1, 3))
	mesh.m_faces = np.asarray(faces, dtype=np.uint32).reshape((-1, 3))
	return mesh


def _polygons(vertices, polygons):
	vertices = np.asarray(vertices, dtype=np.float32).reshape((-1, 3))
	return Mesh.createFromPolygons(vertices, polygons)


def _rows(mesh):
	return tuple(tuple(int(value) for value in polygon) for polygon in mesh.getPolygons())


def test_meshops_accept_attributes_on_imported_scene_meshes(tmp_path):
	"""Reproduce the standard importer metadata rejection seen in stage 0.27."""
	from dpVision.parser import Parser
	from dpVision.meshops import FaceConstraint, split_mesh_faces
	import dpVision.parsers.parserOBJ

	obj_path = tmp_path / "source.obj"
	obj_path.write_text(
		"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 8 8 8\nf 1 2 3\n",
		encoding="utf-8",
	)
	mesh = Parser.load(str(obj_path))
	assert isinstance(mesh, Mesh)
	assert Parser.get_source_reference(mesh)["path"] == str(obj_path.resolve())
	source_vertices = mesh.m_vertices.copy()
	source_faces = mesh.m_faces.copy()
	mesh._last_is_transparent = False
	mesh.label = "imported source"
	mesh.description = "imported triangle"
	mesh.point_size = 3.5
	mesh.b_renderSmooth = False
	mesh._gpu_uploaded = True
	mesh.vao = 123
	mesh.uniform_locs = {"model": 7}
	mesh._frame_count = 19
	mesh._shader_failed = True
	mesh._pending_texture_release = [456]
	result = remove_unused_vertices(mesh)
	assert result.mesh.label == mesh.label
	assert result.mesh.description == mesh.description
	assert result.mesh.point_size == mesh.point_size
	assert result.mesh.b_renderSmooth is False
	assert result.mesh._last_is_transparent is None
	assert result.mesh._gpu_uploaded is False
	assert result.mesh.vao is None
	assert result.mesh.uniform_locs == {}
	assert result.mesh._frame_count == 0
	assert result.mesh._shader_failed is False
	assert result.mesh._pending_texture_release == []
	assert not hasattr(result.mesh, "source_path")
	assert not hasattr(result.mesh, "source_reference")
	assert Parser.get_source_reference(result.mesh) is None
	assert len(result.mesh.m_vertices) == 3
	assert len(mesh.m_vertices) == 4
	assert np.array_equal(mesh.m_vertices, source_vertices)
	assert np.array_equal(mesh.m_faces, source_faces)
	mesh_result = split_mesh_faces(
		mesh, [FaceConstraint(0, (.2, .2, 0), (.6, .1, 0))])
	assert mesh_result.mesh.polygonCount() > mesh.polygonCount()
	assert Parser.get_source_reference(mesh_result.mesh) is None
	assert np.array_equal(mesh.m_vertices, source_vertices)
	assert np.array_equal(mesh.m_faces, source_faces)
	mesh.unsupported_payload = {"owner": object()}
	from dpVision.meshops import intersect_meshes
	assert intersect_meshes(mesh, mesh).contacts
	with pytest.raises(ValueError, match="cannot safely preserve custom Mesh attributes"):
		remove_unused_vertices(mesh)
	del mesh.unsupported_payload


def test_topology_modified_import_reloads_saved_output_geometry_in_atmdl(tmp_path):
	from dpVision.parser import Parser
	import dpVision.parsers.parserOBJ
	from dpVision.parsers.parserATMDL import ParserATMDL, WriterATMDL

	source_path = tmp_path / "source.obj"
	source_path.write_text(
		"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 8 8 8\nf 1 2 3\n",
		encoding="utf-8",
	)
	mesh = Parser.load(str(source_path))
	result = remove_unused_vertices(mesh).mesh
	output_path = tmp_path / "modified.obj"
	assert Parser.save(result, str(output_path))
	assert Parser.get_source_reference(result)["path"] == str(output_path.resolve())
	scene_path = tmp_path / "modified.atmdl"
	assert WriterATMDL.save(result, str(scene_path))
	reloaded = ParserATMDL.load(str(scene_path))
	reloaded_meshes = [node for node in Parser._iter_source_tracked_objects(reloaded)
		if isinstance(node, Mesh)]
	assert len(reloaded_meshes) == 1
	reloaded_mesh = reloaded_meshes[0]
	assert reloaded_mesh.m_vertices.shape == (3, 3)
	assert reloaded_mesh.polygonCount() == 1
	assert not np.array_equal(reloaded_mesh.m_vertices, mesh.m_vertices)


def test_extract_submesh_preserves_selected_source_order_maps_and_attributes():
	mesh = _polygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [4, 1, 0],
		 [3, 1, 0], [9, 9, 9]],
		[[0, 1, 2], [3, 4, 5, 6], [1, 3, 6]])
	mesh.m_vcolors = np.arange(32, dtype=np.uint8).reshape(8, 4)
	mesh.m_vnormals = np.arange(24, dtype=np.float32).reshape(8, 3)
	mesh.m_fcolors = np.arange(16, dtype=np.uint8).reshape(4, 4)
	mesh.m_fnormals = np.arange(12, dtype=np.float32).reshape(4, 3)
	mesh.m_tcoords = np.arange(20, dtype=np.float32).reshape(10, 2)
	mesh.m_tindices = np.asarray([[0, 1, 2], [3, 4, 5], [6, 7, 8], [1, 2, 3]], dtype=np.uint32)
	before_vertices, before_polygons = mesh.m_vertices.copy(), _rows(mesh)
	result = extract_submesh(mesh, [2, 1, 2])
	assert result.report.operation == "extract_submesh"
	assert result.polygon_new_to_old == (1, 2)
	assert result.polygon_old_to_new == (-1, 0, 1)
	assert result.vertex_new_to_old == (1, 3, 4, 5, 6)
	assert result.vertex_old_to_new == (-1, 0, -1, 1, 2, 3, 4, -1)
	assert _rows(result.mesh) == ((1, 2, 3, 4), (0, 1, 4))
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors[[1, 2, 3]])
	assert np.array_equal(result.mesh.m_fnormals, mesh.m_fnormals[[1, 2, 3]])
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices[[1, 2, 3]])
	assert np.array_equal(result.mesh.m_vcolors, mesh.m_vcolors[[1, 3, 4, 5, 6]])
	assert result.mesh.parent is None and result.mesh.m_data == []
	assert np.array_equal(mesh.m_vertices, before_vertices) and _rows(mesh) == before_polygons
	assert not np.shares_memory(result.mesh.m_vertices, mesh.m_vertices)
	assert not np.shares_memory(result.mesh.m_fcolors, mesh.m_fcolors)


def test_extract_submesh_legacy_empty_full_noncompact_and_uv_forms():
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]], [[0, 1, 2]])
	mesh.m_tcoords = np.arange(8, dtype=np.float32).reshape(4, 2)
	mesh.m_tindices = mesh.m_faces.copy()
	full = extract_submesh(mesh, [0, 0])
	assert _rows(full.mesh) == ((0, 1, 2),)
	assert full.vertex_old_to_new == (0, 1, 2, -1)
	assert np.array_equal(full.mesh.m_tcoords, mesh.m_tcoords[:3])
	assert np.array_equal(full.mesh.m_tindices, full.mesh.m_faces)
	empty = extract_submesh(mesh, [])
	assert empty.polygon_old_to_new == (-1,) and empty.polygon_new_to_old == ()
	assert empty.mesh.m_vertices.shape == (0, 3) and empty.mesh.m_faces.shape == (0, 3)
	all_vertices = extract_submesh(mesh, [0], compact_vertices=False)
	assert all_vertices.mesh.m_vertices.shape == (4, 3)
	assert all_vertices.vertex_old_to_new == (0, 1, 2, 3)
	assert all_vertices.mesh.m_tcoords.shape == (4, 2)
	assert np.array_equal(all_vertices.mesh.m_tindices, mesh.m_tindices)
	mesh.m_tcoords = np.arange(12, dtype=np.float32).reshape(6, 2)
	mesh.m_tindices = np.asarray([[3, 4, 5]], dtype=np.uint32)
	independent = extract_submesh(mesh, [0])
	assert np.array_equal(independent.mesh.m_tcoords, mesh.m_tcoords)
	assert np.array_equal(independent.mesh.m_tindices, mesh.m_tindices)


def test_extract_submesh_disconnected_selection_maps_original_ids():
	mesh = _polygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0], [9, 9, 9]],
		[[0, 1, 2], [3, 4, 5]])
	result = extract_submesh(mesh, [1, 0])
	assert result.polygon_new_to_old == (0, 1)
	assert result.vertex_new_to_old == (0, 1, 2, 3, 4, 5)
	assert result.polygon_old_to_new == (0, 1)
	assert result.vertex_old_to_new == (0, 1, 2, 3, 4, 5, -1)
	assert _rows(result.mesh) == ((0, 1, 2), (3, 4, 5))


@pytest.mark.parametrize("ids, exception", [
	([ -1 ], ValueError), ([1], ValueError), ([1.0], TypeError), ([True], TypeError),
	(3, TypeError),
])
def test_extract_submesh_rejects_invalid_polygon_ids(ids, exception):
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	with pytest.raises(exception):
		extract_submesh(mesh, ids)


def test_extract_submesh_rejects_ambiguous_and_unsupported_attributes_and_copies_materials():
	from PyQt5.QtGui import QColor, QImage
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]], [[0, 1, 2]])
	mesh.m_tcoords = np.zeros((4, 2), dtype=np.float32)
	with pytest.raises(ValueError, match="indexing is ambiguous"):
		extract_submesh(mesh, [0])
	mesh.m_tcoords = np.empty((0, 2), dtype=np.float32)
	mesh.m_fcolors = np.zeros((2, 4), dtype=np.uint8)
	with pytest.raises(ValueError, match="m_fcolors"):
		extract_submesh(mesh, [0])
	mesh.m_fcolors = np.empty((0, 4), dtype=np.uint8)
	image = QImage(2, 2, QImage.Format_RGBA8888)
	image.fill(QColor(12, 34, 56, 78))
	mesh.materials[""].dTexImage = image
	mesh.materials[""].dTexture = object()
	result = extract_submesh(mesh, [0])
	assert result.report.warnings
	assert result.mesh.materials[""].dTexImage is not image
	assert result.mesh.materials[""].dTexImage.pixelColor(0, 0) == image.pixelColor(0, 0)
	mesh.materials[""].dTexImage = None
	with pytest.raises(ValueError, match="GPU texture without a copyable CPU image"):
		extract_submesh(mesh, [0])


def test_split_connected_components_keeps_edge_components_and_mappings_deterministic():
	mesh = _polygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
		 [3, 0, 0], [4, 0, 0], [3, 1, 0], [0, 0, 0], [9, 9, 9]],
		[[0, 1, 2], [1, 3, 2], [4, 5, 6], [7, 6, 5]])
	first = split_connected_components(mesh)
	second = split_connected_components(mesh)
	assert len(first) == 2 and len(second) == 2
	assert all(result.report.operation == "split_connected_components" for result in first)
	assert [result.polygon_new_to_old for result in first] == [(0, 1), (2, 3)]
	assert [result.polygon_old_to_new for result in first] == [(0, 1, -1, -1), (-1, -1, 0, 1)]
	assert [result.vertex_new_to_old for result in first] == [(0, 1, 2, 3), (4, 5, 6, 7)]
	assert [tuple(_rows(result.mesh)) for result in first] == [((0, 1, 2), (1, 3, 2)), ((0, 1, 2), (3, 2, 1))]
	assert [r.polygon_new_to_old for r in first] == [r.polygon_new_to_old for r in second]
	assert len(split_connected_components(mesh, compact_vertices=False)[0].mesh.m_vertices) == 9
	assert split_connected_components(_legacy([[0, 0, 0]], [])) == ()


def test_split_components_vertex_touch_coincident_ids_and_isolated_vertices():
	mesh = _polygons(
		[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [2, 0, 0], [1, 0, 0],
		 [0, -1, 0], [8, 8, 8]],
		[[0, 1, 2], [0, 4, 6], [3, 4, 5]])
	components = split_connected_components(mesh)
	assert len(components) == 3
	assert components[0].vertex_new_to_old == (0, 1, 2)
	assert components[1].vertex_new_to_old == (0, 4, 6)
	assert components[2].vertex_new_to_old == (3, 4, 5)
	assert np.array_equal(mesh.m_vertices[0], mesh.m_vertices[3])
	assert all(7 not in result.vertex_new_to_old for result in components)


def test_concatenate_then_split_recovers_triangle_and_quad_provenance():
	from dpVision.meshops import concatenate_meshes
	triangle = Mesh.createFromPolygons([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	quad = Mesh.createFromPolygons([[3, 0, 0], [4, 0, 0], [4, 1, 0], [3, 1, 0]], [[0, 1, 2, 3]])
	joined = concatenate_meshes((triangle, quad))
	components = split_connected_components(joined.mesh)
	assert len(components) == 2
	for component in components:
		old_poly = component.polygon_new_to_old[0]
		if old_poly == 0:
			assert _rows(component.mesh) == ((0, 1, 2),)
			assert np.array_equal(component.mesh.m_vertices, triangle.m_vertices)
			assert component.vertex_new_to_old == (0, 1, 2)
			assert joined.polygon_provenance[old_poly] == (0, 0)
		else:
			assert _rows(component.mesh) == ((0, 1, 2, 3),)
			assert np.array_equal(component.mesh.m_vertices, quad.m_vertices)
			assert component.vertex_new_to_old == (3, 4, 5, 6)
			assert joined.polygon_provenance[old_poly] == (1, 0)


def test_remove_unused_legacy_vertices_maps_attributes_and_preserves_topology():
	mesh = _legacy(
		[[9, 9, 9], [0, 0, 0], [8, 8, 8], [1, 0, 0], [0, 1, 0], [7, 7, 7]],
		[[3, 4, 1], [1, 4, 3]],
	)
	mesh.m_vcolors = np.arange(24, dtype=np.uint8).reshape(6, 4)
	mesh.m_vnormals = np.arange(18, dtype=np.float32).reshape(6, 3)
	mesh.m_fcolors = np.asarray([[11, 12, 13, 14], [21, 22, 23, 24]], dtype=np.uint8)
	mesh.m_fnormals = np.asarray([[0, 0, 1], [0, 1, 0]], dtype=np.float32)
	mesh.m_tcoords = np.arange(16, dtype=np.float32).reshape(8, 2)
	mesh.m_tindices = np.asarray([[4, 5, 1], [1, 5, 4]], dtype=np.uint32)
	vertices_before, faces_before = mesh.m_vertices.copy(), mesh.m_faces.copy()
	colors_before, normals_before = mesh.m_vcolors.copy(), mesh.m_vnormals.copy()
	uvs_before, uv_indices_before = mesh.m_tcoords.copy(), mesh.m_tindices.copy()

	result = remove_unused_vertices(mesh)

	assert not result.mesh.hasPolygonTopology()
	assert result.mesh.m_vertices.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
	assert result.mesh.m_faces.tolist() == [[1, 2, 0], [0, 2, 1]]
	assert result.vertex_old_to_new == (-1, 0, -1, 1, 2, -1)
	assert result.vertex_new_to_old == (1, 3, 4)
	assert result.polygon_old_to_new == (0, 1)
	assert result.polygon_new_to_old == (0, 1)
	with pytest.raises(TypeError):
		result.vertex_old_to_new[0] = 2
	assert np.array_equal(result.mesh.m_vcolors, colors_before[[1, 3, 4]])
	assert np.array_equal(result.mesh.m_vnormals, normals_before[[1, 3, 4]])
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors)
	assert np.array_equal(result.mesh.m_fnormals, mesh.m_fnormals)
	assert np.array_equal(result.mesh.m_tcoords, uvs_before)
	assert np.array_equal(result.mesh.m_tindices, uv_indices_before)
	assert result.report.removed_vertex_count == 3
	assert result.report.removed_polygon_count == 0
	assert np.array_equal(mesh.m_vertices, vertices_before)
	assert np.array_equal(mesh.m_faces, faces_before)
	assert np.array_equal(mesh.m_vcolors, colors_before)
	assert np.array_equal(mesh.m_vnormals, normals_before)
	assert np.array_equal(mesh.m_tcoords, uvs_before)
	assert np.array_equal(mesh.m_tindices, uv_indices_before)
	for source, output in ((mesh.m_vertices, result.mesh.m_vertices),
						(mesh.m_faces, result.mesh.m_faces),
						(mesh.m_vcolors, result.mesh.m_vcolors),
						(mesh.m_fcolors, result.mesh.m_fcolors),
						(mesh.m_tcoords, result.mesh.m_tcoords),
						(mesh.m_tindices, result.mesh.m_tindices)):
		assert not np.shares_memory(source, output)


def test_remove_unused_preserves_authoritative_mixed_source_polygons_and_duplicate_points():
	vertices = np.asarray([
		[8, 8, 8], [0, 0, 0], [1, 0, 0], [8, 8, 8],
		[0, 1, 0], [1, 1, 0], [0, 0, 0], [9, 9, 9],
	], dtype=np.float32)
	mesh = _polygons(vertices, [[1, 2, 4], [6, 2, 5, 4]])
	mesh.m_vcolors = np.arange(32, dtype=np.uint8).reshape(8, 4)
	before = _rows(mesh)
	result = remove_unused_vertices(mesh)

	assert result.mesh.hasPolygonTopology()
	assert _rows(result.mesh) == ((0, 1, 2), (4, 1, 3, 2))
	assert tuple(map(len, result.mesh.getPolygons())) == (3, 4)
	assert result.vertex_old_to_new == (-1, 0, 1, -1, 2, 3, 4, -1)
	assert result.vertex_new_to_old == (1, 2, 4, 5, 6)
	assert _rows(mesh) == before
	assert np.array_equal(result.mesh.m_vcolors, mesh.m_vcolors[[1, 2, 4, 5, 6]])
	assert np.array_equal(result.mesh.getTriangles(), [[0, 1, 2], [4, 1, 3], [4, 3, 2]])
	assert result.mesh.getTriangleToPolygon().tolist() == [0, 1, 1]
	assert result.mesh.getPolygonEdges().shape == (7, 2)


def test_remove_unused_identity_result_is_independent_and_preserves_duplicate_coordinates():
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 1, 2], [3, 2, 1]])
	mesh.label = "source label"
	mesh.b_renderTexture = False
	mesh.edge_color = (0.2, 0.3, 0.4)
	mesh.materials[""].diffuse = [0.1, 0.2, 0.3]
	result = remove_unused_vertices(mesh)
	assert result.vertex_old_to_new == (0, 1, 2, 3)
	assert result.mesh is not mesh and result.mesh.parent is None
	assert result.mesh.m_data == []
	assert result.mesh.label == mesh.label
	assert result.mesh.b_renderTexture is False and result.mesh.edge_color == mesh.edge_color
	assert np.array_equal(result.mesh.m_vertices, mesh.m_vertices)
	assert not np.shares_memory(result.mesh.m_vertices, mesh.m_vertices)
	result.mesh.materials[""].diffuse[0] = 0.9
	assert mesh.materials[""].diffuse[0] == 0.1
	assert result.report.removed_vertex_count == 0


def test_remove_unused_handles_empty_mesh_and_mesh_with_no_polygons():
	for empty in (_legacy([], []), _polygons([], [])):
		empty_result = remove_unused_vertices(empty)
		assert empty_result.vertex_old_to_new == ()
		assert empty_result.polygon_old_to_new == ()
		assert empty_result.mesh.m_vertices.shape == (0, 3)
		assert empty_result.mesh.hasPolygonTopology() == empty.hasPolygonTopology()
		assert empty_result.mesh.polygonCount() == 0

	no_faces = _legacy([[0, 0, 0], [1, 0, 0]], [])
	no_faces.m_vcolors = np.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
	result = remove_unused_vertices(no_faces)
	assert result.vertex_old_to_new == (-1, -1)
	assert result.mesh.m_vertices.shape == (0, 3)
	assert result.mesh.m_vcolors.shape == (0, 4)
	assert result.mesh.polygonCount() == 0


def test_remove_unused_remaps_shared_vertex_texture_coordinates():
	mesh = _legacy(
		[[8, 8, 8], [0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 2, 3]])
	mesh.m_tcoords = np.asarray([[9, 9], [0, 0], [1, 0], [0, 1]], dtype=np.float32)
	mesh.m_tindices = mesh.m_faces.copy()
	mesh.materials[""].dTexture = object()
	mesh.materials[""].dTexImage = None
	with pytest.raises(ValueError, match="GPU texture without a copyable CPU image"):
		remove_unused_vertices(mesh)
	mesh.materials[""].dTexture = None
	result = remove_unused_vertices(mesh)
	assert result.mesh.m_tcoords.tolist() == [[0, 0], [1, 0], [0, 1]]
	assert np.array_equal(result.mesh.m_tindices, result.mesh.m_faces)


def test_cleanup_copies_cpu_texture_images_and_reports_context_texture_reset():
	from PyQt5.QtGui import QImage, QColor

	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh.m_tcoords = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
	mesh.m_tindices = mesh.m_faces.copy()
	image = QImage(2, 2, QImage.Format_RGBA8888)
	image.fill(QColor(12, 34, 56, 78))
	mesh.materials[""].dTexImage = image
	mesh.materials[""].dTexture = object()
	result = remove_unused_vertices(mesh)
	assert result.report.warnings
	assert result.mesh.materials[""].dTexture is None
	assert result.mesh.materials[""].dTexImage is not image
	assert result.mesh.materials[""].dTexImage.pixelColor(0, 0) == image.pixelColor(0, 0)
	assert result.mesh._refresh_render_layout()["drawT"]
	assert not np.shares_memory(result.mesh.m_tcoords, mesh.m_tcoords)


def test_remove_unused_rejects_ambiguous_uvs_and_unsupported_populated_attributes():
	mesh = _legacy([[8, 8, 8], [0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 2, 3]])
	mesh.m_tcoords = np.zeros((4, 2), dtype=np.float32)
	with pytest.raises(ValueError, match="indexing is ambiguous"):
		remove_unused_vertices(mesh)

	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh.m_vcolors = np.ones((2, 4), dtype=np.uint8)
	with pytest.raises(ValueError, match="m_vcolors"):
		remove_unused_vertices(mesh)

	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh.plugin_index = np.asarray([0, 1, 2])
	with pytest.raises(ValueError, match="custom Mesh attributes"):
		remove_unused_vertices(mesh)


def test_remove_degenerate_polygons_preserves_legacy_order_and_maps():
	vertices = [
		[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0],
		[3, 0, 0], [4, 0, 0], [0, 0, 0], [1e-8, 0, 0], [0, 1e-8, 0],
		[1000, 1000, 1000], [2, 1e-14, 0],
	]
	mesh = _legacy(vertices, [[0, 0, 1], [0, 1, 3], [4, 5, 6], [0, 1, 10], [6, 7, 8]])
	mesh.m_vcolors = np.arange(44, dtype=np.uint8).reshape(11, 4)
	mesh.m_fcolors = np.arange(20, dtype=np.uint8).reshape(5, 4)
	mesh.m_fnormals = np.arange(15, dtype=np.float32).reshape(5, 3)
	vertices_before, faces_before = mesh.m_vertices.copy(), mesh.m_faces.copy()
	colors_before, face_colors_before = mesh.m_vcolors.copy(), mesh.m_fcolors.copy()
	face_normals_before = mesh.m_fnormals.copy()
	result = remove_degenerate_polygons(mesh)
	assert not result.mesh.hasPolygonTopology()
	assert result.mesh.m_faces.tolist() == [[6, 7, 8]]
	assert result.vertex_old_to_new == tuple(range(11))
	assert result.polygon_old_to_new == (-1, -1, -1, -1, 0)
	assert result.polygon_new_to_old == (4,)
	assert result.report.removed_polygon_count == 4
	assert result.report.removed_vertex_count == 0
	assert np.array_equal(result.mesh.m_vcolors, colors_before)
	assert np.array_equal(result.mesh.m_fcolors, face_colors_before[[4]])
	assert np.array_equal(result.mesh.m_fnormals, face_normals_before[[4]])
	assert mesh.polygonCount() == 5
	assert np.array_equal(mesh.m_vertices, vertices_before)
	assert np.array_equal(mesh.m_faces, faces_before)
	assert np.array_equal(mesh.m_vcolors, colors_before)
	assert np.array_equal(mesh.m_fcolors, face_colors_before)
	assert np.array_equal(mesh.m_fnormals, face_normals_before)
	assert not np.shares_memory(result.mesh.m_fcolors, mesh.m_fcolors)


def test_remove_degenerate_mixed_topology_selects_derived_triangle_attributes():
	vertices = [
		[0, 0, 0], [1, 0, 0], [2, 0, 0],
		[3, 0, 0], [4, 0, 0], [4, 1, 0], [3, 1, 0],
	]
	mesh = _polygons(vertices, [[0, 1, 2], [3, 4, 5, 6]])
	mesh.m_fcolors = np.arange(12, dtype=np.uint8).reshape(3, 4)
	mesh.m_fnormals = np.arange(9, dtype=np.float32).reshape(3, 3)
	mesh.m_tcoords = np.arange(20, dtype=np.float32).reshape(10, 2)
	mesh.m_tindices = np.asarray([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.uint32)
	mesh.m_vnormals = np.arange(21, dtype=np.float32).reshape(7, 3)
	result = remove_degenerate_polygons(mesh)
	assert result.mesh.hasPolygonTopology()
	assert _rows(result.mesh) == ((3, 4, 5, 6),)
	assert result.polygon_old_to_new == (-1, 0)
	assert result.polygon_new_to_old == (1,)
	assert result.vertex_old_to_new == tuple(range(7))
	assert result.mesh.getTriangleToPolygon().tolist() == [0, 0]
	assert result.mesh.getTriangles().tolist() == [[3, 4, 5], [3, 5, 6]]
	assert np.array_equal(result.mesh.m_fcolors, mesh.m_fcolors[[1, 2]])
	assert np.array_equal(result.mesh.m_fnormals, mesh.m_fnormals[[1, 2]])
	assert np.array_equal(result.mesh.m_tindices, mesh.m_tindices[[1, 2]])
	assert np.array_equal(result.mesh.m_tcoords, mesh.m_tcoords)
	assert np.array_equal(result.mesh.m_vnormals, mesh.m_vnormals)
	assert result.mesh._refresh_render_layout()["drawFC"]
	assert result.mesh._refresh_render_layout()["drawFN"]
	assert not np.shares_memory(result.mesh._polygon_indices, mesh._polygon_indices)
	assert not np.shares_memory(result.mesh.m_fcolors, mesh.m_fcolors)
	assert not np.shares_memory(result.mesh.m_tindices, mesh.m_tindices)
	assert _rows(mesh) == ((0, 1, 2), (3, 4, 5, 6))


def test_remove_degenerate_noop_preserves_authoritative_triangle_and_quad_modes():
	triangle = _polygons([[0, 0, 0], [1e-8, 0, 0], [0, 1e-8, 0]], [[0, 1, 2]])
	quad = _polygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
	for mesh in (triangle, quad):
		result = remove_degenerate_polygons(mesh)
		assert result.mesh is not mesh
		assert result.mesh.hasPolygonTopology()
		assert tuple(map(len, result.mesh.getPolygons())) == tuple(map(len, mesh.getPolygons()))
		assert result.vertex_old_to_new == tuple(range(len(mesh.m_vertices)))
		assert result.polygon_old_to_new == tuple(range(mesh.polygonCount()))
		assert not np.shares_memory(result.mesh.m_vertices, mesh.m_vertices)


def test_remove_degenerate_preserves_valid_small_polygon_and_distant_vertex():
	mesh = _polygons(
		[[0, 0, 0], [1e-8, 0, 0], [0, 1e-8, 0], [1e9, -1e9, 1e9]],
		[[0, 1, 2]],
	)
	result = remove_degenerate_polygons(mesh)
	assert result.mesh.polygonCount() == 1
	assert result.mesh is not mesh
	assert result.polygon_old_to_new == (0,)
	assert result.mesh.m_vertices.shape == (4, 3)
	assert not np.shares_memory(result.mesh.m_vertices, mesh.m_vertices)


def test_remove_all_degenerate_polygons_keeps_vertices_and_can_be_followed_by_compaction():
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [2, 0, 0], [9, 9, 9]], [[0, 1, 2], [0, 0, 1]])
	filtered = remove_degenerate_polygons(mesh)
	assert filtered.mesh.polygonCount() == 0
	assert filtered.mesh.m_vertices.shape == (4, 3)
	assert filtered.vertex_old_to_new == (0, 1, 2, 3)
	assert filtered.polygon_old_to_new == (-1, -1)
	compacted = remove_unused_vertices(filtered.mesh)
	assert compacted.mesh.m_vertices.shape == (0, 3)
	assert compacted.vertex_old_to_new == (-1, -1, -1, -1)


def test_sequential_cleanup_maps_compose_back_to_original_ids():
	mesh = _legacy(
		[[9, 9, 9], [0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]],
		[[1, 2, 3], [1, 1, 2], [1, 4, 2]],
	)
	filtered = remove_degenerate_polygons(mesh)
	compacted = remove_unused_vertices(filtered.mesh)
	assert filtered.polygon_old_to_new == (-1, -1, 0)
	assert compacted.polygon_old_to_new == (0,)
	assert compacted.vertex_old_to_new == (-1, 0, 1, -1, 2)
	assert compacted.mesh.m_faces.tolist() == [[0, 2, 1]]
	assert compacted.mesh.m_vertices.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf"), float("-inf"), "bad"])
def test_remove_degenerate_uses_analyze_mesh_tolerance_contract(tolerance):
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	exception = TypeError if isinstance(tolerance, str) else ValueError
	with pytest.raises(exception):
		remove_degenerate_polygons(mesh, relative_area_tolerance=tolerance)


@pytest.mark.parametrize("operation", [remove_unused_vertices, remove_degenerate_polygons])
def test_cleanup_result_is_detached_from_transform_parent_and_scene_descendants(operation):
	transform = Transform()
	transform.matrix[0, 3] = 100.0
	mesh = _legacy([[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]], [[0, 1, 2]])
	child = Object()
	assert mesh.addChild(child)
	assert transform.addChild(mesh)
	vertices_before = mesh.m_vertices.copy()
	result = operation(mesh)

	assert result.mesh.parent is None
	assert result.mesh.m_data == []
	if operation is remove_unused_vertices:
		assert result.mesh.m_vertices.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
	else:
		assert result.mesh.m_vertices.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]]
	assert np.array_equal(mesh.m_vertices, vertices_before)
	assert mesh.parent is transform and transform.children() == [mesh]
	assert mesh.children() == [child] and child.parent is mesh
	assert transform.matrix[0, 3] == 100.0


def test_cleanup_results_remain_serializable_for_legacy_and_polygon_modes(tmp_path):
	from dpVision.parsers.parserDPV import ParserDPV

	meshes = [
		remove_unused_vertices(_legacy(
			[[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9]], [[0, 1, 2]])).mesh,
		remove_unused_vertices(_polygons(
			[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [9, 9, 9]],
			[[0, 1, 2, 3]])).mesh,
		remove_degenerate_polygons(_legacy(
			[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 1], [0, 1, 2]])).mesh,
		remove_degenerate_polygons(_polygons(
			[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [4, 1, 0], [3, 1, 0]],
			[[0, 1, 2], [3, 4, 5, 6]])).mesh,
	]
	for index, mesh in enumerate(meshes):
		path = tmp_path / f"cleaned-{index}.dpv"
		assert ParserDPV.save(mesh, str(path))
		restored = ParserDPV.load(str(path))
		assert restored.hasPolygonTopology() == mesh.hasPolygonTopology()
		assert _rows(restored) == _rows(mesh)
		assert np.array_equal(restored.m_vertices, mesh.m_vertices)
