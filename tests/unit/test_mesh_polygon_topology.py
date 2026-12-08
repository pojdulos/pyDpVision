import copy

import numpy as np
import pytest

from dpVision.mesh import Mesh


def test_legacy_mesh_construction_assignment_aliasing_and_writable_faces():
	mesh = Mesh()
	assert mesh.m_faces.shape == (0, 3)
	faces = np.array([[0, 1, 2]], dtype=np.uint32)
	mesh.m_faces = faces
	assert mesh.m_faces is faces
	mesh.m_faces[0, 0] = 2
	assert faces[0, 0] == 2


def test_legacy_create_add_face_and_polygon_fan_semantics():
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2]])
	assert mesh.m_faces.tolist() == [[0, 1, 2]]
	mesh.addFace([0, 2, 3])
	mesh.addFaceX([0, 1, 2, 3])
	assert mesh.m_faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 2, 3]]
	legacy_reference = np.array([[0, 1, 2]], dtype=np.uint)
	legacy_reference = np.vstack([legacy_reference, [0, 2, 3]])
	legacy_reference = np.vstack([legacy_reference] + [[0, 1, 2], [0, 2, 3]])
	assert mesh.m_faces.dtype == legacy_reference.dtype
	assert np.array_equal(mesh.m_faces, legacy_reference)
	assert mesh.m_tindices.shape == (0, 3)
	normal_mesh = Mesh.create(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
	assert normal_mesh.m_vnormals.shape == (4, 3)
	assert np.allclose(normal_mesh.m_vnormals, [0, 0, 1])


def test_polygon_triangle_quad_and_mixed_triangulation_and_mapping():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
		[[0, 1, 2], [0, 1, 2, 3]],
	)
	assert mesh.m_faces.tolist() == [[0, 1, 2], [0, 1, 2], [0, 2, 3]]
	assert mesh.getTriangleToPolygon().tolist() == [0, 1, 1]
	mapping = mesh.getTriangleToPolygon()
	assert not mapping.flags.writeable
	with pytest.raises(ValueError):
		mapping.flags.writeable = True
	polygon_row = mesh.getPolygons()[0]
	triangle_view = mesh.getTriangles()
	assert not polygon_row.flags.writeable and not triangle_view.flags.writeable
	with pytest.raises(ValueError):
		polygon_row.flags.writeable = True
	with pytest.raises(ValueError):
		triangle_view.flags.writeable = True
	assert mesh.polygonCount() == 2 and mesh.triangleCount() == 3
	with pytest.raises(ValueError):
		mesh.getQuads()
	mesh.calcVN()
	assert mesh.m_vnormals.shape == (4, 3)
	triangle_mesh = Mesh.createFromPolygons(np.zeros((3, 3)), [[0, 1, 2]])
	assert triangle_mesh.getQuads().shape == (0, 4)


def test_quad_edges_exclude_fan_diagonal_and_regular_grid_is_vectorized_shape():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
	assert mesh.isQuadMesh() and not mesh.isTriangleMesh()
	assert mesh.getQuads().tolist() == [[0, 1, 2, 3]]
	assert mesh.getPolygonEdges().tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]]
	quad_view = mesh.getQuads()
	assert not quad_view.flags.writeable
	with pytest.raises(ValueError):
		quad_view.flags.writeable = True
	grid = np.arange(400, dtype=np.uint32).reshape(100, 4)
	grid_mesh = Mesh.createFromPolygons(np.zeros((400, 3)), grid)
	assert grid_mesh.m_faces.shape == (200, 3)
	grid[0] = [5, 6, 7, 8]
	assert grid_mesh.getPolygons()[0].tolist() == [0, 1, 2, 3]
	triangle_rows = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
	triangle_grid = Mesh.createFromPolygons(np.zeros((4, 3)), triangle_rows)
	assert triangle_grid.getTriangles().tolist() == triangle_rows.tolist()
	mixed_dtypes = Mesh.createFromPolygons(np.zeros((4, 3)), [
		np.array([0, 1, 2], dtype=np.int32),
		np.array([0, 1, 2, 3], dtype=np.uint64),
	])
	assert mixed_dtypes.getPolygons()[1].tolist() == [0, 1, 2, 3]
	with pytest.raises(ValueError):
		Mesh.createFromPolygons(np.zeros((4, 3)), [np.array([-1, 1, 2], dtype=np.int64)])


def test_empty_topology_and_atomic_validation():
	mesh = Mesh.createFromPolygons(np.zeros((3, 3)), [])
	assert mesh.hasPolygonTopology() and mesh.polygonCount() == mesh.triangleCount() == 0
	before = (mesh.getTriangles(), mesh.getPolygons())
	for indices, offsets in [
		([0, 1, 3], [0, 3]),
		([0, 1, 2], [1, 3]),
		([0, 1, 2, 3], [0, 4]),
		([0, 1, 2**32], [0, 3]),
		([0.0, 1.0, 2.0], [0, 3]),
		([0, 1, 2], [0, 2, 3]),
		([0, 0, 2], [0, 3]),
	]:
		with pytest.raises((ValueError, TypeError, OverflowError)):
			mesh.setPolygons(indices, offsets)
	assert np.array_equal(mesh.getTriangles(), before[0])
	assert mesh.getPolygons() == before[1]


def test_nonplanar_quad_fan_is_deterministic_and_coordinates_do_not_rewrite_topology():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0.4], [0, 1, 0]], [[0, 1, 2, 3]])
	connectivity = mesh.getPolygons()[0].copy()
	triangles = mesh.getTriangles().copy()
	assert triangles.tolist() == [[0, 1, 2], [0, 2, 3]]
	mesh.setVertexCoordinates([[0, 0, 0], [1, 0, 0], [1, 1, -0.3], [0, 1, 0]])
	assert mesh.getPolygons()[0].tolist() == connectivity.tolist()
	assert np.array_equal(mesh.getTriangles(), triangles)
	assert mesh.getTriangleToPolygon().tolist() == [0, 0]


def test_polygon_storage_is_owned_read_only_and_legacy_mutations_are_guarded():
	mesh = Mesh.createFromPolygons(np.zeros((4, 3)), [[0, 1, 2, 3]])
	assert not mesh._polygon_indices.flags.writeable
	assert not mesh.m_faces.flags.writeable
	with pytest.raises(ValueError):
		mesh.m_faces[0, 0] = 1
	with pytest.raises(ValueError):
		mesh.m_faces.flags.writeable = True
	with pytest.raises(RuntimeError):
		mesh.m_faces = np.empty((0, 3), dtype=np.uint)
	with pytest.raises(RuntimeError):
		mesh.addFace([0, 1, 2])
	with pytest.raises(RuntimeError):
		mesh.addFaceX([0, 1, 2])
	mesh.invert_normals()
	assert mesh.getPolygons()[0].tolist() == [0, 3, 2, 1]
	with pytest.raises(RuntimeError):
		mesh.addVertex(0, 0, 1)
	mesh.m_vnormals = np.ones((4, 3), dtype=np.float32)
	mesh.setVertexCoordinates(np.ones((4, 3), dtype=np.float32))
	assert mesh.m_vnormals.shape == (0, 3)
	with pytest.raises(ValueError):
		mesh.setVertexCoordinates(np.ones((3, 3), dtype=np.float32))

	connectivity = np.array([0, 1, 2, 3], dtype=np.int32)
	offsets = np.array([0, 4], dtype=np.int64)
	mesh.setPolygons(connectivity, offsets)
	connectivity[:] = 0
	offsets[:] = 0
	assert mesh.getPolygons()[0].tolist() == [0, 1, 2, 3]


def test_discard_converts_to_writable_triangle_topology_and_copy_preserves_mode():
	mesh = Mesh.createFromPolygons(np.zeros((4, 3)), [[0, 1, 2, 3]])
	clone = copy.deepcopy(mesh)
	assert clone.hasPolygonTopology()
	assert not clone.m_faces.flags.writeable
	mesh.discardPolygonTopology()
	assert not mesh.hasPolygonTopology()
	mesh.m_faces[0, 0] = 3
	assert mesh.m_faces.flags.writeable
	with_attributes = Mesh.createFromPolygons(np.zeros((4, 3)), [[0, 1, 2, 3]])
	with_attributes.m_fcolors = np.ones((2, 4), dtype=np.uint8)
	with_attributes.discardPolygonTopology()
	assert with_attributes.m_fcolors.shape == (2, 4)


def test_topology_replacement_invalidates_render_cache_and_stale_normals():
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh.vBuf = np.ones((1, 3))
	mesh.iBuf = np.ones(3)
	mesh.tBuf = np.ones((1, 2))
	mesh._gpu_uploaded = True
	mesh.setPolygons([[0, 1, 2]])
	assert mesh.vBuf is mesh.iBuf is mesh.tBuf is None
	assert not mesh._gpu_uploaded
	assert mesh.m_fnormals.shape == (0, 3)
	assert mesh.m_vnormals.shape == (0, 3)
	mesh.setPolygons([[0, 1, 2], [0, 2, 1, 3]])
	mesh.m_fcolors = np.full((3, 4), 127, dtype=np.uint8)
	mesh.m_fnormals = np.full((3, 3), 0.25, dtype=np.float32)
	mesh.m_vnormals = np.full((4, 3), 0.5, dtype=np.float32)
	mesh.m_tindices = mesh.getTriangles().copy()
	connectivity_before = tuple(poly.copy() for poly in mesh.getPolygons())
	triangles_before = mesh.getTriangles().copy()
	mapping_before = mesh.getTriangleToPolygon().copy()
	colors_before = mesh.m_fcolors.copy()
	normals_before = mesh.m_fnormals.copy()
	vertex_normals_before = mesh.m_vnormals.copy()
	texture_indices_before = mesh.m_tindices.copy()
	with pytest.raises(ValueError):
		mesh.setPolygons([[0, 1, 8]])
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), connectivity_before))
	assert np.array_equal(mesh.getTriangles(), triangles_before)
	assert np.array_equal(mesh.getTriangleToPolygon(), mapping_before)
	assert np.array_equal(mesh.m_fcolors, colors_before)
	assert np.array_equal(mesh.m_fnormals, normals_before)
	assert np.array_equal(mesh.m_vnormals, vertex_normals_before)
	assert np.array_equal(mesh.m_tindices, texture_indices_before)


def test_polygon_mode_rejects_non_xyz_vertex_arrays():
	mesh = Mesh()
	mesh.m_vertices = np.zeros((4, 2), dtype=np.float32)
	with pytest.raises(ValueError):
		mesh.setPolygons([[0, 1, 2]])
	assert not mesh.hasPolygonTopology()


def test_polygon_winding_reversal_preserves_quad_fan_and_permutates_attributes_twice():
	vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0.8], [0, 1, 0]], dtype=np.float32)
	mesh = Mesh.createFromPolygons(vertices, [[0, 1, 2, 3], [0, 2, 1]])
	triangles = mesh.getTriangles().copy()
	connectivity = tuple(p.copy() for p in mesh.getPolygons())
	mesh.calcFN()
	face_normals = mesh.m_fnormals.copy()
	mesh.calcVN()
	vertex_normals = mesh.m_vnormals.copy()
	mesh.m_fcolors = np.arange(12, dtype=np.uint8).reshape(3, 4)
	mesh.m_tindices = np.array([[4, 8, 12], [5, 9, 13], [6, 10, 14]], dtype=np.uint32)
	colors, tex = mesh.m_fcolors.copy(), mesh.m_tindices.copy()
	mesh.m_vcolors = np.arange(16, dtype=np.uint8).reshape(4, 4)
	vertex_colors = mesh.m_vcolors.copy()
	mesh.invert_normals()
	assert mesh.getPolygons()[0].tolist() == [0, 3, 2, 1]
	assert mesh.getTriangles().tolist() == [[0, 3, 2], [0, 2, 1], [0, 1, 2]]
	assert np.array_equal(mesh.m_fcolors, colors[[1, 0, 2]])
	assert np.array_equal(mesh.m_tindices, tex[[1, 0, 2]][:, [0, 2, 1]])
	assert np.array_equal(mesh.m_vcolors, vertex_colors)
	assert np.allclose(mesh.m_fnormals, -face_normals[[1, 0, 2]])
	assert np.allclose(mesh.m_vnormals, -vertex_normals)
	mesh.invert_normals()
	assert all(np.array_equal(a, b) for a, b in zip(mesh.getPolygons(), connectivity))
	assert np.array_equal(mesh.getTriangles(), triangles)
	assert np.array_equal(mesh.m_fcolors, colors)
	assert np.array_equal(mesh.m_tindices, tex)
	assert np.array_equal(mesh.m_vcolors, vertex_colors)


def test_polygon_coordinate_input_is_validated_atomically_and_owned():
	input_vertices = np.zeros((4, 3), dtype=np.float64)
	mesh = Mesh.createFromPolygons(input_vertices, [[0, 1, 2, 3]])
	assert not np.shares_memory(mesh.m_vertices, input_vertices)
	owned_coordinates = mesh.m_vertices
	mesh.setPolygons([[0, 1, 2, 3]])
	assert mesh.m_vertices is owned_coordinates
	mesh.m_vcolors = np.ones((4, 4), dtype=np.uint8)
	before = mesh.m_vertices.copy()
	with pytest.raises(ValueError):
		mesh.m_vertices = np.full((4, 3), np.nan)
	assert np.array_equal(mesh.m_vertices, before)
	for invalid in (np.zeros((4, 2)), np.full((4, 3), np.nan), np.full((4, 3), np.inf), np.zeros((4, 3), dtype=object)):
		with pytest.raises(ValueError):
			mesh.setVertexCoordinates(invalid)
	assert np.array_equal(mesh.m_vertices, before)
	coords = np.ones((4, 3), dtype=np.float64)
	mesh.m_vnormals = np.ones((4, 3), dtype=np.float32)
	mesh.setVertexCoordinates(coords)
	coords[:] = 9
	assert mesh.m_vertices.dtype == np.float32 and mesh.m_vertices.flags.owndata
	assert np.all(mesh.m_vertices == 1) and mesh.m_vcolors.shape == (4, 4)
	assert mesh.m_vnormals.shape == (0, 3) and mesh.getLocalBB()[2] == [1.0, 1.0, 1.0]


def test_mesh_copy_has_independent_data_and_invalid_render_handles():
	mesh = Mesh.createFromPolygons(np.zeros((4, 3)), [[0, 1, 2, 3]])
	mesh.m_vcolors = np.ones((4, 4), dtype=np.uint8)
	mesh.v_vbo, mesh.ebo, mesh.vao = 12, 13, 14
	mesh.vBuf = np.ones((4, 3))
	clone = copy.deepcopy(mesh)
	assert clone.v_vbo is clone.ebo is clone.vao is None
	assert clone.vBuf is clone.iBuf is clone.cBuf is clone.nBuf is clone.tBuf is None
	assert not clone.getPolygons()[0].flags.writeable
	assert not np.shares_memory(mesh.m_vertices, clone.m_vertices)
	assert not np.shares_memory(mesh._polygon_indices, clone._polygon_indices)
	assert not np.shares_memory(mesh.m_vcolors, clone.m_vcolors)
	mesh.materials[''].diffuse[0] = 0.37
	assert clone.materials[''].diffuse[0] != 0.37
	class ContextTexture:
		def __deepcopy__(self, memo):
			raise RuntimeError('OpenGL context resource')
	mesh.materials[''].dTexture = ContextTexture()
	texture_clone = copy.deepcopy(mesh)
	assert texture_clone.materials[''].dTexture is None
	parent = Mesh.createFromPolygons(np.zeros((4, 3)), [[0, 1, 2, 3]])
	child = Mesh.createFromPolygons(np.ones((4, 3)), [[0, 1, 2, 3]])
	parent.addChild(child)
	subtree = parent.deep_copy_subtree()
	assert subtree.m_data[0] is not child
	assert not np.shares_memory(subtree.m_data[0].m_vertices, child.m_vertices)


def test_polygon_edge_vectorized_triangles_and_topology_loss_guard(tmp_path):
	mesh = Mesh.createFromPolygons(np.zeros((4, 3)), [[0, 1, 2], [1, 3, 2]])
	assert mesh.getPolygonEdges().tolist() == [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]
	from dpVision.parsers.parserDPV import ParserDPV
	dpv_path = tmp_path / "polygon.dpv"
	assert ParserDPV.save(mesh, str(dpv_path))
	reloaded = ParserDPV.load(str(dpv_path))
	assert reloaded.hasPolygonTopology()
	assert np.array_equal(reloaded.getPolygons(), mesh.getPolygons())
	from dpVision.parsers.parserOBJ import ParserOBJ
	from dpVision.parsers.parserPLY import ParserPLY
	from dpVision.parsers.parserSTL import ParserSTL
	assert ParserOBJ.save(mesh, str(tmp_path / 'polygon.obj'))
	assert ParserPLY.save(mesh, str(tmp_path / 'polygon.ply'))
	with pytest.raises(ValueError, match="derived triangles"):
		ParserSTL.save(mesh, str(tmp_path / 'unsafe.stl'))
	from dpVision.conversion import mesh_to_grid25D
	with pytest.raises(ValueError, match="drops mesh topology"):
		mesh_to_grid25D(mesh)


def test_mocked_render_cache_reuploads_and_attribute_state_transitions(monkeypatch):
	import dpVision.mesh as mesh_module
	mesh = Mesh.createFromPolygons(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
	mesh.shader_program = 1
	mesh.uniform_locs = {key: i for i, key in enumerate(('myColor', 'useVColors', 'useVNormals', 'texture1', 'useTexture', 'useFlatShading', 'model', 'view', 'projection'))}
	buffer_uploads, enabled, disabled = [], [], []
	next_id = iter(range(1, 100))
	for name in ('glUseProgram', 'glBindVertexArray', 'glBindBuffer', 'glVertexAttribPointer', 'glUniform4f', 'glUniform1i', 'glUniformMatrix4fv', 'glActiveTexture', 'glBindTexture', 'glDrawElements'):
		monkeypatch.setattr(mesh_module, name, lambda *args: None)
	monkeypatch.setattr(mesh_module, 'glGenBuffers', lambda count: next(next_id))
	monkeypatch.setattr(mesh_module, 'glGenVertexArrays', lambda count: next(next_id))
	monkeypatch.setattr(mesh_module, 'glBufferData', lambda *args: buffer_uploads.append(args))
	monkeypatch.setattr(mesh_module, 'glEnableVertexAttribArray', lambda index: enabled.append(index))
	monkeypatch.setattr(mesh_module, 'glDisableVertexAttribArray', lambda index: disabled.append(index))
	monkeypatch.setattr(mesh_module, 'glGetFloatv', lambda enum, target: target.__setitem__(slice(None), np.eye(4, dtype=np.float32)))
	mesh.renderWithShaders2()
	assert mesh.iBuf.size == 6 and mesh.vBuf.shape == (4, 3)
	mesh.m_vcolors = np.full((4, 4), 128, dtype=np.uint8)
	mesh.notifyRenderDataChanged()
	mesh.renderWithShaders2()
	assert 1 in enabled and mesh.cBuf.shape == (4, 4)
	assert len(buffer_uploads) >= 5
	mesh.m_vcolors = np.empty((0, 4), dtype=np.uint8)
	mesh.notifyRenderDataChanged()
	mesh.renderWithShaders2()
	assert 1 in disabled and mesh.cBuf is None
	class TextureHandle:
		def textureId(self):
			return 71
	mesh.m_tcoords = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
	mesh.m_tindices = mesh.m_faces.copy()
	mesh.materials[''].dTexture = TextureHandle()
	mesh.notifyRenderDataChanged()
	upload_count = len(buffer_uploads)
	mesh.renderWithShaders2()
	assert mesh.vBuf.shape == (4, 3) and mesh.tBuf.shape == (4, 2)
	assert 3 in enabled and len(buffer_uploads) > upload_count
	mesh.m_tindices = np.array([[0, 3, 2], [0, 2, 1]], dtype=np.uint32)
	mesh.notifyRenderDataChanged()
	mesh.renderWithShaders2()
	assert mesh.vBuf.shape == (6, 3) and mesh.tBuf.shape == (6, 2)
	mesh.b_renderTexture = False
	mesh.notifyRenderDataChanged()
	mesh.renderWithShaders2()
	assert 3 in disabled
	mesh.b_renderTexture = True
	mesh.notifyRenderDataChanged()
	mesh.renderWithShaders2()
	assert 3 in enabled


def test_render_layout_refreshes_texture_and_indexing_transitions_without_notification(monkeypatch):
	import dpVision.mesh as mesh_module
	from OpenGL.GL import GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER
	vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
	mesh = Mesh.createFromPolygons(vertices, [[0, 1, 2, 3]])
	mesh.shader_program = 1
	mesh.uniform_locs = {key: i for i, key in enumerate(('myColor', 'useVColors', 'useVNormals', 'texture1', 'useTexture', 'useFlatShading', 'model', 'view', 'projection'))}
	mesh.wboit_shader = 2
	mesh.wboit_uniform_locs = {key: i for i, key in enumerate(('u_wboit_pass', 'myColor', 'useVColors', 'useVNormals', 'useFlatShading', 'texture1', 'useTexture', 'model', 'view', 'projection', 'u_cameraPos'))}
	mesh.materials[''].alpha = 0.5
	buffer_data, enabled, disabled = [], [], []
	next_id = iter(range(1, 100))
	for name in ('glUseProgram', 'glBindVertexArray', 'glBindBuffer', 'glVertexAttribPointer', 'glUniform4f', 'glUniform1i', 'glUniform3f', 'glUniformMatrix4fv', 'glActiveTexture', 'glBindTexture', 'glDrawElements', 'glPolygonMode'):
		monkeypatch.setattr(mesh_module, name, lambda *args: None)
	monkeypatch.setattr(mesh_module, 'glGenBuffers', lambda count: next(next_id))
	monkeypatch.setattr(mesh_module, 'glGenVertexArrays', lambda count: next(next_id))
	monkeypatch.setattr(mesh_module, 'glBufferData', lambda target, size, data, usage: buffer_data.append((target, np.array(data, copy=True))))
	monkeypatch.setattr(mesh_module, 'glEnableVertexAttribArray', lambda index: enabled.append(index))
	monkeypatch.setattr(mesh_module, 'glDisableVertexAttribArray', lambda index: disabled.append(index))
	monkeypatch.setattr(mesh_module, 'glGetFloatv', lambda enum, target: target.__setitem__(slice(None), np.eye(4, dtype=np.float32)))
	mesh.render_wboit(0)
	assert mesh.vBuf.shape == (4, 3) and mesh.iBuf.tolist() == [0, 1, 2, 0, 2, 3]
	mesh.m_tcoords = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
	mesh.m_tindices = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.uint32)
	class TextureHandle:
		def textureId(self):
			return 52
	mesh.materials[''].dTexture = TextureHandle()
	mesh.renderWithShaders2()
	expected_vertices = vertices[mesh.m_faces].reshape(-1, 3)
	expected_uvs = mesh.m_tcoords[mesh.m_tindices].reshape(-1, 2)
	expected_indices = np.arange(6, dtype=np.uint32)
	assert np.array_equal(mesh.vBuf, expected_vertices)
	assert np.array_equal(mesh.tBuf, expected_uvs)
	assert np.array_equal(mesh.iBuf, expected_indices)
	assert any(target == GL_ARRAY_BUFFER and np.array_equal(data, expected_uvs) for target, data in buffer_data)
	assert any(target == GL_ELEMENT_ARRAY_BUFFER and np.array_equal(data, expected_indices) for target, data in buffer_data)
	assert 3 in enabled
	vertex_colors = np.arange(16, dtype=np.uint8).reshape(4, 4)
	mesh.m_vcolors = vertex_colors
	mesh.renderWithShaders2()
	assert np.array_equal(mesh.cBuf, vertex_colors[mesh.m_faces].reshape(-1, 4))
	mesh.m_vcolors = np.empty((0, 4), dtype=np.uint8)
	mesh.renderWithShaders2()
	assert mesh.cBuf is None and 1 in disabled
	mesh.m_vcolors = vertex_colors
	mesh.renderWithShaders2()
	assert np.array_equal(mesh.cBuf, vertex_colors[mesh.m_faces].reshape(-1, 4))
	assert 1 in enabled
	mesh.b_renderTexture = False
	mesh.renderWithShaders2()
	assert np.array_equal(mesh.vBuf, vertices)
	assert np.array_equal(mesh.iBuf, mesh.m_faces.reshape(-1))
	assert mesh.tBuf is None and 3 in disabled
	mesh.b_renderTexture = True
	mesh.render_wboit(1)
	assert np.array_equal(mesh.vBuf, expected_vertices)
	assert np.array_equal(mesh.tBuf, expected_uvs)
