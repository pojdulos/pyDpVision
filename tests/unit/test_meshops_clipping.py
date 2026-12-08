import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import analyze_topology, clip_mesh_by_plane


def test_triangle_crossing_and_halfspace_selection():
	mesh = Mesh.create([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	result = clip_mesh_by_plane(mesh, [0, 0, 0], [1, 0, 0])
	assert np.allclose(result.negative.m_vertices, [[-1, 0, 0], [0, 0, 0], [0, 1, 0]])
	assert result.negative.m_faces.tolist() == [[0, 1, 2]]
	assert np.allclose(result.positive.m_vertices, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	assert clip_mesh_by_plane(mesh, [0, 0, 0], [1, 0, 0], keep="positive").negative.polygonCount() == 0


def test_shared_intersected_edge_reuses_vertices_and_keeps_winding():
	mesh = Mesh.create([[0, 0, -1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
		[[0, 1, 2], [0, 2, 3]])
	result = clip_mesh_by_plane(mesh, [0, 0, 0], [0, 0, 1], keep="positive")
	assert len(result.positive.m_vertices) == 6
	assert np.count_nonzero(np.all(result.positive.m_vertices == [0.5, 0.5, 0], axis=1)) == 1
	assert not analyze_topology(result.positive).inconsistent_orientation_edges


def test_quad_mixed_provenance_and_open_cut_boundary():
	vertices = [[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
		[-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]]
	quads = [[0,3,2,1], [4,5,6,7], [0,1,5,4], [1,2,6,5], [2,3,7,6], [3,0,4,7]]
	mesh = Mesh.createFromPolygons(vertices, [quads[0], [*quads[1][:3]], *quads[2:]])
	result = clip_mesh_by_plane(mesh, [0,0,0], [1,0,0], keep="negative")
	assert result.negative.triangleCount() > 0
	assert set(result.negative_source_polygons).issubset(set(range(mesh.polygonCount())))
	topology = analyze_topology(result.negative)
	assert topology.boundary_edges


def test_clipped_cube_has_open_cut_loop():
	vertices = [[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
		[-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]]
	faces = [[0,3,2,1], [4,5,6,7], [0,1,5,4],
		[1,2,6,5], [2,3,7,6], [3,0,4,7]]
	result = clip_mesh_by_plane(Mesh.createFromPolygons(vertices, faces),
		[0,0,0], [1,0,0], keep="negative")
	topology = analyze_topology(result.negative)
	chains, branches = topology.boundary_chains()
	assert len(topology.boundary_edges) == 8
	assert len(chains) == 1 and chains[0].closed and not branches


def test_coplanar_and_on_plane_vertices_are_retained():
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0], [-1,0,1]], [[0,1,2], [0,3,2]])
	r = clip_mesh_by_plane(mesh, [0,0,0], [0,0,1])
	assert r.negative.polygonCount() == 1
	assert r.positive.polygonCount() == 2
	assert 1 in r.negative_degenerate_triangles


def test_transform_and_non_axis_plane():
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	transform = np.eye(4); transform[:3,3] = [3,2,1]
	r = clip_mesh_by_plane(mesh, [3.2,2,1], [1,1,0], transform=transform)
	assert r.negative.m_vertices.dtype == np.float32
	coords = r.negative.m_vertices[:,0] + r.negative.m_vertices[:,1]
	assert np.count_nonzero(np.isclose(coords, 5.2)) == 2


def test_explicit_rotation_transforms_vertex_and_face_normals():
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_vnormals = np.tile([1., 0., 0.], (3, 1))
	mesh.m_fnormals = np.array([[1., 0., 0.]])
	rotation = np.eye(4)
	rotation[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
	r = clip_mesh_by_plane(mesh, [10,0,0], [1,0,0], transform=rotation)
	assert np.allclose(r.negative.m_vnormals, [[0,1,0]] * 3)
	assert np.allclose(r.negative.m_fnormals, [[0,1,0]])


def test_nonuniform_scale_uses_normal_inverse_transpose_and_normalizes():
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_vnormals = np.tile([1., 1., 0.], (3, 1))
	mesh.m_fnormals = np.array([[1., 1., 0.]])
	transform = np.eye(4); transform[0,0] = 2
	r = clip_mesh_by_plane(mesh, [10,0,0], [1,0,0], transform=transform)
	expected = np.array([1., 2., 0.]) / np.sqrt(5)
	assert np.allclose(r.negative.m_vnormals, np.tile(expected, (3,1)))
	assert np.allclose(r.negative.m_fnormals, [expected])


def test_explicit_transform_preserves_and_interpolates_vertex_colors():
	mesh = Mesh.create([[-1,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_vcolors = np.array([[0,0,0,255], [200,100,50,255], [0,0,0,255]], dtype=np.uint8)
	mesh.m_vnormals = np.tile([1., 0., 0.], (3, 1))
	colors_before = mesh.m_vcolors.copy()
	transform = np.eye(4)
	transform[:3, :3] = [[0., -1., 0.], [2., 0., 0.], [0., 0., 1.]]
	r = clip_mesh_by_plane(mesh, [0,0,0], [0,1,0],
		keep="negative", transform=transform)
	assert [100,50,25,255] in r.negative.m_vcolors.tolist()
	assert r.negative.m_vcolors.dtype == mesh.m_vcolors.dtype
	assert np.allclose(r.negative.m_vnormals, [[0,1,0]] * len(r.negative.m_vnormals))
	assert np.array_equal(mesh.m_vcolors, colors_before)


def test_reflection_normal_orientation_matches_preserved_face_winding():
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_vnormals = np.tile([0., 0., 1.], (3, 1))
	mesh.m_fnormals = np.array([[0., 0., 1.]])
	transform = np.eye(4); transform[0,0] = -1
	r = clip_mesh_by_plane(mesh, [10,0,0], [1,0,0], transform=transform)
	face = r.negative.m_vertices[r.negative.m_faces[0]]
	winding_normal = np.cross(face[1]-face[0], face[2]-face[0])
	winding_normal /= np.linalg.norm(winding_normal)
	assert np.allclose(r.negative.m_vnormals, [[0,0,-1]] * 3)
	assert np.allclose(r.negative.m_fnormals, [winding_normal])


def test_no_transform_preserves_existing_normal_values():
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_vnormals = np.tile([2., 0., 0.], (3, 1))
	mesh.m_fnormals = np.array([[0., 0., 3.]])
	r = clip_mesh_by_plane(mesh, [10,0,0], [1,0,0])
	assert np.array_equal(r.negative.m_vnormals, mesh.m_vnormals)
	assert np.array_equal(r.negative.m_fnormals, mesh.m_fnormals)


def test_nonzero_tolerance_snaps_classification_without_moving_vertices():
	tolerance = 0.1
	mesh = Mesh.create([[-0.2,0,0], [0.05,1,0], [0.2,0,1]], [[0,1,2]])
	r = clip_mesh_by_plane(mesh, [0,0,0], [1,0,0], tolerance=tolerance)
	assert np.isclose(r.negative.m_vertices[:,0].max(), 0.05)
	assert np.isclose(r.positive.m_vertices[:,0].min(), 0.0)
	assert np.count_nonzero(np.all(np.isclose(r.negative.m_vertices, [0.05,1,0]), axis=1)) == 1
	assert np.count_nonzero(np.all(np.isclose(r.positive.m_vertices, [0.05,1,0]), axis=1)) == 1
	assert not r.negative_degenerate_triangles
	assert not r.positive_degenerate_triangles


def test_interpolated_vertex_attribute_source_immutability_and_detached_mesh():
	mesh = Mesh.create([[-1,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_vcolors = np.array([[0,0,0,255], [200,100,50,255], [0,0,0,255]], dtype=np.uint8)
	before = mesh.m_vertices.copy(); colors = mesh.m_vcolors.copy()
	r = clip_mesh_by_plane(mesh, [0,0,0], [1,0,0], keep="negative")
	assert [100,50,25,255] in r.negative.m_vcolors.tolist()
	assert np.array_equal(mesh.m_vertices, before) and np.array_equal(mesh.m_vcolors, colors)
	assert r.negative.parent is None and not np.shares_memory(mesh.m_vertices, r.negative.m_vertices)


def test_derived_face_attributes_follow_source_triangle_provenance():
	mesh = Mesh.createFromPolygons([[0,0,0], [1,0,0], [1,1,0], [0,1,0]], [[0,1,2,3]])
	mesh.m_fcolors = np.array([[11,0,0,255], [22,0,0,255]], dtype=np.uint8)
	r = clip_mesh_by_plane(mesh, [0.5,0,0], [1,0,0], keep="negative")
	assert set(r.negative_source_polygons) == {0}
	assert set(r.negative.m_fcolors[:,0]) == {11,22}


def test_invalid_geometry_and_unsupported_textures_rejected():
	degenerate = Mesh.create([[0,0,0], [1,0,0], [2,0,0]], [[0,1,2]])
	with pytest.raises(ValueError, match="zero area"):
		clip_mesh_by_plane(degenerate, [0,0,0], [0,0,1])
	mesh = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	mesh.m_tcoords = np.zeros((3,2)); mesh.m_tindices = mesh.m_faces.copy()
	with pytest.raises(ValueError, match="texture"):
		clip_mesh_by_plane(mesh, [0,0,0], [0,0,1])
	invalid = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	invalid.m_faces[0, 2] = 9
	with pytest.raises(ValueError, match="invalid vertex"):
		clip_mesh_by_plane(invalid, [0,0,0], [0,0,1])
	bad_attribute = Mesh.create([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
	bad_attribute.m_vcolors = np.ones((2,4), dtype=np.uint8)
	with pytest.raises(ValueError, match="m_vcolors"):
		clip_mesh_by_plane(bad_attribute, [0,0,0], [0,0,1])


def test_empty_and_fully_retained_outputs():
	mesh = Mesh.create([[1,0,0], [2,0,0], [1,1,0]], [[0,1,2]])
	r = clip_mesh_by_plane(mesh, [0,0,0], [1,0,0])
	assert r.negative.triangleCount() == 0
	assert r.positive.triangleCount() == 1
