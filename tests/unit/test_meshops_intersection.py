import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import intersect_mesh_plane


def cube():
	v = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
		[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float)
	f = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
		[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
	return Mesh.create(v, f)


def test_cube_section_closed_and_oblique():
	result = intersect_mesh_plane(cube(), [0,0,0], [0,0,1])
	assert len(result.contours) == 1 and result.contours[0].closed
	assert result.contours[0].points.shape == (8,3)
	assert np.allclose(np.abs(result.contours[0].points[:,2]), 0)
	oblique = intersect_mesh_plane(cube(), [0,0,0], [1,1,1])
	assert len(oblique.contours) == 1 and oblique.contours[0].closed
	assert np.allclose(oblique.contours[0].points @ np.ones(3), 0)


def test_open_surface_and_disconnected_contours():
	v = np.array([[-2,-1,-1],[-2,1,1],[-2,0,2],[2,-1,-1],[2,1,1],[2,0,2]])
	m = Mesh.create(v, [[0,1,2],[3,4,5]])
	r = intersect_mesh_plane(m, [0,0,0], [0,0,1])
	assert len(r.contours) == 2
	assert all(not c.closed and len(c.points) == 2 for c in r.contours)


def test_coplanar_quad_boundary_excludes_triangulation_diagonal():
	m = Mesh.createFromPolygons([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [[0,1,2,3]])
	r = intersect_mesh_plane(m, [0,0,0], [0,0,1])
	assert len(r.contours) == 1 and r.contours[0].closed
	assert len(r.graph.edges) == 4
	assert len(r.contours[0].points) == 4


def test_shared_edge_and_shared_vertex_are_topological():
	m = Mesh.create([[0,0,-1],[0,1,1],[1,0,1],[-1,0,1]], [[0,1,2],[0,3,1]])
	r = intersect_mesh_plane(m, [0,0,0], [0,0,1])
	assert len(r.graph.vertices) == 3
	assert sorted(r.graph.degrees) == [1,1,2]
	shared_edge = Mesh.create(
		[[0,0,0],[1,0,0],[0,1,1],[0,-1,-1]], [[0,1,2],[1,0,3]])
	edge_result = intersect_mesh_plane(shared_edge, [0,0,0], [0,0,1])
	assert len(edge_result.graph.edges) == 1
	assert len(edge_result.contours) == 1 and not edge_result.contours[0].closed


def test_transform_tolerance_and_large_offset():
	vertices = np.array([[1e9,0,0],[1e9,1,0],[1e9,0,1]], dtype=float)
	m = Mesh.create(vertices, [[0,1,2]])
	transform = np.eye(4); transform[0,3] = 4
	r = intersect_mesh_plane(m, [1e9+4,0,0], [0,0,1], transform=transform, tolerance=1e-8)
	assert len(r.contours) == 1
	assert np.all(r.contours[0].points[:,0] >= 1e9+4)


def test_empty_miss_and_invalid_inputs():
	r = intersect_mesh_plane(cube(), [0,0,5], [0,0,1])
	assert not r.contours and not r.graph.edges
	with pytest.raises(ValueError):
		intersect_mesh_plane(cube(), [0,0,0], [0,0,0])
	with pytest.raises(ValueError):
		intersect_mesh_plane(cube(), [0,0,0], [0,0,1], tolerance=-1)
	triangle = Mesh.create([[0,0,-1],[1,0,1],[0,1,1]], [[0,1,2]])
	cut = intersect_mesh_plane(triangle, [0,0,0], [0,0,1])
	assert len(cut.contours) == 1 and len(cut.contours[0].points) == 2


def test_branching_graph_preserves_maximal_paths():
	m = Mesh.create([[0,0,0],[0,1,-1],[1,0,1],[-1,0,-1],
		[0,-1,1],[1,1,-1],[-1,1,1]],
		[[0,1,2],[0,3,4],[0,5,6]])
	r = intersect_mesh_plane(m, [0,0,0], [0,0,1])
	assert any(degree > 2 for degree in r.graph.degrees)
	assert r.graph.branch_vertices


def test_mixed_triangle_quad_surface():
	m = Mesh.createFromPolygons(
		[[-1,-1,-1],[1,-1,1],[1,1,1],[-1,1,-1],[0,2,1]],
		[[0,1,2,3],[2,4,3]])
	r = intersect_mesh_plane(m, [0,0,0], [0,0,1])
	assert r.contours
	assert all(np.allclose(c.points[:,2], 0) for c in r.contours)
