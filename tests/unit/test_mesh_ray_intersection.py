import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import (
	CLASSIFICATION_TOLERANCE, HIT_EDGE, HIT_VERTEX, RaycastResult,
	cast_mesh_rays, intersect_mesh_rays,
)


def _mesh(vertices, faces):
	mesh = Mesh()
	mesh.m_vertices = np.asarray(vertices, dtype=np.float64)
	mesh.m_faces = np.asarray(faces, dtype=np.int64)
	return mesh


def _triangle(z=0.):
	return _mesh([[0, 0, z], [1, 0, z], [0, 1, z]], [[0, 1, 2]])


def test_nearest_all_hit_and_nonunit_parameter_semantics():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[0, 0, -1], [1, 0, -1], [0, 1, -1]], [[0, 1, 2], [3, 4, 5]])
	nearest = cast_mesh_rays(mesh, [0.2, 0.2, 2], [0, 0, -2])
	all_hits = intersect_mesh_rays(mesh, [0.2, 0.2, 2], [0, 0, -2])
	assert isinstance(nearest, RaycastResult)
	assert nearest.t.shape == (1,) and nearest.t.tolist() == [1.]
	assert nearest.flags.tolist() == [0]
	assert all_hits.t.tolist() == [1., 1.5]
	assert all_hits.triangle_ids.tolist() == [0, 1]
	assert np.allclose(all_hits.points, [[.2, .2, 0], [.2, .2, -1]])


def test_interval_endpoints_per_ray_and_empty_shapes():
	mesh = _triangle()
	result = intersect_mesh_rays(mesh, [[.2, .2, 1], [.2, .2, 1]],
		[[0, 0, -1], [0, 0, -1]], t_min=[1, 0], t_max=[1, .5])
	assert result.ray_splits.tolist() == [0, 1, 1]
	assert result.t.tolist() == [1.]
	assert intersect_mesh_rays(mesh, np.empty((0, 3)), np.empty((0, 3))).ray_splits.tolist() == [0]
	empty = _mesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
	assert not cast_mesh_rays(empty, [0, 0, 1], [0, 0, -1]).hit[0]
	assert len(intersect_mesh_rays(empty, [0, 0, 1], [0, 0, -1]).t) == 0
	# The closed segment endpoint is included, but the same hit beyond t=1 is not.
	assert len(intersect_mesh_rays(mesh, [0.2, 0.2, 1], [0, 0, -1], t_max=1).t) == 1
	assert len(intersect_mesh_rays(mesh, [0.2, 0.2, 2], [0, 0, -1], t_max=1).t) == 0
	layers = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[0, 0, -1], [1, 0, -1], [0, 1, -1]], [[0, 1, 2], [3, 4, 5]])
	bounded = cast_mesh_rays(layers, [.2, .2, 1], [0, 0, -1], t_min=1.5)
	assert bounded.hit.tolist() == [True] and bounded.t.tolist() == [2.]


def test_degenerate_skipping_duplicate_multiplicity_and_deterministic_tie():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]],
		[[0, 1, 2], [0, 0, 1], [0, 1, 3], [0, 1, 2]])
	hits = intersect_mesh_rays(mesh, [.2, .2, 1], [0, 0, -1])
	assert hits.triangle_ids.tolist() == [0, 3]
	assert cast_mesh_rays(mesh, [.2, .2, 1], [0, 0, -1]).triangle_ids.tolist() == [0]
	degenerate = _mesh([[0, 0, 0], [1, 0, 0]], [[0, 0, 1]])
	assert not cast_mesh_rays(degenerate, [0, 0, 1], [0, 0, -1]).hit[0]


def test_boundary_classification_and_shared_edge_raw_hits():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
		[[0, 1, 2], [1, 3, 2]])
	vertex = intersect_mesh_rays(mesh, [0, 0, 1], [0, 0, -1])
	assert vertex.triangle_ids.tolist() == [0]
	assert int(vertex.flags[0]) & int(HIT_EDGE)
	assert int(vertex.flags[0]) & int(HIT_VERTEX)
	edge = intersect_mesh_rays(mesh, [.5, .5, 1], [0, 0, -1])
	assert edge.triangle_ids.tolist() == [0, 1]
	assert np.all(edge.flags & HIT_EDGE)
	assert np.all(edge.barycentric >= -CLASSIFICATION_TOLERANCE)
	near_edge = intersect_mesh_rays(mesh, [5e-13, .25, 1], [0, 0, -1])
	assert len(near_edge.t) == 1 and int(near_edge.flags[0]) & int(HIT_EDGE)
	outside = intersect_mesh_rays(mesh, [-5e-13, .25, 1], [0, 0, -1])
	assert len(outside.t) == 0  # Classification tolerance never expands acceptance.
	nearest_vertex = cast_mesh_rays(mesh, [0, 0, 1], [0, 0, -1])
	nearest_edge = cast_mesh_rays(mesh, [.5, .5, 1], [0, 0, -1])
	assert nearest_vertex.flags.tolist() == [int(HIT_EDGE | HIT_VERTEX)]
	assert nearest_edge.flags.tolist() == [int(HIT_EDGE)]
	all_vertex = intersect_mesh_rays(mesh, [0, 0, 1], [0, 0, -1])
	all_edge = intersect_mesh_rays(mesh, [.5, .5, 1], [0, 0, -1])
	assert nearest_vertex.flags[0] == all_vertex.flags[0]
	assert nearest_edge.flags[0] == all_edge.flags[0]
	miss = cast_mesh_rays(mesh, [2, 2, 1], [0, 0, -1])
	assert miss.hit.tolist() == [False] and miss.flags.tolist() == [0]


def test_nonmanifold_shared_edge_preserves_primitive_multiplicity():
	mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 1, 1]],
		[[0, 1, 2], [1, 0, 3], [0, 1, 4]])
	hits = intersect_mesh_rays(mesh, [.5, 0, 1], [0, 0, -1])
	assert hits.triangle_ids.tolist() == [0, 1, 2]


def test_polygon_source_mapping_affine_transform_and_inside_ray():
	mesh = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
	matrix = np.diag([2., 3., 4., 1.]); matrix[:3, 3] = [5., -2., 7.]
	# The quad's derived diagonal has two raw primitive hits; both map to polygon 0.
	origin = matrix[:3, :3] @ np.array([.5, .5, 1.]) + matrix[:3, 3]
	direction = matrix[:3, :3] @ np.array([0., 0., -1.])
	hits = intersect_mesh_rays(mesh, origin, direction, transform=matrix)
	assert hits.source_polygon_ids.tolist() == [0, 0]
	assert hits.t.tolist() == [1., 1.]
	assert cast_mesh_rays(mesh, origin, direction, transform=matrix).t.tolist() == [1.]
	tetra = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
		[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
	inside = intersect_mesh_rays(tetra, [.1, .1, .1], [0, 0, 1])
	assert np.allclose(inside.t, [.7])


@pytest.mark.parametrize("origins,directions", [
	([0, 0, 0], [0, 0, 0]), ([0, 0, np.nan], [0, 0, 1]),
])
def test_invalid_rays_raise(origins, directions):
	with pytest.raises((ValueError, TypeError)):
		intersect_mesh_rays(_triangle(), origins, directions)


def test_malformed_connectivity_and_readonly_outputs():
	bad = _mesh([[0, 0, 0], [1, 0, 0]], [[0, 1, 2]])
	with pytest.raises(ValueError): cast_mesh_rays(bad, [0, 0, 1], [0, 0, -1])
	bad_vertices = _mesh([[0, 0, 0], [1, 0, 0], [0, np.inf, 0]], [[0, 1, 2]])
	with pytest.raises(ValueError): cast_mesh_rays(bad_vertices, [0, 0, 1], [0, 0, -1])
	result = intersect_mesh_rays(_triangle(), [.2, .2, 1], [0, 0, -1])
	for array in (result.ray_splits, result.t, result.points, result.triangle_ids,
				result.source_polygon_ids, result.barycentric, result.flags):
		assert not array.flags.writeable
	assert result.triangle_ids.dtype.kind in "iu"
	legacy = RaycastResult(*(np.empty(0) for _ in range(6)))
	assert legacy.flags is None


def test_spatial_index_classifies_prepared_hits():
	pytest.importorskip("open3d")
	from dpVision.meshops import MeshSpatialIndex
	result = MeshSpatialIndex(_triangle()).cast_rays([.2, .2, 1], [0, 0, -1])
	assert result.hit.tolist() == [True]
	assert result.flags.tolist() == [0]


def test_chunk_boundary_invariance_and_source_nonmutation():
	vertices = np.array([[0, 0, z] for z in range(12)] +
		[[1, 0, z] for z in range(12)] + [[0, 1, z] for z in range(12)], float)
	faces = [[i, 12 + i, 24 + i] for i in range(12)]
	mesh = _mesh(vertices, faces)
	before = (mesh.m_vertices.copy(), mesh.m_faces.copy())
	a = intersect_mesh_rays(mesh, [.1, .1, 20], [0, 0, -1], chunk_size=3)
	b = intersect_mesh_rays(mesh, [.1, .1, 20], [0, 0, -1], chunk_size=7)
	near_a = cast_mesh_rays(mesh, [.1, .1, 20], [0, 0, -1], chunk_size=3)
	near_b = cast_mesh_rays(mesh, [.1, .1, 20], [0, 0, -1], chunk_size=7)
	assert np.array_equal(a.triangle_ids, b.triangle_ids)
	assert np.array_equal(a.t, b.t)
	assert np.array_equal(near_a.triangle_ids, near_b.triangle_ids)
	assert np.array_equal(near_a.t, near_b.t)
	assert np.array_equal(near_a.flags, near_b.flags)
	assert np.array_equal(mesh.m_vertices, before[0]) and np.array_equal(mesh.m_faces, before[1])
	cast_mesh_rays(mesh, [.1, .1, 20], [0, 0, -1])
	assert np.array_equal(mesh.m_vertices, before[0]) and np.array_equal(mesh.m_faces, before[1])
	tri = mesh.m_vertices[mesh.m_faces[a.triangle_ids]]
	reconstructed = np.einsum("ij,ijk->ik", a.barycentric, tri)
	assert np.allclose(reconstructed, a.points)


def test_parallel_coplanar_near_parallel_and_opposite_orientation():
	mesh = _triangle()
	assert len(intersect_mesh_rays(mesh, [.2, .2, 1], [1, 0, 0]).t) == 0
	assert len(intersect_mesh_rays(mesh, [.2, .2, 0], [1, 0, 0]).t) == 0
	# Finite, very long near-parallel hit. Determinant policy is exact zero only.
	wide = _mesh([[-1e15, -1, 0], [1e15, -1, 0], [0, 1, 0]], [[0, 1, 2]])
	answer = intersect_mesh_rays(wide, [.2, 0, 1], [1, 0, -1e-14])
	assert len(answer.t) == 1 and np.isfinite(answer.t[0])
	opposite = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 2, 1]])
	assert len(intersect_mesh_rays(opposite, [.2, .2, 1], [0, 0, -1]).t) == 1


def test_large_offset_small_geometry_and_invalid_interval_or_transform():
	offset = 1e9
	mesh = _mesh([[offset, offset, offset], [offset + .01, offset, offset],
		[offset, offset + .01, offset]], [[0, 1, 2]])
	result = intersect_mesh_rays(mesh, [offset + .002, offset + .002, offset + 1],
		[0, 0, -1])
	assert result.t.tolist() == [1.]
	with pytest.raises(ValueError): intersect_mesh_rays(_triangle(), [0, 0, 1], [0, 0, -1], t_min=-1)
	with pytest.raises(ValueError): intersect_mesh_rays(_triangle(), [0, 0, 1], [0, 0, -1], transform=np.zeros((4, 4)))
	large = _mesh([[0, 0, 0], [1e200, 0, 0], [0, 1e200, 0]], [[0, 1, 2]])
	with pytest.raises(ValueError, match="overflows float64"):
		intersect_mesh_rays(large, [1, 1, 1], [0, 0, -1])


@pytest.mark.parametrize("scale, origin_xy, squared_cross", [
	(1e-100, 2e-101, 0.),
	(1e100, 2e99, np.inf),
])
def test_finite_nonzero_cross_components_define_nondegenerate_triangle(
	scale, origin_xy, squared_cross):
	mesh = _mesh([[0, 0, 0], [scale, 0, 0], [0, scale, 0]], [[0, 1, 2]])
	with np.errstate(over="ignore", under="ignore"):
		cross = np.cross(mesh.m_vertices[1], mesh.m_vertices[2])
		squared = np.dot(cross, cross)
	assert np.isfinite(cross).all() and np.any(cross != 0.)
	assert squared == squared_cross
	origin = [origin_xy, origin_xy, 1.]
	nearest = cast_mesh_rays(mesh, origin, [0, 0, -1])
	all_hits = intersect_mesh_rays(mesh, origin, [0, 0, -1])
	assert nearest.hit.tolist() == [True]
	assert nearest.t.tolist() == [1.]
	assert all_hits.t.tolist() == [1.]
	assert nearest.triangle_ids.tolist() == all_hits.triangle_ids.tolist() == [0]


def test_open3d_nearest_agreement_for_unambiguous_hit():
	pytest.importorskip("open3d")
	from dpVision.meshops import MeshSpatialIndex
	mesh = _triangle()
	origin, direction = [.2, .3, 2.], [0., 0., -2.]
	direct = cast_mesh_rays(mesh, origin, direction)
	prepared = MeshSpatialIndex(mesh).cast_rays(origin, direction)
	assert direct.hit.tolist() == prepared.hit.tolist() == [True]
	assert np.allclose(direct.t, prepared.t, rtol=1e-6, atol=1e-7)
	assert direct.triangle_ids.tolist() == prepared.triangle_ids.tolist()
	assert np.allclose(direct.points, prepared.points, atol=2e-7)
