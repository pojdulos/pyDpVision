import builtins

import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import MeshSpatialIndex


def _mesh():
	return Mesh.createFromPolygons(
		np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 1, 1]], dtype=float),
		[[0, 1, 2, 3], [1, 4, 2]],
	)


def _open3d_or_skip():
	pytest.importorskip("open3d", reason="optional spatial backend is not installed")


def test_meshops_import_does_not_import_open3d():
	# Importing the meshops package itself must remain backend-independent.
	assert MeshSpatialIndex.__name__ == "MeshSpatialIndex"


def test_missing_backend_has_installation_guidance(monkeypatch):
	mesh = _mesh()
	original_import = builtins.__import__

	def without_open3d(name, *args, **kwargs):
		if name == "open3d":
			raise ImportError("blocked for optional-dependency test")
		return original_import(name, *args, **kwargs)

	monkeypatch.setattr(builtins, "__import__", without_open3d)
	with pytest.raises(ImportError, match="pip install open3d==0.20.0"):
		MeshSpatialIndex(mesh)


def test_mixed_polygon_mapping_closest_barycentric_and_snapshot():
	_open3d_or_skip()
	mesh = _mesh()
	index = MeshSpatialIndex(mesh, batch_size=1)
	queries = [[0.75, 0.75, 0.2], [0.2, 0.2, 0.5], [0.8, 0.8, 0.8]]
	answer = index.closest_points(queries)
	assert answer.points.shape == (3, 3)
	assert answer.barycentric.shape == (3, 3)
	assert answer.triangle_ids.dtype == np.int64
	assert answer.source_polygon_ids.dtype == np.int64
	assert not answer.points.flags.writeable
	assert np.allclose(answer.barycentric.sum(axis=1), 1)
	for row, triangle_id in enumerate(answer.triangle_ids):
		triangle = mesh.m_vertices[mesh.m_faces[triangle_id]]
		rebuilt = answer.barycentric[row] @ triangle
		assert np.allclose(rebuilt, answer.points[row], atol=2e-6)
	assert answer.source_polygon_ids.tolist() == [0, 0, 1]
	old = answer.points.copy()
	batched = MeshSpatialIndex(_mesh(), batch_size=100).closest_points(queries)
	assert np.allclose(batched.points, answer.points)
	assert np.array_equal(batched.source_polygon_ids, answer.source_polygon_ids)
	mesh.setVertexCoordinates(mesh.m_vertices + [0, 0, 5])
	assert np.array_equal(index.closest_points(queries).points, old)


def test_legacy_triangle_identity_mapping_and_ambiguous_shared_edge():
	_open3d_or_skip()
	mesh = Mesh()
	mesh.m_vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
	mesh.m_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
	index = MeshSpatialIndex(mesh)
	answer = index.closest_points([[0.5, 0.5, 2]])
	assert answer.source_polygon_ids[0] == answer.triangle_ids[0]
	assert np.allclose(answer.points[0], [0.5, 0.5, 0])
	assert answer.distances[0] == pytest.approx(2)


def test_ray_hits_misses_nonunit_direction_and_shapes():
	_open3d_or_skip()
	mesh = _mesh()
	index = MeshSpatialIndex(mesh, batch_size=1)
	answer = index.cast_rays(
		[[0.25, 0.25, 2], [3, 3, 2], [0.25, 0.25, -2]],
		[[0, 0, -2], [0, 0, -1], [0, 0, 2]])
	assert answer.hit.tolist() == [True, False, True]
	assert answer.t[0] == pytest.approx(1.0, abs=1e-6)
	assert answer.t[1] == np.inf
	assert answer.triangle_ids[1] == answer.source_polygon_ids[1] == -1
	assert np.isnan(answer.points[1]).all()
	assert np.allclose(answer.points[0], np.array([0.25, 0.25, 2]) + answer.t[0] * np.array([0, 0, -2]))
	assert np.allclose(answer.barycentric[0].sum(), 1)
	tri = mesh.m_faces[answer.triangle_ids[0]]
	assert np.allclose(answer.barycentric[0] @ mesh.m_vertices[tri], answer.points[0], atol=2e-6)


def test_rays_return_only_the_nearest_forward_hit():
	_open3d_or_skip()
	mesh = Mesh()
	mesh.m_vertices = np.array([
		[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[0, 0, 1], [1, 0, 1], [0, 1, 1],
	], dtype=np.float32)
	mesh.m_faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
	answer = MeshSpatialIndex(mesh).cast_rays([0.2, 0.2, 2], [0, 0, -2])
	assert answer.hit[0]
	assert answer.t[0] == pytest.approx(0.5, abs=1e-6)
	assert np.allclose(answer.points[0], [0.2, 0.2, 1], atol=1e-6)
	assert answer.source_polygon_ids[0] == 1


def test_world_transform_indexes_transformed_triangles_with_nonuniform_scale():
	_open3d_or_skip()
	mesh = Mesh()
	mesh.m_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]], dtype=np.float32)
	mesh.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	matrix = np.diag([3., 2., 0.5, 1.])
	matrix[:3, 3] = [10, -4, 7]
	index = MeshSpatialIndex(mesh, transform=matrix)
	query = np.array([11.2, -3.8, 8.])
	answer = index.closest_points(query)
	world_triangle = mesh.m_vertices @ matrix[:3, :3].T + matrix[:3, 3]
	normal = np.cross(world_triangle[1] - world_triangle[0], world_triangle[2] - world_triangle[0])
	expected = query - normal * (np.dot(query - world_triangle[0], normal) / np.dot(normal, normal))
	assert np.allclose(answer.points[0], expected, atol=2e-6)
	assert answer.distances[0] == pytest.approx(np.linalg.norm(query - expected), abs=2e-6)


def test_large_offset_origin_translation_and_query_validation():
	_open3d_or_skip()
	mesh = Mesh()
	mesh.m_vertices = np.array([[1e8, 1e8, 1e8], [1e8 + 8, 1e8, 1e8], [1e8, 1e8 + 8, 1e8]], dtype=np.float64)
	mesh.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	index = MeshSpatialIndex(mesh)
	result = index.closest_points([1e8 + 2, 1e8 + 2, 1e8 + 4])
	assert np.allclose(result.points[0], [1e8 + 2, 1e8 + 2, 1e8], atol=1e-6)
	assert result.distances[0] == pytest.approx(4)
	with pytest.raises(ValueError, match="non-finite"):
		index.closest_points([[np.nan, 0, 0]])
	with pytest.raises(ValueError, match="nonzero"):
		index.cast_rays([[0, 0, 0]], [[0, 0, 0]])


def test_empty_and_degenerate_mesh_rejected():
	empty = Mesh()
	with pytest.raises(ValueError, match="nonempty"):
		MeshSpatialIndex(empty)
	bad = Mesh()
	bad.m_vertices = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
	bad.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	with pytest.raises(ValueError, match="zero-area"):
		MeshSpatialIndex(bad)
	bad.m_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
	bad.m_faces = np.array([[0, 1, 3]], dtype=np.uint32)
	with pytest.raises(ValueError, match="out-of-range"):
		MeshSpatialIndex(bad)
	compressed = Mesh()
	compressed.m_vertices = np.array([[0, 0, 0], [1e-50, 0, 0], [0, 1, 0]], dtype=np.float64)
	compressed.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	with pytest.raises(ValueError, match="collapses"):
		MeshSpatialIndex(compressed)
