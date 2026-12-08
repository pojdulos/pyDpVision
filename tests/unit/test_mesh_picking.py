import builtins

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dpVision.baseObject import BaseObject
from dpVision.mesh import Mesh
from dpVision.meshops import cast_mesh_rays
from dpVision.object import Object
from dpVision.picking import PickingContext
from dpVision.transform import Transform
from dpVision.view_transform import (
	ViewTransformSnapshot, orthographic_projection_matrix,
	perspective_frustum_matrix,
)


def snapshot(mode="orthographic", unit="mm"):
	scale = {"nm": 1e6, "?m": 1000., "mm": 1., "cm": .1, "m": .001}[unit]
	projection = (perspective_frustum_matrix(-scale, scale, -scale, scale, scale, 20 * scale)
	              if mode == "perspective" else
	              orthographic_projection_matrix(-10 * scale, 10 * scale, -10 * scale, 10 * scale, scale, 20 * scale))
	return ViewTransformSnapshot(
		projection, np.eye(4), np.eye(4), scale, unit, mode,
		(200, 200), (200, 200), (0, 0, 200, 200))


def triangle_mesh(z=-5.):
	mesh = Mesh()
	mesh.m_vertices = np.array([[-2., -2., z], [2., -2., z], [0., 2., z]], dtype=np.float64)
	mesh.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	return mesh


def query(mesh, mode="orthographic", unit="mm", screen=(100, 100)):
	return mesh.pick(PickingContext(snapshot(mode, unit), screen))


def test_interior_hit_and_metadata_match_direct_meshops():
	mesh = triangle_mesh()
	hit, = query(mesh)
	direct = cast_mesh_rays(mesh, [0, 0, -1], [0, 0, -19], t_min=0, t_max=1)
	assert hit.object is mesh and hit.element_type == "face" and hit.element_id == 0
	assert np.allclose(hit.position, [0, 0, -5])
	assert hit.ray_parameter == pytest.approx(4 / 19)
	assert np.array_equal(hit.position, direct.points[0])
	assert hit.metadata["triangle_id"] == int(direct.triangle_ids[0])
	assert hit.metadata["barycentric"] == pytest.approx(direct.barycentric[0])
	assert hit.metadata["hit_edge"] is False and hit.metadata["hit_vertex"] is False
	assert hit.screen_distance == 0


def test_miss_nearest_hit_and_closed_near_far_interval():
	mesh = Mesh()
	mesh.m_vertices = np.array([
		[-2, -2, -3], [2, -2, -3], [0, 2, -3],
		[-2, -2, -8], [2, -2, -8], [0, 2, -8],
	], dtype=np.float64)
	mesh.m_faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
	hit, = query(mesh)
	assert hit.ray_parameter == pytest.approx(2 / 19)
	assert query(mesh, screen=(0, 0)) == ()
	# Near clip begins at z=-1, far clip ends at z=-20.
	near = triangle_mesh(-.5)
	far = triangle_mesh(-21)
	assert query(near) == () and query(far) == ()


def test_polygon_internal_diagonal_keeps_source_polygon_and_triangle_id():
	mesh = Mesh.createFromPolygons(
		[[-2, -2, -5], [2, -2, -5], [2, 2, -5], [-2, 2, -5]], [[0, 1, 2, 3]])
	hits = query(mesh, screen=(100, 100))
	assert len(hits) == 1
	assert hits[0].element_id == hits[0].metadata["source_polygon_id"] == 0
	assert hits[0].metadata["triangle_id"] in (0, 1)
	assert hits[0].metadata["hit_edge"] is True


def test_boundary_flags_and_barycentric_reconstruction():
	mesh = triangle_mesh()
	hit, = query(mesh, screen=(100, 120))
	bary = np.asarray(hit.metadata["barycentric"])
	triangle = mesh.m_vertices[mesh.m_faces[0]]
	assert np.allclose(bary @ triangle, [0, -2, -5])
	assert hit.metadata["hit_edge"]
	assert hit.metadata["hit_vertex"] is False
	vertex_hit, = query(mesh, screen=(80, 120))
	assert vertex_hit.metadata["hit_edge"] and vertex_hit.metadata["hit_vertex"]


def test_empty_degenerate_and_mixed_meshes():
	assert Mesh().pick(PickingContext(snapshot(), (100, 100))) == ()
	mesh = Mesh()
	mesh.m_vertices = np.array([[0, 0, -5], [0, 0, -5], [0, 0, -5], [-2, -2, -5], [2, -2, -5], [0, 2, -5]], dtype=float)
	mesh.m_faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
	hit, = query(mesh)
	assert hit.metadata["triangle_id"] == 1


@pytest.mark.parametrize("mode", ["perspective", "orthographic"])
@pytest.mark.parametrize("unit", ["nm", "?m", "mm", "cm", "m"])
def test_view_snapshots_and_supported_units(mode, unit):
	hit, = query(triangle_mesh(), mode, unit)
	assert np.allclose(hit.position, [0, 0, -5])


def test_nested_rotation_and_nonuniform_scale_preserve_world_ray():
	parent = Transform()
	parent.m_translation[:] = [4, -2, 7]
	parent.m_rotation = Rotation.from_euler("z", 27, degrees=True)
	parent.m_scale[:] = [2, .5, 3]
	parent.updateMatrix()
	child = Transform(parent=parent)
	child.m_translation[:] = [-1, 5, 2]
	child.m_rotation = Rotation.from_euler("x", -13, degrees=True)
	child.m_scale[:] = [.25, 4, 1.5]
	child.updateMatrix()
	world = child.getGlobalTransformation()
	world_hit = np.array([0., 0., -5.])
	local_hit = np.linalg.inv(world)[:3, :3] @ (world_hit - world[:3, 3])
	mesh = triangle_mesh()
	mesh.m_vertices += local_hit - mesh.m_vertices.mean(axis=0)
	child.addChild(mesh)
	hit, = query(mesh)
	assert np.allclose(hit.position, world_hit, atol=1e-10)
	assert hit.ray_parameter == pytest.approx(4 / 19)


def test_invalid_singular_and_nonfinite_global_transform_rejected():
	mesh = triangle_mesh()
	parent = Transform()
	parent.m_scale[0] = 0
	parent.updateMatrix()
	parent.addChild(mesh)
	with pytest.raises(ValueError, match="invertible"):
		query(mesh)
	parent.m_scale[0] = np.nan
	parent.updateMatrix()
	with pytest.raises(ValueError):
		query(mesh)


def test_no_mesh_mutation_no_open3d_and_base_default(monkeypatch):
	mesh = triangle_mesh()
	vertices = mesh.m_vertices.copy(); faces = mesh.m_faces.copy()
	original_import = builtins.__import__
	def guarded(name, *args, **kwargs):
		if name == "open3d" or name.startswith("open3d."):
			raise AssertionError("Open3D import attempted")
		return original_import(name, *args, **kwargs)
	monkeypatch.setattr(builtins, "__import__", guarded)
	assert len(query(mesh)) == 1
	assert np.array_equal(mesh.m_vertices, vertices)
	assert np.array_equal(mesh.m_faces, faces)
	assert BaseObject().pick(PickingContext(snapshot(), (100, 100))) == ()
