import builtins
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import HeightFieldProjection, project_meshes_to_height_field
from dpVision.meshops import heightfield as heightfield_module


def _plane(x=(0., 2.), y=(0., 2.), z=lambda x, y: 1.):
	x0, x1 = x
	y0, y1 = y
	vertices = np.array([
		[x0, y0, z(x0, y0)], [x1, y0, z(x1, y0)],
		[x1, y1, z(x1, y1)], [x0, y1, z(x0, y1)],
	], dtype=np.float64)
	return Mesh.createFromPolygons(vertices, [[0, 1, 2, 3]])


def _curved_grid():
	vertices = np.array([[x, y, .1*x*x + .2*y*y + .05*x*y]
		for y in np.linspace(0, 2, 9) for x in np.linspace(0, 2, 9)])
	faces = []
	for row in range(8):
		for col in range(8):
			a = row * 9 + col
			faces.append([a, a + 1, a + 10, a + 9])
	return Mesh.createFromPolygons(vertices, faces)


@pytest.fixture
def reference_raycast(monkeypatch):
	"""Use independent float64 ray/triangle math for projection orchestration."""
	class ReferenceIndex:
		def __init__(self, mesh, *, transform=None, batch_size=65536):
			matrix = np.eye(4) if transform is None else transform
			vertices = np.asarray(mesh.m_vertices, dtype=np.float64)
			self.vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
			self.faces = np.asarray(mesh.getTriangles(), dtype=np.int64)
			self.source_ids = (np.asarray(mesh.getTriangleToPolygon(), dtype=np.int64)
				if mesh.hasPolygonTopology() else np.arange(len(self.faces)))
		def cast_rays(self, origins, directions):
			hit = np.zeros(len(origins), dtype=bool)
			t = np.full(len(origins), np.inf)
			points = np.full((len(origins), 3), np.nan)
			ids = np.full(len(origins), -1, dtype=np.int64)
			for ray_id, (origin, direction) in enumerate(zip(origins, directions)):
				for tri_id, face in enumerate(self.faces):
					a, b, c = self.vertices[face]
					e1, e2 = b-a, c-a
					p = np.cross(direction, e2)
					det = np.dot(e1, p)
					if abs(det) < 1e-14:
						continue
					inv = 1. / det
					s = origin-a
					u = inv*np.dot(s, p)
					q = np.cross(s, e1)
					v = inv*np.dot(direction, q)
					distance = inv*np.dot(e2, q)
					if u >= -1e-12 and v >= -1e-12 and u+v <= 1+1e-12 and 0 <= distance < t[ray_id]:
						hit[ray_id], t[ray_id], ids[ray_id] = True, distance, tri_id
						points[ray_id] = origin + distance*direction
			return SimpleNamespace(hit=hit, t=t, points=points, triangle_ids=ids,
				source_polygon_ids=np.where(hit, self.source_ids[np.maximum(ids, 0)], -1))
	monkeypatch.setattr(heightfield_module, "MeshSpatialIndex", ReferenceIndex)


def test_import_stays_optional_and_missing_dependency_is_clear(monkeypatch):
	assert HeightFieldProjection.__name__ == "HeightFieldProjection"
	mesh = _plane()
	original_import = builtins.__import__
	def blocked(name, *args, **kwargs):
		if name == "open3d":
			raise ImportError("blocked")
		return original_import(name, *args, **kwargs)
	monkeypatch.setattr(builtins, "__import__", blocked)
	with pytest.raises(ImportError, match="open3d==0.20.0"):
		project_meshes_to_height_field(mesh, origin=[0, 0], spacing=1, shape=(3, 3))


def test_analytical_horizontal_tilted_and_curved_fields(reference_raycast):
	for mesh, fn in ((_plane(), lambda x, y: 1.),
		(_plane(z=lambda x, y: 2*x - .5*y + 3), lambda x, y: 2*x - .5*y + 3),
		(_curved_grid(), lambda x, y: .1*x*x + .2*y*y + .05*x*y)):
		result = project_meshes_to_height_field(mesh, origin=[0, 0],
			spacing=1, shape=(3, 3))
		expected = np.array([[fn(x, y) for x in range(3)] for y in range(3)])
		assert result.mask.all()
		assert np.allclose(result.heights, expected, atol=2e-6)
		assert np.allclose(result.points[:, :, 0], np.tile(np.arange(3), (3, 1)), atol=2e-6)
		assert np.allclose(result.points[:, :, 1], np.tile(np.arange(3)[:, None], (1, 3)), atol=2e-6)


def test_highest_envelope_multiple_meshes_spacing_and_batch_invariance(reference_raycast):
	low, high = _plane(z=lambda x, y: x+y), _plane(z=lambda x, y: x+y+5)
	stacked = Mesh.createFromPolygons(
		np.vstack((low.m_vertices, high.m_vertices)), [[0, 1, 2, 3], [4, 5, 6, 7]])
	stacked_result = project_meshes_to_height_field(stacked, origin=[0, 0],
		spacing=1, shape=(3, 3))
	assert np.allclose(stacked_result.heights, [[x+y+5 for x in range(3)] for y in range(3)])
	kwargs = dict(origin=[0, 0], spacing=[.5, 2], shape=(2, 3))
	one = project_meshes_to_height_field([low, high], batch_size=1, **kwargs)
	batched = project_meshes_to_height_field([low, high], batch_size=100, **kwargs)
	expected = np.array([[5 + x*.5 + y*2 for x in range(3)] for y in range(2)])
	assert np.allclose(one.heights, expected, atol=2e-6)
	assert np.all(one.mesh_ids == 1)
	assert np.all(one.source_polygon_ids >= 0)
	assert np.array_equal(one.mask, batched.mask)
	assert np.array_equal(one.to_mesh().getPolygons(), batched.to_mesh().getPolygons())


def test_gaps_do_not_bridge_open_disconnected_sources(reference_raycast):
	result = project_meshes_to_height_field(
		[_plane(x=(0, 1)), _plane(x=(3, 4), z=lambda x, y: 2)],
		origin=[0, 0], spacing=1, shape=(3, 5))
	assert result.mask.tolist() == [[True, True, False, True, True]] * 3
	assert np.isnan(result.heights[:, 2]).all()
	mesh = result.to_mesh()
	assert mesh.hasPolygonTopology() and mesh.polygonCount() == 4
	assert mesh.m_vertices.shape == (12, 3)
	assert result.to_mesh(quads=False).polygonCount() == 8


def test_transform_large_offset_float64_and_geometry_unchanged(reference_raycast):
	mesh = _plane()
	original = mesh.m_vertices.copy()
	matrix = np.eye(4)
	matrix[:3, 3] = [1e8, -1e8, 4]
	origin, spacing = np.array([1e8, -1e8]), np.array([1., 1.])
	result = project_meshes_to_height_field(mesh, origin=origin, spacing=spacing,
		shape=(3, 3), transforms=matrix)
	assert np.allclose(result.heights, 5, atol=2e-6)
	assert result.points.dtype == result.heights.dtype == np.float64
	assert np.array_equal(mesh.m_vertices, original)
	assert origin.flags.writeable and spacing.flags.writeable
	assert result.to_mesh().polygonCount() == 0


def test_positioned_projection_frame_composition_and_round_trip(reference_raycast):
	angle = .37
	rotation_z = np.array([[np.cos(angle), -np.sin(angle), 0],
		[np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
	rotation_y = np.array([[np.cos(-.24), 0, np.sin(-.24)],
		[0, 1, 0], [-np.sin(-.24), 0, np.cos(-.24)]])
	rotation_x = np.array([[1, 0, 0], [0, np.cos(.19), -np.sin(.19)],
		[0, np.sin(.19), np.cos(.19)]])
	grid_to_world = np.eye(4)
	grid_to_world[:3, :3] = rotation_z @ rotation_y @ rotation_x
	grid_to_world[:3, 3] = [8., -3., 4.]
	mesh_to_grid = np.eye(4)
	mesh_to_grid[:3, :3] = rotation_z
	mesh_to_grid[:3, 3] = [.1, -.15, .4]
	mesh_to_world = grid_to_world @ mesh_to_grid
	computed_mesh_to_grid = np.linalg.inv(grid_to_world) @ mesh_to_world
	mesh = _plane(x=(-2, 2), y=(-2, 2), z=lambda x, y: .3*x - .2*y + 1)
	original = mesh.m_vertices.copy()
	result = project_meshes_to_height_field(mesh, origin=[-.5, -.5], spacing=.25,
		shape=(5, 5), transforms=computed_mesh_to_grid)
	assert result.mask.all()
	grid_x = np.tile(-.5 + np.arange(5)*.25, (5, 1))
	grid_y = np.tile((- .5 + np.arange(5)*.25)[:, None], (1, 5))
	assert np.array_equal(result.points[:, :, 0], grid_x)
	assert np.array_equal(result.points[:, :, 1], grid_y)
	x_local = np.cos(angle)*(grid_x-.1) + np.sin(angle)*(grid_y+.15)
	y_local = -np.sin(angle)*(grid_x-.1) + np.cos(angle)*(grid_y+.15)
	expected_grid = np.stack((grid_x, grid_y,
		.3*x_local-.2*y_local+1.4), axis=-1)
	assert np.allclose(result.points, expected_grid, atol=3e-6)
	world_points = result.points @ grid_to_world[:3, :3].T + grid_to_world[:3, 3]
	expected_world = expected_grid @ grid_to_world[:3, :3].T + grid_to_world[:3, 3]
	assert np.allclose(world_points, expected_world, atol=3e-6)
	assert np.array_equal(mesh.m_vertices, original)


def test_projection_contract_rejects_direction_option_and_validates_spacing():
	assert HeightFieldProjection.__name__ == "HeightFieldProjection"
	with pytest.raises(TypeError, match="direction"):
		project_meshes_to_height_field(_plane(), origin=[0, 0], spacing=1,
			shape=(2, 2), direction=(0, 0, 1))
	with pytest.raises(ValueError, match="positive"):
		project_meshes_to_height_field(_plane(), origin=[0, 0], spacing=0,
			shape=(2, 2))


def test_actual_mesh_spatial_index_open3d_integration():
	probe = subprocess.run([sys.executable, "-c", "import open3d"],
		capture_output=True, text=True, timeout=30)
	if probe.returncode:
		pytest.skip(f"Open3D runtime cannot load in this interpreter: {probe.stderr[-500:]}")
	mesh = _curved_grid()
	result = project_meshes_to_height_field(mesh, origin=[0, 0], spacing=.25,
		shape=(8, 8), batch_size=17)
	assert result.mask.all()
	expected_x = np.tile(np.arange(8)*.25, (8, 1))
	expected_y = np.tile((np.arange(8)*.25)[:, None], (1, 8))
	assert np.allclose(result.points[:, :, 0], expected_x, atol=1e-12)
	assert np.allclose(result.points[:, :, 1], expected_y, atol=1e-12)
	expected_z = .1*expected_x**2 + .2*expected_y**2 + .05*expected_x*expected_y
	assert np.allclose(result.heights, expected_z, atol=2e-5)
	angle = .31
	local_rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
		[np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
	ax, ay, az = .19, -.24, .37
	rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)],
		[0, np.sin(ax), np.cos(ax)]])
	ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0],
		[-np.sin(ay), 0, np.cos(ay)]])
	rz = np.array([[np.cos(az), -np.sin(az), 0],
		[np.sin(az), np.cos(az), 0], [0, 0, 1]])
	frame_rotation = rz @ ry @ rx
	grid_to_world = np.eye(4)
	grid_to_world[:3, :3] = frame_rotation
	grid_to_world[:3, 3] = [6., -2., 3.]
	mesh_to_grid = np.eye(4)
	mesh_to_grid[:3, :3] = local_rotation
	mesh_to_grid[:3, 3] = [.1, -.15, .4]
	mesh_to_world = grid_to_world @ mesh_to_grid
	composed = np.linalg.inv(grid_to_world) @ mesh_to_world
	positioned_source = _plane(x=(-2, 2), y=(-2, 2), z=lambda x, y: .3*x-.2*y+1)
	positioned = project_meshes_to_height_field(positioned_source, origin=[-.25, -.25],
		spacing=.25, shape=(4, 4), transforms=composed)
	position_x = np.tile(-.25 + np.arange(4)*.25, (4, 1))
	position_y = np.tile((-.25 + np.arange(4)*.25)[:, None], (1, 4))
	x_mesh = np.cos(angle)*(position_x-.1) + np.sin(angle)*(position_y+.15)
	y_mesh = -np.sin(angle)*(position_x-.1) + np.cos(angle)*(position_y+.15)
	position_z = .3*x_mesh-.2*y_mesh+1.4
	assert positioned.mask.all()
	assert np.array_equal(positioned.points[:, :, 0], position_x)
	assert np.array_equal(positioned.points[:, :, 1], position_y)
	assert np.allclose(positioned.heights, position_z, atol=2e-5)
	world_points = positioned.points @ grid_to_world[:3, :3].T + grid_to_world[:3, 3]
	assert np.allclose(world_points[:, :, 2],
		(np.stack((position_x, position_y, position_z), axis=-1)
			@ grid_to_world[:3, :3].T + grid_to_world[:3, 3])[:, :, 2], atol=2e-5)
