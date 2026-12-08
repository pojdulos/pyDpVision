import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dpVision.baseObject import BaseObject
from dpVision.picking import PickHit, PickingContext
from dpVision.view_transform import (
	ViewTransformSnapshot,
	Ray3D,
	Segment3D,
	inverse_affine,
	orthographic_projection_matrix,
	perspective_frustum_matrix,
	segment_to_ray,
	transform_ray,
	unproject_segment,
)


def make_snapshot(mode="perspective"):
	projection = (perspective_frustum_matrix(-1, 1, -1, 1, 1, 20)
	              if mode == "perspective"
	              else orthographic_projection_matrix(-10, 10, -10, 10, 1, 20))
	return ViewTransformSnapshot(
		projection, np.eye(4), np.eye(4), 1.0, "mm", mode,
		(200, 100), (400, 200), (0, 0, 400, 200), "resizeGL")


@pytest.mark.parametrize("mode", ["perspective", "orthographic"])
def test_context_geometry_is_derived_from_snapshot_and_screen_position(mode):
	snapshot = make_snapshot(mode)
	context = PickingContext(snapshot, (74.5, 42.25), 3)
	expected_segment = unproject_segment(snapshot, (74.5, 42.25))
	expected_ray = segment_to_ray(expected_segment)
	assert np.array_equal(context.segment.start, expected_segment.start)
	assert np.array_equal(context.segment.end, expected_segment.end)
	assert np.array_equal(context.ray.origin, expected_ray.origin)
	assert np.array_equal(context.ray.direction, expected_ray.direction)
	assert (context.ray.t_min, context.ray.t_max) == (0.0, 1.0)
	assert context.tolerance_pixels == 3


def test_context_detaches_snapshot_and_screen_coordinates():
	snapshot = make_snapshot()
	position = np.array([20.0, 30.0])
	context = PickingContext(snapshot, position)
	position[:] = 0
	assert np.array_equal(context.screen_position, [20, 30])
	assert context.snapshot is not snapshot
	assert np.array_equal(context.snapshot.projection, snapshot.projection)
	with pytest.raises(ValueError):
		context.screen_position[0] = 5
	for name in ("projection", "view", "viewer_transform"):
		matrix = getattr(context.snapshot, name)
		assert matrix is not getattr(snapshot, name)
		assert not np.shares_memory(matrix, getattr(snapshot, name))
		with pytest.raises(ValueError):
			matrix.setflags(write=True)
	expected = unproject_segment(context.snapshot, context.screen_position)
	assert np.array_equal(context.segment.start, expected.start)
	assert np.array_equal(context.segment.end, expected.end)
	with pytest.raises(ValueError):
		context.snapshot.projection[0, 0] *= 2
	with pytest.raises(ValueError):
		context.ray.direction.setflags(write=True)
	assert np.array_equal(context.ray.origin, expected.start)
	assert np.array_equal(context.ray.direction, expected.end - expected.start)


def test_context_and_hit_use_identity_equality_and_hashing():
	snapshot = make_snapshot()
	context = PickingContext(snapshot, (40, 30))
	equivalent_context = PickingContext(snapshot, (40, 30))
	assert context != equivalent_context
	assert context == context
	assert isinstance(hash(context), int)

	first = PickHit(object(), [1, 2, 3], "vertex")
	second = PickHit(first.object, [1, 2, 3], "vertex")
	assert first != second
	assert first == first
	assert isinstance(hash(first), int)
	# PickHit has no context, so it does not impose a context-independent upper bound.
	assert PickHit(object(), [0, 0, 0], "surface", ray_parameter=1.25).ray_parameter == 1.25

	segment = Segment3D([0, 0, 0], [1, 0, 0])
	ray = Ray3D([0, 0, 0], [1, 0, 0])
	assert segment != Segment3D([0, 0, 0], [1, 0, 0])
	assert ray != Ray3D([0, 0, 0], [1, 0, 0])
	assert isinstance(hash(segment), int)
	assert isinstance(hash(ray), int)
	assert snapshot != make_snapshot()
	assert isinstance(hash(snapshot), int)


@pytest.mark.parametrize("tolerance", [-1, np.inf, np.nan, "bad"])
def test_context_rejects_invalid_logical_pixel_tolerance(tolerance):
	with pytest.raises(ValueError):
		PickingContext(make_snapshot(), (10, 10), tolerance)


def test_context_rejects_invalid_screen_position_and_snapshot():
	for position in ((1,), (1, np.nan), (1, np.inf)):
		with pytest.raises(ValueError):
			PickingContext(make_snapshot(), position)
	with pytest.raises(TypeError):
		PickingContext(object(), (1, 2))


def test_local_ray_preserves_parameter_under_nested_nonuniform_affine_frames():
	parent = np.eye(4)
	parent[:3, :3] = Rotation.from_euler("z", 27, degrees=True).as_matrix() @ np.diag([2, 0.5, 3])
	parent[:3, 3] = [4, -2, 7]
	child = np.eye(4)
	child[:3, :3] = Rotation.from_euler("x", -13, degrees=True).as_matrix() @ np.diag([0.25, 4, 1.5])
	child[:3, 3] = [-1, 5, 2]
	object_to_world = parent @ child
	context = PickingContext(make_snapshot("orthographic"), (100, 50))
	local = context.local_ray(object_to_world)
	expected = transform_ray(inverse_affine(object_to_world), context.ray)
	assert np.allclose(local.origin, expected.origin)
	assert np.allclose(local.direction, expected.direction)
	assert (local.t_min, local.t_max) == (context.ray.t_min, context.ray.t_max)


def test_default_base_object_pick_returns_no_hits_and_subclass_is_independent():
	context = PickingContext(make_snapshot(), (100, 50))
	assert BaseObject().pick(context) == ()

	class PluginObject(BaseObject):
		def pick(self, query):
			return (PickHit(self, query.segment.start, "acme.measurement", "custom/id",
			                screen_distance=0.25, ray_parameter=0.0),)

	object_instance = PluginObject()
	hits = object_instance.pick(context)
	assert len(hits) == 1
	assert hits[0].object is object_instance
	assert hits[0].element_type == "acme.measurement"
	assert hits[0].element_id == "custom/id"


def test_pick_hit_supports_multiple_exact_and_off_ray_proximity_hits():
	object_instance = BaseObject()
	context = PickingContext(make_snapshot(), (100, 50))
	center = context.ray.origin + 0.4 * context.ray.direction
	off_ray = center + np.array([0.01, 0.02, 0.0])
	hits = [
		PickHit(object_instance, center, "surface.triangle", 7,
		        screen_distance=0, ray_parameter=0.4),
		PickHit(object_instance, off_ray, "plugin.handle", ("control", 2),
		        screen_distance=1.25, metadata={"kind": "screen proximity"}),
	]
	assert len(hits) == 2
	assert hits[0].ray_parameter == pytest.approx(0.4)
	assert hits[1].ray_parameter is None
	assert not np.allclose(hits[1].position, center)


def test_hit_coordinates_are_detached_and_read_only():
	position = np.array([1.0, 2.0, 3.0])
	hit = PickHit(object(), position, "vertex", screen_distance=2)
	position[:] = 0
	assert np.array_equal(hit.position, [1, 2, 3])
	with pytest.raises(ValueError):
		hit.position[0] = 4


@pytest.mark.parametrize("kwargs", [
	{"position": [np.nan, 0, 0]},
	{"element_type": ""},
	{"screen_distance": -1},
	{"screen_distance": np.inf},
	{"ray_parameter": -1},
	{"ray_parameter": np.nan},
])
def test_hit_rejects_invalid_coordinates_and_scalar_semantics(kwargs):
	values = dict(position=[0, 0, 0], element_type="vertex", screen_distance=0,
	              ray_parameter=None)
	values.update(kwargs)
	with pytest.raises(ValueError):
		PickHit(object(), **values)


def test_pick_query_api_needs_no_viewer_or_opengl_context():
	context = PickingContext(make_snapshot("orthographic"), (10, 10))
	assert context.ray.t_max == 1.0
	assert BaseObject().pick(context) == ()
