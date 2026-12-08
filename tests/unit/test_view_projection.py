import numpy as np
import pytest

from dpVision.view_transform import (
	Ray3D, Segment3D, ViewTransformSnapshot, inverse_affine, orthographic_projection_matrix,
	perspective_frustum_matrix, project_points, segment_to_ray, transform_points,
	transform_ray, transform_segment, unproject_points, unproject_segment,
)


def snapshot(mode="perspective", *, size=(200, 100), fb=(400, 200), viewport=None,
	         projection=None, view=None, viewer=None):
	if projection is None:
		projection = (perspective_frustum_matrix(-1, 1, -0.5, 0.5, 1, 11)
		              if mode == "perspective" else
		              orthographic_projection_matrix(-2, 2, -1, 1, 1, 11))
	return ViewTransformSnapshot(
		projection, np.eye(4) if view is None else view,
		np.eye(4) if viewer is None else viewer, 1.0, "mm", mode,
		size, fb, (0, 0, *fb) if viewport is None else viewport)


def test_analytical_perspective_projection_and_top_left_logical_coordinates():
	view = snapshot()
	result = project_points(view, [0, 0, -1])
	assert result.valid and result.inside_clip and not result.behind
	assert np.allclose(result.screen, [100, 50])
	assert result.depth == pytest.approx(-1)
	assert np.allclose(project_points(view, [0.5, 0.25, -1]).ndc[:2], [0.5, 0.5])
	assert np.allclose(project_points(view, [0.5, 0.25, -1]).screen, [150, 25])


@pytest.mark.parametrize("mode", ["perspective", "orthographic"])
def test_projection_unprojection_round_trip_and_window_depth(mode):
	view = snapshot(mode)
	points = np.array([[0.2, -0.1, -2], [-0.5, 0.25, -6]])
	projected = project_points(view, points)
	assert projected.valid.all()
	assert np.allclose(unproject_points(view, projected.screen, projected.depth), points, atol=1e-12)
	assert np.allclose(unproject_points(view, projected.screen, (projected.depth + 1) / 2,
	                                     depth_mode="window"), points, atol=1e-12)


def test_asymmetric_frustum_clip_boundaries_outside_and_behind():
	projection = perspective_frustum_matrix(-2, 4, -3, 1, 2, 10)
	view = snapshot(projection=projection, size=(100, 100), fb=(100, 100))
	near = project_points(view, [-2, 0, -2])
	far = project_points(view, [4, 0, -2])
	assert near.inside_clip and near.ndc[0] == pytest.approx(-1)
	assert far.inside_clip and far.ndc[0] == pytest.approx(1)
	assert project_points(view, [0, 0, -10]).inside_clip
	assert not project_points(view, [5, 0, -2]).inside_clip
	back = project_points(view, [0, 0, 1])
	assert back.valid and back.behind and not back.inside_clip
	outside_screen = project_points(view, [8, 0, -2])
	assert outside_screen.valid and not outside_screen.inside_clip
	assert outside_screen.screen[0] > 100


def test_viewport_offset_and_fractional_scale_are_explicit():
	view = snapshot(size=(101, 51), fb=(152, 77), viewport=(10, 8, 120, 60))
	result = project_points(view, [0, 0, -1])
	assert result.screen == pytest.approx([70 / (152 / 101), (77 - 38) / (77 / 51)])
	assert np.allclose(unproject_points(view, result.screen, result.depth), [0, 0, -1])
	assert view.framebuffer_size_source == "dpr_estimate"


def test_ortho_rays_are_parallel_and_perspective_rays_converge_at_camera():
	ortho = snapshot("orthographic", size=(200, 100), fb=(200, 100))
	left = unproject_segment(ortho, [20, 50])
	right = unproject_segment(ortho, [180, 50])
	assert np.allclose(left.direction, right.direction)
	assert np.allclose(left.start, [-1.6, 0, -1])
	persp = snapshot(size=(200, 100), fb=(200, 100))
	rays = [segment_to_ray(unproject_segment(persp, p)) for p in ([30, 50], [170, 50])]
	for ray in rays:
		assert np.allclose(ray.origin - 0.1 * ray.direction, [0, 0, 0], atol=1e-12)


def test_object_transform_and_nested_nonuniform_scale_round_trip():
	parent = np.diag([2.0, 3.0, 0.5, 1.0])
	parent[:3, 3] = [4, -2, 1]
	child = np.eye(4)
	child[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ np.diag([0.5, 2, 4])
	child[:3, 3] = [1, 2, -3]
	local_to_world = parent @ child
	local = np.array([0.1, -0.2, -2.0])
	world = transform_points(local_to_world, local)
	view = snapshot()
	projected = project_points(view, local, object_to_world=local_to_world)
	reconstructed = unproject_points(view, projected.screen, projected.depth, object_to_world=local_to_world)
	assert reconstructed == pytest.approx(local)
	assert world == pytest.approx(transform_points(local_to_world, reconstructed))


def test_ray_parameter_is_invariant_under_nonuniform_scale_and_hit_reconstructs():
	transform = np.diag([2.0, 0.5, 3.0, 1.0])
	transform[:3, 3] = [10, -4, 2]
	ray = Ray3D(np.array([1., 2., 3.]), np.array([0.5, -2., 1.]), 0.25, 4.0)
	world_ray = transform_ray(transform, ray)
	t = 1.75
	local_hit = ray.origin + t * ray.direction
	world_hit = world_ray.origin + t * world_ray.direction
	assert world_ray.t_min == ray.t_min and world_ray.t_max == ray.t_max
	assert world_hit == pytest.approx(transform_points(transform, local_hit))


def test_empty_batches_immutability_invalid_sizes_singularities_and_inputs():
	view = snapshot()
	points = np.empty((0, 3), dtype=np.float64)
	result = project_points(view, points)
	assert result.screen.shape == (0, 2) and result.valid.shape == (0,)
	assert unproject_points(view, np.empty((0, 2)), np.empty(0)).shape == (0, 3)
	input_points = np.array([[0., 0., -1.]])
	original = input_points.copy()
	project_points(view, input_points)
	assert np.array_equal(input_points, original)
	with pytest.raises(ValueError):
		project_points(snapshot(size=(0, 1), fb=(0, 1)), [0, 0, 0])
	with pytest.raises(ValueError, match="singular"):
		inverse_affine(np.diag([1, 1, 0, 1]))
	with pytest.raises(ValueError, match="singular"):
		unproject_points(snapshot(projection=np.zeros((4, 4))), [0, 0], 0)
	with pytest.raises(ValueError, match="finite"):
		project_points(view, [np.nan, 0, 0])
	zero_w = np.eye(4)
	zero_w[3] = 0
	zero_divisor = project_points(snapshot(projection=zero_w), [1, 2, 3])
	assert not zero_divisor.valid and zero_divisor.zero_divisor
	assert not zero_divisor.inside_clip
	with pytest.raises(ValueError, match="depth_mode"):
		unproject_points(view, [20, 30], 0.5, depth_mode="guess")
	with pytest.raises(ValueError, match="depth"):
		unproject_points(view, [[20, 30], [40, 50]], [0.0])


def test_segment_and_ray_transform_preserve_finite_clip_interval():
	segment = Segment3D(np.array([0., 0., 0.]), np.array([0., 0., -4.]))
	ray = segment_to_ray(segment)
	assert ray.origin == pytest.approx(segment.start)
	assert ray.direction == pytest.approx(segment.direction)
	assert (ray.t_min, ray.t_max) == (0, 1)
	assert segment_to_ray(segment, finite=False).t_max == np.inf
	transformed = transform_segment(np.diag([2., 3., 4., 1.]), segment)
	assert transformed.end == pytest.approx([0, 0, -16])


def test_ray_and_segment_copy_numeric_sequences_as_read_only_float64():
	origin = [1, 2, 3]
	direction = np.array([0.25, -2.0, 4.5], dtype=np.float32)
	ray = Ray3D(origin, direction, 0, np.inf)
	segment = Segment3D(origin, direction)
	origin[0] = -10
	direction[0] = 20
	assert ray.origin == pytest.approx([1, 2, 3])
	assert ray.direction == pytest.approx([0.25, -2.0, 4.5])
	assert segment.start == pytest.approx([1, 2, 3])
	assert segment.end == pytest.approx([0.25, -2.0, 4.5])
	assert ray.origin.dtype == ray.direction.dtype == np.float64
	assert segment.start.dtype == segment.end.dtype == np.float64
	with pytest.raises(ValueError):
		ray.origin[0] = 9
	with pytest.raises(ValueError):
		ray.direction.setflags(write=True)
	with pytest.raises(ValueError):
		segment.end[0] = 9
	assert np.linalg.norm(ray.direction) != pytest.approx(1.0)


@pytest.mark.parametrize("origin,direction,t_min,t_max", [
	([0, 0], [1, 0, 0], 0, 1),
	([0, 0, 0], [0, 0, 0], 0, 1),
	([0, np.inf, 0], [1, 0, 0], 0, 1),
	([0, 0, 0], [1, np.nan, 0], 0, 1),
	([0, 0, 0], [1, 0, 0], np.nan, 1),
	([0, 0, 0], [1, 0, 0], -np.inf, 1),
	([0, 0, 0], [1, 0, 0], -1, 1),
	([0, 0, 0], [1, 0, 0], 0, -np.inf),
	([0, 0, 0], [1, 0, 0], 0, np.nan),
	([0, 0, 0], [1, 0, 0], 2, 1),
])
def test_ray_rejects_invalid_coordinate_and_parameter_contracts(origin, direction, t_min, t_max):
	with pytest.raises(ValueError):
		Ray3D(origin, direction, t_min, t_max)


@pytest.mark.parametrize("start,end", [
	([0, 0], [1, 2, 3]),
	([0, 0, np.nan], [1, 2, 3]),
	([0, 0, 0], [1, np.inf, 3]),
	([-np.finfo(np.float64).max, 0, 0], [np.finfo(np.float64).max, 0, 0]),
])
def test_segment_rejects_invalid_coordinates(start, end):
	with pytest.raises(ValueError):
		Segment3D(start, end)


def test_zero_length_segment_is_allowed_but_cannot_become_a_ray():
	segment = Segment3D([2, 3, 4], [2, 3, 4])
	assert segment.direction == pytest.approx([0, 0, 0])
	with pytest.raises(ValueError, match="nonzero"):
		segment_to_ray(segment)


def test_project_validity_rejects_division_and_screen_arithmetic_overflow():
	tiny_finite_divisor = np.zeros((4, 4), dtype=np.float64)
	tiny_finite_divisor[0, 0] = 1e-300
	tiny_finite_divisor[3, 0] = 1e-300
	meaningful = project_points(snapshot(projection=tiny_finite_divisor), [1, 0, 0])
	assert meaningful.valid and meaningful.inside_clip
	assert meaningful.ndc[0] == pytest.approx(1.0)

	division_overflow = np.zeros((4, 4), dtype=np.float64)
	division_overflow[0, 0] = 1.0
	division_overflow[3, 0] = 1e-320
	result = project_points(snapshot(projection=division_overflow), [1, 0, 0])
	assert not result.valid and not result.zero_divisor

	screen_overflow = np.eye(4, dtype=np.float64)
	result = project_points(snapshot(projection=screen_overflow), [1e308, 0, 0])
	assert not result.valid

	clip_overflow = np.eye(4, dtype=np.float64)
	clip_overflow[0, 0] = 2.0
	result = project_points(snapshot(projection=clip_overflow), [1e308, 0, 0])
	assert not result.valid


def test_unproject_rejects_cartesian_and_object_local_overflow():
	class SnapshotStub:
		logical_size = (2, 1)
		framebuffer_size = (2, 1)
		viewport = (0, 0, 2, 1)

		def __init__(self, matrix):
			self.matrix = matrix

		def world_to_clip(self):
			return self.matrix

	inverse = np.diag([1e308, 1.0, 1.0, 1e-308])
	stub = SnapshotStub(np.linalg.inv(inverse))
	with pytest.raises(ValueError, match="Cartesian"):
		unproject_points(stub, [2.0, 0.5], 0.0)

	large_world_inverse = np.diag([1e308, 1.0, 1.0, 1.0])
	stub = SnapshotStub(np.linalg.inv(large_world_inverse))
	with pytest.raises(ValueError, match="object-local"):
		unproject_points(stub, [2.0, 0.5], 0.0, object_to_world=np.diag([0.5, 1, 1, 1]))


@pytest.mark.parametrize("depth_mode,depth", [("ndc", 1.5), ("window", 1.25), ("window", -0.25)])
def test_unprojection_permits_finite_depth_extrapolation(depth_mode, depth):
	view = snapshot()
	point = unproject_points(view, [100, 50], depth, depth_mode=depth_mode)
	result = project_points(view, point)
	expected_ndc = depth if depth_mode == "ndc" else 2 * depth - 1
	assert result.valid
	assert result.depth == pytest.approx(expected_ndc)
	assert not result.inside_clip


