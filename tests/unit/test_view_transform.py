import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from PyQt5.QtWidgets import QApplication

from dpVision.transform import Transform
from dpVision import AP
from dpVision.gui.gLViewer import GLViewer
from dpVision.view_transform import (
	ViewTransformSnapshot,
	look_at_matrix,
	millimeters_to_display_scale,
	orthographic_projection_matrix,
	perspective_frustum_matrix,
	world_to_clip_matrix,
	world_to_eye_matrix,
)


def test_default_look_at_maps_eye_to_origin_and_target_to_negative_z():
	view = look_at_matrix((0, 0, 200), (0, 0, 0), (0, 1, 0))
	assert np.array_equal(view, np.array([
		[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -200], [0, 0, 0, 1]
	], dtype=float))
	assert np.allclose(view @ [0, 0, 0, 1], [0, 0, -200, 1])
	assert np.allclose(view @ [0, 0, 200, 1], [0, 0, 0, 1])


def test_nonzero_target_and_nonperpendicular_up_make_orthonormal_basis():
	eye = np.array([4.0, -3.0, 8.0])
	target = np.array([1.0, 2.0, 0.5])
	view = look_at_matrix(eye, target, [0.3, 1.0, 0.2])
	basis = view[:3, :3]
	assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-14)
	assert np.linalg.det(basis) == pytest.approx(1.0)
	assert np.allclose(view @ np.append(eye, 1), [0, 0, 0, 1])
	assert (view @ np.append(target, 1))[2] < 0


@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read-only"])
def test_look_at_does_not_modify_float64_input_arrays(read_only):
	eye = np.array([4.0, -3.0, 8.0], dtype=np.float64)
	target = np.array([1.0, 2.0, 0.5], dtype=np.float64)
	up = np.array([0.3, 1.0, 0.2], dtype=np.float64)
	inputs = (eye, target, up)
	originals = tuple(value.copy() for value in inputs)
	if read_only:
		for value in inputs:
			value.setflags(write=False)
	look_at_matrix(eye, target, up)
	for value, original in zip(inputs, originals):
		assert np.array_equal(value, original)


@pytest.mark.parametrize("eye,target,up", [
	([0, 0, 0], [0, 0, 0], [0, 1, 0]),
	([0, 0, 1], [0, 0, 0], [0, 0, 0]),
	([0, 0, 1], [0, 0, 0], [0, 0, 2]),
	([0, 0, 1], [float("nan"), 0, 0], [0, 1, 0]),
])
def test_invalid_camera_input_is_rejected(eye, target, up):
	with pytest.raises(ValueError):
		look_at_matrix(eye, target, up)


def test_perspective_frustum_analytic_center_and_asymmetric_shift():
	projection = perspective_frustum_matrix(-2, 4, -3, 1, 2, 10)
	assert projection.dtype == np.float64
	assert np.allclose(projection @ [0, 0, -2, 1], [-2 / 3, 1, -2, 2])
	assert np.allclose(projection @ [0, 0, -10, 1], [-10 / 3, 5, 10, 10])
	near_left = projection @ [-2, 0, -2, 1]
	near_right = projection @ [4, 0, -2, 1]
	assert near_left[0] / near_left[3] == pytest.approx(-1)
	assert near_right[0] / near_right[3] == pytest.approx(1)


def test_orthographic_projection_analytic_corners_and_aspect_dimensions():
	projection = orthographic_projection_matrix(-4, 8, -2, 6, 2, 10)
	assert np.allclose(projection @ [-4, -2, -2, 1], [-1, -1, -1, 1])
	assert np.allclose(projection @ [8, 6, -10, 1], [1, 1, 1, 1])
	wide = orthographic_projection_matrix(-8, 8, -4, 4, 1, 11)
	tall = orthographic_projection_matrix(-4, 4, -8, 8, 1, 11)
	assert wide[0, 0] == pytest.approx(tall[1, 1])
	assert wide[1, 1] == pytest.approx(tall[0, 0])


@pytest.mark.parametrize("function,args", [
	(perspective_frustum_matrix, (1, 1, -1, 1, 1, 10)),
	(perspective_frustum_matrix, (-1, 1, -1, 1, 0, 10)),
	(perspective_frustum_matrix, (-1, 1, -1, 1, 10, 10)),
	(orthographic_projection_matrix, (1, 1, -1, 1, 1, 10)),
	(orthographic_projection_matrix, (-1, 1, -1, 1, 10, 1)),
])
def test_invalid_projection_configuration_is_rejected(function, args):
	with pytest.raises(ValueError):
		function(*args)


@pytest.mark.parametrize("unit,expected", [
	("nm", 1_000_000.0), ("\u00b5m", 1_000.0), ("mm", 1.0),
	("cm", 0.1), ("m", 0.001),
])
def test_supported_scene_millimeter_display_scales(unit, expected):
	assert millimeters_to_display_scale(unit) == expected


def test_unknown_display_unit_is_rejected():
	with pytest.raises(ValueError):
		millimeters_to_display_scale("inch")


def test_composition_matches_independent_sequential_point_transforms():
	view = look_at_matrix([3, 2, 5], [0, 0, 0], [0.2, 1, 0.1])
	projection = perspective_frustum_matrix(-2, 3, -1, 2, 1, 50)
	viewer = np.eye(4)
	viewer[:3, :3] = Rotation.from_euler("z", 30, degrees=True).as_matrix() @ np.diag([2, 3, 4])
	viewer[:3, 3] = [7, -2, 1]
	parent = np.eye(4)
	parent[:3, :3] = Rotation.from_euler("x", -20, degrees=True).as_matrix() @ np.diag([1.5, 0.5, 2.0])
	parent[:3, 3] = [2, 1, -4]
	child = np.eye(4)
	child[:3, :3] = Rotation.from_euler("y", 15, degrees=True).as_matrix() @ np.diag([0.75, 1.25, 0.4])
	child[:3, 3] = [-1, 3, 2]
	object_to_world = parent @ child
	point = np.array([0.3, -0.8, 1.2, 1.0])
	sequential = projection @ (view @ (viewer @ (np.diag([0.1, 0.1, 0.1, 1]) @ (object_to_world @ point))))
	composed = world_to_clip_matrix(projection, view, viewer, 0.1, object_to_world)
	assert np.allclose(composed @ point, sequential, rtol=0, atol=1e-13)
	assert np.allclose(world_to_eye_matrix(view, viewer, 0.1, object_to_world) @ point,
	                   view @ (viewer @ (np.diag([0.1, 0.1, 0.1, 1]) @ (object_to_world @ point))))


def test_snapshot_copies_inputs_is_read_only_and_returns_fresh_compositions():
	projection, view, viewer = np.eye(4), np.eye(4), np.eye(4)
	snapshot = ViewTransformSnapshot(
		projection, view, viewer, 1.0, "mm", "orthographic", (320, 200), (640, 400), (0, 0, 640, 400))
	for source, name in ((projection, "projection"), (view, "view"), (viewer, "viewer_transform")):
		source[0, 0] = 7
		stored = getattr(snapshot, name)
		assert stored[0, 0] == 1
		assert not np.shares_memory(source, stored)
		with pytest.raises(ValueError):
			stored.setflags(write=True)
		with pytest.raises(ValueError):
			stored[0, 0] = 3
	first_eye = snapshot.world_to_eye()
	second_eye = snapshot.world_to_eye()
	first_clip = snapshot.world_to_clip()
	second_clip = snapshot.world_to_clip()
	for first, second in ((first_eye, second_eye), (first_clip, second_clip)):
		assert first.flags.writeable and second.flags.writeable
		assert not np.shares_memory(first, second)
		first[0, 0] = 9
		assert second[0, 0] == 1
	assert snapshot.world_to_clip()[0, 0] == 1


def test_viewer_transform_uses_transform_matrix_translation_rotation_and_scale():
	transform = Transform()
	transform.setTranslation(2, -3, 4)
	transform.setRotation([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
	transform.setScale(2, 3, 4)
	actual = transform.toNumPy() @ [1, 2, 3, 1]
	expected = np.array([2, -3, 4, 1]) + np.array([-6, 2, 12, 0])
	assert np.allclose(actual, expected, atol=1e-12)


def test_glviewer_snapshot_matches_ordinary_camera_and_is_state_isolated(monkeypatch):
	qapp = QApplication.instance() or QApplication([])
	class App:
		def onMouseMoveSlot(self, _event):
			pass
		def onMousePressSlot(self, _event):
			pass
	class Window:
		workspace = type("Workspace", (), {"m_currentObject": None})()
		def onCurrentObjectUpdated(self, _obj):
			pass
	monkeypatch.setattr(AP, "mainApp", App())
	viewer = GLViewer(Window())
	viewer.resize(320, 200)
	viewer._camera.pos = [4, -3, 8]
	viewer._camera.dir = [1, 2, 0.5]
	viewer._camera.up = [0.3, 1, 0.2]
	viewer.transform.setTranslation(3, 4, 5)
	viewer.display_unit = "cm"
	snapshot = viewer.view_transform_snapshot()
	assert snapshot.logical_size == (320, 200)
	assert snapshot.framebuffer_size == tuple(round(v * viewer.devicePixelRatioF()) for v in (320, 200))
	assert snapshot.viewport == (0, 0, *snapshot.framebuffer_size)
	assert snapshot.display_scale == 0.1
	assert snapshot.projection_mode == "perspective"
	assert np.allclose(snapshot.view, look_at_matrix([4, -3, 8], [1, 2, 0.5], [0.3, 1, 0.2]))
	old_clip = snapshot.world_to_clip()
	viewer.transform.setTranslation(30, 40, 50)
	viewer._camera.pos = [0, 0, 10]
	viewer._projection = GLViewer.Projection.ORTHOGONAL
	assert snapshot.projection_mode == "perspective"
	assert np.array_equal(snapshot.world_to_clip(), old_clip)
	assert viewer.view_transform_snapshot().projection_mode == "orthographic"
	viewer._projection = "unsupported"
	with pytest.raises(ValueError, match="unsupported viewer projection"):
		viewer.view_transform_snapshot()
	viewer.close()
	qapp.processEvents()
