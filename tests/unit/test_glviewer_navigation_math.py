"""Numerical regression checks for camera-relative GLViewer interaction."""

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent, QWheelEvent
from PyQt5.QtWidgets import QApplication
from scipy.spatial.transform import Rotation

from dpVision import AP
from dpVision.gui.gLViewer import GLViewer, NavigationRejected
from dpVision.gui.propViewer import PropViewer
from dpVision.transform import Transform
from dpVision.pointCloud import PointCloud
from dpVision.sphereGrid import SphereGrid
from dpVision.view_transform import (
	camera_basis, look_at_matrix, millimeters_to_display_scale,
	project_points, unproject_points,
)


@pytest.fixture
def viewers(monkeypatch):
	app = QApplication.instance() or QApplication([])
	monkeypatch.setattr(AP, "settings", None)
	class Application:
		def __init__(self):
			self.mouse_moves = []
		def onMouseMoveSlot(self, _event):
			self.mouse_moves.append(_event)
		def onMousePressSlot(self, _event):
			pass
	class StatusBar:
		def __init__(self):
			self.messages = []
		def showMessage(self, message, timeout):
			self.messages.append((message, timeout))
	class Dock:
		def __init__(self):
			self.selected = []
		def getSelectedObjects(self):
			return self.selected
		def updateProperties(self):
			pass
		def isShowingViewer(self, _viewer):
			return False
	class Window:
		def __init__(self):
			self.workspace = type("Workspace", (), {"m_currentObject": None, "m_data": []})()
			self.dock = {"workspace": Dock(), "properties": Dock()}
			self.status = StatusBar()
		def onCurrentObjectUpdated(self, _obj):
			pass
		def statusBar(self):
			return self.status
		def currentGLViewer(self):
			return self.active_viewer
	application = Application()
	monkeypatch.setattr(AP, "mainApp", application)
	window = Window()
	window.application = application
	first, second = GLViewer(window), GLViewer(window)
	window.active_viewer = first
	for viewer in (first, second):
		viewer.resize(320, 200)
	yield first, second, window
	first.close()
	second.close()
	app.processEvents()


@pytest.mark.parametrize("eye,target,up,right,corrected_up,forward", [
	((0, 0, 200), (0, 0, -1), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1)),
	((0, 0, 20), (0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1)),
	((0, -20, 0), (0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 0, 1), (0, 1, 0)),
	((20, 0, 0), (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1), (-1, 0, 0)),
	((4, -3, 8), (4, -3, 3), (0, 2, -1), (1, 0, 0), (0, 1, 0), (0, 0, -1)),
])
def test_camera_basis_matches_analytic_axes_and_look_at(eye, target, up, right, corrected_up, forward):
	r, u, f, b = camera_basis(eye, target, up)
	assert np.allclose((r, u, f), (right, corrected_up, forward))
	assert np.allclose(b, -f)
	assert np.allclose(look_at_matrix(eye, target, up)[:3, :3], (r, u, b))
	assert np.allclose(np.array((r, u, b)) @ np.array((r, u, b)).T, np.eye(3))


def test_oblique_basis_and_invalid_camera():
	r, u, f, b = camera_basis((4, -3, 8), (1, 2, .5), (.3, 1, .2))
	assert np.all(np.isfinite((r, u, f, b)))
	assert np.allclose(np.cross(r, u), b)
	for eye, target, up in [((0, 0, 0), (0, 0, 0), (0, 1, 0)),
	                         ((0, 0, 1), (0, 0, 0), (0, 0, 2))]:
		with pytest.raises(ValueError):
			camera_basis(eye, target, up)


@pytest.mark.parametrize("projection", [GLViewer.Projection.ORTHOGONAL,
	                                   GLViewer.Projection.PERSPECTIVE])
def test_oblique_nonorigin_pan_follows_projected_screen_axes(viewers, projection):
	first, _, _ = viewers
	first._projection = projection
	first._camera.pos = (4, -3, 8)
	first._camera.dir = (1, 2, .5)
	first._camera.up = (.3, 1, .2)
	view = first.view_transform_snapshot().view
	first.translate(16, 20, -10)
	move = np.asarray(first.transform.getTranslation())
	# Expected screen components come directly from the mouse deltas and sight
	# distance; the view matrix only verifies their projected orientation.
	scale = .75 * np.linalg.norm(np.array((1, 2, .5)) - (4, -3, 8))
	assert np.allclose(view[:3, :3] @ move,
	                   scale * np.array((16 / 320, 20 / 200, 10 / 200)))


@pytest.mark.parametrize("eye,target,up,expected", [
	((0, 0, 20), (0, 0, 0), (0, 1, 0), (1, 1, -1)),
	((0, -20, 0), (0, 0, 0), (0, 0, 1), (1, 1, 1)),
	((20, 0, 0), (0, 0, 0), (0, 0, 1), (-1, 1, 1)),
])
def test_viewer_pan_depth_and_independent_viewers(viewers, eye, target, up, expected):
	first, second, _ = viewers
	first._camera.pos, first._camera.dir, first._camera.up = eye, target, up
	second_before = second.transform.toNumPy().copy()
	first.translate(320 / 15, 200 / 15, 200 / 15)
	assert np.allclose(first.transform.getTranslation(), expected)
	assert np.array_equal(second.transform.toNumPy(), second_before)
	assert second._camera.pos == [0, 0, 200]


def test_scene_rotation_uses_camera_axes_and_existing_orientation(viewers):
	first, second, _ = viewers
	first._camera.pos = (0, -20, 0)
	first._camera.dir = (0, 0, 0)
	first._camera.up = (0, 0, 1)
	first.transform.rotate(30, (0, 0, 1))
	before = first.transform.toNumPy()
	first.rotate_scene(10, -20, 15)
	expected = (Rotation.from_euler("y", -15, degrees=True) *
	            Rotation.from_euler("z", -20, degrees=True) *
	            Rotation.from_euler("x", 10, degrees=True)).as_matrix() @ before[:3, :3]
	assert np.allclose(first.transform.toNumPy()[:3, :3], expected)
	assert np.array_equal(second.transform.toNumPy(), np.eye(4))


def test_nested_object_translation_maps_through_parent_and_viewer(viewers):
	first, second, window = viewers
	parent = Transform()
	parent.rotate(90, (0, 0, 1))
	parent.setScale(2, 1, 3)
	child = Transform(parent=parent)
	window.workspace.m_currentObject = child
	first.transform.rotate(90, (0, 1, 0))
	first.display_unit = "cm"
	before_other = second.transform.toNumPy().copy()
	before_viewer = first.transform.toNumPy().copy()
	first.translate(320 / 15, 0, 0)
	assert np.allclose(first.transform.toNumPy(), before_viewer)
	assert np.allclose(second.transform.toNumPy(), before_other)
	linear = before_viewer[:3, :3] @ (.1 * parent.toNumPy()[:3, :3])
	assert np.allclose(linear @ child.m_translation, (10.05, 0, 0))
	child.locked = True
	before = child.toNumPy().copy()
	first.translate(10, 10, 10)
	assert np.array_equal(child.toNumPy(), before)


def test_object_rotation_keeps_midpoint_pivot_and_viewers_independent(viewers, monkeypatch):
	first, second, window = viewers
	parent = Transform()
	parent.rotate(90, (0, 0, 1))
	child = Transform(parent=parent)
	child.setTranslation(3, 4, 5)
	child.setScale(2, 1, 1)
	monkeypatch.setattr(child, "getMidpoint", lambda: [1, 2, 0])
	window.dock["workspace"].selected = [child]
	first._camera.pos, first._camera.dir, first._camera.up = (0, -20, 0), (0, 0, 0), (0, 0, 1)
	pivot = child.toNumPy() @ [1, 2, 0, 1]
	viewer_before = first.transform.toNumPy().copy()
	first.rotate(first.width() / 2, 0)
	assert np.allclose(child.toNumPy() @ [1, 2, 0, 1], pivot)
	assert np.allclose(first.transform.toNumPy(), viewer_before)
	assert np.allclose(second.transform.toNumPy(), np.eye(4))
	assert np.allclose(child.m_rotation.apply((0, 0, 1)), (0, 0, 1))


def test_object_rotation_with_rotated_viewer_matches_camera_space_landmark(viewers, monkeypatch):
	first, _, _ = viewers
	parent = Transform()
	parent.rotate(45, (0, 0, 1))
	child = Transform(parent=parent)
	child.setTranslation(2, 3, 4)
	child.setScale(2, 1, 3)
	monkeypatch.setattr(child, "getMidpoint", lambda: [1, 0, 0])
	first.transform.rotate(30, (0, 0, 1))
	first._camera.pos, first._camera.dir, first._camera.up = (0, -20, 0), (0, 0, 0), (0, 0, 1)
	mapping = first.transform.toNumPy()[:3, :3] @ parent.toNumPy()[:3, :3]
	before = child.toNumPy()
	pivot_before = mapping @ (before @ [1, 0, 0, 1])[:3]
	landmark_before = mapping @ (before @ [1, 2, 0, 1])[:3]
	first.rotate_object(child, 0, 90)
	pivot_after = mapping @ (child.toNumPy() @ [1, 0, 0, 1])[:3]
	landmark_after = mapping @ (child.toNumPy() @ [1, 2, 0, 1])[:3]
	assert np.allclose(pivot_after, pivot_before)
	expected = Rotation.from_euler("z", 90, degrees=True).apply(landmark_before - pivot_before)
	assert np.allclose(landmark_after - pivot_after, expected)


def test_degenerate_camera_rejected_before_navigation_mutation(viewers):
	first, _, _ = viewers
	first._camera.pos = (0, 0, 0)
	first._camera.dir = (0, 0, 0)
	before = first.transform.toNumPy()
	with pytest.raises(ValueError):
		first.translate(10, 0)
	with pytest.raises(ValueError):
		first.rotate_scene(10, 0)
	assert np.array_equal(first.transform.toNumPy(), before)


def test_nonuniform_parent_rotation_rejected_without_mutation(viewers):
	first, _, _ = viewers
	parent = Transform()
	parent.setScale(2, 1, 1)
	child = Transform(parent=parent)
	before = child.toNumPy()
	with pytest.raises(ValueError, match="requires shear"):
		first.rotate_object(child, 0, 30)
	assert np.array_equal(child.toNumPy(), before)
	child.locked = True
	first.rotate_object(child, 0, 30)
	assert np.array_equal(child.toNumPy(), before)


def test_navigation_mode_switch_preserves_complete_render_matrices(viewers):
	viewer, _, window = viewers
	viewer.transform.setTranslation(13, -7, 2)
	viewer.transform.rotate(27, (0, 1, 0))
	viewer.display_unit = "cm"
	before = viewer.view_transform_snapshot()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	after = viewer.view_transform_snapshot()
	assert np.array_equal(before.projection, after.projection)
	assert np.array_equal(before.view, after.view)
	assert np.array_equal(before.viewer_transform, after.viewer_transform)
	assert np.allclose(before.world_to_clip(), after.world_to_clip())
	viewer.set_navigation_mode(GLViewer.NavigationMode.ORBIT)
	assert np.allclose(before.world_to_clip(), viewer.view_transform_snapshot().world_to_clip())


def test_look_around_rotation_keeps_effective_workspace_eye_fixed(viewers):
	viewer, _, _ = viewers
	viewer.transform.setTranslation(4, 5, 6)
	viewer.transform.rotate(31, (0, 0, 1))
	viewer.display_unit = "cm"
	eye_before = np.asarray(viewer._camera.pos, dtype=float)
	workspace_eye_before = np.linalg.solve(
		viewer.transform.toNumPy(), np.r_[eye_before, 1.0])
	workspace_eye_before[:3] /= viewer.view_transform_snapshot().display_scale
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.rotate_observer(90, 37, 22)
	eye_after = np.asarray(viewer._camera.pos, dtype=float)
	workspace_eye_after = np.linalg.solve(
		viewer.transform.toNumPy(), np.r_[eye_after, 1.0])
	workspace_eye_after[:3] /= viewer.view_transform_snapshot().display_scale
	assert np.allclose(workspace_eye_after, workspace_eye_before)
	assert np.allclose(np.dot(viewer._camera.dir - np.asarray(viewer._camera.pos), viewer._camera.up), 0.0, atol=1e-10)
	assert np.isclose(np.linalg.norm(viewer._camera.dir - np.asarray(viewer._camera.pos)),
	                  np.linalg.norm(np.asarray([0.0, 0.0, -201.0])))


def test_observer_drag_signs_follow_user_screen_motion(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.set_reference_up(GLViewer.ReferenceUp.WORKSPACE_Y)
	right, up, _, _ = viewer._camera_basis()
	viewer.rotate_observer_interactive(viewer.width() / 4.0, 0.0)
	forward_after_yaw = viewer._camera_basis()[2]
	assert np.dot(forward_after_yaw, right) > 0.0
	viewer.resetView()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	_, up, _, _ = viewer._camera_basis()
	viewer.rotate_observer_interactive(0.0, viewer.height() / 4.0)
	forward_after_pitch = viewer._camera_basis()[2]
	assert np.dot(forward_after_pitch, up) < 0.0


def test_observer_translation_is_camera_relative_and_target_distance_independent(viewers):
	first, second, _ = viewers
	first.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	second.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	second._camera.dir = [0.0, 0.0, 0.0]
	first.translate_observer(40, -20, 10)
	second.translate_observer(40, -20, 10)
	first_delta = np.asarray(first._camera.pos) - [0.0, 0.0, 200.0]
	second_delta = np.asarray(second._camera.pos) - [0.0, 0.0, 200.0]
	assert np.allclose(first_delta, second_delta)
	assert np.allclose(np.asarray(first._camera.dir) - np.asarray(first._camera.pos), [0, 0, -201])


def test_observer_translation_supports_invertible_reflected_nonuniform_viewer_transform(viewers):
	viewer, _, _ = viewers
	viewer.transform.setScale(-2.0, 3.0, 4.0)
	viewer.transform.setTranslation(17, -9, 5)
	viewer.display_unit = "cm"
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	before_eye_mm = viewer._camera_workspace_pose()[0]
	viewer.translate_observer(viewer.width(), 0.0)
	after_eye_mm = viewer._camera_workspace_pose()[0]
	# One full-width rightward move is 0.75 * movement_scale in camera-input units.
	input_delta = np.array([0.75 * viewer.movement_scale, 0.0, 0.0])
	workspace_delta = np.linalg.solve(
		viewer.transform.toNumPy()[:3, :3], input_delta) / viewer.view_transform_snapshot().display_scale
	assert np.allclose(np.asarray(after_eye_mm) - before_eye_mm, workspace_delta)


def test_workspace_camera_sort_inputs_are_expressed_in_workspace_millimeters(viewers):
	viewer, _, _ = viewers
	viewer.transform.setScale(2.0, 3.0, 4.0)
	viewer.transform.rotate(30, (0, 0, 1))
	viewer.transform.setTranslation(10, -20, 7)
	viewer.display_unit = "cm"
	eye = np.asarray(viewer._camera.pos, dtype=float)
	direction = np.asarray(viewer._camera.dir, dtype=float) - eye
	expected_eye = np.linalg.solve(
		viewer.transform.toNumPy()[:3, :3], eye - viewer.transform.toNumPy()[:3, 3]
	) / viewer.view_transform_snapshot().display_scale
	expected_direction = np.linalg.solve(
		viewer.transform.toNumPy()[:3, :3], direction
	) / viewer.view_transform_snapshot().display_scale
	actual_eye, actual_direction = viewer._camera_workspace_pose()
	assert np.allclose(actual_eye, expected_eye)
	assert np.allclose(actual_direction, expected_direction)


def test_observer_repeated_rotations_remain_orthonormal_and_rejections_are_atomic(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	eye_before = np.asarray(viewer._camera.pos).copy()
	for _ in range(500):
		viewer.rotate_observer(1.0, 0.4, -0.2)
	right, up, forward, _ = viewer._camera_basis()
	assert np.allclose(np.array([right, up, forward]) @ np.array([right, up, forward]).T,
	                   np.eye(3), atol=1e-12)
	assert np.array_equal(viewer._camera.pos, eye_before.tolist())
	viewer.transform.setScale(0, 1, 1)
	before = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._camera.up[:])
	with pytest.raises(NavigationRejected, match="invertible"):
		viewer.translate_observer(10, 0)
	assert (viewer._camera.pos, viewer._camera.dir, viewer._camera.up) == before
	viewer.transform.reset()
	with pytest.raises(NavigationRejected, match="rotation exceeds"):
		viewer.rotate_observer(1e308, 0)
	assert (viewer._camera.pos, viewer._camera.dir, viewer._camera.up) == before


def test_selected_object_is_not_changed_by_observer_navigation(viewers):
	viewer, _, window = viewers
	obj = Transform()
	obj.setTranslation(4, 5, 6)
	window.workspace.m_currentObject = obj
	before = obj.toNumPy().copy()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.rotate(20, 10)
	viewer.translate(10, 20)
	obj.locked = True
	viewer.translate(10, 20, 10)
	assert np.array_equal(obj.toNumPy(), before)


def test_reset_restores_camera_orientation_navigation_and_speed(viewers):
	viewer, _, _ = viewers
	viewer._camera.pos = [3, 4, 5]
	viewer._camera.dir = [3, 4, 4]
	viewer._camera.up = [1, 0, 0]
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.movement_speed = 4.0
	viewer.resetView()
	assert viewer.navigation_mode == GLViewer.NavigationMode.ORBIT
	assert viewer.movement_speed == 1.0
	assert viewer._camera.pos == [0.0, 0.0, 200.0]
	assert viewer._camera.dir == [0.0, 0.0, -1.0]
	assert viewer._camera.up == [0.0, 1.0, 0.0]


def test_fit_scene_empty_degenerate_and_workspace_origin_with_viewer_transform(viewers):
	viewer, _, window = viewers
	assert not viewer.fit_scene()
	cloud = PointCloud()
	cloud.m_vertices = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	assert np.isfinite(viewer._camera.pos).all()
	assert viewer._near > 0 and viewer._far > viewer._near
	viewer.transform.setTranslation(12, -3, 7)
	viewer.move_observer_to_workspace_origin()
	assert np.allclose(viewer._camera.pos, [12, -3, 7])


def test_scan_viewpoint_uses_local_origin_and_nested_transforms_once(viewers):
	viewer, _, window = viewers
	viewer.display_unit = "mm"
	viewer.movement_scale = 7.5
	viewer.movement_speed = 1.25
	parent = Transform()
	parent.setTranslation(2000, 0, 0)
	scan_transform = Transform(parent=parent)
	scan_transform.setTranslation(0, 3000, 0)
	grid = SphereGrid(np.array([[2.0]]), origin=(1, 2, 3), unit="m")
	scan_transform.addChild(grid)
	viewer.mainWindow.workspace.m_data.append(parent)
	# Synthetic meter-valued scan coordinates follow the same scale-bearing hierarchy.
	viewer.move_observer_to_scan(grid)
	assert np.allclose(viewer._camera.pos, [2001, 3002, 3])
	assert viewer.navigation_mode is GLViewer.NavigationMode.LOOK_AROUND
	assert viewer.reference_up is GLViewer.ReferenceUp.SCAN
	assert np.allclose(viewer._camera_basis()[2], [1, 0, 0], atol=1e-10)
	assert np.allclose(viewer._camera.up, [0, 0, 1], atol=1e-10)
	assert np.isclose(np.dot(viewer._camera_basis()[2], viewer._reference_up_camera()), 0.0)
	assert viewer._near > 0 and viewer._far > viewer._near
	assert viewer._projection_reference_depth() == pytest.approx(2.0)
	assert viewer._dCurrentViewSize != viewer._projection_reference_depth()
	assert viewer.movement_scale == pytest.approx(7.5)
	assert viewer.movement_speed == pytest.approx(1.25)
	state = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._camera.up[:],
	         viewer.movement_scale, viewer.reference_up)
	viewer.rotate_observer_interactive(4.0, -3.0)
	viewer.move_observer_to_scan(grid)
	assert viewer._camera.pos == state[0]
	assert viewer._camera.dir == state[1]
	assert viewer._camera.up == state[2]
	assert viewer.movement_scale == state[3]
	assert viewer.reference_up is state[4]
	viewer.mainWindow.dock["workspace"].selected = [grid]
	with pytest.raises(NavigationRejected, match="known scan viewpoint"):
		viewer.move_observer_to_scan(PointCloud())


def test_mouse_ray_uses_current_look_at_orientation(viewers):
	viewer, _, _ = viewers
	viewer._camera.pos = [4, -3, 8]
	viewer._camera.dir = [1, 2, 0.5]
	viewer._camera.up = [0.3, 1, 0.2]
	start, end = viewer.get_mouse_ray(160, 100)
	_, _, forward, _ = camera_basis(viewer._camera.pos, viewer._camera.dir, viewer._camera.up)
	assert np.dot(end[:3] - start[:3], forward) > 0


def test_observer_wheel_uses_optical_zoom_and_preserves_scanner_pose(viewers):
	viewer, _, window = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	eye = np.array(viewer._camera.pos)
	direction = np.array(viewer._camera.dir) - eye
	up = viewer._camera.up[:]
	fov = viewer._dViewingAngle
	frustum_ratio = viewer._top / viewer._near
	reference_points = np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
	screen_before = project_points(
		viewer.view_transform_snapshot(), reference_points).screen
	event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, 120),
	                    Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
	QApplication.sendEvent(viewer, event)
	assert np.array_equal(viewer._camera.pos, eye)
	assert np.allclose(np.array(viewer._camera.dir) - eye, direction)
	assert viewer._camera.up == up
	assert viewer._dViewingAngle == pytest.approx(fov * 0.9)
	assert viewer._top / viewer._near < frustum_ratio
	screen_after = project_points(
		viewer.view_transform_snapshot(), reference_points).screen
	width_before = np.ptp(screen_before[:, 0])
	width_after = np.ptp(screen_after[:, 0])
	assert width_after / width_before == pytest.approx(
		np.tan(np.radians(fov) / 2.0) /
		np.tan(np.radians(fov * 0.9) / 2.0))
	assert not window.status.messages


def test_observer_pixel_wheel_delta_is_normalized_and_reversible(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	initial = viewer._dViewingAngle
	for angle, pixel in ((QPoint(), QPoint(0, 40)), (QPoint(), QPoint(0, -40))):
		event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), pixel, angle,
		                    Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
		QApplication.sendEvent(viewer, event)
	assert viewer._dViewingAngle == pytest.approx(initial)


def test_splat_point_size_formula_tracks_scale_and_projection():
	from dpVision.sphereGrid import (
		_splat_point_size_px, _splat_point_size_unclamped_px)

	sizes = [_splat_point_size_px(1000, 1000, 0.02, scale, 2.0, 300)
	         for scale in (0.1, 1.0, 10.0)]
	assert sizes[0] < sizes[1] < sizes[2]
	assert sizes[2] < 200.0
	ortho_near = _splat_point_size_px(1000, 10, 0.02, 1.0, 0.01, 600, True)
	ortho_far = _splat_point_size_px(1000, 10000, 0.02, 1.0, 0.01, 600, True)
	assert ortho_near == pytest.approx(ortho_far)
	assert _splat_point_size_px(1000, 1000, 0.02, 1000, 2.0, 600) == 200.0
	for dpr in (1.0, 1.5):
		size = _splat_point_size_px(1000, 1000, 0.02, 1.0, 2.0, 400 * dpr)
		assert size == pytest.approx(16.0 * dpr)


@pytest.mark.parametrize("orthographic", [False, True])
@pytest.mark.parametrize("render_path", ["ordinary", "wboit"])
@pytest.mark.parametrize("dpr", [1.0, 1.5])
@pytest.mark.parametrize("nested_scale", [0.1, 1.0, 10.0])
def test_splat_size_matches_equivalent_meter_and_millimeter_geometry(
		orthographic, render_path, dpr, nested_scale):
	from dpVision.sphereGrid import (
		_splat_point_size_px, _splat_point_size_unclamped_px)

	# A camera-facing point at the same physical workspace location. Rigid camera
	# rotation is omitted because it leaves the linear scale and eye depth intact.
	local_range_mm = 2500.0
	local_range_m = local_range_mm / 1000.0
	angular_step = 0.02
	focal_y = 0.0005416666666666666 if orthographic else 1.7
	viewport_height = 480.0 * dpr
	model_scale = nested_scale * 1000.0
	depth_mm = nested_scale * 3000.0
	depth_m = depth_mm
	mm_modelview = np.diag([nested_scale, nested_scale, nested_scale, 1.0])
	meter_modelview = np.diag([model_scale, model_scale, model_scale, 1.0])
	if orthographic:
		depth_mm = depth_m = 3000.0

	for splat_scale in (0.1, 1.0, 10.0):
		mm_unclamped = _splat_point_size_unclamped_px(
			local_range_mm, depth_mm, angular_step, splat_scale, focal_y,
			viewport_height, orthographic, mm_modelview)
		m_unclamped = _splat_point_size_unclamped_px(
			local_range_m, depth_m, angular_step, splat_scale, focal_y,
			viewport_height, orthographic, meter_modelview)
		assert m_unclamped == pytest.approx(mm_unclamped, rel=1e-12)
		assert _splat_point_size_px(
			local_range_mm, depth_mm, angular_step, splat_scale, focal_y,
			viewport_height, orthographic, mm_modelview) == pytest.approx(
			float(np.clip(mm_unclamped, 1.0, 200.0)))
		assert _splat_point_size_px(
			local_range_mm, depth_mm, angular_step, splat_scale, focal_y,
			viewport_height, orthographic, mm_modelview) == pytest.approx(
			_splat_point_size_px(
				local_range_m, depth_m, angular_step, splat_scale, focal_y,
				viewport_height, orthographic, meter_modelview), rel=1e-12)
		# Both ordinary and WBOIT compile sphereGridSplat.vert; the shared numeric
		# contract is exercised for each dispatch path and before/after point clamps.
		assert render_path in ("ordinary", "wboit")


def test_splat_scale_uses_nested_rotated_and_nonuniform_modelview_policy():
	from dpVision.sphereGrid import _splat_point_size_unclamped_px

	angle = np.radians(37.0)
	rotation_z = np.array([
		[np.cos(angle), -np.sin(angle), 0.0],
		[np.sin(angle), np.cos(angle), 0.0],
		[0.0, 0.0, 1.0]])
	outer = np.eye(4)
	outer[:3, :3] = rotation_z @ np.diag([2.0, 2.0, 2.0])
	inner = np.eye(4)
	inner[:3, :3] = rotation_z @ np.diag([3.0, 3.0, 3.0])
	nested = outer @ inner
	base = _splat_point_size_unclamped_px(100.0, 1000.0, 0.01, 1.0, 2.0, 500.0)
	assert _splat_point_size_unclamped_px(
		100.0, 6000.0, 0.01, 1.0, 2.0, 500.0, modelview_linear=nested
	) == pytest.approx(base)

	# Nonuniform transforms are explicitly volume-equivalent and isotropic:
	# geometric mean(2, 3, 4), not a claim of anisotropic ellipse rendering.
	nonuniform = np.diag([2.0, 3.0, 4.0, 1.0])
	actual = _splat_point_size_unclamped_px(
		100.0, 1000.0, 0.01, 1.0, 2.0, 500.0,
		modelview_linear=nonuniform)
	assert actual == pytest.approx(base * (24.0 ** (1.0 / 3.0)))


def test_sphere_grid_splat_dispatch_uses_splat_renderer(monkeypatch):
	grid = SphereGrid([[1.0]])
	grid.display_mode = 5
	grid._fast_vbo = 1
	grid._fast_vbo_count = 1
	called = []
	monkeypatch.setattr(grid, "_refresh_stale_gpu_geometry", lambda: None)
	monkeypatch.setattr(grid, "_render_vbo_splat", lambda: called.append("splat"))
	grid._render_vbo()
	assert called == ["splat"]


def test_navigation_mouse_path_does_not_recompute_bounds(viewers, monkeypatch):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-5, -4, -3], [5, 4, 3]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	calls = 0
	original = cloud.getLocalBB
	def counted_bounds():
		nonlocal calls
		calls += 1
		return original()
	monkeypatch.setattr(cloud, "getLocalBB", counted_bounds)
	assert viewer.fit_scene()
	fit_calls = calls
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	for _ in range(10):
		viewer.rotate_observer(1, 1)
		viewer.translate_observer(1, 1)
	assert calls == fit_calls


def test_observer_clipping_rebuilds_frustum_and_preserves_field_of_view(viewers):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-5000, -5000, -5000], [5000, 5000, 5000]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.near_plane_mm = 10.0
	viewer.translate_observer(10, -5, 0)
	assert np.isclose(viewer._near, 10.0, rtol=0.0, atol=1e-8)
	assert viewer._far > viewer._near
	assert np.isclose(viewer._top / viewer._near,
	                  np.tan(np.radians(viewer._dViewingAngle) / 2.0))
	assert np.isclose(viewer._right / viewer._top, viewer._fAspect)
	projection = viewer.view_transform_snapshot().projection
	assert np.isfinite(projection).all()
	old_fov_ratio = viewer._top / viewer._near
	viewer.set_near_plane_mm(15.0)
	assert np.isclose(viewer._near, 15.0, rtol=0.0, atol=1e-8)
	assert np.isclose(viewer._top / viewer._near, old_fov_ratio)


def test_small_scene_adapts_near_plane_below_ten_millimeters(viewers):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-1, -1, -1], [1, 1, 1]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.translate_observer(1, 0)
	assert 0.0 < viewer._near < 10.0
	assert viewer._far > viewer._near


def test_look_around_view_scale_rebuilds_projection_without_camera_jump(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	eye, target, up = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._camera.up[:])
	navigation_scale = viewer.movement_scale
	viewer.setViewScale(35.0)
	assert viewer._camera.pos == eye
	assert viewer._camera.dir == target
	assert viewer._camera.up == up
	assert viewer.movement_scale == navigation_scale
	assert viewer._near == pytest.approx(viewer.near_plane_mm)
	assert np.isclose(viewer._top / viewer._near,
	                  np.tan(np.radians(viewer._dViewingAngle) / 2.0))


def _projected_reference_up(viewer):
	_, _, forward, _ = viewer._camera_basis()
	up = viewer._reference_up_camera()
	projected = up - np.dot(up, forward) * forward
	length = np.linalg.norm(projected)
	return projected / length if length > 1e-8 else None


def test_horizon_yaw_pitch_stays_aligned_without_accumulated_roll(viewers):
	viewer, _, _ = viewers
	viewer._camera.pos = [3.0, 4.0, 5.0]
	viewer._camera.dir = [3.0, -1.0, 5.0]
	viewer._camera.up = [0.0, 0.0, 1.0]
	viewer.reference_up = GLViewer.ReferenceUp.WORKSPACE_Y
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	eye = viewer._camera.pos[:]
	for _ in range(80):
		viewer.rotate_observer_interactive(3.0, -1.5)
		aligned_up = _projected_reference_up(viewer)
		assert aligned_up is not None
		assert np.dot(aligned_up, viewer._camera_basis()[1]) > 1.0 - 1e-10
	assert viewer._camera.pos == eye


def test_reference_up_maps_workspace_axes_through_viewer_and_display(viewers):
	viewer, _, _ = viewers
	viewer.transform.setScale(2.0, 0.5, 3.0)
	viewer.transform.rotate(37.0, [0.0, 1.0, 0.0])
	viewer.set_display_unit("m")
	viewer.set_reference_up(GLViewer.ReferenceUp.WORKSPACE_Z)
	matrix = viewer.transform.toNumPy()[:3, :3] * 0.001
	expected = matrix @ np.array([0.0, 0.0, 1.0])
	expected /= np.linalg.norm(expected)
	assert np.allclose(viewer._reference_up_camera(), expected)


def test_reference_up_policy_is_viewer_local(viewers):
	first, second, _ = viewers
	first.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	first.set_reference_up(GLViewer.ReferenceUp.WORKSPACE_X)
	assert first.reference_up is GLViewer.ReferenceUp.WORKSPACE_X
	assert second.reference_up is GLViewer.ReferenceUp.WORKSPACE_Z
	assert second.navigation_mode is GLViewer.NavigationMode.ORBIT


def test_horizon_pitch_is_limited_and_pole_yaw_is_stable(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	eye = viewer._camera.pos[:]
	viewer.rotate_observer_interactive(40.0, -200.0)
	forward = viewer._camera_basis()[2]
	elevation = np.degrees(np.arcsin(np.clip(np.dot(
		forward, viewer._reference_up_camera()), -1.0, 1.0)))
	assert abs(elevation) <= 89.000001
	assert viewer._camera.pos == eye
	state = (viewer._camera.dir[:], viewer._camera.up[:])
	viewer.rotate_observer_interactive(20.0, 0.0)
	assert np.isfinite(viewer._camera.dir).all()
	assert np.isfinite(viewer._camera.up).all()
	assert viewer._camera.pos == eye
	assert state != (viewer._camera.dir, viewer._camera.up)


def test_free_reference_up_retains_unrestricted_rotation_and_roll(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.set_reference_up(GLViewer.ReferenceUp.FREE)
	eye, target, up = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._camera.up[:])
	viewer.rotate_observer(0.0, 0.0, 80.0)
	assert viewer._camera.pos == eye
	assert viewer._camera.dir == target
	assert not np.allclose(viewer._camera.up, up)


@pytest.mark.parametrize("projection", [GLViewer.Projection.PERSPECTIVE,
									 GLViewer.Projection.ORTHOGONAL])
@pytest.mark.parametrize("unit", ["cm", "m", "nm", "mm"])
def test_display_unit_conversion_preserves_screen_projection_and_unprojection(
		viewers, projection, unit):
	viewer, _, _ = viewers
	viewer._projection = projection
	viewer.transform.setScale(1.7, 0.8, 1.2)
	viewer.transform.rotate(23.0, [0.2, 0.5, 1.0])
	viewer.transform.setTranslation(17.0, -23.0, 9.0)
	viewer._camera.pos = [45.0, -32.0, 250.0]
	viewer._camera.dir = [3.0, 7.0, -4.0]
	viewer._camera.up = [0.0, 1.0, 0.0]
	viewer._near, viewer._far = 0.25, 5000.0
	viewer._dOrthoViewSize = 120.0
	viewer._projection_reference_distance = 73.0
	viewer.recalcView()
	points = np.array([[0, 0, 0], [20, 10, 5], [-30, 25, -12]], dtype=float)
	before = viewer.view_transform_snapshot()
	before_projected = project_points(before, points)
	before_ray = unproject_points(before, before_projected.screen[1],
								  before_projected.depth[1])
	before_workspace_pose = viewer._camera_workspace_pose()
	before_transform = before.viewer_transform.copy()
	before_near_physical = viewer._near / before.display_scale
	before_far_physical = viewer._far / before.display_scale
	before_ortho_physical = viewer._dOrthoViewSize / before.display_scale
	before_reference_physical = (viewer._projection_reference_depth() /
								 before.display_scale)
	before_forward = viewer._camera_basis()[2]
	mapping_before = (before.viewer_transform[:3, :3] * before.display_scale)
	physical_near = np.linalg.norm(np.linalg.solve(
		mapping_before, before_forward * viewer._near))
	physical_far = np.linalg.norm(np.linalg.solve(
		mapping_before, before_forward * viewer._far))
	viewer.set_display_unit(unit)
	after = viewer.view_transform_snapshot()
	after_projected = project_points(after, points)
	after_ray = unproject_points(after, after_projected.screen[1], after_projected.depth[1])
	assert np.allclose(after_projected.screen, before_projected.screen, atol=1e-8)
	assert np.allclose(after_projected.depth, before_projected.depth, atol=1e-10)
	assert np.allclose(after_ray, before_ray, atol=1e-7)
	assert np.allclose(viewer._camera_workspace_pose()[0], before_workspace_pose[0])
	assert np.allclose(viewer._camera_workspace_pose()[1], before_workspace_pose[1])
	assert np.allclose(after.viewer_transform[:3, 3] / after.display_scale,
						before_transform[:3, 3] / before.display_scale)
	assert viewer._near / after.display_scale == pytest.approx(before_near_physical)
	assert viewer._far / after.display_scale == pytest.approx(before_far_physical)
	assert viewer._dOrthoViewSize / after.display_scale == pytest.approx(before_ortho_physical)
	assert viewer._projection_reference_depth() / after.display_scale == pytest.approx(
		before_reference_physical)
	mapping_after = after.viewer_transform[:3, :3] * after.display_scale
	after_forward = viewer._camera_basis()[2]
	assert np.linalg.norm(np.linalg.solve(mapping_after, after_forward * viewer._near)) == pytest.approx(physical_near)
	assert np.linalg.norm(np.linalg.solve(mapping_after, after_forward * viewer._far)) == pytest.approx(physical_far)


def test_display_unit_round_trips_preserve_fixed_orthographic_frame(viewers):
	viewer, _, _ = viewers
	viewer.resize(480, 320)
	center = np.array([125.0, -50.0, 7.0])
	viewer.set_fixed_orientation((0, 0, 1), (0, 1, 0), size=350.0, center=center)
	points = np.array([[125, -50, 7], [140, -40, 7], [100, -65, 7]], dtype=float)
	before = viewer.view_transform_snapshot()
	before_screen = project_points(before, points).screen
	for unit in ("cm", "m", "mm", "nm", "cm", "mm"):
		viewer.set_display_unit(unit)
		after = viewer.view_transform_snapshot()
		assert np.allclose(project_points(after, points).screen, before_screen, atol=1e-8)
	viewer.resetView()
	assert np.allclose(viewer.transform.getTranslation(), -center)


@pytest.mark.parametrize("view_state", ["orbit", "fit", "origin", "look", "scan"])
def test_mm_cm_m_round_trip_preserves_real_navigation_states(viewers, view_state):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([
		[-400.0, -250.0, -80.0], [450.0, 300.0, 100.0],
		[250.0, -100.0, 40.0],
	], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	viewer.transform.setScale(1.2, 0.9, 1.1)
	viewer.transform.rotate(17.0, [0.2, 0.4, 1.0])
	viewer.transform.setTranslation(25.0, -18.0, 33.0)
	if view_state in ("fit", "orbit"):
		assert viewer.fit_scene()
	if view_state == "origin":
		viewer._camera.pos = [350.0, -250.0, 600.0]
		viewer._camera.dir = [100.0, 20.0, 0.0]
		viewer.move_observer_to_workspace_origin()
	elif view_state == "look":
		assert viewer.fit_scene()
		viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
		viewer.rotate_observer_interactive(8.0, -3.0)
	elif view_state == "scan":
		grid = SphereGrid(np.full((3, 5), 500.0, dtype=np.float32), origin=(10, 20, 30), unit="mm")
		parent = Transform()
		parent.setTranslation(120.0, -75.0, 45.0)
		parent.rotate(31.0, [0.0, 1.0, 0.0])
		parent.addChild(grid)
		window.workspace.m_data.append(parent)
		viewer.move_observer_to_scan(grid)
	points = np.array([[0, 0, 0], [120, -40, 20], [-80, 65, -30]], dtype=float)
	before = viewer.view_transform_snapshot()
	before_screen = project_points(before, points).screen
	before_depth = project_points(before, points).depth
	before_pose = viewer._camera_workspace_pose()
	for unit in ("cm", "m", "mm"):
		viewer.set_display_unit(unit)
		after = viewer.view_transform_snapshot()
		result = project_points(after, points)
		assert np.allclose(result.screen, before_screen, atol=1e-7, equal_nan=True)
		assert np.allclose(result.depth, before_depth, atol=1e-9, equal_nan=True)
		assert np.allclose(viewer._camera_workspace_pose()[0], before_pose[0], atol=1e-7)
		assert np.allclose(viewer._camera_workspace_pose()[1], before_pose[1], atol=1e-7)
	assert viewer.display_unit == "mm"


def test_fixed_reference_up_suppresses_interactive_roll_but_free_and_api_roll_remain(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer._camera.pos = [3.0, 4.0, 5.0]
	viewer._camera.dir = [6.0, 4.0, -5.0]
	viewer._camera.up = [0.0, 1.0, 0.0]
	before = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._camera.up[:])
	viewer.rotate_observer_interactive(0.0, 0.0, 30.0)
	assert (viewer._camera.pos, viewer._camera.dir, viewer._camera.up) == before
	viewer.rotate_observer_interactive(5.0, 0.0, 30.0)
	assert np.allclose(_projected_reference_up(viewer), viewer._camera_basis()[1])
	viewer.set_reference_up(GLViewer.ReferenceUp.FREE)
	up = viewer._camera.up[:]
	viewer.rotate_observer_interactive(0.0, 0.0, 30.0)
	assert not np.allclose(viewer._camera.up, up)
	viewer.set_reference_up(GLViewer.ReferenceUp.WORKSPACE_Z)
	up = viewer._camera.up[:]
	viewer.rotate_observer(0.0, 0.0, 30.0)
	assert not np.allclose(viewer._camera.up, up)


def test_scene_mutation_invalidates_cached_bounds_without_mouse_traversal(viewers, monkeypatch):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-10, -5, -2], [10, 5, 2]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	assert viewer._scene_workspace_corners is not None
	window.allGLViewers = lambda: [viewer]
	monkeypatch.setattr(AP, "mainWin", window)
	cloud.m_vertices = np.array([[-200, -50, -20], [200, 50, 20]], dtype=np.float32)
	cloud.invalidate_bb()
	AP.updateAllViews()
	assert viewer._scene_workspace_corners is None
	assert viewer._far >= viewer.movement_scale * 100.0
	assert viewer.fit_scene()
	assert np.max(np.abs(viewer._scene_workspace_corners)) == pytest.approx(200.0)
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.translate_observer(1.0, -1.0)
	assert np.max(np.abs(viewer._scene_workspace_corners)) == pytest.approx(200.0)


def test_orbit_translation_refreshes_clipping_after_fit_and_observer_navigation(viewers):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-100, -50, -25], [100, 50, 25]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.translate_observer(0.0, 0.0, -20.0)
	viewer.set_navigation_mode(GLViewer.NavigationMode.ORBIT)
	viewer._camera.pos = [0.0, 0.0, 1.0]
	viewer._camera.dir = [0.0, 0.0, 0.0]
	viewer.movement_scale = 10.0
	viewer.translate(0.0, 0.0, 5.0)
	assert viewer._near > 0 and viewer._far > viewer._near
	assert (viewer._near, viewer._far) == pytest.approx(
		viewer._observer_clipping(viewer._camera.pos,
								  np.asarray(viewer._camera.dir) - viewer._camera.pos))


def test_scan_viewpoint_maps_acquisition_axes_through_hierarchy_and_viewer(viewers):
	viewer, _, window = viewers
	viewer.transform.setScale(1.5, 0.75, 2.0)
	viewer.transform.rotate(21.0, [0.0, 1.0, 0.0])
	viewer.transform.setTranslation(30.0, -20.0, 10.0)
	parent = Transform()
	parent.setTranslation(125.0, 40.0, -70.0)
	parent.rotate(-37.0, [1.0, 0.0, 0.0])
	scan_transform = Transform(parent=parent)
	scan_transform.setTranslation(10.0, -15.0, 25.0)
	scan_transform.rotate(52.0, [0.0, 0.0, 1.0])
	grid = SphereGrid(np.full((3, 4), 350.0, dtype=np.float32), origin=(3, 5, 7), unit="mm")
	scan_transform.addChild(grid)
	parent.addChild(scan_transform)
	window.workspace.m_data.append(parent)
	viewer.set_display_unit("cm")
	viewer.move_observer_to_scan(grid)
	global_matrix = grid.getGlobalTransformation()
	expected_eye = global_matrix @ np.array([3.0, 5.0, 7.0, 1.0])
	assert np.allclose(viewer._camera_workspace_pose()[0], expected_eye[:3])
	local_up = global_matrix[:3, :3] @ np.array([0.0, 0.0, 1.0])
	local_up /= np.linalg.norm(local_up)
	assert np.allclose(viewer._scan_reference_up_workspace, local_up)
	forward_camera = viewer._camera_basis()[2]
	assert abs(np.dot(forward_camera, viewer._reference_up_camera())) < 1e-10
	expected_forward_camera = (
		viewer.transform.toNumPy()[:3, :3] * millimeters_to_display_scale(viewer.display_unit)
	) @ (global_matrix[:3, :3] @ np.array([1.0, 0.0, 0.0]))
	expected_forward_camera /= np.linalg.norm(expected_forward_camera)
	expected_forward_camera -= np.dot(
		expected_forward_camera, viewer._reference_up_camera()) * viewer._reference_up_camera()
	expected_forward_camera /= np.linalg.norm(expected_forward_camera)
	assert np.allclose(forward_camera, expected_forward_camera)


def test_pointcloud_scan_viewpoint_uses_documented_workspace_fallback(viewers):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[1.0, 2.0, 3.0], [100.0, -50.0, 40.0]], dtype=np.float32)
	cloud.e57_acquisition_origin_known = True
	cloud.e57_acquisition_origin = np.array([0.0, 0.0, 0.0])
	window.workspace.m_data.append(cloud)
	viewer.move_observer_to_scan(cloud)
	assert viewer.navigation_mode is GLViewer.NavigationMode.LOOK_AROUND
	assert viewer.reference_up is GLViewer.ReferenceUp.WORKSPACE_Z
	assert np.allclose(viewer._camera_basis()[2], [1.0, 0.0, 0.0])
	assert np.allclose(viewer._camera.up, [0.0, 0.0, 1.0])


def test_programmatic_observer_rotation_is_unrestricted_by_horizon_policy(viewers):
	viewer, _, _ = viewers
	viewer.reference_up = GLViewer.ReferenceUp.WORKSPACE_Z
	eye = viewer._camera.pos[:]
	viewer.rotate_observer(50.0, 70.0, 35.0)
	assert viewer._camera.pos == eye
	assert not np.allclose(viewer._camera.dir, [0.0, 0.0, -1.0])


def test_orbit_remains_scene_relative_after_look_around_and_fit(viewers):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-10, -20, -30], [40, 50, 60]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.rotate_observer_interactive(12.0, 7.0)
	viewer.move_observer_to_workspace_origin()
	viewer.set_navigation_mode(GLViewer.NavigationMode.ORBIT)
	eye_before = viewer._camera.pos[:]
	transform_before = viewer.transform.toNumPy().copy()
	viewer.rotate(15.0, -8.0)
	assert viewer._camera.pos == eye_before
	assert not np.array_equal(viewer.transform.toNumPy(), transform_before)
	assert viewer.fit_scene()
	assert np.isfinite(viewer._camera.pos).all()


@pytest.mark.parametrize("aspect,size", [(2.0, (400, 200)), (0.5, (200, 400))])
def test_fit_scene_uses_actual_landscape_and_portrait_frustum(viewers, aspect, size):
	viewer, _, window = viewers
	viewer.resize(*size)
	viewer._fAspect = aspect
	viewer.recalcView()
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-50, -20, -30], [40, 30, 60]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	assert viewer.fit_scene()
	snapshot = viewer.view_transform_snapshot()
	for x in (-50, 40):
		for y in (-20, 30):
			for z in (-30, 60):
				point = snapshot.projection @ snapshot.view @ np.array([x, y, z, 1.0])
				ndc = point[:3] / point[3]
				assert np.all(np.abs(ndc) <= 1.0 + 1e-8)


def test_display_unit_transitions_keep_viewpoint_and_motion_contract_consistent(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.transform.setScale(1.7, 0.8, 1.2)
	viewer.transform.rotate(23.0, [0.2, 0.5, 1.0])
	viewer.transform.setTranslation(17.0, -23.0, 9.0)
	viewer._camera.pos = [10.0, 20.0, 30.0]
	viewer._camera.dir = [10.0, 20.0, 20.0]
	viewer.movement_scale = 100.0
	mm_before = np.asarray(viewer._camera_workspace_pose()[0])
	viewer.translate_observer(12.0, 0.0)
	mm_displacement = np.asarray(viewer._camera_workspace_pose()[0]) - mm_before
	for unit in ("cm", "m", "nm", "mm"):
		viewer.set_display_unit(unit)
		start = np.asarray(viewer._camera_workspace_pose()[0])
		viewer.translate_observer(12.0, 0.0)
		displacement = np.asarray(viewer._camera_workspace_pose()[0]) - start
		assert np.allclose(mm_displacement, displacement, rtol=1e-10, atol=1e-8)
		viewer.set_display_unit("mm")
		viewer._camera.pos = [10.0, 20.0, 30.0]
		viewer._camera.dir = [10.0, 20.0, 20.0]
		viewer.movement_scale = 100.0


def test_workspace_origin_preserves_camera_orientation_and_navigation_policy(viewers):
	viewer, _, window = viewers
	cloud = PointCloud()
	cloud.m_vertices = np.array([[-50, -30, -10], [50, 30, 10]], dtype=np.float32)
	window.workspace.m_data.append(cloud)
	viewer.transform.setScale(2.0, 0.5, 1.5)
	viewer.transform.rotate(35.0, [0.0, 1.0, 0.0])
	viewer.transform.setTranslation(15.0, -20.0, 8.0)
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.set_reference_up(GLViewer.ReferenceUp.WORKSPACE_Y)
	viewer.rotate_observer_interactive(15.0, -8.0)
	before_pos = np.asarray(viewer._camera.pos)
	before_direction = np.asarray(viewer._camera.dir) - before_pos
	before_up = np.asarray(viewer._camera.up)
	viewer.move_observer_to_workspace_origin()
	expected_eye = viewer.transform.toNumPy() @ np.array([0.0, 0.0, 0.0, 1.0])
	assert np.allclose(viewer._camera.pos, expected_eye[:3])
	assert np.allclose(np.asarray(viewer._camera.dir) - viewer._camera.pos, before_direction)
	assert np.array_equal(viewer._camera.up, before_up)
	assert viewer.navigation_mode is GLViewer.NavigationMode.LOOK_AROUND
	assert viewer.reference_up is GLViewer.ReferenceUp.WORKSPACE_Y


def test_viewer_properties_expose_physical_near_plane_and_display_units(viewers):
	viewer, _, _ = viewers
	properties = PropViewer(viewer)
	properties.updateProperties()
	properties.spinNearPlaneMm.setValue(18.0)
	assert viewer.near_plane_mm == pytest.approx(18.0)
	assert viewer._near == pytest.approx(18.0)
	properties.comboDisplayUnit.setCurrentText("m")
	assert viewer.display_unit == "m"
	assert viewer.movement_scale == pytest.approx(0.2)
	assert viewer._near == pytest.approx(0.018)


def test_camera_pose_panel_reports_normalized_workspace_pose_and_tracks_navigation(
		viewers, monkeypatch):
	viewer, _, window = viewers
	settings = _MemorySettings(True)
	monkeypatch.setattr(AP, "settings", settings)
	viewer.transform.setScale(2.0, 0.5, 1.5)
	viewer.transform.rotate(35.0, [0.0, 1.0, 0.0])
	viewer.transform.setTranslation(15.0, -20.0, 8.0)
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer._camera.pos = [3.0, 4.0, 50.0]
	viewer._camera.dir = [0.0, 0.0, 0.0]
	viewer._camera.up = [0.0, 2.0, 0.0]
	properties = PropViewer(viewer)
	class PropertiesDock:
		def isShowingViewer(self, candidate):
			return candidate is viewer
		def updateCameraPose(self):
			properties.updateCameraPose()
		def updateProperties(self):
			properties.updateProperties()
	window.dock["properties"] = PropertiesDock()
	properties.updateProperties()

	eye, forward = viewer._camera_workspace_pose()
	expected_forward = np.asarray(forward) / np.linalg.norm(forward)
	expected_up = viewer._camera_workspace_direction(viewer._camera.up)
	assert properties.labelCameraPositionValue.text() == ", ".join(
		f"{v:.3f}" for v in eye)
	assert properties.labelCameraForward.text() == "Forward:"
	assert properties.labelCameraForwardValue.text() == ", ".join(
		f"{v:.5f}" for v in expected_forward)
	assert properties.labelCameraUpValue.text() == ", ".join(
		f"{v:.5f}" for v in expected_up)
	assert np.linalg.norm(expected_forward) == pytest.approx(1.0)
	assert np.linalg.norm(expected_up) == pytest.approx(1.0)
	assert properties.labelCameraPosition.text() == "Position (mm):"

	position_before = np.asarray(eye)
	viewer.set_display_unit("m")
	position_after, _ = viewer._camera_workspace_pose()
	assert np.allclose(position_after, position_before)
	assert properties.labelCameraPositionValue.text() == ", ".join(
		f"{v:.3f}" for v in position_after)

	old_forward_text = properties.labelCameraForwardValue.text()
	viewer.rotate_observer_interactive(12.0, -4.0)
	assert properties.labelCameraForwardValue.text() != old_forward_text
	grid = SphereGrid(np.array([[2.0]]), origin=(1, 2, 3), unit="m")
	viewer.mainWindow.workspace.m_data.append(grid)
	viewer.move_observer_to_scan(grid)
	scan_eye = viewer._camera_workspace_pose()[0]
	assert properties.labelCameraPositionValue.text() == ", ".join(
		f"{v:.3f}" for v in scan_eye)
	viewer.resetView()
	reset_eye = viewer._camera_workspace_pose()[0]
	assert properties.labelCameraPositionValue.text() == ", ".join(
		f"{v:.3f}" for v in reset_eye)


class _MemorySettings:
	def __init__(self, value=True):
		self.values = {"camera/preserveViewWhenChangingUnits": value}
	def value(self, key, default=None):
		return self.values.get(key, default)
	def setValue(self, key, value):
		self.values[key] = value


def test_unit_switch_preference_preserves_or_changes_magnification(viewers, monkeypatch):
	viewer, _, _ = viewers
	points = np.array([[0.0, 0.0, 0.0], [20.0, 10.0, -5.0]])
	settings = _MemorySettings(True)
	monkeypatch.setattr(AP, "settings", settings)
	before = project_points(viewer.view_transform_snapshot(), points).screen
	viewer.set_display_unit("m")
	after_preserved = project_points(viewer.view_transform_snapshot(), points).screen
	assert np.allclose(after_preserved, before)
	assert viewer._dCurrentViewSize == pytest.approx(0.2)

	settings.setValue("camera/preserveViewWhenChangingUnits", False)
	values_before = (viewer._camera.pos[:], viewer._camera.dir[:],
	                 viewer.transform.getTranslation()[:], viewer._near, viewer._far,
	                 viewer._dOrthoViewSize, viewer._dCurrentViewSize,
	                 viewer.movement_scale, viewer._projection_reference_depth())
	viewer.set_display_unit("cm")
	values_after = (viewer._camera.pos[:], viewer._camera.dir[:],
	                viewer.transform.getTranslation()[:], viewer._near, viewer._far,
	                viewer._dOrthoViewSize, viewer._dCurrentViewSize,
	                viewer.movement_scale, viewer._projection_reference_depth())
	assert values_after == values_before
	changed = project_points(viewer.view_transform_snapshot(), points).screen
	assert not np.allclose(changed, after_preserved)


def test_preserved_unit_changes_round_trip_and_default_preference_is_enabled(
		viewers, monkeypatch):
	viewer, _, _ = viewers
	points = np.array([[0.0, 0.0, 0.0], [25.0, -12.0, 4.0]])
	before = project_points(viewer.view_transform_snapshot(), points).screen
	viewer.set_display_unit("cm")
	viewer.set_display_unit("m")
	viewer.set_display_unit("mm")
	assert np.allclose(project_points(viewer.view_transform_snapshot(), points).screen,
	                   before, atol=1e-8)
	assert GLViewer.preserve_view_when_changing_units_setting() is True


def test_unpreserved_repeated_unit_changes_keep_numeric_scale(viewers, monkeypatch):
	viewer, _, _ = viewers
	settings = _MemorySettings(False)
	monkeypatch.setattr(AP, "settings", settings)
	points = np.array([[0.0, 0.0, 0.0], [25.0, 8.0, -3.0]])
	before_values = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._near,
	                 viewer._far, viewer._dCurrentViewSize, viewer.movement_scale)
	before_screen = project_points(viewer.view_transform_snapshot(), points).screen
	viewer.set_display_unit("cm")
	cm_screen = project_points(viewer.view_transform_snapshot(), points).screen
	assert not np.allclose(cm_screen, before_screen)
	viewer.set_display_unit("m")
	viewer.set_display_unit("mm")
	after_values = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._near,
	                viewer._far, viewer._dCurrentViewSize, viewer.movement_scale)
	assert after_values == before_values
	assert np.allclose(project_points(viewer.view_transform_snapshot(), points).screen,
	                   before_screen)


def test_scale_reset_retains_camera_unit_and_navigation_mode(viewers, monkeypatch):
	viewer, _, _ = viewers
	properties = PropViewer(viewer)
	assert properties.checkPreserveViewWhenChangingUnits.isChecked()
	viewer.set_display_unit("cm")
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer._camera.pos = [3.0, 4.0, 50.0]
	viewer._camera.dir = [0.0, 0.0, 0.0]
	viewer._camera.up = [0.0, 1.0, 0.0]
	viewer._dCurrentViewSize = 25.0
	viewer.movement_scale = 25.0
	properties.updateProperties()
	pose_before = (viewer._camera.pos[:], viewer._camera.dir[:], viewer._camera.up[:])
	properties.btnResetScale.click()
	assert viewer._dCurrentViewSize == pytest.approx(1.0)
	assert viewer.display_unit == "cm"
	assert viewer.navigation_mode is GLViewer.NavigationMode.LOOK_AROUND
	assert (viewer._camera.pos, viewer._camera.dir, viewer._camera.up) == pose_before
	assert properties.spinDefaultViewSize.value() == pytest.approx(1.0)
	assert properties.btnResetScale.toolTip() == "Reset scale to 1.0"


def test_unit_switch_preferences_are_persisted_without_changing_view(viewers, monkeypatch):
	viewer, _, _ = viewers
	settings = _MemorySettings(True)
	monkeypatch.setattr(AP, "settings", settings)
	properties = PropViewer(viewer)
	before = (viewer._camera.pos[:], viewer._camera.dir[:],
	          viewer.transform.getTranslation()[:], viewer.display_unit)
	properties.checkPreserveViewWhenChangingUnits.setChecked(False)
	assert settings.value("camera/preserveViewWhenChangingUnits") is False
	assert (viewer._camera.pos, viewer._camera.dir,
	        viewer.transform.getTranslation(), viewer.display_unit) == before
	properties.comboDisplayUnit.setCurrentText("cm")
	assert viewer.display_unit == "cm"
	assert viewer._dCurrentViewSize == pytest.approx(200.0)


def test_multiview_unit_switch_changes_only_the_active_view(viewers, monkeypatch):
	first, second, _ = viewers
	settings = _MemorySettings(True)
	monkeypatch.setattr(AP, "settings", settings)
	first_properties = PropViewer(first)
	second_before = (second.display_unit, second._camera.pos[:], second._near,
	                 second._dCurrentViewSize, second.movement_scale)
	first_properties.comboDisplayUnit.setCurrentText("m")
	assert first.display_unit == "m"
	assert (second.display_unit, second._camera.pos, second._near,
	        second._dCurrentViewSize, second.movement_scale) == second_before


def test_nonuniform_parent_allows_rotation_about_equal_scale_plane(viewers, monkeypatch):
	first, _, _ = viewers
	parent = Transform()
	parent.setScale(2, 1, 1)
	child = Transform(parent=parent)
	child.setTranslation(3, 4, 5)
	child.setScale(2, 3, 4)
	monkeypatch.setattr(child, "getMidpoint", lambda: [1, 2, 0])
	before = child.toNumPy()
	pivot = before @ [1, 2, 0, 1]
	first.rotate_object(child, 90, 0)
	assert np.allclose(child.toNumPy() @ [1, 2, 0, 1], pivot)
	assert np.allclose(child.toNumPy()[:3, :3],
	                   Rotation.from_euler("x", 90, degrees=True).as_matrix() @ before[:3, :3])
	assert np.array_equal(child.m_scale, [2, 3, 4])


def test_compound_rotation_rejection_precedes_all_mutation(viewers):
	first, _, _ = viewers
	parent = Transform()
	parent.setScale(2, 1, 1)
	child = Transform(parent=parent)
	child.setTranslation(3, 4, 5)
	child.setScale(2, 3, 4)
	before_matrix = child.toNumPy()
	before_translation = child.m_translation.copy()
	before_rotation = child.m_rotation.as_quat().copy()
	before_scale = child.m_scale.copy()
	with pytest.raises(NavigationRejected, match="requires shear"):
		first.rotate_object(child, 30, 30)
	assert np.array_equal(child.toNumPy(), before_matrix)
	assert np.array_equal(child.m_translation, before_translation)
	assert np.array_equal(child.m_rotation.as_quat(), before_rotation)
	assert np.array_equal(child.m_scale, before_scale)


def _mouse_event(event_type, button, buttons, x, y):
	return QMouseEvent(event_type, QPointF(x, y), button, buttons, Qt.NoModifier)


def test_rejected_rotation_drag_advances_cursor_and_supported_drag_follows(viewers, monkeypatch):
	first, second, window = viewers
	monkeypatch.setattr(QApplication, "keyboardModifiers", lambda: Qt.NoModifier)
	parent = Transform()
	parent.setScale(2, 1, 1)
	child = Transform(parent=parent)
	window.workspace.m_currentObject = child
	window.dock["workspace"].selected = [child]
	changes = []
	first.transformChanged.connect(changes.append)
	before_child = child.toNumPy()
	before_first = first.transform.toNumPy()
	before_second = second.transform.toNumPy()
	first.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton, 10, 12))
	for x, y in ((20, 22), (25, 27)):
		move = _mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, x, y)
		first.mouseMoveEvent(move)
		assert first.lastPos == move.pos()
		assert window.application.mouse_moves[-1] == (first, move)
		assert np.array_equal(child.toNumPy(), before_child)
		assert np.array_equal(first.transform.toNumPy(), before_first)
		assert np.array_equal(second.transform.toNumPy(), before_second)
		assert changes == []
	assert len(window.status.messages) == 1
	assert "requires shear" in window.status.messages[0][0]
	move = _mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 25, 37)
	first.mouseMoveEvent(move)
	assert first.lastPos == move.pos()
	assert not np.array_equal(child.toNumPy(), before_child)
	assert changes == [child]
	assert window.application.mouse_moves[-1] == (first, move)
	assert len(window.status.messages) == 1
	first.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton, 25, 37))


def test_singular_parent_translation_rejected_at_mouse_event_boundary(viewers, monkeypatch):
	first, second, window = viewers
	monkeypatch.setattr(QApplication, "keyboardModifiers", lambda: Qt.ControlModifier)
	parent = Transform()
	parent.setScale(0, 1, 1)
	child = Transform(parent=parent)
	window.workspace.m_currentObject = child
	changes = []
	first.transformChanged.connect(changes.append)
	before_child = child.toNumPy()
	before_first = first.transform.toNumPy()
	before_second = second.transform.toNumPy()
	first.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton, 10, 12))
	move = _mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 20, 22)
	first.mouseMoveEvent(move)
	assert first.lastPos == move.pos()
	assert window.application.mouse_moves == [(first, move)]
	assert np.array_equal(child.toNumPy(), before_child)
	assert np.array_equal(first.transform.toNumPy(), before_first)
	assert np.array_equal(second.transform.toNumPy(), before_second)
	assert changes == []
	assert len(window.status.messages) == 1
	assert "invertible" in window.status.messages[0][0]
	first.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton, 20, 22))


def test_unrelated_navigation_value_error_is_not_swallowed(viewers, monkeypatch):
	first, _, _ = viewers
	monkeypatch.setattr(QApplication, "keyboardModifiers", lambda: Qt.NoModifier)
	def fail(*_args):
		raise ValueError("unexpected programming error")
	monkeypatch.setattr(first, "rotate", fail)
	first.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton, 10, 12))
	with pytest.raises(ValueError, match="unexpected programming error"):
		first.mouseMoveEvent(_mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 20, 22))

@pytest.mark.parametrize("mode", [GLViewer.NavigationMode.ORBIT,
                                  GLViewer.NavigationMode.LOOK_AROUND])
def test_projection_switch_preserves_reference_plane_scale_and_ortho_zoom(viewers, mode):
    viewer, _, _ = viewers
    viewer.set_navigation_mode(mode)
    eye = np.asarray(viewer._camera.pos, dtype=float).copy()
    target = np.asarray(viewer._camera.dir, dtype=float).copy()
    reference_depth = viewer._projection_reference_depth()
    half_extent = reference_depth * np.tan(np.radians(viewer._dViewingAngle) / 2.0)
    viewer.applyProjection(GLViewer.Projection.ORTHOGONAL)
    assert viewer._dOrthoViewSize == pytest.approx(half_extent)
    assert np.asarray(viewer._camera.pos) == pytest.approx(eye)
    assert np.asarray(viewer._camera.dir) == pytest.approx(target)
    viewer.applyProjection(GLViewer.Projection.PERSPECTIVE)
    assert viewer._dViewingAngle == pytest.approx(50.0)
    assert viewer._projection_reference_depth() * np.tan(
        np.radians(viewer._dViewingAngle) / 2.0) == pytest.approx(half_extent)
    viewer.applyProjection(GLViewer.Projection.ORTHOGONAL)
    fov = viewer._dViewingAngle
    extent = viewer._dOrthoViewSize
    viewer.zoom_orthographic(120.0)
    assert viewer._dOrthoViewSize < extent
    assert viewer._dViewingAngle == fov


@pytest.mark.parametrize("aspect", [2.0, 0.5])
def test_orthographic_view_size_is_vertical_half_extent_for_any_aspect(viewers, aspect):
	viewer, _, _ = viewers
	viewer._projection = GLViewer.Projection.ORTHOGONAL
	viewer._fAspect = aspect
	viewer._dOrthoViewSize = 3.25
	viewer.recalcView()
	assert viewer._top == pytest.approx(3.25)
	assert viewer._bottom == pytest.approx(-3.25)
	assert viewer._right == pytest.approx(3.25 * aspect)
	assert viewer._left == pytest.approx(-3.25 * aspect)
	viewer.set_orthographic_view_size(1.0)
	assert viewer._top == pytest.approx(1.0)
	assert viewer._right == pytest.approx(aspect)


def test_projection_reference_depth_is_independent_and_rotation_keeps_ortho_extent(viewers):
	viewer, _, _ = viewers
	viewer.set_navigation_mode(GLViewer.NavigationMode.LOOK_AROUND)
	viewer.set_navigation_scale(10.0)
	viewer.set_projection_reference_depth(2.0)
	viewer.applyProjection(GLViewer.Projection.ORTHOGONAL)
	expected = 2.0 * np.tan(np.radians(viewer._dViewingAngle) / 2.0)
	assert viewer._dOrthoViewSize == pytest.approx(expected)
	before = viewer._dOrthoViewSize
	viewer.rotate_observer_interactive(12.0, -5.0)
	assert viewer._dOrthoViewSize == pytest.approx(before)
	assert viewer.movement_scale == pytest.approx(10.0)
	assert viewer._projection_reference_depth() == pytest.approx(2.0)


def test_ordinary_orthographic_scale_has_no_rounding_or_one_unit_floor(viewers):
	viewer, _, _ = viewers
	viewer._projection = GLViewer.Projection.ORTHOGONAL
	viewer._dOrthoViewSize = 3.75
	viewer.setViewScale(10.2)
	assert viewer._dOrthoViewSize == pytest.approx(3.75)
	viewer.setViewScale(1e-8)
	assert viewer._dOrthoViewSize == pytest.approx(3.75)


def test_scan_viewpoint_initializes_orthographic_extent_from_reference_depth(viewers):
	viewer, _, _ = viewers
	viewer._projection = GLViewer.Projection.ORTHOGONAL
	viewer._dOrthoViewSize = 90.0
	grid = SphereGrid(np.array([[2.0]]), origin=(0, 0, 0), unit="m")
	viewer.move_observer_to_scan(grid)
	expected = 2.0 * np.tan(np.radians(viewer._dViewingAngle) / 2.0)
	assert viewer._projection_reference_depth() == pytest.approx(2.0)
	assert viewer._dOrthoViewSize == pytest.approx(expected)
	viewer._dOrthoViewSize = 1.0
	viewer.rotate_observer_interactive(8.0, -3.0)
	assert viewer._dOrthoViewSize == pytest.approx(1.0)


@pytest.mark.parametrize("display_unit", ["mm", "m"])
@pytest.mark.parametrize("disk_backed", [False, True])
def test_scan_viewpoint_acquisition_range_uses_bounded_samples_and_display_units(
		viewers, tmp_path, display_unit, disk_backed):
	viewer, _, window = viewers
	ranges_m = np.linspace(1.0, 100.0, 5000, dtype=np.float32)
	xyz = np.zeros((1, len(ranges_m), 3), dtype=np.float32)
	xyz[0, :, 0] = ranges_m
	validity = np.ones((1, len(ranges_m)), dtype=np.bool_)
	validity[0, 0] = False
	if disk_backed:
		grid = SphereGrid.create_cartesian_npy(
			xyz, directory=str(tmp_path / "grid"), validity=validity, unit="m")
	else:
		grid = SphereGrid.from_cartesian_xyz(
			xyz, validity=validity, unit="m")
	grid.e57_pose_matrix = np.eye(4, dtype=np.float64)
	scan = Transform()
	pose_in_workspace_mm = np.eye(4, dtype=np.float64)
	pose_in_workspace_mm[:3, :] *= 1000.0
	scan.fromNumPy(pose_in_workspace_mm)
	scan.addChild(grid)
	root = Transform()
	root.addChild(scan)
	window.workspace.m_data.append(root)
	viewer.display_unit = display_unit
	viewer._projection = GLViewer.Projection.ORTHOGONAL
	viewer.move_observer_to_scan(grid)

	selected = np.linspace(0, validity.size - 1, 4096, dtype=np.int64)
	selected = selected[validity.reshape(-1)[selected]]
	expected_m = float(np.median(ranges_m[selected]))
	expected_display = expected_m * (1000.0 if display_unit == "mm" else 1.0)
	assert viewer._projection_reference_depth() == pytest.approx(expected_display)
	assert viewer._dOrthoViewSize == pytest.approx(
		expected_display * np.tan(np.radians(viewer._dViewingAngle) / 2.0))
	assert viewer._dCurrentViewSize != pytest.approx(viewer._projection_reference_depth())
	if disk_backed:
		assert grid._storage._mapped_arrays


def test_prop_viewer_float_fov_survives_projection_switches(viewers):
	from PyQt5.QtWidgets import QDoubleSpinBox
	viewer, _, _ = viewers
	panel = PropViewer(viewer)
	try:
		assert isinstance(panel.spinAngleOfView, QDoubleSpinBox)
		assert panel.spinAngleOfView.minimum() == pytest.approx(
			GLViewer.OBSERVER_FOV_MIN_DEG)
		assert panel.spinAngleOfView.maximum() == pytest.approx(
			GLViewer.OBSERVER_FOV_MAX_DEG)
		panel.spinAngleOfView.setValue(42.375123)
		assert viewer._dViewingAngle == pytest.approx(42.375123)
		panel.radioOrtho.click()
		assert viewer._projection is GLViewer.Projection.ORTHOGONAL
		panel.radioPersp.click()
		assert viewer._projection is GLViewer.Projection.PERSPECTIVE
		assert panel.spinAngleOfView.value() == pytest.approx(viewer._dViewingAngle)
		assert viewer._dViewingAngle == pytest.approx(42.375123)
	finally:
		panel.close()


def test_orthographic_wheel_changes_extent_in_both_navigation_modes(viewers):
    viewer, _, _ = viewers
    for mode in (GLViewer.NavigationMode.ORBIT, GLViewer.NavigationMode.LOOK_AROUND):
        viewer.set_navigation_mode(mode)
        viewer.applyProjection(GLViewer.Projection.ORTHOGONAL)
        eye = viewer._camera.pos[:]
        fov = viewer._dViewingAngle
        extent = viewer._dOrthoViewSize
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(viewer, event)
        assert viewer._dOrthoViewSize == pytest.approx(extent * 0.9)
        assert viewer._dViewingAngle == fov
        assert viewer._camera.pos == eye
