import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QCloseEvent, QImage, QMouseEvent
from PyQt5.QtWidgets import QApplication
from PyQt5 import sip

from dpVision import AP, BaseObject, Volumetric
from dpVision.gui.gLViewer import GLViewer


class RecordingObject(BaseObject):
	def __init__(self, handles_press=True):
		super().__init__()
		self.handles_press = handles_press
		self.presses = []
		self.releases = []
		self.drags = []
		self.moves = []

	def on_mouse_press(self, viewer, event):
		self.presses.append((viewer, event))
		return self.handles_press

	def on_mouse_release(self, viewer, event):
		self.releases.append((viewer, event))
		return True

	def on_mouse_drag(self, viewer, event):
		self.drags.append((viewer, event))
		return True

	def on_mouse_move(self, dx, dy):
		self.moves.append((dx, dy))


class FakeApplication:
	def __init__(self):
		self.mouse_moves = []
		self.mouse_presses = []

	def onMouseMoveSlot(self, event):
		self.mouse_moves.append(event)

	def onMousePressSlot(self, event):
		self.mouse_presses.append(event)


class FakeWindow:
	def __init__(self, obj=None):
		self.workspace = type("Workspace", (), {"m_currentObject": obj})()

	def onCurrentObjectUpdated(self, obj):
		pass


@pytest.fixture(scope="module")
def qapp():
	return QApplication.instance() or QApplication([])


@pytest.fixture
def viewer_env(qapp, monkeypatch):
	app = FakeApplication()
	monkeypatch.setattr(AP, "mainApp", app)
	monkeypatch.setattr(AP, "mouse_key_pressed", False)
	obj = RecordingObject()
	viewer = GLViewer(FakeWindow(obj))
	viewer.resize(320, 240)
	viewer.rotate = lambda *args: pytest.fail("unexpected camera rotation")
	viewer.translate = lambda *args: pytest.fail("unexpected camera translation")
	return viewer, obj, app


def mouse_event(event_type, button, buttons, x=10, y=12):
	return QMouseEvent(event_type, QPointF(x, y), button, buttons, Qt.NoModifier)


def test_base_object_declines_mouse_press_and_release(qapp):
	obj = BaseObject()
	viewer = object()
	event = QEvent(QEvent.User)
	assert obj.on_mouse_press(viewer, event) is False
	assert obj.on_mouse_release(viewer, event) is False


def test_handled_press_suppresses_navigation_and_routes_matching_release(viewer_env):
	viewer, obj, app = viewer_env
	press = mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton)
	release = mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton)
	viewer.mousePressEvent(press)
	viewer.mouseReleaseEvent(release)
	assert obj.presses == [(viewer, press)]
	assert obj.releases == [(viewer, release)]
	assert not AP.mouse_key_pressed
	assert app.mouse_presses == [(viewer, press)]
	assert viewer._mouse_gesture_owner is None
	assert obj.drags == []


def test_claimed_press_routes_multiple_drags_then_release_without_navigation(viewer_env):
	viewer, obj, _ = viewer_env
	press = mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton, 10, 12)
	moves = [mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 14, 17),
		 mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 20, 24)]
	release = mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton)
	viewer.mousePressEvent(press)
	for move in moves:
		viewer.mouseMoveEvent(move)
	viewer.mouseReleaseEvent(release)
	assert obj.drags == [(viewer, move) for move in moves]
	assert obj.releases == [(viewer, release)]


def test_unhandled_press_preserves_camera_navigation(viewer_env):
	viewer, obj, _ = viewer_env
	obj.handles_press = False
	rotations = []
	viewer.rotate = lambda *args: rotations.append(args)
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton))
	assert AP.mouse_key_pressed
	viewer.mouseMoveEvent(mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 16, 20))
	assert rotations == [(6.0, 8.0, 0.0)]
	viewer.mouseReleaseEvent(mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton))
	assert obj.releases == []
	assert not AP.mouse_key_pressed


@pytest.mark.parametrize("modifier, expected", [
	(Qt.ControlModifier, (6.0, -8.0, 0.0)),
	(Qt.ShiftModifier, (0.0, 0.0, -8.0)),
])
def test_unhandled_press_preserves_camera_pan_and_zoom(viewer_env, monkeypatch, modifier, expected):
	viewer, obj, _ = viewer_env
	obj.handles_press = False
	translations = []
	monkeypatch.setattr(QApplication, "keyboardModifiers", lambda: modifier)
	viewer.translate = lambda *args: translations.append(args)
	viewer.rotate = lambda *args: pytest.fail("unexpected camera rotation")
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton))
	viewer.mouseMoveEvent(mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 16, 20))
	assert translations == [expected]
	viewer.mouseReleaseEvent(mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton))


def test_selection_area_has_priority_over_scene_object(viewer_env):
	viewer, obj, _ = viewer_env
	viewer.selection_mode = True
	viewer.selection_pixmap = viewer.selection_pixmap.fromImage(
		QImage(64, 64, QImage.Format_ARGB32))
	viewer.drawSelectionPath = lambda pos: None
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton))
	assert obj.presses == []
	assert viewer.is_drawing_selection


def test_claimed_gesture_stays_with_original_object_after_selection_changes(viewer_env):
	viewer, first, _ = viewer_env
	second = RecordingObject()
	press = mouse_event(QEvent.MouseButtonPress, Qt.RightButton, Qt.RightButton)
	viewer.mousePressEvent(press)
	viewer.mainWindow.workspace.m_currentObject = second
	move = mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.RightButton, 18, 22)
	viewer.mouseMoveEvent(move)
	release = mouse_event(QEvent.MouseButtonRelease, Qt.RightButton, Qt.NoButton)
	viewer.mouseReleaseEvent(release)
	assert first.releases == [(viewer, release)]
	assert first.drags == [(viewer, move)]
	assert second.presses == second.releases == []


@pytest.mark.parametrize("cancel", [
	"ungrab", "deactivate", "application_deactivate", "focus", "close",
	"unexpected_button", "missing_button_state",
])
def test_cancellation_clears_ownership_and_notifies_owner(viewer_env, cancel):
	viewer, obj, _ = viewer_env
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.MiddleButton, Qt.MiddleButton))
	if cancel == "ungrab":
		viewer.event(QEvent(QEvent.UngrabMouse))
	elif cancel == "deactivate":
		viewer.event(QEvent(QEvent.WindowDeactivate))
	elif cancel == "application_deactivate":
		viewer.event(QEvent(QEvent.ApplicationDeactivate))
	elif cancel == "focus":
		from PyQt5.QtGui import QFocusEvent
		viewer.focusOutEvent(QFocusEvent(QEvent.FocusOut))
	elif cancel == "close":
		viewer.closeEvent(QCloseEvent())
	elif cancel == "unexpected_button":
		viewer.mouseReleaseEvent(mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton))
	else:
		viewer.mouseMoveEvent(mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.NoButton))
	assert viewer._mouse_gesture_owner is None
	assert len(obj.releases) == 1
	assert obj.drags == []


def test_object_destruction_clears_weak_gesture_owner(viewer_env, qapp):
	viewer, obj, _ = viewer_env
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton))
	sip.delete(obj)
	qapp.processEvents()
	assert viewer._mouse_gesture_owner is None
	viewer.mouseReleaseEvent(mouse_event(QEvent.MouseButtonRelease, Qt.LeftButton, Qt.NoButton))


def test_viewer_close_clears_owner(viewer_env):
	viewer, _, _ = viewer_env
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton))
	viewer.closeEvent(QCloseEvent())
	assert viewer._mouse_gesture_owner is None


def test_selection_mode_change_cancels_claimed_gesture(viewer_env):
	viewer, obj, _ = viewer_env
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.RightButton, Qt.RightButton))
	viewer.selection_mode = True
	viewer.mouseMoveEvent(mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.RightButton, 14, 16))
	assert viewer._mouse_gesture_owner is None
	assert len(obj.releases) == 1


def test_volumetric_right_drag_window_level_remains_unchanged(viewer_env, monkeypatch):
	viewer, _, _ = viewer_env
	volume = Volumetric()
	volume.m_min = 0
	volume.m_max = 100
	volume.m_minDisplWin = 20
	volume.m_maxDisplWin = 80
	updates = []
	monkeypatch.setattr(AP, "updateProperties", lambda: updates.append("properties"))
	monkeypatch.setattr(AP, "updateAllViews", lambda: updates.append("views"))
	viewer.mainWindow.workspace.m_currentObject = volume
	viewer.mousePressEvent(mouse_event(QEvent.MouseButtonPress, Qt.RightButton, Qt.RightButton))
	viewer.mouseMoveEvent(mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.RightButton, 12, 15))
	viewer.mouseReleaseEvent(mouse_event(QEvent.MouseButtonRelease, Qt.RightButton, Qt.NoButton))
	assert volume.m_minDisplWin == 25
	assert volume.m_maxDisplWin == 81
	assert updates == ["properties", "views"]


def test_mouse_signals_still_include_consumed_press_and_move(viewer_env):
	viewer, _, app = viewer_env
	seen_press = []
	seen_move = []
	viewer.mousePressedSignal.connect(seen_press.append)
	viewer.mouseMovedSignal.connect(seen_move.append)
	press = mouse_event(QEvent.MouseButtonPress, Qt.LeftButton, Qt.LeftButton)
	move = mouse_event(QEvent.MouseMove, Qt.NoButton, Qt.LeftButton, 11, 13)
	viewer.mousePressEvent(press)
	viewer.mouseMoveEvent(move)
	assert seen_press == [(viewer, press)]
	assert seen_move == [(viewer, move)]
	assert app.mouse_presses == [(viewer, press)]
	assert app.mouse_moves == [(viewer, move)]
