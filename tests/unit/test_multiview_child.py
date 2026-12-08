"""Production multiview MDI integration without requiring a native GL context."""

import numpy as np
import pytest
from PyQt5.QtCore import QObject, QEvent
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtWidgets import QAction, QApplication, QHeaderView, QMdiArea, QMainWindow

from dpVision import AP
from dpVision.gui.gLViewer import GLViewer
from dpVision.gui.mainWindow import MainWindow
from dpVision.gui.mdiChild import MdiChild
from dpVision.gui.multiviewChild import MultiviewChild
from dpVision.view_transform import camera_basis
from dpVision.workspace import Workspace


class _App:
    def onMouseMoveSlot(self, *_):
        pass

    def onMousePressSlot(self, *_):
        pass


class _Properties:
    def __init__(self):
        self.selected = None

    def selectionChanged(self, obj):
        self.selected = obj

    def updateProperties(self):
        pass

    def isShowingViewer(self, viewer):
        return self.selected is viewer


class _WorkspaceDock:
    def __init__(self):
        self.selected = []

    def getSelectedObjects(self):
        return self.selected


class _Host(QMainWindow):
    currentGLViewer = MainWindow.currentGLViewer
    allGLViewers = MainWindow.allGLViewers
    updateSelectionActions = MainWindow.updateSelectionActions
    _build_navigation_toolbar = MainWindow._build_navigation_toolbar
    updateNavigationToolbar = MainWindow.updateNavigationToolbar
    _changeNavigationMode = MainWindow._changeNavigationMode
    _changeReferenceUp = MainWindow._changeReferenceUp
    _changeNavigationSpeed = MainWindow._changeNavigationSpeed
    _fitActiveScene = MainWindow._fitActiveScene
    _moveActiveViewerToOrigin = MainWindow._moveActiveViewerToOrigin
    _moveActiveViewerToScan = MainWindow._moveActiveViewerToScan
    _resetActiveViewer = MainWindow._resetActiveViewer

    def __init__(self):
        super().__init__()
        self.workspace = Workspace()
        self.dock = {"workspace": _WorkspaceDock(), "properties": _Properties()}
        self.mdiArea = QMdiArea(self)
        self.action_select_Vertex = QAction(self)
        self.action_select_None = QAction(self)
        self.action_select_Vertex.setCheckable(True)
        self.action_select_None.setCheckable(True)

    def onCurrentObjectUpdated(self, _obj):
        pass


@pytest.fixture
def host(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(AP, "mainApp", _App())
    win = _Host()
    yield win
    for subwindow in list(win.mdiArea.subWindowList()):
        subwindow.close()
    win.close()
    app.processEvents()


def test_production_container_orientation_activation_and_lifecycle(host, monkeypatch):
    monkeypatch.setattr("dpVision.gui.gLViewer.glOrtho", lambda *_: None)
    monkeypatch.setattr("dpVision.gui.gLViewer.glFrustum", lambda *_: None)
    single = MdiChild.create(host, host.mdiArea)
    multi = MdiChild.create_multiview(host, host.mdiArea)
    child = multi.widget()
    assert isinstance(child, MultiviewChild)
    assert len({id(viewer) for viewer in child.viewers.values()}) == 4
    assert all(viewer.mainWindow is host for viewer in child.viewers.values())
    assert child.active_viewer is child.viewers["3D"]
    assert np.isclose(child.viewers["XY"]._dOrthoViewSize, 90.0)
    child.viewers["XY"].zoom_orthographic(-120)
    assert child.viewers["XY"]._dOrthoViewSize > 90.0
    assert len(host.allGLViewers()) == 5
    for name, right, up in (
        ("XY", (1, 0, 0), (0, 1, 0)),
        ("XZ", (1, 0, 0), (0, 0, 1)),
        ("YZ", (0, 1, 0), (0, 0, 1)),
    ):
        viewer = child.viewers[name]
        actual_right, actual_up, *_ = camera_basis(viewer._camera.pos, viewer._camera.dir, viewer._camera.up)
        assert np.allclose(actual_right, right)
        assert np.allclose(actual_up, up)
        assert viewer._projection is GLViewer.Projection.ORTHOGONAL

        before = viewer.transform.toNumPy().copy()
        viewer.rotate(10, 10)
        assert np.array_equal(viewer.transform.toNumPy(), before)
        viewer.applyProjection(GLViewer.Projection.PERSPECTIVE)
        assert viewer._projection is GLViewer.Projection.ORTHOGONAL
    assert child.viewers["3D"]._projection is GLViewer.Projection.PERSPECTIVE
    free = child.viewers["3D"]
    free_before = free.transform.toNumPy().copy()
    free.rotate(10, 10)
    assert not np.array_equal(free.transform.toNumPy(), free_before)
    free.applyProjection(GLViewer.Projection.ORTHOGONAL)
    assert free._projection is GLViewer.Projection.ORTHOGONAL
    free.applyProjection(GLViewer.Projection.PERSPECTIVE)
    host.mdiArea.setActiveSubWindow(multi)
    xy = child.viewers["XY"]
    QApplication.sendEvent(xy, QEvent(QEvent.FocusIn))
    assert child.active_viewer is xy
    assert host.currentGLViewer() is xy
    assert host.dock["properties"].selected is xy
    xy.selection_mode = True
    host.updateSelectionActions()
    assert host.action_select_Vertex.isChecked()
    child.set_active_viewer(child.viewers["XZ"])
    assert not host.action_select_Vertex.isChecked()
    assert host.action_select_None.isChecked()
    selected_object = QObject()
    host.workspace.m_currentObject = selected_object
    host.dock["properties"].selected = selected_object
    child.set_active_viewer(child.viewers["XZ"])
    assert host.dock["properties"].selected is selected_object
    previous = tuple(child.viewers.values())
    child.toggle_maximize("XZ")
    assert child._maximized == "XZ"
    child.toggle_maximize("XZ")
    assert tuple(child.viewers.values()) == previous
    multi.close()
    QApplication.processEvents()
    assert host.allGLViewers() == [single.widget().m_widget]


def test_navigation_toolbar_tracks_active_viewer_and_selected_scan(host, monkeypatch):
    monkeypatch.setattr("dpVision.gui.gLViewer.glOrtho", lambda *_: None)
    monkeypatch.setattr("dpVision.gui.gLViewer.glFrustum", lambda *_: None)
    host._build_navigation_toolbar()
    multi = MdiChild.create_multiview(host, host.mdiArea)
    child = multi.widget()
    viewer = child.viewers["3D"]
    child.set_active_viewer(viewer)
    host.updateNavigationToolbar()
    before_pos = viewer._camera.pos[:]
    before_target = viewer._camera.dir[:]
    idx = host.navigationModeControl.findData(GLViewer.NavigationMode.LOOK_AROUND)
    host.navigationModeControl.setCurrentIndex(idx)
    assert viewer.navigation_mode is GLViewer.NavigationMode.LOOK_AROUND
    assert viewer._camera.pos == before_pos
    assert viewer._camera.dir == before_target
    assert host.navigationSpeedControl.isEnabled()
    assert not host.actionScanViewpoint.isEnabled()
    reference_idx = host.referenceUpControl.findData(GLViewer.ReferenceUp.WORKSPACE_X)
    host.referenceUpControl.setCurrentIndex(reference_idx)
    assert viewer.reference_up is GLViewer.ReferenceUp.WORKSPACE_X
    assert viewer._camera.pos == before_pos
    assert viewer._camera.dir == before_target

    from dpVision.sphereGrid import SphereGrid
    scan = SphereGrid(np.array([[2.0]], dtype=np.float32), origin=(1, 2, 3))
    host.dock["workspace"].selected = [scan]
    host.updateNavigationToolbar()
    assert host.actionScanViewpoint.isEnabled()
    assert host.referenceUpControl.findData(GLViewer.ReferenceUp.SCAN) >= 0
    viewer.move_observer_to_scan(scan)
    assert viewer.navigation_mode is GLViewer.NavigationMode.LOOK_AROUND
    assert host.navigationModeControl.currentData() is GLViewer.NavigationMode.LOOK_AROUND
    assert host.referenceUpControl.currentData() is GLViewer.ReferenceUp.SCAN

    fixed = child.viewers["XY"]
    child.set_active_viewer(fixed)
    assert host.navigationModeControl.currentData() is GLViewer.NavigationMode.ORBIT
    assert not host.navigationModeControl.isEnabled()
    assert not host.referenceUpControl.isEnabled()
    assert not host.navigationSpeedControl.isEnabled()
    multi.close()
    QApplication.processEvents()


@pytest.mark.parametrize("name", ["XY", "XZ", "YZ"])
@pytest.mark.parametrize("size", [0.02, 25000.0])
def test_fixed_view_pan_uses_orthographic_extents_and_reset_frame(host, monkeypatch, name, size):
    monkeypatch.setattr("dpVision.gui.gLViewer.glOrtho", lambda *_: None)
    monkeypatch.setattr("dpVision.gui.gLViewer.glFrustum", lambda *_: None)
    viewer = GLViewer(host)
    viewer.resize(640, 320)
    eye, up = MultiviewChild._PLANES[name]
    center = np.asarray([125.0, -50.0, 7.0])
    viewer.set_fixed_orientation(eye, up, size=size, center=center)
    before = np.asarray(viewer.transform.getTranslation(), dtype=float)
    expected_right = (viewer._right - viewer._left) * 17.0 / viewer.width()
    expected_up = (viewer._top - viewer._bottom) * -9.0 / viewer.height()
    right, up_axis, *_ = camera_basis(viewer._camera.pos, viewer._camera.dir, viewer._camera.up)

    viewer.translate(17.0, -9.0)
    after = np.asarray(viewer.transform.getTranslation(), dtype=float)
    assert np.allclose(after - before, expected_right * right + expected_up * up_axis)

    from dpVision.transform import Transform
    parent = Transform()
    parent.setScale(2.0, 0.5, 1.5)
    parent.rotate(31.0, [0.0, 0.0, 1.0])
    obj = Transform(parent=parent)
    parent.addChild(obj)
    host.workspace.m_currentObject = obj
    local_before = obj.getTranslation()
    viewer.translate(17.0, -9.0)
    local_delta = np.asarray(obj.getTranslation()) - np.asarray(local_before)
    world_delta = parent.matrix[:3, :3] @ local_delta
    observed_camera_delta = viewer.transform.toNumPy()[:3, :3] @ world_delta
    assert np.allclose(observed_camera_delta, expected_right * right + expected_up * up_axis)
    host.workspace.m_currentObject = None

    viewer.zoom_orthographic(-120)
    viewer.resetView()
    assert viewer._dOrthoViewSize == pytest.approx(size * 0.45)
    assert np.allclose(viewer.transform.getTranslation(), -center)


def test_real_properties_dock_preserves_fractional_orthographic_scale(host):
    from PyQt5.QtGui import QColor
    from dpVision.gui.dockWidgetProperties import DockWidgetProperties
    from dpVision.gui.gLViewer import GLViewer as ProductionGLViewer
    from dpVision.gui.propViewer import PropViewer
    from dpVision.transform import Transform

    class GLViewer:
        _UNIT_SCALES = {"mm": 1000.0}
        display_unit = "mm"
        _fBgColor = QColor(0, 0, 0)
        _projection = ProductionGLViewer.Projection.ORTHOGONAL
        _dOrthoViewSize = 0.125
        _projection_reference_distance = 12.5
        movement_scale = 4.25
        movement_speed = 1.5
        _fixed_orientation = ((0, 0, 1), (0, 1, 0))
        _dViewingAngle = 45
        _dCurrentViewSize = 200.0

        def __init__(self):
            self.transform = Transform()

        def recalcView(self):
            pass

        def set_orthographic_view_size(self, value):
            self._dOrthoViewSize = value
            self.recalcView()
            self.update()

        def update(self):
            pass

        def set_projection_reference_depth(self, value):
            self._projection_reference_distance = value

        def set_navigation_scale(self, value):
            self.movement_scale = value

        def set_navigation_speed(self, value):
            self.movement_speed = value

    viewer = GLViewer()
    dock = DockWidgetProperties(host)
    host.setCentralWidget(host.mdiArea)
    host.addDockWidget(Qt.RightDockWidgetArea, dock)
    host.resize(900, 600)
    host.show()
    host.resizeDocks([dock], [380], Qt.Horizontal)
    dock.selectionChanged(viewer)
    panel = dock.m_widget
    viewer_panel = panel.findChild(PropViewer)
    assert viewer_panel is not None
    assert viewer_panel.spinOrthoViewSize.value() == pytest.approx(0.125)
    assert viewer_panel.spinProjectionReferenceDepth.value() == pytest.approx(12.5)
    assert viewer_panel.spinNavigationScale.value() == pytest.approx(4.25)
    assert viewer_panel.spinNavigationSpeed.value() == pytest.approx(1.5)
    assert viewer_panel.spinAngleOfView.minimum() == pytest.approx(
        ProductionGLViewer.OBSERVER_FOV_MIN_DEG)
    assert viewer_panel.spinAngleOfView.maximum() == pytest.approx(
        ProductionGLViewer.OBSERVER_FOV_MAX_DEG)
    assert viewer_panel.minimumSizeHint().width() < 500
    app = QApplication.instance()
    dock.resize(380, dock.height())
    app.processEvents()
    wide_group_width = viewer_panel.groupBoxView.width()
    assert dock.width() > 300
    assert wide_group_width > 200
    assert viewer_panel.matrixTable.width() > 150
    assert viewer_panel.matrixTable.horizontalHeader().sectionResizeMode(0) == QHeaderView.Stretch
    host.resizeDocks([dock], [230], Qt.Horizontal)
    app.processEvents()
    assert 0 < viewer_panel.groupBoxView.width() < wide_group_width
    assert viewer_panel.groupBoxView.width() <= viewer_panel.width()
    assert dock.minimumWidth() <= 230
    assert viewer_panel.labelCameraPositionValue.wordWrap()
    for current_size in (0.5, 2e7):
        viewer._dCurrentViewSize = current_size
        viewer_panel.updateProperties()
        assert viewer_panel.spinDefaultViewSize.value() == pytest.approx(current_size)
        assert viewer_panel.spinDefaultViewSize.minimum() <= current_size
        assert viewer_panel.spinDefaultViewSize.maximum() >= current_size
    for size in (0.3125, 1e-6, 1e12):
        viewer_panel.spinOrthoViewSize.setValue(size)
        assert viewer._dOrthoViewSize == pytest.approx(size)
    for invalid in (0.0, -1.0, float("nan"), float("inf")):
        viewer_panel.changedOrthoViewSize(invalid)
    assert viewer._dOrthoViewSize == pytest.approx(1e12)

    viewer_panel.spinProjectionReferenceDepth.setValue(0.25)
    viewer_panel.spinNavigationScale.setValue(0.75)
    viewer_panel.spinNavigationSpeed.setValue(2.0)
    assert viewer._projection_reference_distance == pytest.approx(0.25)
    assert viewer.movement_scale == pytest.approx(0.75)
    assert viewer.movement_speed == pytest.approx(2.0)
    assert viewer_panel.spinOrthoViewSize.minimum() > 0.0
    assert viewer_panel.spinOrthoViewSize.maximum() >= 1e12

    class SelectedObject:
        def hasCategory(self, _category):
            return False

    selected = SelectedObject()
    dock.selectionChanged(selected)
    object_panel = dock.m_widget
    dock.updateProperties()
    assert dock.m_widget is object_panel
    assert not dock.m_widget.findChildren(PropViewer)


def test_fixed_view_scale_keeps_orthographic_control_inside_supported_range(host):
    viewer = GLViewer(host)
    for size, expected in (
            (1e-9, GLViewer.ORTHO_VIEW_SIZE_MIN),
            (1e20, GLViewer.ORTHO_VIEW_SIZE_MAX)):
        viewer.set_fixed_orientation((0, 0, 1), (0, 1, 0), size=size)
        assert viewer._dOrthoViewSize == pytest.approx(expected)
        viewer.resetView()
        assert viewer._dOrthoViewSize == pytest.approx(expected)


def test_real_dock_tracks_wheel_zoom_without_replacing_selected_properties(host, monkeypatch):
    from dpVision.gui.dockWidgetProperties import DockWidgetProperties
    from dpVision.gui.propViewer import PropViewer

    monkeypatch.setattr("dpVision.gui.gLViewer.glOrtho", lambda *_: None)
    monkeypatch.setattr("dpVision.gui.gLViewer.glFrustum", lambda *_: None)
    dock = DockWidgetProperties(host)
    host.dock["properties"] = dock
    multi = MdiChild.create_multiview(host, host.mdiArea)
    child = multi.widget()
    host.mdiArea.setActiveSubWindow(multi)
    viewer = child.viewers["XY"]
    child.set_active_viewer(viewer)
    panel = dock.m_widget.findChild(PropViewer)
    assert panel is not None
    viewer._dOrthoViewSize = 0.125
    panel.updateProperties()
    for _ in range(2):
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(),
                            QPoint(0, -120), Qt.NoButton, Qt.NoModifier,
                            Qt.NoScrollPhase, False)
        QApplication.sendEvent(viewer, event)
    assert viewer._dOrthoViewSize == pytest.approx(0.125 / (0.9 ** 2))
    assert panel.spinOrthoViewSize.value() == pytest.approx(viewer._dOrthoViewSize)

    panel.onDefaultViewSizeChanged(5.5)
    viewer.zoom_orthographic(-120)
    viewer.resetView()
    assert viewer._dDefaultViewSize == pytest.approx(5.5)
    assert viewer._dOrthoViewSize == pytest.approx(5.5 * 0.45)

    selected_panel = dock.m_widget
    class SelectedObject:
        def hasCategory(self, _category):
            return False

    host.workspace.m_currentObject = SelectedObject()
    dock.selectionChanged(host.workspace.m_currentObject)
    selected_panel = dock.m_widget
    QApplication.sendEvent(viewer, QWheelEvent(
        QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, -120),
        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    assert dock.m_widget is selected_panel
