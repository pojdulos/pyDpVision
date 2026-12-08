"""Focused regressions for R02 Cartesian rendering policy."""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from dpVision.globals import AP
from dpVision.renderPolicy import rendering_in_viewer
from dpVision.sphereGrid import DisplayMode, SphereGrid
import dpVision.sphereGrid as sphere_grid_module


def _rgb_grid():
    xyz = np.zeros((1, 3, 3), dtype=np.float32)
    xyz[0, :, 0] = (1.0, 2.0, 3.0)
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    return SphereGrid.from_cartesian_xyz(xyz, rgb=rgb)


def test_cartesian_vbo_keeps_spatial_rgb_samples_after_footprint():
    grid = _rgb_grid()
    baked = grid._bake_cartesian_vbo()
    np.testing.assert_array_equal(baked[:, 6:9], np.eye(3, dtype=np.float32))
    assert grid._fast_vbo_stride == 9 * 4


def test_cartesian_point_renderer_binds_rgb_after_footprint(monkeypatch):
    grid = _rgb_grid()
    grid.display_mode = DisplayMode.RGB
    grid._fast_vbo = 1
    grid._fast_vbo_count = 3
    grid._fast_vbo_stride = 9 * 4
    monkeypatch.setattr(grid, "_refresh_stale_gpu_geometry", lambda: None)
    monkeypatch.setattr(grid, "_render_matrices", lambda: (np.eye(4), np.eye(4)))
    monkeypatch.setattr(grid, "get_colormap_range", lambda: (0.0, 1.0))
    monkeypatch.setattr(grid, "_log_first_draw_submission", lambda: None)
    pointers = []
    monkeypatch.setattr(sphere_grid_module, "glVertexAttribPointer",
                        lambda *args: pointers.append(args))
    for name in ("glUseProgram", "glUniformMatrix4fv", "glUniform1f",
                 "glUniform1i", "glUniform3fv", "glActiveTexture",
                 "glBindTexture", "glBindBuffer", "glEnableVertexAttribArray",
                 "glEnable", "glPointSize", "glDrawArrays",
                 "glDisableVertexAttribArray"):
        monkeypatch.setattr(sphere_grid_module, name, lambda *args: None)
    monkeypatch.setattr(sphere_grid_module, "glGetUniformLocation",
                        lambda *_args: 0)
    monkeypatch.setattr(sphere_grid_module, "glGetFloatv",
                        lambda *_args: np.eye(4, dtype=np.float32))
    grid._render_vbo()
    rgb_pointer = next(call for call in pointers if call[0] == 2)
    assert rgb_pointer[4] == grid._fast_vbo_stride
    assert rgb_pointer[5].value == 6 * 4


def test_fixed_multiview_uses_points_without_changing_requested_splat(monkeypatch):
    grid = _rgb_grid()
    grid.display_mode = DisplayMode.SPLAT
    grid._splat_color_mode = DisplayMode.RGB
    revision = grid._geometry_revision
    xyz = grid.cartesian_xyz
    settings = SimpleNamespace(value=lambda key, default=False, type=None: False)
    monkeypatch.setattr(AP, "settings", settings)
    fixed_view = SimpleNamespace(_fixed_orientation=((0, 0, 1), (0, 1, 0)))
    free_ortho = SimpleNamespace(_fixed_orientation=None)
    with rendering_in_viewer(fixed_view):
        assert grid.is_transparent is False
    with rendering_in_viewer(free_ortho):
        assert grid.is_transparent is True
    assert grid.display_mode is DisplayMode.SPLAT
    assert grid._splat_color_mode is DisplayMode.RGB
    assert grid._geometry_revision == revision
    np.testing.assert_array_equal(grid.cartesian_xyz, xyz)


def test_fixed_multiview_splat_override_is_viewer_local_setting(monkeypatch):
    grid = _rgb_grid()
    grid.display_mode = DisplayMode.SPLAT
    settings = SimpleNamespace(value=lambda key, default=False, type=None: True)
    monkeypatch.setattr(AP, "settings", settings)
    fixed_view = SimpleNamespace(_fixed_orientation=((0, 0, 1), (0, 1, 0)))
    with rendering_in_viewer(fixed_view):
        assert grid.is_transparent is True


def _fake_import_grid(name):
    grid = SphereGrid.from_cartesian_xyz(np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32))
    grid.label = name
    grid.e57_pose_matrix = np.eye(4)
    grid.e57_import_measurements = {"source_record_count": 1, "source_valid_count": 1}
    return grid


def _write_two_scan_fixture(path):
    import importlib.util
    helper_path = Path(__file__).with_name("test_e57_organized_geometry.py")
    spec = importlib.util.spec_from_file_location("_e57_fixture_helpers", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper._write_scaled_integer_e57(path, scan_count=2)


def test_gui_cartesian_multi_scan_import_attaches_only_complete_hierarchy(tmp_path):
    from dpVision.parsers.parserE57 import E57LoaderWorker
    from dpVision.performance import PerformanceTrace

    source = tmp_path / "two-scan-fixture.e57"
    _write_two_scan_fixture(source)
    worker = E57LoaderWorker(str(source), "cartesian_resident")
    emitted, failed = [], []
    worker.loadingFinished.connect(emitted.append)
    worker.errorOccurred.connect(failed.append)
    worker._is_running = True
    worker._run_cartesian(PerformanceTrace(source=str(source), mode="cartesian_resident"))
    assert not failed
    assert len(emitted) == 1
    assert len(emitted[0].children()) == 2
    assert [scan.children()[0].label for scan in emitted[0].children()] == [
        "scaled-integer-fixture-0", "scaled-integer-fixture-1"]
    assert all(len(scan.children()) == 1 for scan in emitted[0].children())


def test_gui_cartesian_later_scan_failure_publishes_no_partial_scene_and_cleans_storage(
        monkeypatch, tmp_path):
    import time
    import dpVision.parsers.e57_geometry as geometry
    from dpVision.parsers.parserE57 import E57LoaderWorker
    from dpVision.performance import PerformanceTrace

    source = tmp_path / "two-scan-failure-fixture.e57"
    _write_two_scan_fixture(source)
    original_import = geometry.import_cartesian_scan_gui
    calls, published = [], []
    def fail_later(path, index, **kwargs):
        calls.append(index)
        if index == 1:
            raise RuntimeError("later scan failed")
        grid = original_import(path, index, **kwargs)
        published.append(grid._storage.directory)
        return grid
    monkeypatch.setattr(geometry, "import_cartesian_scan_gui", fail_later)
    worker = E57LoaderWorker(str(source), "cartesian_disk")
    emitted, failed = [], []
    worker.loadingFinished.connect(emitted.append)
    worker.errorOccurred.connect(failed.append)
    worker._is_running = True
    worker._run_cartesian(PerformanceTrace(source=str(source), mode="cartesian_disk"))
    assert calls == [0, 1]
    assert not emitted
    assert failed == ["later scan failed"]
    deadline = time.monotonic() + 2.0
    while published and published[0].exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert published and not published[0].exists()


def test_cartesian_import_terminates_active_decoder_on_cancel(monkeypatch, tmp_path):
    import dpVision.parsers.e57_geometry as geometry
    source = tmp_path / "active-cancel.e57"
    source.write_bytes(b"generated decoder fixture seam")
    monkeypatch.setattr(geometry, "_xml_metadata", lambda *_args: {
        "coordinate_fields": {"cartesianX": {}, "cartesianY": {}, "cartesianZ": {}},
        "scan_name": "fixture", "fields": {}})
    stopped = {"value": False, "terminated": False}
    class _Stream:
        def __iter__(self): return iter(())
    class _Process:
        stdout = _Stream()
        stderr = _Stream()
        returncode = None
        def __init__(self, *_args, **_kwargs): self.poll_count = 0
        def poll(self):
            self.poll_count += 1
            if self.poll_count >= 2:
                stopped["value"] = True
            return self.returncode
        def terminate(self):
            stopped["terminated"] = True
            stopped["value"] = True
            self.returncode = -15
        def wait(self, timeout=None): return self.returncode
    monkeypatch.setattr(geometry.subprocess, "Popen", _Process)
    with pytest.raises(InterruptedError, match="cancelled"):
        geometry.import_cartesian_scan(
            source, progress_callback=lambda *_: None,
            is_running=lambda: not stopped["value"])
    assert stopped["terminated"]


def test_cartesian_export_rejects_unrepresentable_extra_root_content():
    from dpVision.parsers.parserE57 import _validate_cartesian_export_hierarchy
    from dpVision.transform import Transform
    grid = _fake_import_grid("scan")
    scan = Transform()
    scan.fromNumPy(np.eye(4) * np.array([[1000, 1000, 1000, 1000]] * 4))
    scan.addChild(grid)
    root = Transform()
    root.addChild(scan)
    root.addChild(Transform())
    import pytest
    with pytest.raises(ValueError, match="additional root hierarchy content"):
        _validate_cartesian_export_hierarchy(root, [grid])


def test_gui_cartesian_cancel_between_scans_discards_completed_scan(monkeypatch, tmp_path):
    import dpVision.parsers.e57_geometry as geometry
    from dpVision.parsers.parserE57 import E57LoaderWorker
    from dpVision.performance import PerformanceTrace

    worker = E57LoaderWorker(str(tmp_path / "fixture.e57"), "cartesian_resident")
    monkeypatch.setattr(geometry, "_xml_metadata", lambda _path, index: {
        "scan_name": f"scan-{index}", "pose": {}})
    calls = []
    def import_scan(_path, index, **_kwargs):
        calls.append(index)
        worker._is_running = False
        return _fake_import_grid("scan-0")
    monkeypatch.setattr(geometry, "import_cartesian_scan_gui", import_scan)
    emitted, failed = [], []
    worker.loadingFinished.connect(emitted.append)
    worker.errorOccurred.connect(failed.append)
    worker._is_running = True
    worker._run_cartesian(PerformanceTrace(source="synthetic.e57", mode="cartesian_resident"))
    assert calls == [0]
    assert not emitted
    assert failed and "cancelled" in failed[0].lower()


def test_cartesian_cancel_after_worker_exit_prevents_parent_mapping(monkeypatch, tmp_path):
    import dpVision.parsers.e57_geometry as geometry

    source = tmp_path / "published-cancel.e57"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(geometry, "_xml_metadata", lambda *_args: {
        "coordinate_fields": {"cartesianX": {}, "cartesianY": {}, "cartesianZ": {}},
        "scan_name": "fixture", "fields": {}})
    stopped = {"value": False}
    created = []
    original_mkdtemp = geometry.tempfile.mkdtemp
    def record_mkdtemp(*args, **kwargs):
        path = Path(original_mkdtemp(*args, **kwargs))
        created.append(path)
        return str(path)
    monkeypatch.setattr(geometry.tempfile, "mkdtemp", record_mkdtemp)
    class _Stream:
        def __iter__(self): return iter(())
    class _Process:
        stdout = _Stream()
        stderr = _Stream()
        returncode = 0
        def __init__(self, *_args, **_kwargs): pass
        def poll(self):
            stopped["value"] = True
            return 0
    monkeypatch.setattr(geometry.subprocess, "Popen", _Process)
    with pytest.raises(InterruptedError, match="cancelled"):
        geometry.import_cartesian_scan(
            source, progress_callback=lambda *_: None,
            is_running=lambda: not stopped["value"])
    assert len(created) == 1 and not created[0].exists()


def test_task_discards_worker_success_if_cancelled_before_gui_attachment():
    from PyQt5.QtCore import QObject, pyqtSignal
    from dpVision.gui.taskManager import Task

    class _Runner(QObject):
        progressStarted = pyqtSignal(int, int, int, str)
        progressValueChanged = pyqtSignal(int)
        progressTextChanged = pyqtSignal(str)
        progressFinished = pyqtSignal()
        finished = pyqtSignal(object)
        failed = pyqtSignal(object)
        def supports_runtime_cancel(self): return True
    class _Button(QObject):
        cancel_button_pressed = pyqtSignal()
        def setText(self, *_): pass
        def setValue(self, *_): pass
        def finish(self, *_): pass
        def setCancelVisible(self, *_): pass
    runner, button = _Runner(), _Button()
    task = Task(runner, button)
    finished, cancelled = [], []
    task.finished.connect(finished.append)
    task.cancelled.connect(lambda: cancelled.append(True))
    task.state = "cancelling"
    result = object()
    task._on_finished(result)
    assert not finished and cancelled == [True]
    assert task.state == "cancelled"


def test_cartesian_worker_phase_progress_changes_after_decode(monkeypatch, tmp_path):
    import dpVision.parsers.e57_geometry as geometry

    source = tmp_path / "phase-fixture.e57"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(geometry, "_xml_metadata", lambda *_args: {
        "coordinate_fields": {"cartesianX": {}, "cartesianY": {}, "cartesianZ": {}},
        "scan_name": "fixture", "fields": {}})
    class _Stream:
        def __init__(self, lines): self.lines = lines
        def __iter__(self): return iter(self.lines)
    class _Process:
        returncode = 0
        stdout = _Stream(["PERF:DECODING_COMPLETE:phase-op\n",
                          "PERF:STORAGE_READY:phase-op\n"])
        stderr = _Stream([])
        def __init__(self, *_args, **_kwargs): pass
        def poll(self): return 0
    monkeypatch.setattr(geometry.subprocess, "Popen", _Process)
    phases = []
    with pytest.raises(FileNotFoundError):
        geometry.import_cartesian_scan(
            source, progress_callback=lambda *_: None,
            is_running=lambda: True, phase_callback=phases.append,
            operation_id="phase-op")
    assert phases == ["Decoder complete; flushing and publishing storage",
                      "Storage published; mapping and materializing resident arrays"]


def test_cancelled_e57_mode_dialog_does_not_change_recent_file(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dpVision.gui import mainWindow as main_window_module
    from dpVision.gui.mainWindow import MainWindow
    source = tmp_path / "recent.e57"
    source.write_bytes(b"fixture")
    previous = [str(source)]
    settings = SimpleNamespace(value=lambda key, default=None: previous if key == "recentFiles" else default,
                               setValue=lambda *_: (_ for _ in ()).throw(AssertionError("settings changed")))
    monkeypatch.setattr(AP, "settings", settings)
    monkeypatch.setattr(main_window_module, "_get_e57_import_options",
                        lambda *_args, **_kwargs: None)
    window = MainWindow.__new__(MainWindow)
    assert window.load_file(str(source)) is None
    assert settings.value("recentFiles") == previous
