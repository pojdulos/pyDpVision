"""Production MainWindow-to-scene regressions for E57 GUI imports."""

from __future__ import annotations

import importlib.util
import os
import sys
import time

import pytest
from PyQt5.QtCore import QEventLoop, QTimer, QObject, pyqtSignal
from PyQt5.QtWidgets import QApplication

from dpVision import AP
from dpVision.gui import mainWindow as main_window_module
from dpVision.gui.mainWindow import MainWindow
from dpVision.gui.taskManager import ParserLoadTaskRunner, TaskManager
from dpVision.parsers.parserE57 import ParserE57, _iter_sphere_grids


class _Settings:
    def __init__(self):
        self.values = {"recentFiles": []}

    def value(self, key, default=None, **_kwargs):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value


class _AppHooks(QObject):
    mouseMovedSignal = pyqtSignal(tuple)
    mousePressedSignal = pyqtSignal(tuple)

    def onMouseMoveSlot(self, *_args):
        pass

    def onMousePressSlot(self, *_args):
        pass


def _fixture_generator():
    script = __import__("pathlib").Path(__file__).parents[2] / "tests" / "fixtures" / "e57_associated_fixture.py"
    spec = importlib.util.spec_from_file_location("r05_e57_fixture", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("mode", [
    "spherical", "cartesian_resident", "cartesian_disk",
])
@pytest.mark.parametrize("use_image", [False, True])
def test_mainwindow_e57_import_chain_attaches_scene_and_persists_options(
        tmp_path, monkeypatch, qapp, mode, use_image):
    from PIL import Image
    import numpy as np

    settings = _Settings()
    monkeypatch.setattr(AP, "settings", settings)
    AP.mainApp = _AppHooks()
    source = tmp_path / "integration.e57"
    fixture = _fixture_generator()
    expected = fixture.write_fixture(source, scan_count=2)
    if use_image:
        pixels = np.zeros((*expected["shape"], 3), dtype=np.uint8)
        pixels[..., 1] = 220
        for index in range(expected["scan_count"]):
            Image.fromarray(pixels).save(
                tmp_path / f"integration_{index}_color.jpg")
    monkeypatch.setattr(main_window_module, "_get_e57_import_options",
                        lambda *_args, **_kwargs: (mode, use_image))

    progress_events = []
    original_start_runner = TaskManager.start_runner
    def observe_runner(manager, runner, *args, **kwargs):
        if isinstance(runner, ParserLoadTaskRunner):
            runner.progressStarted.connect(lambda lo, hi, value, text:
                progress_events.append(("start", int(hi), int(value), str(text))))
            runner.progressValueChanged.connect(lambda value:
                progress_events.append(("value", int(value), "", "")))
        return original_start_runner(manager, runner, *args, **kwargs)
    monkeypatch.setattr(TaskManager, "start_runner", observe_runner)

    window = MainWindow()
    AP.mainWin = window
    completed = {"object": None, "error": None}
    loop = QEventLoop()
    started = window.load_file(
        str(source),
        on_success=lambda obj: (completed.__setitem__("object", obj), loop.quit()),
        on_error=lambda error=None: (completed.__setitem__("error", error), loop.quit()))
    assert started is True
    assert settings.value("e57ImportMode") == mode
    assert settings.value("e57UseAssociatedColorImage") is use_image
    task = window.taskManager._tasks[0]
    assert isinstance(task.runner.parser, ParserE57)
    assert task.runner.parser.mode == mode
    assert task.runner.parser.use_associated_color_image is use_image
    worker = task.runner.parser._worker
    assert worker is not None
    QTimer.singleShot(30000, loop.quit)
    loop.exec_()
    worker._thread.join(timeout=5.0)
    assert not worker._thread.is_alive()

    assert completed["error"] is None
    assert completed["object"] is not None
    grids = list(_iter_sphere_grids(completed["object"]))
    assert len(grids) == 2
    expected_source = "associated_external_jpeg" if use_image else "embedded_e57_point_rgb"
    assert all(grid.e57_color_provenance["source"] == expected_source for grid in grids)
    if use_image:
        for grid in grids:
            assert tuple(grid.get_rgb_at_indices(
                np.asarray([0]), np.asarray([0]))[0]) == (0, 220, 0)
    else:
        assert all(np.any(np.all(grid.rgb == (255, 0, 0), axis=-1))
                   for grid in grids)
    assert settings.value("recentFiles")[0] == str(source)
    assert window.workspace.m_data
    assert not window.taskManager._tasks
    if mode == "spherical" and not use_image:
        recent_action = window.menuRecentFiles.actions()[0]
        assert recent_action.data() == str(source)
        root_count = len(window.workspace.m_data)
        recent_loop = QEventLoop()
        recent_task_holder = {"worker": None}
        def wait_for_recent_load():
            if (len(window.workspace.m_data) > root_count
                    and not window.taskManager._tasks):
                recent_loop.quit()
            else:
                QTimer.singleShot(5, wait_for_recent_load)
        recent_action.trigger()
        recent_task = window.taskManager._tasks[0]
        recent_task_holder["worker"] = recent_task.runner.parser._worker
        wait_for_recent_load()
        QTimer.singleShot(30000, recent_loop.quit)
        recent_loop.exec_()
        recent_task_holder["worker"]._thread.join(timeout=5.0)
        assert not recent_task_holder["worker"]._thread.is_alive()
        assert len(window.workspace.m_data) == root_count + 1
    if mode.startswith("cartesian"):
        assert any(item[0] == "start" and item[1] == 100
                   for item in progress_events)
        indeterminate_indices = [index for index, item in enumerate(progress_events)
                                 if item[0] == "start" and item[1] == 0]
        assert indeterminate_indices
        assert any("Preparing scan metadata" in item[3]
                   for item in progress_events if item[0] == "start")
        assert any("associated color image" in item[3]
                   for item in progress_events if item[0] == "start") == use_image
        if any(item[0] == "value" and item[1] == 100 for item in progress_events):
            first_complete = next(index for index, item in enumerate(progress_events)
                                  if item[0] == "value" and item[1] == 100)
            assert any(index > first_complete for index in indeterminate_indices)
    window._close_decision_pending = True
    window.close()
    AP.mainWin = None


def test_parser_e57_constructor_has_explicit_backward_compatible_option(tmp_path):
    parser = ParserE57(str(tmp_path / "scan.e57"))
    assert parser.use_associated_color_image is True
    assert ParserE57(str(tmp_path / "scan.e57"), "spherical", False).use_associated_color_image is False


def test_mainwindow_e57_failure_and_cancellation_clean_up_tasks(
        tmp_path, monkeypatch, qapp):
    import threading
    from dpVision.parsers.parserE57 import E57LoaderWorker

    settings = _Settings()
    monkeypatch.setattr(AP, "settings", settings)
    AP.mainApp = _AppHooks()
    monkeypatch.setattr(main_window_module, "_get_e57_import_options",
                        lambda *_args, **_kwargs: ("cartesian_resident", False))
    window = MainWindow()
    AP.mainWin = window

    malformed = tmp_path / "malformed.e57"
    malformed.write_bytes(b"not an E57")
    failed = {"called": False}
    failure_loop = QEventLoop()
    assert window.load_file(str(malformed),
                            on_error=lambda *_args: (failed.__setitem__("called", True),
                                                     failure_loop.quit()))
    failure_worker = window.taskManager._tasks[0].runner.parser._worker
    QTimer.singleShot(10000, failure_loop.quit)
    failure_loop.exec_()
    failure_worker._thread.join(timeout=5.0)
    assert not failure_worker._thread.is_alive()
    assert failed["called"]
    assert not window.taskManager._tasks
    assert not window.workspace.m_data
    assert not settings.value("recentFiles")

    started = threading.Event()
    def wait_for_cancel(self):
        started.set()
        while self._is_running:
            time.sleep(0.005)
        self.errorOccurred.emit("cancelled")
    import time
    monkeypatch.setattr(E57LoaderWorker, "run", wait_for_cancel)
    fixture_source = tmp_path / "cancelled.e57"
    fixture_source.write_bytes(b"unused until cancellation")
    loop = QEventLoop()
    assert window.load_file(str(fixture_source))
    task = window.taskManager._tasks[0]
    worker = task.runner.parser._worker
    assert started.wait(5)
    task.cancel()
    def wait_for_cleanup():
        if not window.taskManager._tasks:
            loop.quit()
        else:
            QTimer.singleShot(5, wait_for_cleanup)
    wait_for_cleanup()
    QTimer.singleShot(10000, loop.quit)
    loop.exec_()
    worker._thread.join(timeout=5.0)
    assert not worker._thread.is_alive()
    assert not window.taskManager._tasks
    assert not window.workspace.m_data
    assert not settings.value("recentFiles")
    window._close_decision_pending = True
    window.close()
    AP.mainWin = None


def test_performance_logging_runtime_toggle_opens_session_and_restores_logger_state(
        tmp_path, monkeypatch, qapp):
    import logging

    settings = _Settings()
    monkeypatch.setattr(AP, "settings", settings)
    AP.mainApp = _AppHooks()
    performance_logger = logging.getLogger("dpVision.performance")
    fingerprint_logger = logging.getLogger("dpVision.fingerprint")
    monkeypatch.setattr(performance_logger, "level", logging.WARNING)
    monkeypatch.setattr(fingerprint_logger, "level", logging.WARNING)
    window = MainWindow()
    previous = {
        "dpVision.performance": (logging.WARNING, performance_logger.propagate),
        "dpVision.fingerprint": (logging.WARNING, fingerprint_logger.propagate),
    }

    window._set_performance_debug_logging(True)
    log_path = window._performance_log_path
    assert settings.value("diagnostics/performanceDebug") is True
    assert log_path.is_file()
    assert "APP_SESSION" in log_path.read_text(encoding="utf-8")
    assert performance_logger.isEnabledFor(logging.DEBUG)
    assert window._performance_log_handler in performance_logger.handlers
    assert window._performance_log_handler in fingerprint_logger.handlers
    from dpVision.performance import PerformanceTrace
    assert PerformanceTrace(source="test", mode="test").enabled

    window._set_performance_debug_logging(False)

    assert settings.value("diagnostics/performanceDebug") is False
    assert window._performance_log_handler is None
    assert performance_logger.level == previous["dpVision.performance"][0]
    assert fingerprint_logger.level == previous["dpVision.fingerprint"][0]
    assert performance_logger.propagate == previous["dpVision.performance"][1]
    assert fingerprint_logger.propagate == previous["dpVision.fingerprint"][1]
    assert not PerformanceTrace(source="test", mode="test").enabled
    window._close_decision_pending = True
    window.close()
