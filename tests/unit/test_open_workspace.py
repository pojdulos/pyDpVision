"""Regression tests for explicit ATMDL/DPW workspace document roots."""

import numpy as np
import pytest
import threading
import time
from PyQt5.QtCore import QObject
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMainWindow

from dpVision import Mesh, Parser, Transform
from dpVision.parsers.parserATMDL import (
	_ATMDLParseError, ATMDLInclusionCycleError, WriterATMDL,
)
from dpVision.gui import mainWindow as main_window_module
from dpVision.gui.mainWindow import MainWindow
from dpVision.gui.taskManager import TaskManager, WorkspaceLoadTaskRunner


IDENTITY = "[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]"


def _write(path, content):
	path.write_text(content, encoding="utf-8")
	return path


@pytest.mark.parametrize("extension", [".atmdl", ".dpw"])
def test_open_document_accepts_empty_scene_and_preserves_legacy_empty_wrapper(tmp_path, extension):
	path = _write(tmp_path / f"empty{extension}", "")
	assert Parser.load_document(str(path), strict=True) == []
	legacy = Parser.load(str(path))
	assert isinstance(legacy, Transform)
	assert legacy.children() == []


def test_document_roots_preserve_order_authored_transforms_and_hierarchy(tmp_path):
	nonidentity = "[1,0,0,5,0,1,0,6,0,0,1,7,0,0,0,1]"
	path = _write(tmp_path / "roots.atmdl", f"""
transformation {{ matrix {IDENTITY} label "identity root"
  transformation {{ matrix {nonidentity} label "nested transform" }}
}}
transformation {{ matrix {nonidentity} label "translated root" }}
""")
	roots = Parser.load_document(str(path), strict=True)
	assert len(roots) == 2
	assert all(isinstance(root, Transform) for root in roots)
	assert [root.label for root in roots] == ["identity root", "translated root"]
	assert np.allclose(roots[0].matrix, np.eye(4))
	assert np.allclose(roots[0].children()[0].matrix[:3, 3], [5, 6, 7])
	assert np.allclose(roots[1].matrix[:3, 3], [5, 6, 7])
	assert roots[0].children()[0].parent is roots[0]

	legacy = Parser.load(str(path))
	assert isinstance(legacy, Transform)
	assert legacy.children()[0].label == "identity root"
	assert legacy.children()[1].label == "translated root"


def test_single_identity_transform_is_preserved_as_authored_root_with_document_source(tmp_path):
	path = _write(tmp_path / "identity.atmdl", f'transformation {{ matrix {IDENTITY} label "identity" }}\n')
	roots = Parser.load_document(str(path), strict=True)
	assert len(roots) == 1
	assert isinstance(roots[0], Transform)
	assert roots[0].label == "identity"
	assert np.array_equal(roots[0].matrix, np.eye(4))
	assert Parser.get_source_reference(roots[0])["path"] == str(path.resolve())


def test_document_roots_roundtrip_workspace_writer_without_synthetic_root(tmp_path):
	mesh = Mesh()
	mesh.m_vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
	mesh.m_faces = np.array([[0, 1, 2]], dtype=np.uint32)
	mesh.label = "triangle mesh"
	geometry = _write(
		tmp_path / "triangle.obj",
		"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
	)
	Parser.mark_loaded_from_path(mesh, str(geometry))
	transform = Transform()
	transform.translate([3, 4, 5])
	transform.label = "authored transform"
	transform.addChild(mesh)

	path = tmp_path / "saved.dpw"
	identity_root = Transform()
	identity_root.label = "second authored root"
	assert WriterATMDL.save([transform, identity_root], str(path))
	roots = Parser.load_document(str(path), strict=True)
	assert len(roots) == 2
	assert isinstance(roots[0], Transform)
	assert isinstance(roots[0].children()[0], Mesh)
	assert roots[0].children()[0].label == "triangle mesh"
	assert np.allclose(roots[0].matrix[:3, 3], [3, 4, 5])
	assert isinstance(roots[1], Transform)
	assert roots[1].label == "second authored root"


def test_strict_workspace_load_resolves_relative_geometry_and_preserves_source(tmp_path):
	geometry = _write(
		tmp_path / "geometry.obj",
		"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
	)
	scene = _write(tmp_path / "scene.atmdl", 'shell { file "geometry.obj" label "external" }\n')
	root = Parser.load_document(str(scene), strict=True)[0]
	assert isinstance(root, Mesh)
	assert root.label == "external"
	assert root.m_vertices.shape == (3, 3)
	assert root.m_faces.shape == (1, 3)
	assert Parser.get_source_reference(root)["path"] == str(geometry.resolve())


def test_strict_workspace_load_fails_missing_assets_and_malformed_properties(tmp_path):
	missing = _write(tmp_path / "missing.atmdl", 'shell { file "absent.obj" }\n')
	with pytest.raises(_ATMDLParseError, match="required external geometry source"):
		Parser.load_document(str(missing), strict=True)
	# Ordinary import retains its legacy generic-shell fallback.
	assert isinstance(Parser.load(str(missing)), Transform)

	malformed = _write(tmp_path / "malformed.dpw", "transformation { matrix [1,2e] }\n")
	with pytest.raises(_ATMDLParseError):
		Parser.load_document(str(malformed), strict=True)


def test_strict_workspace_load_fails_inclusion_cycles(tmp_path):
	first = _write(tmp_path / "first.atmdl", 'shell { file "second.dpw" }\n')
	_write(tmp_path / "second.dpw", 'shell { file "first.atmdl" }\n')
	with pytest.raises(ATMDLInclusionCycleError):
		Parser.load_document(str(first), strict=True)


def test_strict_mode_propagates_into_nested_permissive_document_and_resets_after_failure(tmp_path):
	outer = _write(tmp_path / "outer.atmdl", 'shell { file "nested.dpw" }\n')
	nested = _write(tmp_path / "nested.dpw", "unrecognized_object { }\n")
	with pytest.raises(_ATMDLParseError, match="failed to parse document object"):
		Parser.load_document(str(outer), strict=True)

	# The next ordinary import of the same permissive input succeeds.
	assert isinstance(Parser.load(str(outer)), Transform)


@pytest.mark.parametrize("animation_body", [
	"sequence { frame { time 1 } unknown_child { } }",
	"sequence { frame malformed_frame }",
	"sequence malformed_sequence",
	"sequence { frame { time 1",
])
def test_strict_animation_rejects_unknown_children_and_malformed_sequence_or_frame(tmp_path, animation_body):
	path = _write(tmp_path / "animation.atmdl", f"animation {{ {animation_body} }}\n")
	with pytest.raises(_ATMDLParseError):
		Parser.load_document(str(path), strict=True)
	# Existing ordinary import remains permissive for these legacy inputs.
	assert isinstance(Parser.load(str(path)), Transform)


@pytest.mark.parametrize("file_property", ['file ""', "file {}", 'file "missing.obj"'])
def test_strict_shell_rejects_empty_or_invalid_required_file_reference(tmp_path, file_property):
	path = _write(tmp_path / "shell.atmdl", f"shell {{ {file_property} }}\n")
	with pytest.raises(_ATMDLParseError):
		Parser.load_document(str(path), strict=True)
	assert isinstance(Parser.load(str(path)), Transform)

class _TaskManagerStub(QObject):
	def __init__(self, *, error=None, result=None, cancel_before_success=False, queued_cancel=False):
		super().__init__()
		self.error = error
		self.result = result
		self.cancel_before_success = cancel_before_success
		self.queued_cancel = queued_cancel
		self.started = False

	def start_runner(self, runner, *, on_success, on_error, **_kwargs):
		self.started = True
		if self.queued_cancel:
			_kwargs.get("on_cancelled", lambda: None)()
			return object()
		if self.error is not None:
			if self.cancel_before_success:
				runner.cancel()
			on_error(self.error)
		elif self.result is not None:
			if self.cancel_before_success:
				runner.cancel()
			on_success(self.result)
		return object()


class _LoadDialogStub:
	instances = []

	def __init__(self, _parent):
		self.closed = False
		self.task = None
		self.deleted = False
		self.__class__.instances.append(self)

	def show(self):
		pass

	def close(self):
		self.closed = True

	def finish(self):
		self.closed = True

	def bind_task(self, task):
		self.task = task

	def deleteLater(self):
		self.deleted = True


def _use_load_dialog_stub(monkeypatch):
	_LoadDialogStub.instances = []
	monkeypatch.setattr(main_window_module, "_WorkspaceLoadDialog", _LoadDialogStub)


def _assert_load_dialog_released():
	dialog = _LoadDialogStub.instances[-1]
	assert dialog.closed
	assert dialog.task is None
	assert dialog.deleted


def test_cancelled_or_failed_workspace_replacement_preserves_existing_roots(tmp_path, monkeypatch):
	from PyQt5.QtWidgets import QMessageBox

	path = _write(tmp_path / "replacement.atmdl", "")
	_use_load_dialog_stub(monkeypatch)
	original = Transform()
	workspace = type("WorkspaceStub", (), {"m_data": [original]})()
	no_task_manager = _TaskManagerStub()
	window = type("MainWindowStub", (), {"workspace": workspace, "taskManager": no_task_manager})()
	monkeypatch.setattr(QMessageBox, "question", lambda *_args, **_kwargs: QMessageBox.No)
	assert MainWindow.load_workspace(window, str(path)) is False
	assert workspace.m_data == [original]
	assert not no_task_manager.started

	error_task_manager = _TaskManagerStub(error=RuntimeError("required asset is missing"))
	window.taskManager = error_task_manager
	monkeypatch.setattr(QMessageBox, "warning", lambda *_args, **_kwargs: None)
	assert MainWindow.load_workspace(window, str(path), confirm=False) is True
	assert workspace.m_data == [original]
	_assert_load_dialog_released()

	# A parser error after cancellation is treated as cancellation, not a load alert.
	cancelled_error_manager = _TaskManagerStub(
		error=RuntimeError("late parser failure"), cancel_before_success=True,
	)
	window.taskManager = cancelled_error_manager
	monkeypatch.setattr(QMessageBox, "warning", lambda *_args, **_kwargs: pytest.fail("cancelled parser error showed a dialog"))
	assert MainWindow.load_workspace(window, str(path), confirm=False) is True
	assert workspace.m_data == [original]
	_assert_load_dialog_released()


def test_cancellation_after_result_production_before_gui_application_discards_roots(tmp_path, monkeypatch):
	_use_load_dialog_stub(monkeypatch)
	path = _write(tmp_path / "replacement.atmdl", "")
	original = Transform()
	workspace = type("WorkspaceStub", (), {"m_data": [original]})()
	task_manager = _TaskManagerStub(result=[Transform()], cancel_before_success=True)
	window = type("MainWindowStub", (), {"workspace": workspace, "taskManager": task_manager})()
	monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args, **_kwargs: pytest.fail("cancelled task showed an error"))
	assert MainWindow.load_workspace(window, str(path), confirm=False) is True
	assert workspace.m_data == [original]
	assert not window._workspace_load_pending
	assert _LoadDialogStub.instances[-1].closed
	_assert_load_dialog_released()


def test_cancelled_load_releases_dialog_and_pending_guard_preserves_workspace(tmp_path, monkeypatch):
	_use_load_dialog_stub(monkeypatch)
	path = _write(tmp_path / "replacement.atmdl", "")
	original = Transform()
	workspace = type("WorkspaceStub", (), {"m_data": [original]})()
	queued_manager = _TaskManagerStub(queued_cancel=True)
	status = type("StatusBarStub", (), {"showMessage": lambda *_args: None})()
	window = type("MainWindowStub", (), {
		"workspace": workspace,
		"taskManager": queued_manager,
		"statusBar": status,
	})()
	assert MainWindow.load_workspace(window, str(path), confirm=False) is True
	assert workspace.m_data == [original]
	assert not window._workspace_load_pending
	_assert_load_dialog_released()

	# A second Open Workspace request while the first is pending is rejected.
	pending_manager = _TaskManagerStub()
	window.taskManager = pending_manager
	window._workspace_load_pending = True
	assert MainWindow.load_workspace(window, str(path), confirm=False) is False
	assert not pending_manager.started
	assert workspace.m_data == [original]


def test_workspace_load_lock_is_application_modal(qt_app):
	dialog = main_window_module._WorkspaceLoadDialog(None)
	assert dialog.windowModality() == Qt.ApplicationModal
	dialog.reject()
	from PyQt5 import sip
	sip.delete(dialog)
	qt_app.processEvents()
	assert QApplication.activeModalWidget() is None


@pytest.fixture
def qt_app():
	return QApplication.instance() or QApplication([])


def test_task_framework_queued_and_running_cancel_update_workspace_runner_state(tmp_path, monkeypatch, qt_app):
	path = _write(tmp_path / "queued.atmdl", "")
	main_window = QMainWindow()
	main_window.statusBar = main_window.statusBar()
	task_manager = TaskManager(main_window)
	task_manager.set_kind_limit("load", 0)
	queued_runner = WorkspaceLoadTaskRunner(str(path), parent=task_manager)
	queued_cancelled = threading.Event()
	queued_task = task_manager.start_runner(
		queued_runner, on_cancelled=queued_cancelled.set, kind="load",
	)
	assert queued_task.state == "queued"
	queued_task.cancel()
	assert queued_cancelled.is_set()
	assert task_manager._queue == []
	assert task_manager._tasks == []
	assert not queued_runner.is_cancelled()

	started = threading.Event()
	release = threading.Event()
	def blocked_load(_path, *, strict):
		assert strict
		started.set()
		release.wait(5)
		return [Transform()]

	monkeypatch.setattr(Parser, "load_document", staticmethod(blocked_load))
	task_manager.set_kind_limit("load", 1)
	running_runner = WorkspaceLoadTaskRunner(str(path), parent=task_manager)
	running_task = task_manager.start_runner(running_runner, kind="load")
	finished = threading.Event()
	results = []
	# Add an observer to the task manager's real result callback boundary.
	running_task.finished.connect(lambda result: (results.append(result), finished.set()))
	assert started.wait(5)
	running_task.cancel()
	assert running_task.state == "cancelling"
	assert running_runner.is_cancelled()
	release.set()
	deadline = time.monotonic() + 5
	while not finished.is_set() and time.monotonic() < deadline:
		qt_app.processEvents()
		time.sleep(0.01)
	assert finished.is_set()
	assert running_runner.is_cancelled()
	assert task_manager._tasks == []
	assert task_manager._queue == []
	assert len(results) == 1

	main_window.close()
	main_window.deleteLater()
	qt_app.processEvents()


def test_successful_replacement_updates_workspace_tree_properties_recent_and_viewers(tmp_path, monkeypatch):
	from dpVision.globals import AP

	_use_load_dialog_stub(monkeypatch)
	path = _write(tmp_path / "replacement.dpw", "")
	root = Transform()
	workspace = type("WorkspaceStub", (), {"m_data": [Transform()], "m_checked": [1], "m_currentObject": root})()
	workspace_dock = type("WorkspaceDockStub", (), {"rebuildTree": lambda self: setattr(self, "rebuilt", True)})()
	properties_dock = type("PropertiesDockStub", (), {"selectionChanged": lambda self, obj: setattr(self, "selection", obj)})()
	dock = {"workspace": workspace_dock, "properties": properties_dock}
	updates = []
	task_manager = _TaskManagerStub(result=[root])
	window = type("MainWindowStub", (), {
		"workspace": workspace,
		"taskManager": task_manager,
		"dock": dock,
		"update_recent_files": lambda self, file_path: updates.append(file_path),
	})()
	monkeypatch.setattr(AP, "updateAllViews", lambda: updates.append("viewers"))
	assert MainWindow.load_workspace(window, str(path), confirm=False) is True
	assert workspace.m_data == [root]
	assert workspace.m_checked == []
	assert workspace.m_currentObject is None
	assert workspace_dock.rebuilt
	assert properties_dock.selection is None
	assert updates == [str(path), "viewers"]
	assert not window._workspace_load_pending
	_assert_load_dialog_released()


def test_successful_empty_document_replaces_nonempty_workspace(tmp_path, monkeypatch):
	from dpVision.globals import AP

	_use_load_dialog_stub(monkeypatch)
	path = _write(tmp_path / "empty.atmdl", "")
	original = Transform()
	workspace = type("WorkspaceStub", (), {"m_data": [original], "m_checked": [original], "m_currentObject": original})()
	workspace_dock = type("WorkspaceDockStub", (), {"rebuildTree": lambda self: setattr(self, "rebuilt", True)})()
	properties_dock = type("PropertiesDockStub", (), {"selectionChanged": lambda self, obj: setattr(self, "selection", obj)})()
	updates = []
	window = type("MainWindowStub", (), {
		"workspace": workspace,
		"taskManager": _TaskManagerStub(result=[]),
		"dock": {"workspace": workspace_dock, "properties": properties_dock},
		"update_recent_files": lambda self, file_path: updates.append(file_path),
	})()
	monkeypatch.setattr(AP, "updateAllViews", lambda: updates.append("viewers"))
	assert MainWindow.load_workspace(window, str(path), confirm=False) is True
	assert workspace.m_data == []
	assert workspace.m_checked == []
	assert workspace.m_currentObject is None
	assert workspace_dock.rebuilt
	assert properties_dock.selection is None
	_assert_load_dialog_released()
