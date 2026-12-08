import sys

import pytest
from PyQt5.QtWidgets import QApplication

from dpVision import AP, AnnotationPath
from dpVision.gui.dockWidgetPythonConsole import DockWidgetPythonConsole


@pytest.fixture(scope="module")
def qapp():
	return QApplication.instance() or QApplication([])


@pytest.fixture
def console(qapp):
	widget = DockWidgetPythonConsole()
	yield widget
	widget.close()


def test_construction_is_idle_and_namespace_persists(console):
	assert console.namespace["AP"] is AP
	assert console.namespace["dpVision"].AP is AP
	assert "x" not in console.namespace
	console._execute_line("x = 41")
	console._execute_line("x + 1")
	assert console.namespace["x"] == 41
	assert "42" in console.output.toPlainText()


def test_stdout_exceptions_and_syntax_errors_are_displayed(console):
	original_stdout, original_stderr = sys.stdout, sys.stderr
	console._execute_line("print('hello')")
	console._execute_line("1 / 0")
	console._execute_line("if True print('bad')")
	text = console.output.toPlainText()
	assert "hello" in text
	assert "ZeroDivisionError" in text
	assert "SyntaxError" in text
	assert sys.stdout is original_stdout
	assert sys.stderr is original_stderr


def test_interactive_multiline_block(console):
	console._execute_line("total = 0")
	console._execute_line("for value in range(3):")
	assert console._continuation
	console._execute_line("    total += value")
	assert console._continuation
	console._execute_line("")
	assert not console._continuation
	assert console.namespace["total"] == 3


def test_helpers_read_live_workspace_state(monkeypatch, console):
	first, second = object(), object()
	workspace = type("WorkspaceStub", (), {})()
	workspace.m_data = [first]
	workspace.m_currentObject = first
	dock = type("WorkspaceDockStub", (), {})()
	dock.selection = [first]
	dock.getSelectedObjects = lambda: dock.selection
	window = type("WindowStub", (), {})()
	window.workspace = workspace
	window.dock = {"workspace": dock}
	monkeypatch.setattr(AP, "mainWin", window)
	assert console.namespace["scene"]() is workspace.m_data
	assert console.namespace["selected"]() == [first]
	assert console.namespace["current"]() is first
	dock.selection = [second]
	workspace.m_data.append(second)
	workspace.m_currentObject = second
	assert console.namespace["selected"]() == [second]
	assert console.namespace["current"]() is second


def test_ap_add_object_uses_host_workspace(monkeypatch, console):
	workspace = type("WorkspaceStub", (), {"m_data": []})()
	workspace.m_currentObject = None
	added = []
	dock = type("WorkspaceDockStub", (), {})()
	dock.getSelectedObjects = lambda: []
	dock.addNewItem = lambda obj, parent=None: added.append((obj, parent))
	properties = type("PropertiesStub", (), {})()
	properties.selectionChanged = lambda obj: None
	window = type("WindowStub", (), {})()
	window.workspace = workspace
	window.dock = {"workspace": dock, "properties": properties}
	monkeypatch.setattr(AP, "mainWin", window)
	monkeypatch.setattr(AP, "updateAllViews", lambda: None)
	path = AnnotationPath([[0, 0, 0], [1, 0, 0]])
	AP.addObject(path)
	assert workspace.m_data == [path]
	assert added == [(path, None)]
	assert console.namespace["scene"]()[0] is path


def test_history_and_visibility_retain_session(console):
	console._execute_line("answer = 7")
	console.history_previous()
	assert console.input.toPlainText() == "answer = 7"
	console.hide()
	console.show()
	assert console.namespace["answer"] == 7


def test_nested_execution_is_rejected(console):
	console._busy = True
	console._execute_line("x = 1")
	assert "already executing" in console.output.toPlainText()
	assert "x" not in console.namespace
