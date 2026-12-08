import sys
import builtins
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest

from dpVision import AP, AnnotationPath, Mesh
from dpVision.object import Object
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


def test_output_input_splitter_is_resizable_noncollapsible_and_outside_buttons(console, qapp):
	splitter = console.output_splitter
	assert splitter.orientation() == Qt.Vertical
	assert splitter.widget(0) is console.output
	assert splitter.widget(1) is console.input
	assert not splitter.childrenCollapsible()
	assert not splitter.isCollapsible(0)
	assert not splitter.isCollapsible(1)
	assert console.output.minimumHeight() >= 80
	assert console.input.minimumHeight() >= 45
	assert splitter.count() == 2
	assert console.tabs.count() == 2
	assert console.tabs.tabText(0) == "Input"
	assert console.tabs.tabText(1) == "Output"
	assert console.runScriptButton.parent() is console.widget()
	assert console.minimumSizeHint().width() < 650
	assert console.copyButton.toolTip()
	assert console.clearButton.toolTip()
	assert console.helpButton.toolTip()
	console.show()
	qapp.processEvents()
	sizes = splitter.sizes()
	console.hide()
	console.show()
	qapp.processEvents()
	assert splitter.sizes() == sizes


def test_console_splitter_sizes_use_qsettings(monkeypatch, console, qapp):
	class SettingsStub:
		def __init__(self):
			self.values = {"pythonConsole/splitterSizes": [210, 70]}

		def value(self, key, default=None):
			return self.values.get(key, default)

		def setValue(self, key, value):
			self.values[key] = value

	settings = SettingsStub()
	monkeypatch.setattr(AP, "settings", settings)
	console.resize(500, 400)
	console.show()
	qapp.processEvents()
	console._restore_splitter_sizes()
	qapp.processEvents()
	loaded_sizes = console.output_splitter.sizes()
	assert loaded_sizes[0] / sum(loaded_sizes) == pytest.approx(0.75, abs=0.05)
	console.output_splitter.setSizes([180, 90])
	qapp.processEvents()
	console._save_splitter_sizes()
	assert settings.value("pythonConsole/splitterSizes") == console.output_splitter.sizes()


def test_layout_switches_preserve_widgets_and_session_state(console, qapp):
	input_widget, output_widget, interpreter = console.input, console.output, console.interpreter
	splitter = console.output_splitter
	input_page, output_page = console._input_tab, console._output_tab
	console.show()
	qapp.processEvents()
	console.input.setPlainText("preserved source")
	cursor = console.input.textCursor()
	cursor.setPosition(0)
	cursor.setPosition(9, cursor.KeepAnchor)
	console.input.setTextCursor(cursor)
	console.write_output("preserved output\n")
	console._execute_line("layout_value = 42")
	console._execute_line("if True:")
	assert console._continuation
	console.history.append("history entry")
	for layout_name in ("side_by_side", "tabs", "top_bottom", "tabs", "side_by_side", "top_bottom"):
		console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData(layout_name))
		qapp.processEvents()
		assert console.input is input_widget
		assert console.output is output_widget
		assert console.interpreter is interpreter
		assert console.namespace["layout_value"] == 42
		assert console.input.toPlainText() == "preserved source"
		assert console.input.textCursor().selectedText() == "preserved"
		assert "preserved output" in console.output.toPlainText()
		assert console.history[-1] == "history entry"
		assert console._continuation
		assert console.tabs.count() == 2
		assert console.tabs.widget(0) is input_page
		assert console.tabs.widget(1) is output_page
		assert [console.tabs.tabText(i) for i in range(console.tabs.count())] == ["Input", "Output"]
		if layout_name == "tabs":
			assert console.input.parentWidget() is input_page
			assert console.output.parentWidget() is output_page
			console.tabs.setCurrentWidget(input_page)
			qapp.processEvents()
			assert console.input.isVisible() and not console.output.isVisible()
			console.tabs.setCurrentWidget(output_page)
			qapp.processEvents()
			assert console.output.isVisible() and not console.input.isVisible()
			console.tabs.setCurrentWidget(input_page)
		else:
			assert console.input.parentWidget() is splitter
			assert console.output.parentWidget() is splitter
			assert console.input.isVisible() and console.output.isVisible()
		assert console.input.textCursor().selectedText() == "preserved"
	assert console.output_splitter.orientation() == Qt.Vertical
	assert console.output_splitter.widget(0) is output_widget
	assert console.output_splitter.widget(1) is input_widget
	assert console.output_splitter.count() == 2
	assert console.tabs.count() == 2
	console.cancel_pending()


def test_layout_settings_restore_and_invalid_values_fall_back(monkeypatch, console, qapp):
	class SettingsStub:
		def __init__(self, values):
			self.values = dict(values)
		def value(self, key, default=None):
			return self.values.get(key, default)
		def setValue(self, key, value):
			self.values[key] = value

	settings = SettingsStub({
		"pythonConsole/layout": "side_by_side",
		"pythonConsole/verticalSplitterSizes": [210, 70],
		"pythonConsole/horizontalSplitterSizes": [100, 300],
	})
	monkeypatch.setattr(AP, "settings", settings)
	reopened = DockWidgetPythonConsole()
	reopened.resize(600, 400)
	reopened.show()
	qapp.processEvents()
	qapp.processEvents()
	assert reopened.layoutComboBox.currentData() == "side_by_side"
	assert reopened.output_splitter.orientation() == Qt.Horizontal
	assert reopened._splitter_defaults["side_by_side"] == [100, 300]
	assert reopened.output_splitter.sizes()[0] / sum(reopened.output_splitter.sizes()) == pytest.approx(.25, abs=.05), reopened.output_splitter.sizes()
	reopened.layoutComboBox.setCurrentIndex(reopened.layoutComboBox.findData("top_bottom"))
	qapp.processEvents()
	assert settings.values["pythonConsole/layout"] == "top_bottom"
	assert reopened.output_splitter.sizes()[0] / sum(reopened.output_splitter.sizes()) == pytest.approx(.75, abs=.05)
	reopened.close()

	settings.values = {"pythonConsole/layout": "not-a-layout", "pythonConsole/splitterSizes": [210, 70]}
	fallback = DockWidgetPythonConsole()
	fallback.resize(500, 400)
	fallback.show()
	qapp.processEvents()
	assert fallback.layoutComboBox.currentData() == "top_bottom"
	assert fallback.output_splitter.sizes()[0] / sum(fallback.output_splitter.sizes()) == pytest.approx(.75, abs=.05)
	fallback.close()

	settings.values = {
		"pythonConsole/verticalSplitterSizes": ["bad", 0],
		"pythonConsole/horizontalSplitterSizes": [1],
	}
	invalid = DockWidgetPythonConsole()
	assert invalid.output_splitter.orientation() == Qt.Vertical
	assert invalid._splitter_defaults["top_bottom"] == [240, 80]
	assert invalid._splitter_defaults["side_by_side"] == [320, 320]
	invalid.close()


def test_legacy_splitter_setting_is_used_without_new_vertical_value(monkeypatch, console):
	class SettingsStub:
		values = {"pythonConsole/splitterSizes": [210, 70]}
		def value(self, key, default=None):
			return self.values.get(key, default)
		def setValue(self, key, value):
			self.values[key] = value
	settings = SettingsStub()
	monkeypatch.setattr(AP, "settings", settings)
	console._restore_splitter_sizes()
	assert console._splitter_defaults["top_bottom"] == [210, 70]


def test_splitter_orientation_sizes_persist_independently(monkeypatch, console, qapp):
	class SettingsStub:
		values = {}
		def value(self, key, default=None):
			return self.values.get(key, default)
		def setValue(self, key, value):
			self.values[key] = list(value) if isinstance(value, list) else value
	settings = SettingsStub()
	monkeypatch.setattr(AP, "settings", settings)
	console.resize(600, 400)
	console.show()
	qapp.processEvents()
	console._layout_name = "top_bottom"
	console.output_splitter.setSizes([200, 100])
	console._save_splitter_sizes()
	vertical = settings.values["pythonConsole/verticalSplitterSizes"]
	console._apply_layout("side_by_side")
	console.output_splitter.setSizes([100, 300])
	qapp.processEvents()
	console._save_splitter_sizes()
	horizontal = settings.values["pythonConsole/horizontalSplitterSizes"]
	console._apply_layout("top_bottom")
	assert settings.values["pythonConsole/verticalSplitterSizes"] == vertical
	assert settings.values["pythonConsole/horizontalSplitterSizes"] == horizontal
	assert settings.values["pythonConsole/splitterSizes"] == vertical


def test_splitter_preferences_survive_rapid_switches_and_constraints(monkeypatch, console, qapp):
	class SettingsStub:
		def __init__(self):
			self.values = {
				"pythonConsole/verticalSplitterSizes": [300, 100],
				"pythonConsole/horizontalSplitterSizes": [100, 300],
			}
		def value(self, key, default=None):
			return self.values.get(key, default)
		def setValue(self, key, value):
			self.values[key] = list(value) if isinstance(value, list) else value
	settings = SettingsStub()
	monkeypatch.setattr(AP, "settings", settings)
	console._restore_splitter_sizes()
	console.resize(360, 220)
	console.show()
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData("side_by_side"))
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData("tabs"))
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData("top_bottom"))
	qapp.processEvents()
	assert console.output_splitter.orientation() == Qt.Vertical
	assert console._splitter_defaults["top_bottom"] == [300, 100]
	assert settings.values["pythonConsole/verticalSplitterSizes"] == [300, 100]
	assert settings.values["pythonConsole/horizontalSplitterSizes"] == [100, 300]
	console.hide()
	console.resize(900, 520)
	console.show()
	qapp.processEvents()
	qapp.processEvents()
	sizes = console.output_splitter.sizes()
	assert sizes[0] / sum(sizes) == pytest.approx(.75, abs=.08), (console.output_splitter.height(), sizes)
	assert settings.values["pythonConsole/verticalSplitterSizes"] == [300, 100]
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData("side_by_side"))
	qapp.processEvents()
	sizes = console.output_splitter.sizes()
	assert sizes[0] / sum(sizes) == pytest.approx(.25, abs=.08)
	assert settings.values["pythonConsole/horizontalSplitterSizes"] == [100, 300]


def test_keep_input_run_only_persistence_and_repeated_edits(monkeypatch, console):
	class SettingsStub:
		def __init__(self):
			self.values = {}
		def value(self, key, default=None):
			return self.values.get(key, default)
		def setValue(self, key, value):
			self.values[key] = value
	settings = SettingsStub()
	monkeypatch.setattr(AP, "settings", settings)
	assert not console.keepInputCheckBox.isChecked()
	console.keepInputCheckBox.setChecked(True)
	assert settings.values["pythonConsole/keepInput"] is True
	console.input.setPlainText("repeat_value = 3")
	console.runButton.click()
	assert console.input.toPlainText() == "repeat_value = 3"
	assert console.namespace["repeat_value"] == 3
	console.input.setPlainText("repeat_value += 4")
	console.runButton.click()
	assert console.namespace["repeat_value"] == 7
	assert console.input.toPlainText() == "repeat_value += 4"
	console.input.setPlainText("raise RuntimeError('retained after failure')")
	console.runButton.click()
	assert console.input.toPlainText() == "raise RuntimeError('retained after failure')"
	assert "RuntimeError: retained after failure" in console.output.toPlainText()
	console.input.setPlainText("4 + 5")
	console.runButton.click()
	assert console.input.toPlainText() == "4 + 5"
	assert console.output.toPlainText().endswith("9\n>>> ")
	reopened = DockWidgetPythonConsole()
	assert reopened.keepInputCheckBox.isChecked()
	reopened.close()

	console.input.setPlainText("step_value = 9\nsecond_line = 10")
	console.stepButton.click()
	assert console.input.toPlainText() == "second_line = 10"
	assert console.namespace["step_value"] == 9
	console.input.setPlainText("if True print('bad')")
	console.runButton.click()
	assert console.input.toPlainText() == "if True print('bad')"
	console._execute_line("if True:")
	console.input.setPlainText("rejected_run = True")
	console.runButton.click()
	assert console.input.toPlainText() == "rejected_run = True"
	assert "rejected_run" not in console.namespace
	console.cancel_pending()


def test_tabs_run_step_rejection_and_script_switch_policy(console, tmp_path, qapp):
	console.show()
	qapp.processEvents()
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData("tabs"))
	console.tabs.setCurrentWidget(console._input_tab)
	console.input.setFocus()
	console.input.setPlainText("tab_run_value = 1")
	console.runButton.click()
	assert console.tabs.currentWidget() is console._output_tab
	assert qapp.focusWidget() is console.output
	console.tabs.setCurrentWidget(console._input_tab)
	console.input.setPlainText("if True:")
	console.stepButton.click()
	assert console.tabs.currentWidget() is console._input_tab
	assert console._continuation
	console.input.setPlainText("rejected_tab_value = True")
	console.runButton.click()
	assert console.tabs.currentWidget() is console._input_tab
	assert console.input.toPlainText() == "rejected_tab_value = True"
	console.cancel_pending()
	script = tmp_path / "accepted.py"
	script.write_text("tab_script_value = True\n", encoding="utf-8")
	console.run_script(script)
	assert console.tabs.currentWidget() is console._input_tab
	console.run_script(script, switch_to_output=True)
	assert console.tabs.currentWidget() is console._output_tab
	console.tabs.setCurrentWidget(console._input_tab)
	console.run_last_script()
	assert console.tabs.currentWidget() is console._output_tab


def test_echo_code_setting_persists_and_run_checkbox_controls_echo(monkeypatch, console):
	class SettingsStub:
		def __init__(self):
			self.values = {"pythonConsole/echoCode": True}
		def value(self, key, default=None):
			return self.values.get(key, default)
		def setValue(self, key, value):
			self.values[key] = value

	settings = SettingsStub()
	monkeypatch.setattr(AP, "settings", settings)
	console.echoCodeCheckBox.setChecked(False)
	assert settings.values["pythonConsole/echoCode"] is False
	console.input.setPlainText("echo_value = 12")
	console.runButton.click()
	assert console.namespace["echo_value"] == 12
	assert "[Run: 1 source line]" in console.output.toPlainText()
	assert "echo_value = 12" not in console.output.toPlainText()
	console.echoCodeCheckBox.setChecked(True)
	console.input.setPlainText("echo_value = 13")
	console.runButton.click()
	assert "echo_value = 13" in console.output.toPlainText()
	reopened = DockWidgetPythonConsole()
	assert reopened.echoCodeCheckBox.isChecked()
	reopened.close()
	settings.values["pythonConsole/echoCode"] = False
	reopened = DockWidgetPythonConsole()
	assert not reopened.echoCodeCheckBox.isChecked()
	reopened.close()
	monkeypatch.setattr(AP, "settings", None)
	reopened = DockWidgetPythonConsole()
	assert reopened.echoCodeCheckBox.isChecked()
	reopened.close()


def test_run_complete_multiline_and_preserves_echo_format(console):
	source = "def outer():\n\n    def inner():\n        return 4\n\n    return inner()\n\nanswer = outer()"
	console.input.setPlainText(source)
	console.runButton.click()
	assert console.namespace["answer"] == 4
	assert source in console.output.toPlainText()
	assert console.history[-1] == source
	console.input.setPlainText("first_run_statement = 1\nsecond_run_statement = first_run_statement + 1\ntext_run = '''a\n\nb'''\nsecond_run_statement")
	console.runButton.click()
	assert console.namespace["second_run_statement"] == 2
	assert console.namespace["text_run"] == "a\n\nb"
	assert not console.output.toPlainText().endswith("2\n>>> ")
	console.input.setPlainText("second_run_statement")
	console.runButton.click()
	assert console.output.toPlainText().endswith("2\n>>> ")
	class_source = "class RunClass:\n    value = 5\n\n\ndef after_class():\n    return RunClass.value\n\nclass_result = after_class()"
	console.input.setPlainText(class_source)
	console.runButton.click()
	assert console.namespace["class_result"] == 5


def test_run_syntax_error_is_atomic_and_pending_step_is_preserved(console):
	console.input.setPlainText("before_error = True\nif True print('bad')")
	console.runButton.click()
	assert "before_error" not in console.namespace
	console._execute_line("if True:")
	console.input.setPlainText("preserved = True")
	console.runButton.click()
	assert console.input.toPlainText() == "preserved = True"
	assert console._continuation
	console.cancelButton.click()
	assert not console._continuation
	assert console.input.toPlainText() == "preserved = True"


def test_step_and_run_busy_rejection_preserve_complete_editor_buffer(console):
	source = "first = 1\nsecond = first + 1"
	for submit in (console.submit_line, console.submit_editor):
		console.input.setPlainText(source)
		console._busy = True
		submit()
		assert console.input.toPlainText() == source
		console._busy = False


def test_clipboard_paste_and_shift_enter_do_not_execute(console, qapp):
	clipboard_source = "paste_first = 1\npaste_second = 2"
	QApplication.clipboard().setText(clipboard_source)
	console.input.setFocus()
	QTest.keyClick(console.input, Qt.Key_V, Qt.ControlModifier)
	qapp.processEvents()
	assert console.input.toPlainText() == clipboard_source
	assert "paste_first" not in console.namespace
	QTest.keyClick(console.input, Qt.Key_Return, Qt.ShiftModifier)
	assert console.input.toPlainText() == clipboard_source + "\n"
	assert "paste_first" not in console.namespace


def test_run_expression_uses_standard_displayhook_and_builtin_underscore(console):
	old_value = getattr(builtins, "_", None)
	was_present = hasattr(builtins, "_")
	try:
		console.input.setPlainText("6 * 7")
		console.runButton.click()
		assert console.output.toPlainText().endswith("42\n>>> ")
		assert builtins._ == 42
		assert "_" not in console.namespace
	finally:
		if was_present:
			builtins._ = old_value
		else:
			del builtins._


def test_step_always_echoes_when_run_echo_is_disabled(console):
	console.echoCodeCheckBox.setChecked(False)
	console.input.setPlainText("step_value = 9")
	console.stepButton.click()
	assert console.namespace["step_value"] == 9
	assert "step_value = 9" in console.output.toPlainText()


def test_run_and_step_keyboard_shortcuts(console, qapp):
	from PyQt5.QtTest import QTest
	console.input.setPlainText("shortcut_run = 1")
	QTest.keyClick(console.input, Qt.Key_Return, Qt.ControlModifier)
	assert console.namespace["shortcut_run"] == 1
	console.input.setPlainText("shortcut_step = 2")
	QTest.keyClick(console.input, Qt.Key_Return)
	assert console.namespace["shortcut_step"] == 2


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


def test_checked_helper_walks_live_scene_tree_without_inheriting_state(monkeypatch, console):
	root_a = Object()
	checked_child = Object()
	unchecked_parent = Object()
	checked_grandchild = Object()
	unchecked_grandchild = Object()
	root_b = Object()
	unchecked_child = Object()
	root_a.label = "root-a"
	checked_child.label = "checked-child"
	unchecked_parent.label = "unchecked-parent"
	checked_grandchild.label = "checked-grandchild"
	unchecked_grandchild.label = "unchecked-grandchild"
	root_b.label = "root-b"
	unchecked_child.label = "unchecked-child"
	root_a.addChild(checked_child)
	root_a.addChild(unchecked_parent)
	checked_child.addChild(unchecked_grandchild)
	unchecked_parent.addChild(checked_grandchild)
	root_b.addChild(unchecked_child)
	checked_child.checked = True
	checked_grandchild.checked = True
	root_b.checked = True
	workspace = type("WorkspaceStub", (), {})()
	workspace.m_data = [root_a, root_b]
	workspace.m_currentObject = root_a
	dock = type("WorkspaceDockStub", (), {})()
	dock.selection = [unchecked_parent]
	dock.getSelectedObjects = lambda: dock.selection
	window = type("WindowStub", (), {})()
	window.workspace = workspace
	window.dock = {"workspace": dock}
	monkeypatch.setattr(AP, "mainWin", window)
	checked = console.namespace["checked"]
	assert checked() == [checked_child, checked_grandchild, root_b]
	assert console.namespace["scene"]() is workspace.m_data
	assert console.namespace["selected"]() == [unchecked_parent]
	assert console.namespace["current"]() is root_a
	assert not root_a.checked and checked_child.checked and root_b.checked
	assert root_a.visible and checked_child.visible and root_b.visible
	unchecked_parent.checked = True
	assert checked() == [checked_child, unchecked_parent, checked_grandchild, root_b]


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


def test_multiline_run_history_recall_is_one_entry(console):
	source = "def remembered():\n\n    return 8\n\nremembered()"
	console.input.setPlainText(source)
	console.runButton.click()
	console.history_previous()
	assert console.input.toPlainText() == source
	assert console.history[-1] == source


def test_run_script_state_restores_after_runtime_exception(console, tmp_path):
	script = tmp_path / "run_failure.py"
	script.write_text("raise RuntimeError('script failure')\n", encoding="utf-8")
	console.namespace["__file__"] = "previous.py"
	console.namespace["__name__"] = "previous_name"
	console.input.setPlainText("run(" + repr(str(script)) + ")")
	console.runButton.click()
	assert "RuntimeError: script failure" in console.output.toPlainText()
	assert console.namespace["__file__"] == "previous.py"
	assert console.namespace["__name__"] == "previous_name"
	assert not console._busy
	assert not console._interactive_execution
	assert not console._executing_interactive_code
	assert not console._script_running


def test_nested_execution_is_rejected(console):
	console._busy = True
	console._execute_line("x = 1")
	assert "already executing" in console.output.toPlainText()
	assert "x" not in console.namespace


def test_script_executes_in_persistent_namespace_and_restores_context(console, tmp_path, monkeypatch):
	console.namespace["existing_value"] = 17
	selected_object = object()
	workspace = type("WorkspaceStub", (), {})()
	workspace.m_data = [selected_object]
	workspace.m_currentObject = selected_object
	dock = type("WorkspaceDockStub", (), {})()
	dock.getSelectedObjects = lambda: [selected_object]
	window = type("WindowStub", (), {})()
	window.workspace = workspace
	window.dock = {"workspace": dock}
	monkeypatch.setattr(AP, "mainWin", window)
	script = tmp_path / "script with spaces.py"
	script.write_text(
		"seen = existing_value\n"
		"def script_function(value):\n"
		"    return value + seen\n"
		"helper_values = (AP, dpVision, np, scene(), selected(), current())\n"
		"script_file = __file__\n"
		"script_name = __name__\n",
		encoding="utf-8",
	)
	old_name = console.namespace["__name__"]
	console.run_script(script)
	assert console.namespace["seen"] == 17
	assert console.namespace["script_function"](5) == 22
	assert console.namespace["helper_values"] == (
		AP, console.namespace["dpVision"], console.namespace["np"],
		[ selected_object ], [ selected_object ], selected_object,
	)
	assert console.namespace["script_file"] == str(script.resolve())
	assert console.namespace["script_name"] == "__main__"
	assert console.namespace["__name__"] == old_name
	assert "__file__" not in console.namespace
	assert console._last_script_path == str(script.resolve())
	assert console.runLastButton.isEnabled()


def test_run_helper_and_multiline_script_capture_stdout_stderr(console, tmp_path):
	script = tmp_path / "multi.py"
	script.write_text(
		"def double(value):\n"
		"    return value * 2\n"
		"print('script stdout')\n"
		"import sys\n"
		"print('script stderr', file=sys.stderr)\n"
		"doubled = double(9)\n",
		encoding="utf-8",
	)
	console.namespace["script_path"] = str(script)
	console._execute_line("run(script_path)")
	assert console.namespace["doubled"] == 18
	assert console.namespace["sys"] is sys
	assert "script stdout" in console.output.toPlainText()
	assert "script stderr" in console.output.toPlainText()


def test_run_script_helper_from_run_expression_multiline_and_step(console, tmp_path):
	script = tmp_path / "via_run.py"
	script.write_text("run_helper_value = globals().get('run_helper_value', 0) + 1\n", encoding="utf-8")
	path = repr(str(script))
	console.input.setPlainText("run(" + path + ")")
	console.runButton.click()
	assert console.namespace["run_helper_value"] == 1
	console.input.setPlainText("run_path = " + path + "\nrun(run_path)\nrun_value_after = run_helper_value")
	console.runButton.click()
	assert console.namespace["run_helper_value"] == 2
	assert console.namespace["run_value_after"] == 2
	console.input.setPlainText("run(" + path + ")")
	console.stepButton.click()
	assert console.namespace["run_helper_value"] == 3
	assert not console._busy
	assert not console._interactive_execution
	assert not console._executing_interactive_code


def test_run_script_paths_are_shown_without_source_dump(console, tmp_path):
	script = tmp_path / "path_only.py"
	script.write_text("private_source_marker = 'must not be echoed'\n", encoding="utf-8")
	console.run_script(script)
	output = console.output.toPlainText()
	assert str(script.resolve()) in output
	assert "private_source_marker" not in output
	assert "must not be echoed" not in output


def test_run_runtime_failure_restores_streams_flags_and_recovers(console):
	original_stdout, original_stderr = sys.stdout, sys.stderr
	console.input.setPlainText(
		"import sys\nprint('run stdout')\nprint('run stderr', file=sys.stderr)\n"
		"raise RuntimeError('run failed')"
	)
	console.runButton.click()
	assert "run stdout" in console.output.toPlainText()
	assert "run stderr" in console.output.toPlainText()
	assert "RuntimeError: run failed" in console.output.toPlainText()
	assert sys.stdout is original_stdout
	assert sys.stderr is original_stderr
	assert not console._busy
	assert not console._interactive_execution
	assert not console._executing_interactive_code
	console.input.setPlainText("run_recovered = True")
	console.runButton.click()
	assert console.namespace["run_recovered"] is True


def test_script_source_encoding_and_unicode_path(console, tmp_path):
	script = tmp_path / "\u017c\u00f3\u0142\u0107 \u6f22\u5b57.py"
	script.write_bytes(b"# coding: latin-1\nencoded_text = 'caf\\xe9'\n")
	console.run_script(script)
	assert console.namespace["encoded_text"] == "caf\u00e9"


def test_script_errors_show_filename_and_leave_console_usable(console, tmp_path):
	syntax_file = tmp_path / "syntax error.py"
	syntax_file.write_text("if True print('bad')\n", encoding="utf-8")
	console.run_script(syntax_file)
	text = console.output.toPlainText()
	assert syntax_file.name in text
	assert "line 1" in text
	assert "SyntaxError" in text
	runtime_file = tmp_path / "runtime.py"
	runtime_file.write_text("raise RuntimeError('script failed')\n", encoding="utf-8")
	console.namespace["__file__"] = "prior.py"
	original_stdout, original_stderr = sys.stdout, sys.stderr
	console.run_script(runtime_file)
	text = console.output.toPlainText()
	assert runtime_file.name in text
	assert "line 1" in text
	assert "RuntimeError: script failed" in text
	assert console.namespace["__name__"] == "__console__"
	assert console.namespace["__file__"] == "prior.py"
	assert sys.stdout is original_stdout
	assert sys.stderr is original_stderr
	assert not console._busy
	assert not console._script_running
	assert console.output.toPlainText().endswith(">>> ")
	console._execute_line("after_failure = 23")
	assert console.namespace["after_failure"] == 23
	assert not console._busy
	assert not console._script_running


def test_compile_warning_is_captured_and_failed_script_restores_prompt(
		console, tmp_path, monkeypatch):
	import warnings
	def capture_warning(*args, **kwargs):
		sys.stderr.write("SyntaxWarning: {}\n".format(args[0]))
	monkeypatch.setattr(
		warnings,
		"showwarning",
		capture_warning,
	)
	warning_file = tmp_path / "compile_warning.py"
	warning_file.write_text("if 1 is 1:\n    warning_value = True\n", encoding="utf-8")
	original_stdout, original_stderr = sys.stdout, sys.stderr
	console.run_script(warning_file)
	assert "SyntaxWarning" in console.output.toPlainText()
	assert console.namespace["warning_value"] is True
	assert sys.stdout is original_stdout and sys.stderr is original_stderr
	assert not console._busy and not console._script_running

	missing = tmp_path / "missing_after_warning.py"
	console.run_script(missing)
	assert "FileNotFoundError" in console.output.toPlainText()
	assert console.output.toPlainText().endswith(">>> ")
	assert sys.stdout is original_stdout and sys.stderr is original_stderr
	assert not console._busy and not console._script_running
	console._execute_line("after_script_failure = 51")
	assert console.namespace["after_script_failure"] == 51


def test_script_read_decode_and_compile_errors_keep_input_tab(console, tmp_path):
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData("tabs"))
	console.tabs.setCurrentWidget(console._input_tab)
	missing = tmp_path / "missing_from_tabs.py"
	console.run_script(missing, switch_to_output=True)
	assert console.tabs.currentWidget() is console._input_tab
	assert "FileNotFoundError" in console.output.toPlainText()
	assert console.output.toPlainText().endswith(">>> ")

	bad_encoding = tmp_path / "bad_encoding_tabs.py"
	bad_encoding.write_bytes(b"# coding: utf-8\nvalue = '\xff'\n")
	console.run_script(bad_encoding, switch_to_output=True)
	assert console.tabs.currentWidget() is console._input_tab
	assert "UnicodeDecodeError" in console.output.toPlainText()
	assert console.output.toPlainText().endswith(">>> ")

	syntax = tmp_path / "syntax_error_tabs.py"
	syntax.write_text("if True print('bad')\n", encoding="utf-8")
	console.run_script(syntax, switch_to_output=True)
	assert console.tabs.currentWidget() is console._input_tab
	assert "SyntaxError" in console.output.toPlainText()
	assert console.output.toPlainText().endswith(">>> ")
	assert not console._busy and not console._script_running
	assert not console._interactive_execution and not console._executing_interactive_code


@pytest.mark.parametrize("layout", ["top_bottom", "side_by_side", "tabs"])
def test_runtime_script_failure_restores_state_in_each_layout(console, tmp_path, layout):
	console.layoutComboBox.setCurrentIndex(console.layoutComboBox.findData(layout))
	if layout == "tabs":
		console.tabs.setCurrentWidget(console._input_tab)
	script = tmp_path / "runtime_failure_{}.py".format(layout)
	script.write_text(
		"import sys\nprint('script output')\nprint('script error', file=sys.stderr)\n"
		"raise RuntimeError('layout failure')\n",
		encoding="utf-8",
	)
	original_stdout, original_stderr = sys.stdout, sys.stderr
	console.run_script(script, switch_to_output=True)
	text = console.output.toPlainText()
	assert "script output" in text and "script error" in text
	assert "RuntimeError: layout failure" in text
	assert sys.stdout is original_stdout and sys.stderr is original_stderr
	assert not console._busy and not console._script_running
	assert not console._interactive_execution and not console._executing_interactive_code
	assert console.output.toPlainText().endswith(">>> ")
	if layout == "tabs":
		assert console.tabs.currentWidget() is console._output_tab
	else:
		assert console.layoutComboBox.currentData() == layout
	console._execute_line("recovered_{} = True".format(layout))
	assert console.namespace["recovered_{}".format(layout)] is True


def test_missing_script_is_reported_and_recorded_for_run_last(console, tmp_path):
	missing = tmp_path / "missing.py"
	console.run_script(missing)
	assert missing.name in console.output.toPlainText()
	assert "FileNotFoundError" in console.output.toPlainText()
	assert console._last_script_path == str(missing.resolve())
	assert console.runLastButton.isEnabled()


def test_run_last_rereads_changed_file(console, tmp_path):
	script = tmp_path / "reload.py"
	script.write_text("reload_value = 1\n", encoding="utf-8")
	console.run_script(script)
	assert console.namespace["reload_value"] == 1
	script.write_text("reload_value = 2\n", encoding="utf-8")
	console.run_last_script()
	assert console.namespace["reload_value"] == 2


def test_script_cannot_recursively_start_another_script(console, tmp_path):
	script = tmp_path / "recursive.py"
	rejected = tmp_path / "rejected.py"
	rejected.write_text("must_not_run = True\n", encoding="utf-8")
	script.write_text(
		"recursive_runs = globals().get('recursive_runs', 0) + 1\n"
		f"run({str(rejected)!r})\n",
		encoding="utf-8",
	)
	console.run_script(script)
	assert console.namespace["recursive_runs"] == 1
	assert "already executing a script" in console.output.toPlainText()
	assert console._last_script_path == str(script.resolve())
	assert "must_not_run" not in console.namespace
	assert not console._script_running


def test_concurrent_script_rejection_does_not_replace_last_path(console, tmp_path):
	accepted = tmp_path / "accepted.py"
	rejected = tmp_path / "rejected.py"
	accepted.write_text("accepted_value = True\n", encoding="utf-8")
	rejected.write_text("rejected_value = True\n", encoding="utf-8")
	console.run_script(accepted)
	console._busy = True
	console.run_script(rejected)
	console._busy = False
	assert console._last_script_path == str(accepted.resolve())
	assert "rejected_value" not in console.namespace


def test_run_helper_works_when_compound_statement_completes(console, tmp_path):
	script = tmp_path / "compound.py"
	script.write_text("compound_script_ran = True\n", encoding="utf-8")
	console.namespace["compound_script_path"] = str(script)
	console._execute_line("if True:")
	console._execute_line("    run(compound_script_path)")
	assert console._continuation
	assert "compound_script_ran" not in console.namespace
	console._execute_line("")
	assert not console._continuation
	assert console.namespace["compound_script_ran"] is True
	assert console._last_script_path == str(script.resolve())


def test_decoding_error_is_reported_and_console_recovers(console, tmp_path):
	script = tmp_path / "invalid source.py"
	script.write_bytes(b"# coding: utf-8\nvalue = '\xff'\n")
	console.run_script(script)
	assert "UnicodeDecodeError" in console.output.toPlainText()
	console._execute_line("decoding_recovery = True")
	assert console.namespace["decoding_recovery"] is True


def test_script_entry_points_reject_pending_interactive_block(console, tmp_path):
	previous = tmp_path / "previous.py"
	previous.write_text("previous_value = True\n", encoding="utf-8")
	console.run_script(previous)
	console._execute_line("if True:")
	assert console._continuation
	script = tmp_path / "should_not_run.py"
	script.write_text("must_not_exist_in_namespace = True\n", encoding="utf-8")
	console.run_script(script)
	console.run_last_script()
	console.choose_script()
	assert "must_not_exist_in_namespace" not in console.namespace
	assert console._last_script_path == str(previous.resolve())
	assert console._continuation
	assert "Finish the pending console command" in console.output.toPlainText()
	console._execute_line("    pass")
	console._execute_line("")
	assert not console._continuation


def test_run_script_button_uses_file_dialog(monkeypatch, console, tmp_path):
	script = tmp_path / "button.py"
	script.write_text("button_value = 42\n", encoding="utf-8")
	monkeypatch.setattr(
		"dpVision.gui.dockWidgetPythonConsole.QFileDialog.getOpenFileName",
		lambda *args, **kwargs: (str(script), "Python files (*.py)"),
	)
	console.choose_script()
	assert console.namespace["button_value"] == 42


def test_intersection_split_example_adds_only_unchecked_detached_results(
		monkeypatch, console):
	mesh_a = Mesh.createFromPolygons(
		[[0, 0, 0], [5, 0, 0], [0, 4, 0]], [[0, 1, 2]])
	mesh_b = Mesh.createFromPolygons(
		[[1, 1, -2], [4, 1, 1], [1, 3, 2]], [[0, 1, 2]])
	mesh_a.label = "horizontal"
	mesh_b.label = "vertical"
	mesh_a.checked = True
	mesh_b.checked = True
	original_vertices = (mesh_a.m_vertices.copy(), mesh_b.m_vertices.copy())
	original_polygons = (
		[polygon.copy() for polygon in mesh_a.getPolygons()],
		[polygon.copy() for polygon in mesh_b.getPolygons()],
	)
	workspace = type("WorkspaceStub", (), {})()
	workspace.m_data = [mesh_a, mesh_b]
	workspace.m_currentObject = None
	added = []
	dock = type("WorkspaceDockStub", (), {})()
	dock.getSelectedObjects = lambda: []
	dock.addNewItem = lambda obj, parent=None: added.append((obj, parent))
	window = type("WindowStub", (), {})()
	window.workspace = workspace
	window.dock = {"workspace": dock}
	window.allGLViewers = lambda: []
	monkeypatch.setattr(AP, "mainWin", window)
	script = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "console_mesh_intersection_split.py"
	console.run_script(script)
	assert "Traceback" not in console.output.toPlainText(), console.output.toPlainText()
	ra, rb = console.namespace["ra"], console.namespace["rb"]
	intersection = console.namespace["intersection"]
	constraints_a = console.namespace["constraints_a"]
	constraints_b = console.namespace["constraints_b"]
	assert len(added) == 2
	assert added[0][0] is ra.mesh and added[1][0] is rb.mesh
	assert "split A" in ra.mesh.label and "split B" in rb.mesh.label
	assert not ra.mesh.checked and not rb.mesh.checked
	assert console.namespace["checked"]() == [mesh_a, mesh_b]
	assert (mesh_a.m_vertices == original_vertices[0]).all()
	assert (mesh_b.m_vertices == original_vertices[1]).all()
	assert all(
		(actual == original).all()
		for mesh, polygons in zip((mesh_a, mesh_b), original_polygons)
		for actual, original in zip(mesh.getPolygons(), polygons)
	)
	assert workspace.m_data[:2] == [mesh_a, mesh_b]
	assert len(intersection.segments) == 1
	segment = intersection.segments[0]
	point_start, point_end = intersection.points[list(segment.vertex_ids)]
	assert not np.allclose(point_start, point_end)
	assert len(segment.pair_barycentrics) == 1
	for segment_id, current_segment in enumerate(intersection.segments):
		segment_start, segment_end = intersection.points[list(current_segment.vertex_ids)]
		for (
			pair,
			bary_a_start,
			bary_b_start,
			bary_a_end,
			bary_b_end,
		) in current_segment.pair_barycentrics:
			assert not np.allclose(bary_a_start, bary_a_end)
			assert not np.allclose(bary_b_start, bary_b_end)
			for mesh, mesh_index, triangles, bary_start, bary_end, constraints in (
				(
					mesh_a, 0, mesh_a.getTriangles(), bary_a_start, bary_a_end,
					constraints_a,
				),
				(
					mesh_b, 1, mesh_b.getTriangles(), bary_b_start, bary_b_end,
					constraints_b,
				),
			):
				triangle_vertices = mesh.m_vertices[triangles[pair[mesh_index]]]
				reconstructed_start = np.asarray(bary_start) @ triangle_vertices
				reconstructed_end = np.asarray(bary_end) @ triangle_vertices
				scale = max(
					1.0,
					float(np.max(np.abs(triangle_vertices))),
					float(np.max(np.abs(segment_start))),
					float(np.max(np.abs(segment_end))),
				)
				reconstruction_bound = intersection.tolerance + (
					64 * np.finfo(np.float64).eps * scale
				)
				assert (
					np.linalg.norm(reconstructed_start - segment_start)
					<= reconstruction_bound
				)
				assert (
					np.linalg.norm(reconstructed_end - segment_end)
					<= reconstruction_bound
				)
				constraint = next(
					item for item in constraints
					if item.identity == (segment_id, pair)
				)
				assert (
					np.linalg.norm(np.asarray(constraint.start) - segment_start)
					<= reconstruction_bound
				)
				assert (
					np.linalg.norm(np.asarray(constraint.end) - segment_end)
					<= reconstruction_bound
				)
		for result in (ra, rb):
			chains = {
				identity: chain
				for _, identity, chain in result.report.constraint_edge_chains
			}
			for pair, *_ in current_segment.pair_barycentrics:
				identity = (segment_id, pair)
				chain = chains[identity]
				output_vertices = result.mesh.m_vertices
				output_triangles = result.mesh.getTriangles()
				output_edges = {
					tuple(sorted(edge))
					for triangle in output_triangles
					for edge in (
						(triangle[0], triangle[1]),
						(triangle[1], triangle[2]),
						(triangle[2], triangle[0]),
					)
				}
				assert all(
					tuple(sorted(edge)) in output_edges
					for edge in zip(chain, chain[1:])
				)
				chain_start, chain_end = output_vertices[[chain[0], chain[-1]]]
				output_roundoff = 64 * np.finfo(np.float32).eps * max(
					1.0, float(np.max(np.abs(output_vertices)))
				)
				chain_bound = intersection.tolerance + output_roundoff
				assert np.linalg.norm(chain_start - segment_start) <= chain_bound
				assert np.linalg.norm(chain_end - segment_end) <= chain_bound
				segment_vector = segment_end - segment_start
				segment_length_squared = float(segment_vector @ segment_vector)
				for chain_vertex in output_vertices[list(chain)]:
					parameter = float(
						(chain_vertex - segment_start) @ segment_vector
						/ segment_length_squared
					)
					closest = segment_start + np.clip(parameter, 0.0, 1.0) * segment_vector
					assert -chain_bound <= parameter * np.sqrt(segment_length_squared)
					assert parameter * np.sqrt(segment_length_squared) <= (
						np.sqrt(segment_length_squared) + chain_bound
					)
					assert np.linalg.norm(chain_vertex - closest) <= chain_bound
	console.run_script(script)
	assert len(added) == 4
	assert len(workspace.m_data) == 6
	assert console.namespace["checked"]() == [mesh_a, mesh_b]
