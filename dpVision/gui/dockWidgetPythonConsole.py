"""Dockable, in-process Python console for trusted interactive development."""

import ast
import code
import contextlib
import os
import sys
import tokenize
import traceback
from pathlib import Path

import dpVision
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
	QApplication,
	QComboBox,
	QDockWidget,
	QCheckBox,
	QFileDialog,
	QHBoxLayout,
	QPlainTextEdit,
	QPushButton,
	QStyle,
	QStackedWidget,
	QSplitter,
	QTabWidget,
	QTextEdit,
	QToolButton,
	QVBoxLayout,
	QWidget,
)

from ..globals import AP


HELP_TEXT = """pyDpVision Python console (trusted code; runs with this process's permissions).
Built-ins: AP, dpVision, np, scene(), selected(), current(), console_help().
scene() returns live root objects; it does not recursively traverse children.
selected() reads the workspace tree selection each time; current() reads the current workspace object.
checked() returns live objects with checked workspace boxes in root-first tree order; each object is checked independently.
Enter / Step submits the first line interactively; an incomplete block keeps the ... prompt.
Shift+Enter inserts a newline. Ctrl+Enter / Run compiles and executes the complete editor buffer.
Run is rejected while a Step block is pending; finish it with a blank line or use Cancel Pending.
Echo code displays Run source when enabled (default); Step always displays its submitted line.
Keep input retains accepted Run source; it applies only to Run / Ctrl+Enter.
Layouts: Top / Bottom, Side by side, or Input / Output tabs. Run switches to Output in tab layout.
Run Script... and Run Last display their path without echoing file contents. Clear Output keeps variables and history.
Run Script... selects a Python file; Run Last rereads the last selected or invoked file.
Use run(path) to execute a script in this persistent namespace. During a script, __file__ is its absolute path and __name__ is __main__; both values are restored afterward.
The runner restores output redirection and does not change the working directory, sys.path or sys.argv.
Synchronous commands run on the GUI thread and can temporarily block the interface.
"""


class _ConsoleInterpreter(code.InteractiveConsole):
	"""InteractiveConsole that forwards interpreter diagnostics to its owner."""

	def __init__(self, owner, namespace):
		super().__init__(namespace, filename="<pyDpVision console>")
		self.owner = owner

	def write(self, data):
		self.owner.write_output(data)

	def runcode(self, compiled):
		self.owner._executing_interactive_code = True
		try:
			exec(compiled, self.locals)
		except BaseException:
			self.write(traceback.format_exc())
		finally:
			self.owner._executing_interactive_code = False


class _InputEditor(QPlainTextEdit):
	"""Small multiline input editor with console submission shortcuts."""

	def __init__(self, console):
		super().__init__(console)
		self.console = console
		self.setPlaceholderText(">>> enter Python command")
		self.setTabChangesFocus(False)

	def keyPressEvent(self, event):
		if event.key() in (Qt.Key_Return, Qt.Key_Enter):
			if event.modifiers() & Qt.ControlModifier:
				self.console.submit_editor()
				return
			if event.modifiers() & Qt.ShiftModifier:
				super().keyPressEvent(event)
				return
			self.console.submit_line()
			return
		if event.key() == Qt.Key_Up and self.console.history:
			if self.textCursor().blockNumber() == 0:
				self.console.history_previous()
				return
		if event.key() == Qt.Key_Down and self.console.history:
			if self.textCursor().blockNumber() == self.document().blockCount() - 1:
				self.console.history_next()
				return
		super().keyPressEvent(event)


class DockWidgetPythonConsole(QDockWidget):
	"""Persistent in-process console whose helpers read the live application."""

	def __init__(self, parent=None):
		super().__init__("Python Console", parent)
		self.setObjectName("DockWidgetPythonConsole")
		self.setAllowedAreas(Qt.AllDockWidgetAreas)
		self.setToolTip("Trusted Python code runs inside the pyDpVision process.")
		self.history = []
		self._history_index = 0
		self._busy = False
		self._continuation = False
		self._interactive_execution = False
		self._executing_interactive_code = False
		self._script_running = False
		self._last_script_path = None
		self.echo_code = True
		self.keep_input = False
		self._layout_name = "top_bottom"
		self._splitter_defaults = {
			"top_bottom": [240, 80],
			"side_by_side": [320, 320],
		}
		self._applying_splitter_sizes = False
		self._splitter_restore_generation = 0
		settings = AP.settings
		if settings is not None:
			try:
				stored_echo = settings.value("pythonConsole/echoCode", True)
			except TypeError:
				stored_echo = settings.value("pythonConsole/echoCode")
			self.echo_code = _setting_bool(stored_echo)
			self.keep_input = _setting_bool(settings.value("pythonConsole/keepInput", False))
			stored_layout = settings.value("pythonConsole/layout", "top_bottom")
			if stored_layout in ("top_bottom", "side_by_side", "tabs"):
				self._layout_name = stored_layout

		content = QWidget(self)
		layout = QVBoxLayout(content)
		layout.setContentsMargins(4, 4, 4, 4)
		self.output = QTextEdit(content)
		self.output.setObjectName("pythonConsoleOutput")
		self.output.setReadOnly(True)
		self.output.setAcceptRichText(False)
		self.input = _InputEditor(self)
		self.input.setObjectName("pythonConsoleInput")
		self.output_splitter = QSplitter(Qt.Vertical, content)
		self.output_splitter.setObjectName("pythonConsoleOutputSplitter")
		self.output_splitter.setChildrenCollapsible(False)
		self.output.setMinimumHeight(80)
		self.input.setMinimumHeight(45)
		self.output_splitter.addWidget(self.output)
		self.output_splitter.addWidget(self.input)
		self.output_splitter.setCollapsible(0, False)
		self.output_splitter.setCollapsible(1, False)
		self.output_splitter.setStretchFactor(0, 1)
		self.output_splitter.setStretchFactor(1, 1)
		self.output_splitter.setSizes(self._splitter_defaults["top_bottom"])
		self.tabs = QTabWidget(content)
		self.tabs.setObjectName("pythonConsoleTabs")
		self._input_tab = QWidget(self.tabs)
		self._output_tab = QWidget(self.tabs)
		self._input_tab_layout = QVBoxLayout(self._input_tab)
		self._output_tab_layout = QVBoxLayout(self._output_tab)
		for tab_layout in (self._input_tab_layout, self._output_tab_layout):
			tab_layout.setContentsMargins(0, 0, 0, 0)
		self.tabs.addTab(self._input_tab, "Input")
		self.tabs.addTab(self._output_tab, "Output")
		self.layout_stack = QStackedWidget(content)
		self.layout_stack.addWidget(self.output_splitter)
		self.layout_stack.addWidget(self.tabs)
		self._restore_splitter_sizes()
		self.output_splitter.splitterMoved.connect(self._save_splitter_sizes)
		controls = QVBoxLayout()
		execution_buttons = QHBoxLayout()
		output_buttons = QHBoxLayout()
		self.layoutComboBox = QComboBox(content)
		self.layoutComboBox.setObjectName("pythonConsoleLayout")
		self.layoutComboBox.addItem("Top / Bottom", "top_bottom")
		self.layoutComboBox.addItem("Side by side", "side_by_side")
		self.layoutComboBox.addItem("Tabs", "tabs")
		self.keepInputCheckBox = QCheckBox("Keep input", content)
		self.keepInputCheckBox.setObjectName("pythonConsoleKeepInput")
		self.keepInputCheckBox.setToolTip("Keep submitted source in the editor after Run / Ctrl+Enter")
		self.keepInputCheckBox.setChecked(self.keep_input)
		self.copyButton = QToolButton(content)
		self.copyButton.setText("Copy")
		self.copyButton.setToolTip("Copy Output to the clipboard")
		self.copyButton.setAccessibleName("Copy Output")
		copy_icon = QIcon.fromTheme("edit-copy")
		if not copy_icon.isNull():
			self.copyButton.setIcon(copy_icon)
		self.clearButton = QToolButton(content)
		self.clearButton.setText("Clear")
		self.clearButton.setToolTip("Clear Output")
		self.clearButton.setAccessibleName("Clear Output")
		self.clearButton.setIcon(QApplication.style().standardIcon(QStyle.SP_TrashIcon))
		self.runScriptButton = QPushButton("Run Script...", content)
		self.runLastButton = QPushButton("Run Last", content)
		self.runButton = QPushButton("Run", content)
		self.stepButton = QPushButton("Step", content)
		self.cancelButton = QPushButton("Cancel Pending", content)
		self.cancelButton.setToolTip("Cancel an incomplete Step block")
		self.cancelButton.setEnabled(False)
		self.echoCodeCheckBox = QCheckBox("Echo code", content)
		self.echoCodeCheckBox.setChecked(self.echo_code)
		self.runLastButton.setEnabled(False)
		self.helpButton = QToolButton(content)
		self.helpButton.setText("Help")
		self.helpButton.setToolTip("Show Python Console help")
		self.helpButton.setAccessibleName("Help")
		self.helpButton.setIcon(QApplication.style().standardIcon(QStyle.SP_DialogHelpButton))
		for button in (
			self.runButton, self.stepButton, self.runScriptButton,
			self.runLastButton, self.cancelButton,
		):
			execution_buttons.addWidget(button)
		execution_buttons.addStretch(1)
		output_buttons.addWidget(self.copyButton)
		output_buttons.addWidget(self.clearButton)
		output_buttons.addWidget(self.echoCodeCheckBox)
		output_buttons.addWidget(self.keepInputCheckBox)
		output_buttons.addWidget(self.layoutComboBox)
		output_buttons.addStretch(1)
		output_buttons.addWidget(self.helpButton)
		controls.addLayout(execution_buttons)
		controls.addLayout(output_buttons)
		layout.addWidget(self.layout_stack, 1)
		layout.addLayout(controls)
		self.setWidget(content)
		self.copyButton.clicked.connect(self.copy_output)
		self.clearButton.clicked.connect(self.clear_output)
		self.helpButton.clicked.connect(self.show_help)
		self.runScriptButton.clicked.connect(self.choose_script)
		self.runLastButton.clicked.connect(self.run_last_script)
		self.runButton.clicked.connect(self.submit_editor)
		self.stepButton.clicked.connect(self.submit_line)
		self.runButton.setToolTip("Run the complete editor buffer (Ctrl+Enter)")
		self.stepButton.setToolTip("Submit the first editor line (Enter)")
		self.cancelButton.clicked.connect(self.cancel_pending)
		self.echoCodeCheckBox.toggled.connect(self._set_echo_code)
		self.keepInputCheckBox.toggled.connect(self._set_keep_input)
		self.layoutComboBox.currentIndexChanged.connect(self._layout_selection_changed)

		self.namespace = self._make_namespace()
		self.interpreter = _ConsoleInterpreter(self, self.namespace)
		self.write_output("pyDpVision Python console. Type console_help() for help.\n")
		self._write_prompt()
		selected_layout = self._layout_name
		self._layout_name = "top_bottom"
		self._apply_layout(selected_layout, persist=False)
		self.layoutComboBox.setCurrentIndex(self.layoutComboBox.findData(self._layout_name))
		self._schedule_active_splitter_restore()

	def showEvent(self, event):
		super().showEvent(event)
		self._schedule_active_splitter_restore()

	def _restore_splitter_sizes(self):
		"""Restore validated, orientation-specific splitter proportions."""
		settings = AP.settings
		if settings is None:
			return
		for layout_name, key in (
			("top_bottom", "pythonConsole/verticalSplitterSizes"),
			("side_by_side", "pythonConsole/horizontalSplitterSizes"),
		):
			stored = settings.value(key)
			sizes = _setting_sizes(stored)
			if sizes is None and layout_name == "top_bottom":
				sizes = _setting_sizes(settings.value("pythonConsole/splitterSizes"))
			if sizes is not None:
				self._splitter_defaults[layout_name] = sizes

	def _restore_active_splitter_sizes(self):
		"""Apply saved relative sizes only for the currently active splitter."""
		layout_name = self._layout_name
		if layout_name == "tabs":
			return
		self._applying_splitter_sizes = True
		try:
			self.output_splitter.setSizes(self._splitter_defaults[layout_name])
		finally:
			self._applying_splitter_sizes = False

	def _schedule_active_splitter_restore(self):
		"""Restore after layout geometry settles, ignoring stale layout callbacks."""
		if self._layout_name == "tabs":
			self._splitter_restore_generation += 1
			return
		self._splitter_restore_generation += 1
		generation = self._splitter_restore_generation
		layout_name = self._layout_name
		QTimer.singleShot(0, lambda: self._restore_scheduled_splitter_sizes(
			generation, layout_name))

	def _restore_scheduled_splitter_sizes(self, generation, layout_name):
		if (
			generation == self._splitter_restore_generation
			and layout_name == self._layout_name
			and layout_name != "tabs"
			and self.isVisible()
		):
			self._restore_active_splitter_sizes()

	def _save_splitter_sizes(self, _position=None, _index=None):
		"""Persist only the active splitter orientation's proportions."""
		settings = AP.settings
		if settings is None or self._layout_name == "tabs" or self._applying_splitter_sizes:
			return
		sizes = self.output_splitter.sizes()
		if len(sizes) == 2 and all(size > 0 for size in sizes):
			self._splitter_defaults[self._layout_name] = sizes
			key = "vertical" if self._layout_name == "top_bottom" else "horizontal"
			settings.setValue("pythonConsole/{}SplitterSizes".format(key), sizes)
			if self._layout_name == "top_bottom":
				settings.setValue("pythonConsole/splitterSizes", sizes)

	def _layout_selection_changed(self, _index):
		self._apply_layout(self.layoutComboBox.currentData())

	def _apply_layout(self, layout_name, persist=True):
		"""Move the single editor/output pair between the requested layouts."""
		if layout_name not in ("top_bottom", "side_by_side", "tabs"):
			layout_name = "top_bottom"
		if layout_name == self._layout_name:
			return
		if self.layout_stack.currentWidget() is self.tabs:
			self._input_tab_layout.removeWidget(self.input)
			self._output_tab_layout.removeWidget(self.output)
			self.input.setParent(None)
			self.output.setParent(None)
		else:
			self.input.setParent(None)
			self.output.setParent(None)
		if layout_name == "tabs":
			self._input_tab_layout.addWidget(self.input)
			self._output_tab_layout.addWidget(self.output)
			self.layout_stack.setCurrentWidget(self.tabs)
		else:
			self.output_splitter.setOrientation(
				Qt.Vertical if layout_name == "top_bottom" else Qt.Horizontal)
			if layout_name == "top_bottom":
				self.output_splitter.addWidget(self.output)
				self.output_splitter.addWidget(self.input)
			else:
				self.output_splitter.addWidget(self.input)
				self.output_splitter.addWidget(self.output)
			self.output_splitter.setCollapsible(0, False)
			self.output_splitter.setCollapsible(1, False)
			self.output_splitter.setStretchFactor(0, 1)
			self.output_splitter.setStretchFactor(1, 1)
			self.layout_stack.setCurrentWidget(self.output_splitter)
		self._layout_name = layout_name
		if layout_name != "tabs":
			self._schedule_active_splitter_restore()
		else:
			self._splitter_restore_generation += 1
		if persist and AP.settings is not None:
			AP.settings.setValue("pythonConsole/layout", layout_name)

	def _show_output_tab(self):
		if self._layout_name == "tabs":
			self.tabs.setCurrentWidget(self._output_tab)
			self.output.setFocus()

	def _make_namespace(self):
		"""Create persistent globals with helpers bound to current application state."""
		def scene():
			"""Return the live root scene objects (not a recursive traversal)."""
			window = AP.mainWin
			return window.workspace.m_data if window is not None else []

		def selected():
			"""Return the current workspace-tree selection as live object instances."""
			window = AP.mainWin
			if window is None:
				return []
			return window.dock["workspace"].getSelectedObjects()

		def current():
			"""Return the workspace's current object, if one is set."""
			window = AP.mainWin
			return window.workspace.m_currentObject if window is not None else None

		def checked():
			"""Return checked live objects in deterministic scene-tree order."""
			results = []
			pending = list(reversed(scene()))
			while pending:
				obj = pending.pop()
				if getattr(obj, "checked", False) is True:
					results.append(obj)
				children = obj.children()
				pending.extend(reversed(children))
			return results

		return {
			"__name__": "__console__",
			"AP": AP,
			"dpVision": dpVision,
			"np": np,
			"scene": scene,
			"selected": selected,
			"current": current,
			"checked": checked,
			"console_help": self.show_help,
			"run": self.run_script,
		}

	def write_output(self, text):
		"""Append plain text without interpreting user output as rich text."""
		if text:
			self.output.moveCursor(self.output.textCursor().End)
			self.output.insertPlainText(str(text))
			self.output.ensureCursorVisible()

	def _write_prompt(self):
		self.write_output("... " if self._continuation else ">>> ")

	def _execute_line(self, line):
		if self._busy:
			self.write_output("Console is already executing a command.\n")
			return
		if line.strip() and (not self.history or self.history[-1] != line):
			self.history.append(line)
		self._history_index = len(self.history)
		self.write_output(line + "\n")
		self._busy = True
		self._interactive_execution = True
		try:
			# Redirect only for this command; original process streams are restored
			# even if user code raises or a Qt callback is entered during execution.
			with contextlib.redirect_stdout(_OutputWriter(self)), contextlib.redirect_stderr(_OutputWriter(self)):
				self._continuation = self.interpreter.push(line)
		except BaseException:
			self.write_output(traceback.format_exc())
			self._continuation = False
		finally:
			self._interactive_execution = False
			self._busy = False
		self.cancelButton.setEnabled(self._continuation)
		self._write_prompt()

	def submit_line(self):
		"""Submit the editor's first logical line to InteractiveConsole."""
		if self._busy:
			self.write_output("Console is already executing a command.\n")
			return
		text = self.input.toPlainText()
		lines = text.splitlines()
		line = lines[0] if lines else ""
		remainder = "\n".join(lines[1:])
		self.input.setPlainText(remainder)
		self._execute_line(line)
		if self._layout_name != "tabs" or self.tabs.currentWidget() is self._input_tab:
			self.input.setFocus()

	def submit_editor(self):
		"""Compile and execute the complete editor buffer as one submission."""
		if self._busy:
			self.write_output("Console is already executing a command.\n")
			return
		if self._continuation:
			self.write_output("Finish or cancel the pending console command before Run.\n")
			return
		text = self.input.toPlainText()
		if not text.strip():
			return
		if text.strip() and (not self.history or self.history[-1] != text):
			self.history.append(text)
		self._history_index = len(self.history)
		if self.echo_code:
			self.write_output(text + ("" if text.endswith("\n") else "\n"))
		else:
			self.write_output("[Run: {} source line{}]\n".format(
				len(text.splitlines()), "" if len(text.splitlines()) == 1 else "s"))
		try:
			tree = ast.parse(text, filename="<pyDpVision console>", mode="exec")
			compiled = compile(tree, "<pyDpVision console>", "exec")
		except BaseException:
			self.write_output(traceback.format_exc())
			self._write_prompt()
			return
		if not self.keep_input:
			self.input.clear()
		self._show_output_tab()
		self._busy = True
		self._interactive_execution = True
		previous_executing_interactive_code = self._executing_interactive_code
		self._executing_interactive_code = True
		try:
			with contextlib.redirect_stdout(_OutputWriter(self)), contextlib.redirect_stderr(_OutputWriter(self)):
				if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
					expr = compile(ast.Expression(tree.body[0].value), "<pyDpVision console>", "eval")
					value = eval(expr, self.namespace)
					sys.displayhook(value)
				else:
					exec(compiled, self.namespace)
		except BaseException:
			self.write_output(traceback.format_exc())
		finally:
			self._executing_interactive_code = previous_executing_interactive_code
			self._interactive_execution = False
			self._busy = False
		self._continuation = False
		self.cancelButton.setEnabled(False)
		self._write_prompt()
		if self._layout_name != "tabs":
			self.input.setFocus()

	def _set_echo_code(self, checked):
		self.echo_code = bool(checked)
		if AP.settings is not None:
			AP.settings.setValue("pythonConsole/echoCode", self.echo_code)

	def _set_keep_input(self, checked):
		"""Persist Run-only source retention preference."""
		self.keep_input = bool(checked)
		if AP.settings is not None:
			AP.settings.setValue("pythonConsole/keepInput", self.keep_input)

	def cancel_pending(self):
		"""Cancel an incomplete InteractiveConsole suite without restarting."""
		if self._busy:
			self.write_output("Console is already executing a command.\n")
			return
		self.interpreter.resetbuffer()
		self._continuation = False
		self.cancelButton.setEnabled(False)
		self.write_output("Pending console command cancelled.\n")
		self._write_prompt()

	def history_previous(self):
		if not self.history:
			return
		self._history_index = max(0, self._history_index - 1)
		self.input.setPlainText(self.history[self._history_index])
		self.input.moveCursor(self.input.textCursor().End)

	def history_next(self):
		self._history_index = min(len(self.history), self._history_index + 1)
		self.input.setPlainText(self.history[self._history_index] if self._history_index < len(self.history) else "")
		self.input.moveCursor(self.input.textCursor().End)

	def copy_output(self):
		self.output.selectAll()
		self.output.copy()
		self.output.moveCursor(self.output.textCursor().End)

	def clear_output(self):
		self.output.clear()

	def show_help(self):
		self.write_output("\n" + HELP_TEXT)
		if not self._busy:
			self._write_prompt()

	def choose_script(self):
		"""Choose and execute a Python source file through the shared runner."""
		if self._busy or self._continuation:
			self.write_output("Finish the pending console command before running a script.\n")
			return
		path, _ = QFileDialog.getOpenFileName(
			self, "Run Python Script", "", "Python files (*.py);;All files (*)")
		if path:
			self.run_script(path, switch_to_output=True)

	def run_last_script(self):
		"""Reread and execute the most recently selected or invoked file."""
		if self._last_script_path is None:
			return
		if self._busy or self._continuation:
			self.write_output("Finish the pending console command before running a script.\n")
			return
		self._execute_script(self._last_script_path, switch_to_output=True)

	def run_script(self, path, switch_to_output=False):
		"""Execute a complete script in the persistent namespace.

		This helper is exposed as ``run(path)`` in the console namespace. The
		interactive command already owns the execution guard when it calls here;
		all other entry points must acquire it directly.
		"""
		try:
			path = os.fspath(path)
			resolved = str(Path(path).expanduser().resolve())
		except (TypeError, ValueError, OSError):
			self.write_output(traceback.format_exc())
			return None
		called_from_command = (
			self._busy and self._interactive_execution
			and self._executing_interactive_code
		)
		# During runcode, push() has not yet stored the completed input's
		# continuation result. This flag permits run() from that submitted code.
		if self._script_running:
			self.write_output("Console is already executing a script.\n")
			return None
		if self._busy and not called_from_command:
			self.write_output("Console is already executing a command.\n")
			return None
		if self._continuation and not called_from_command:
			self.write_output("Finish the pending console command before running a script.\n")
			return None
		return self._execute_script(
			resolved,
			guard_owned=called_from_command,
			allow_continuation=called_from_command,
			remember_path=True,
			switch_to_output=switch_to_output,
		)

	def _execute_script(
		self, path, guard_owned=False, allow_continuation=False, remember_path=False,
		switch_to_output=False,
	):
		"""Read, compile and execute a whole file with temporary script globals."""
		if self._script_running:
			self.write_output("Console is already executing a script.\n")
			return None
		if self._busy and not guard_owned:
			self.write_output("Console is already executing a command.\n")
			return None
		if self._continuation and not allow_continuation:
			self.write_output("Finish the pending console command before running a script.\n")
			return None
		if remember_path:
			self._last_script_path = path
			self.runLastButton.setEnabled(True)
		self.write_output("[Script: {}]\n".format(path))
		self._script_running = True
		owns_guard = not guard_owned
		if owns_guard:
			self._busy = True
		previous_file = self.namespace.get("__file__", _MISSING)
		previous_name = self.namespace.get("__name__", _MISSING)
		try:
			with contextlib.redirect_stdout(_OutputWriter(self)), contextlib.redirect_stderr(_OutputWriter(self)):
				with tokenize.open(path) as source_file:
					source = source_file.read()
				compiled = compile(source, path, "exec")
				if switch_to_output:
					self._show_output_tab()
				self.namespace["__file__"] = path
				self.namespace["__name__"] = "__main__"
				exec(compiled, self.namespace)
		except BaseException:
			self.write_output(traceback.format_exc())
		finally:
			_restore_global(self.namespace, "__file__", previous_file)
			_restore_global(self.namespace, "__name__", previous_name)
			self._script_running = False
			if owns_guard:
				self._busy = False
				self._write_prompt()
		return None


class _OutputWriter:
	"""Minimal text stream that forwards writes to the console output."""

	def __init__(self, console):
		self.console = console

	def write(self, text):
		self.console.write_output(text)
		return len(text)

	def flush(self):
		pass

	@property
	def encoding(self):
		return "utf-8"


class _Missing:
	pass


_MISSING = _Missing()


def _restore_global(namespace, name, value):
	if value is _MISSING:
		namespace.pop(name, None)
	else:
		namespace[name] = value


def _setting_bool(value):
	"""Convert QSettings bool/string representations to a Python bool."""
	if isinstance(value, str):
		return value.strip().lower() not in ("0", "false", "no", "off", "")
	return bool(value)


def _setting_sizes(value):
	"""Return a safe pair of positive splitter sizes from QSettings data."""
	if not isinstance(value, (list, tuple)) or len(value) != 2:
		return None
	try:
		sizes = [int(size) for size in value]
	except (TypeError, ValueError, OverflowError):
		return None
	return sizes if all(size > 0 for size in sizes) else None
