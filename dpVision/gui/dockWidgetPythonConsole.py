"""Dockable, in-process Python console for trusted interactive development."""

import code
import contextlib
import os
import tokenize
import traceback
from pathlib import Path

import dpVision
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
	QDockWidget,
	QFileDialog,
	QHBoxLayout,
	QPlainTextEdit,
	QPushButton,
	QSplitter,
	QTextEdit,
	QVBoxLayout,
	QWidget,
)

from ..globals import AP


HELP_TEXT = """pyDpVision Python console (trusted code; runs with this process's permissions).
Built-ins: AP, dpVision, np, scene(), selected(), current(), console_help().
scene() returns live root objects; it does not recursively traverse children.
selected() reads the workspace tree selection each time; current() reads the current workspace object.
checked() returns live objects with checked workspace boxes in root-first tree order; each object is checked independently.
Enter submits one line. An incomplete block keeps the ... prompt; use Shift+Enter for a blank line.
Ctrl+Enter submits the editor contents as a multiline block. Clear Output keeps variables and history.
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
		self.output_splitter.setStretchFactor(0, 3)
		self.output_splitter.setStretchFactor(1, 1)
		self.output_splitter.setSizes([240, 80])
		self._restore_splitter_sizes()
		self.output_splitter.splitterMoved.connect(self._save_splitter_sizes)
		buttons = QHBoxLayout()
		self.copyButton = QPushButton("Copy Output", content)
		self.clearButton = QPushButton("Clear Output", content)
		self.runScriptButton = QPushButton("Run Script...", content)
		self.runLastButton = QPushButton("Run Last", content)
		self.runLastButton.setEnabled(False)
		self.helpButton = QPushButton("Help", content)
		buttons.addWidget(self.copyButton)
		buttons.addWidget(self.clearButton)
		buttons.addWidget(self.runScriptButton)
		buttons.addWidget(self.runLastButton)
		buttons.addStretch(1)
		buttons.addWidget(self.helpButton)
		layout.addWidget(self.output_splitter, 1)
		layout.addLayout(buttons)
		self.setWidget(content)
		self.copyButton.clicked.connect(self.copy_output)
		self.clearButton.clicked.connect(self.clear_output)
		self.helpButton.clicked.connect(self.show_help)
		self.runScriptButton.clicked.connect(self.choose_script)
		self.runLastButton.clicked.connect(self.run_last_script)

		self.namespace = self._make_namespace()
		self.interpreter = _ConsoleInterpreter(self, self.namespace)
		self.write_output("pyDpVision Python console. Type console_help() for help.\n")
		self._write_prompt()

	def _restore_splitter_sizes(self):
		"""Restore the saved output/input height ratio when settings are available."""
		settings = AP.settings
		if settings is None:
			return
		stored = settings.value("pythonConsole/splitterSizes")
		if not isinstance(stored, (list, tuple)) or len(stored) != 2:
			return
		try:
			sizes = [int(size) for size in stored]
		except (TypeError, ValueError):
			return
		if all(size > 0 for size in sizes):
			self.output_splitter.setSizes(sizes)

	def _save_splitter_sizes(self, _position=None, _index=None):
		"""Persist current splitter sizes through the host QSettings instance."""
		settings = AP.settings
		if settings is None:
			return
		sizes = self.output_splitter.sizes()
		if len(sizes) == 2 and all(size > 0 for size in sizes):
			settings.setValue("pythonConsole/splitterSizes", sizes)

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
		self._write_prompt()

	def submit_line(self):
		"""Submit the editor's first logical line to InteractiveConsole."""
		text = self.input.toPlainText()
		lines = text.splitlines()
		line = lines[0] if lines else ""
		remainder = "\n".join(lines[1:])
		self.input.setPlainText(remainder)
		self._execute_line(line)
		self.input.setFocus()

	def submit_editor(self):
		"""Submit all editor lines in order, preserving interactive block state."""
		text = self.input.toPlainText()
		self.input.clear()
		lines = text.splitlines()
		if text.endswith("\n"):
			lines.append("")
		for line in lines or [""]:
			self._execute_line(line)
		self.input.setFocus()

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
			self.run_script(path)

	def run_last_script(self):
		"""Reread and execute the most recently selected or invoked file."""
		if self._last_script_path is None:
			return
		if self._busy or self._continuation:
			self.write_output("Finish the pending console command before running a script.\n")
			return
		self._execute_script(self._last_script_path)

	def run_script(self, path):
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
		)

	def _execute_script(
		self, path, guard_owned=False, allow_continuation=False, remember_path=False,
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
