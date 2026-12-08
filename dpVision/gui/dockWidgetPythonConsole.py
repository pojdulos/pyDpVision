"""Dockable, in-process Python console for trusted interactive development."""

import code
import contextlib
import traceback

import dpVision
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
	QDockWidget,
	QHBoxLayout,
	QPlainTextEdit,
	QPushButton,
	QTextEdit,
	QVBoxLayout,
	QWidget,
)

from ..globals import AP


HELP_TEXT = """pyDpVision Python console (trusted code; runs with this process's permissions).
Built-ins: AP, dpVision, np, scene(), selected(), current(), console_help().
scene() returns live root objects; it does not recursively traverse children.
selected() reads the workspace tree selection each time; current() reads the current workspace object.
Enter submits one line. An incomplete block keeps the ... prompt; use Shift+Enter for a blank line.
Ctrl+Enter submits the editor contents as a multiline block. Clear Output keeps variables and history.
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
		try:
			exec(compiled, self.locals)
		except BaseException:
			self.write(traceback.format_exc())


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

		content = QWidget(self)
		layout = QVBoxLayout(content)
		layout.setContentsMargins(4, 4, 4, 4)
		self.output = QTextEdit(content)
		self.output.setObjectName("pythonConsoleOutput")
		self.output.setReadOnly(True)
		self.output.setAcceptRichText(False)
		self.input = _InputEditor(self)
		self.input.setObjectName("pythonConsoleInput")
		self.input.setFixedHeight(self.input.fontMetrics().lineSpacing() * 3 + 12)
		buttons = QHBoxLayout()
		self.copyButton = QPushButton("Copy Output", content)
		self.clearButton = QPushButton("Clear Output", content)
		self.helpButton = QPushButton("Help", content)
		buttons.addWidget(self.copyButton)
		buttons.addWidget(self.clearButton)
		buttons.addStretch(1)
		buttons.addWidget(self.helpButton)
		layout.addWidget(self.output, 1)
		layout.addWidget(self.input)
		layout.addLayout(buttons)
		self.setWidget(content)
		self.copyButton.clicked.connect(self.copy_output)
		self.clearButton.clicked.connect(self.clear_output)
		self.helpButton.clicked.connect(self.show_help)

		self.namespace = self._make_namespace()
		self.interpreter = _ConsoleInterpreter(self, self.namespace)
		self.write_output("pyDpVision Python console. Type console_help() for help.\n")
		self._write_prompt()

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

		return {
			"__name__": "__console__",
			"AP": AP,
			"dpVision": dpVision,
			"np": np,
			"scene": scene,
			"selected": selected,
			"current": current,
			"console_help": self.show_help,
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
		try:
			# Redirect only for this command; original process streams are restored
			# even if user code raises or a Qt callback is entered during execution.
			with contextlib.redirect_stdout(_OutputWriter(self)), contextlib.redirect_stderr(_OutputWriter(self)):
				self._continuation = self.interpreter.push(line)
		except BaseException:
			self.write_output(traceback.format_exc())
			self._continuation = False
		finally:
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
