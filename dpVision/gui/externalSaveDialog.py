"""Compact confirmation dialog for pending external representations."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QDialogButtonBox, QHeaderView, QLabel, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QMessageBox,
)

from ..fingerprint import SavedContentState


class ExternalSaveConfirmationDialog(QDialog):
    """Show pending external objects and return a QMessageBox-compatible choice."""

    def __init__(self, rows, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Unsaved external data")
        self.resize(820, 390)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Review external objects that are new, modified, or unverified. "
            "Save them before exiting?", self))

        self.table = QTableWidget(len(rows), 4, self)
        self.table.setObjectName("externalSaveObjectsTable")
        self.table.setHorizontalHeaderLabels(("Label", "Type", "State", "Workspace path"))
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)

        for row_index, record in enumerate(rows):
            obj, state, reason, hierarchy, source = record
            state_text = {
                SavedContentState.NEW: "NEW",
                SavedContentState.MODIFIED: "MODIFIED",
                SavedContentState.UNKNOWN: "UNKNOWN / UNVERIFIED",
            }.get(state, state.value.upper())
            values = (getattr(obj, "label", ""), type(obj).__name__, state_text, hierarchy)
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if source:
                    item.setToolTip(f"External source: {source}")
                if column == 2 and reason:
                    item.setToolTip(reason)
                self.table.setItem(row_index, column, item)

        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(self)
        self.save_button = buttons.addButton("Save", QDialogButtonBox.AcceptRole)
        self.discard_button = buttons.addButton("Discard", QDialogButtonBox.DestructiveRole)
        self.cancel_button = buttons.addButton(QDialogButtonBox.Cancel)
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(lambda: self._finish(QMessageBox.Save))
        self.discard_button.clicked.connect(lambda: self._finish(QMessageBox.Discard))
        self.cancel_button.clicked.connect(lambda: self._finish(QMessageBox.Cancel))
        layout.addWidget(buttons)

    def _finish(self, result):
        """Return the existing QMessageBox Save, Discard, or Cancel constant."""
        self.done(result)

    def reject(self):
        """Treat Escape as Cancel, matching the previous confirmation prompt."""
        self.done(QMessageBox.Cancel)
