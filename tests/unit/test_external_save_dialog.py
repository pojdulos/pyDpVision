"""Focused tests for pending external-save confirmation details and actions."""

import pytest
import logging
from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget

from dpVision import PointCloud
from dpVision.fingerprint import SavedContentState
from dpVision.gui.externalSaveDialog import ExternalSaveConfirmationDialog
from dpVision.gui.mainWindow import MainWindow
from dpVision.gui import mainWindow as main_window_module


@pytest.fixture(scope="module")
def app():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


class SceneObject:
    def __init__(self, label, children=(), source_reference=None):
        self.label = label
        self._children = list(children)
        self.source_reference = source_reference
        self._saved_content_baselines = {"external": "unchanged"}

    def children(self):
        return self._children


def test_dialog_lists_duplicate_labels_with_hierarchy_and_source_tooltips(app):
    first = SceneObject("Volume", source_reference={
        "kind": "file", "path": "D:/data/first.nrrd"})
    second = SceneObject("Volume", source_reference={
        "kind": "file", "path": "D:/data/second.nrrd"})
    rows = [
        (first, SavedContentState.MODIFIED, "Current content digest differs.",
         "Study A [SceneObject] / Volume [SceneObject]", first.source_reference["path"]),
        (second, SavedContentState.UNKNOWN, "File evidence is missing.",
         "Study B [SceneObject] / Volume [SceneObject]", second.source_reference["path"]),
    ]
    dialog = ExternalSaveConfirmationDialog(rows)
    assert dialog.table.rowCount() == 2
    assert dialog.table.item(0, 0).text() == "Volume"
    assert dialog.table.item(0, 2).text() == "MODIFIED"
    assert dialog.table.item(1, 2).text() == "UNKNOWN / UNVERIFIED"
    assert dialog.table.item(1, 2).toolTip() == "File evidence is missing."
    assert dialog.table.item(0, 0).toolTip() == "External source: D:/data/first.nrrd"
    assert dialog.table.item(0, 3).text() != dialog.table.item(1, 3).text()
    assert first._saved_content_baselines == {"external": "unchanged"}
    assert second._saved_content_baselines == {"external": "unchanged"}
    dialog.close()


def test_same_hierarchy_duplicate_labels_get_distinct_object_identifiers(app):
    first = SceneObject("Volume")
    second = SceneObject("Volume")
    parent = SceneObject("Study", children=[first, second])
    window = type("Window", (), {
        "workspace": type("Workspace", (), {"m_data": [parent]})(),
        "_external_save_diagnostics": {
            id(first): (SavedContentState.NEW, "No external representation has been saved."),
            id(second): (SavedContentState.MODIFIED, "Content changed."),
        },
    })()
    rows = MainWindow._external_save_confirmation_rows(window, [first, second])
    dialog = ExternalSaveConfirmationDialog(rows)
    assert dialog.table.item(0, 3).text() != dialog.table.item(1, 3).text()
    assert hex(id(first)) in dialog.table.item(0, 3).text()
    assert hex(id(second)) in dialog.table.item(1, 3).text()
    dialog.close()


@pytest.mark.parametrize("button_name,choice", [
    ("save_button", QMessageBox.Save),
    ("discard_button", QMessageBox.Discard),
    ("cancel_button", QMessageBox.Cancel),
])
def test_dialog_buttons_return_existing_action_constants(app, button_name, choice):
    obj = SceneObject("Cloud")
    dialog = ExternalSaveConfirmationDialog([
        (obj, SavedContentState.NEW, "No external representation has been saved.",
         "Cloud [SceneObject]", "")
    ])
    getattr(dialog, button_name).click()
    assert dialog.result() == choice


def test_close_logs_pending_state_and_reason_without_rehashing(app, monkeypatch, caplog):
    cloud = PointCloud()
    cloud.label = "Unverified cloud"
    cloud.source_reference = {"kind": "file", "path": "D:/data/source.ply"}
    calls = []
    original_fingerprint = cloud.content_fingerprint
    cloud.content_fingerprint = lambda: (calls.append(True), original_fingerprint())[1]
    window = QWidget()
    window.workspace = type("Workspace", (), {"m_data": [cloud]})()
    window._external_objects_needing_save = lambda: MainWindow._external_objects_needing_save(window)
    monkeypatch.setattr(
        main_window_module.ExternalSaveConfirmationDialog, "exec_",
        lambda _self: QMessageBox.Cancel)

    class Event:
        accepted = None
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False

    with caplog.at_level(logging.DEBUG, logger="dpVision.gui.mainWindow"):
        event = Event()
        MainWindow.closeEvent(window, event)
    assert event.accepted is False
    assert "Pending external object" in caplog.text
    assert "state=unknown" in caplog.text
    assert "source.ply" in caplog.text
    assert "no valid saved-content baseline" in caplog.text
    assert calls == []
    window.close()
