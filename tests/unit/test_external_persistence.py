"""External persistence state and close-decision integration tests."""

from pathlib import Path

import numpy as np
import os
import pytest
from dpVision import AnnotationPoint, Parser, PointCloud, SavedContentState
from dpVision.gui import mainWindow as main_window_module
from dpVision.gui.mainWindow import MainWindow
from dpVision.gui.taskManager import _ParserSaveWorker
from dpVision.externalPersistence import (
    parser_output_paths,
    record_loaded_external_baseline,
    record_verified_save,
)
from dpVision.parsers.parserPLY import ParserPLY
from dpVision.parsers.parserOBJ import ParserOBJ


@pytest.fixture(scope="module", autouse=True)
def _qt_application():
    from PyQt5.QtWidgets import QApplication
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def test_obj_output_paths_include_primary_file_and_generated_mtl_for_mesh(tmp_path):
    from dpVision import Mesh
    cloud = PointCloud()
    assert parser_output_paths(ParserOBJ, cloud, tmp_path / "cloud.obj") == (
        str(tmp_path / "cloud.obj"),)
    mesh = Mesh()
    assert parser_output_paths(ParserOBJ, mesh, tmp_path / "mesh.obj") == (
        str(tmp_path / "mesh.obj"), str(tmp_path / "mesh.mtl"))


def test_obj_texture_destinations_match_writer_and_are_shared_path_protected(tmp_path):
    from PyQt5.QtGui import QColor, QImage
    from dpVision import Mesh
    from dpVision.externalPersistence import ExternalPathProtection
    source_image = QImage(2, 2, QImage.Format_RGBA8888)
    source_image.fill(QColor("red"))
    source_dir = tmp_path / "input"
    source_dir.mkdir()
    source_texture = source_dir / "source-texture.png"
    assert source_image.save(str(source_texture))
    mesh = Mesh()
    mesh.label = "same label"
    mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
    material = mesh.materials[mesh.currentMaterial]
    material.dTexFileName = str(source_texture)
    material.dTexImage = source_image
    target = tmp_path / "first.obj"
    expected = (str(target), str(tmp_path / "first.mtl"), str(tmp_path / source_texture.name))
    preexisting_generated_texture = Path(expected[2])
    preexisting_generated_texture.write_bytes(b"old generated texture")
    assert parser_output_paths(ParserOBJ, mesh, target) == expected
    assert Parser.save(mesh, str(target))
    assert all(Path(path).is_file() for path in expected)
    assert mesh.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert {row[0] for row in mesh._saved_content_baselines["external"].file_stats} == set(expected)
    loaded = Parser.load(str(target))
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN
    preexisting_generated_texture.unlink()
    assert loaded.saved_content_state(kind="external") is SavedContentState.UNKNOWN
    second_mesh = Mesh()
    second_mesh.materials[second_mesh.currentMaterial].dTexFileName = str(source_texture)
    protection = ExternalPathProtection([loaded])
    second_outputs = parser_output_paths(ParserOBJ, second_mesh, tmp_path / "second.obj")
    assert str(tmp_path / source_texture.name) in second_outputs
    assert not protection.can_write(second_mesh, second_outputs)
    copied_dir = tmp_path / "copied"
    copied_dir.mkdir()
    copied_target = copied_dir / "copied.obj"
    assert Parser.save(second_mesh, str(copied_target))
    assert (copied_dir / source_texture.name).read_bytes() == source_texture.read_bytes()
    assert f"map_Kd {source_texture.name}" in (copied_dir / "copied.mtl").read_text(encoding="utf-8")


def test_obj_multi_node_material_and_texture_collisions_match_predicted_paths(tmp_path):
    from PyQt5.QtGui import QColor, QImage
    from dpVision import Mesh, Transform
    image = QImage(1, 1, QImage.Format_RGBA8888)
    image.fill(QColor("blue"))
    source_dir = tmp_path / "input"
    source_dir.mkdir()
    source_texture = source_dir / "shared.png"
    assert image.save(str(source_texture))
    root = Transform()
    for _ in range(2):
        mesh = Mesh()
        mesh.label = "duplicate"
        mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
        mesh.materials[mesh.currentMaterial].dTexFileName = str(source_texture)
        mesh.materials[mesh.currentMaterial].dTexImage = image
        root.addChild(mesh)
    target = tmp_path / "multi.obj"
    predicted = parser_output_paths(ParserOBJ, root, target)
    assert predicted == (
        str(target), str(tmp_path / "multi.mtl"),
        str(tmp_path / "shared.png"), str(tmp_path / "shared_1.png"))
    assert ParserOBJ.save(root, str(target))
    assert all(Path(path).is_file() for path in predicted)
    material_text = (tmp_path / "multi.mtl").read_text(encoding="utf-8")
    assert [line for line in material_text.splitlines() if line.startswith("newmtl ")] == [
        "newmtl duplicate_material", "newmtl duplicate_material_1"]
    assert "map_Kd shared.png" in material_text
    assert "map_Kd shared_1.png" in material_text


def test_obj_generated_texture_write_failure_cannot_establish_clean_baseline(tmp_path, monkeypatch):
    from PyQt5.QtGui import QColor, QImage
    from dpVision import Mesh
    image = QImage(2, 2, QImage.Format_RGBA8888)
    image.fill(QColor("red"))
    mesh = Mesh()
    mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
    material = mesh.materials[mesh.currentMaterial]
    material.dTexImage = image
    material.dTexFileName = "generated.png"
    monkeypatch.setattr(QImage, "save", lambda *_args, **_kwargs: False)

    target = tmp_path / "failed.obj"
    assert Parser.save(mesh, str(target)) is False
    assert mesh.saved_content_state(kind="external") is SavedContentState.NEW
    assert Parser.get_source_reference(mesh) is None
    assert not target.exists()


@pytest.mark.parametrize("dependency", ["missing.mtl", "broken.png"])
def test_obj_loader_with_unavailable_required_dependency_is_not_clean(tmp_path, dependency):
    target = tmp_path / "input.obj"
    mtl = tmp_path / "input.mtl"
    if dependency == "broken.png":
        mtl.write_text("newmtl m\nmap_Kd broken.png\n", encoding="utf-8")
        (tmp_path / "broken.png").write_bytes(b"not an image")
        obj_mtl = "input.mtl"
    else:
        obj_mtl = dependency
    target.write_text(
        f"mtllib {obj_mtl}\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8")
    loaded = Parser.load(str(target))
    if dependency == "missing.mtl":
        assert loaded is None
    else:
        assert loaded is not None
        assert loaded.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_unreadable_obj_material_library_cannot_establish_baseline(tmp_path, monkeypatch):
    import builtins
    target = tmp_path / "input.obj"
    mtl = tmp_path / "input.mtl"
    target.write_text("mtllib input.mtl\n", encoding="utf-8")
    mtl.write_text("newmtl m\n", encoding="utf-8")
    mesh = PointCloud()
    Parser.mark_loaded_from_path(mesh, target)
    original_open = builtins.open

    def denied_open(file, *args, **kwargs):
        if os.path.abspath(os.fspath(file)) == str(mtl.resolve()):
            raise PermissionError("test unreadable MTL")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", denied_open)
    assert not record_loaded_external_baseline(mesh)
    assert mesh.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_obj_destination_approval_is_rechecked_before_async_write(tmp_path):
    cloud = PointCloud()
    target = tmp_path / "approved.obj"
    current = [str(target), str(tmp_path / "different.mtl")]
    writes = []

    class ChangingWriter(Parser):
        descr = "test"
        @staticmethod
        def supports_save_progress(): return False
        @staticmethod
        def get_output_paths(_obj, _path): return tuple(current)
        @staticmethod
        def save(*_args, **_kwargs):
            writes.append(True)
            return True

    failures = []
    worker = _ParserSaveWorker(ChangingWriter, cloud, str(target),
        approved_output_paths=(str(target), str(tmp_path / "approved.mtl")))
    worker.failed.connect(failures.append)
    worker.run()
    assert not writes
    assert failures and "destinations changed" in failures[0]
    assert cloud.saved_content_state(kind="external") is SavedContentState.NEW


def test_synchronous_interactive_save_rechecks_destinations_after_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication, QWidget
    from dpVision import Mesh
    app = QApplication.instance() or QApplication([])
    mesh = Mesh()
    approved = (str(tmp_path / "mesh.obj"), str(tmp_path / "mesh.mtl"))
    changed = (str(tmp_path / "mesh.obj"), str(tmp_path / "other.mtl"))
    predictions = iter([approved, changed])
    monkeypatch.setattr(ParserOBJ, "get_output_paths",
        classmethod(lambda _cls, _obj, _path: next(predictions)))
    choices = iter([(str(tmp_path / "mesh.obj"), "OBJ (*.obj)"), ("", "")])
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
        lambda *_args: next(choices))
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args: None)
    window = QWidget()
    window.workspace = type("Workspace", (), {"m_data": [mesh]})()
    assert not MainWindow._save_external_interactively(window, mesh)
    assert not (tmp_path / "mesh.obj").exists()
    assert mesh.saved_content_state(kind="external") is SavedContentState.NEW
    window.close()
    assert app is not None


@pytest.mark.parametrize("workflow", ["save_as", "workspace"])
def test_scene_document_destination_cannot_overwrite_external_representation(
        tmp_path, monkeypatch, workflow):
    target = tmp_path / "protected.atmdl"
    target.write_text("external representation", encoding="utf-8")
    asset = PointCloud()
    Parser.mark_loaded_from_path(asset, target)

    class ExternalParser:
        @staticmethod
        def get_representation_paths(_obj, path): return (str(path),)

    original_get_parser = Parser.get_parser_class
    monkeypatch.setattr(Parser, "get_parser_class", staticmethod(
        lambda path: ExternalParser if os.path.abspath(os.fspath(path)) == str(target.resolve())
        else original_get_parser(path)))
    annotation = AnnotationPoint()
    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {
        "m_data": [asset, annotation], "m_currentObject": annotation,
    })()
    fake.dock = {"workspace": type("Dock", (), {
        "getSelectedObjects": lambda _self: [annotation],
    })()}
    fake.taskManager = type("Manager", (), {"_active_by_kind": {}, "_queue": []})()
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    fake._save_operation_active = lambda: False
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
        lambda *_args: (str(target), "ATMDL/DPW scene (*.atmdl *.dpw)"))
    warnings = []
    monkeypatch.setattr(main_window_module.QMessageBox, "warning",
        lambda _parent, _title, message: warnings.append(message))
    monkeypatch.setattr(main_window_module.QMessageBox, "question",
        lambda *_args: main_window_module.QMessageBox.Yes)
    if workflow == "save_as":
        started = []
        monkeypatch.setattr(main_window_module, "ParserSaveTaskRunner",
            lambda *_args, **_kwargs: started.append(True))
        MainWindow.fileSave(fake)
        assert not started
    else:
        assert MainWindow.saveWorkspace(fake) is False
    assert warnings
    assert target.read_text(encoding="utf-8") == "external representation"


def test_programmatic_removal_ignores_new_and_modified_persistence_state(tmp_path):
    from dpVision import Transform
    new_obj = PointCloud()
    source = tmp_path / "modified.ply"
    initial = PointCloud()
    initial.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(initial, str(source))
    modified_obj = Parser.load(str(source))
    modified_obj.m_vertices[0, 0] = 1
    assert modified_obj.saved_content_state(kind="external") is SavedContentState.MODIFIED
    assert new_obj.saved_content_state(kind="external") is SavedContentState.NEW
    for obj in (new_obj, modified_obj):
        parent = Transform()
        assert parent.addChild(obj)
        obj.saved_content_state = lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("programmatic removal consulted persistence state"))
        parent.removeChild(obj)
        assert obj not in parent.children()


def test_rejected_new_save_does_not_inherit_an_older_clean_baseline(tmp_path, monkeypatch):
    from dpVision.externalPersistence import save_external_object
    source = tmp_path / "accepted.ply"
    initial = PointCloud()
    initial.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(initial, str(source))
    cloud = Parser.load(str(source))
    old_reference = Parser.get_source_reference(cloud)

    class NoOutputWriter(Parser):
        @staticmethod
        def canSaveExt(ext): return ext == ".ply"
        @staticmethod
        def canSaveObject(_obj): return True
        @staticmethod
        def save(_obj, _path): return True

    monkeypatch.setattr(Parser, "parsers", [NoOutputWriter])
    succeeded, accepted = save_external_object(cloud, str(tmp_path / "missing.ply"))
    assert succeeded and not accepted
    assert Parser.get_source_reference(cloud) == old_reference
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN


def test_ordinary_selected_object_atmdl_save_as_and_external_filter_separation(tmp_path, monkeypatch):
    from dpVision import AnnotationPoint
    from dpVision.gui.taskManager import _ParserSaveWorker
    annotation = AnnotationPoint()
    annotation.label = "selected annotation"
    target = tmp_path / "selected.atmdl"
    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {"m_data": [annotation], "m_currentObject": annotation})()
    fake.dock = {"workspace": type("Dock", (), {"getSelectedObjects": lambda _self: [annotation]})()}
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    fake.taskManager = type("Manager", (), {"_active_by_kind": {}, "_queue": []})()
    fake._save_operation_active = lambda: MainWindow._save_operation_active(fake)

    class DirectRunner:
        def __init__(self, obj, path, parent=None, approved_output_paths=None):
            self.obj, self.path = obj, path
            self.approved_output_paths = approved_output_paths
            self.parser_cls = Parser.get_save_parser_class(obj, path)
            self.save_kwargs = {}

    def run_direct(self, runner, on_success, on_error, **_kwargs):
        worker = _ParserSaveWorker(runner.parser_cls, runner.obj, runner.path,
            runner.save_kwargs, runner.approved_output_paths)
        worker.finished.connect(on_success)
        worker.failed.connect(on_error)
        worker.run()

    fake.taskManager.start_runner = run_direct.__get__(fake.taskManager)
    monkeypatch.setattr(main_window_module, "ParserSaveTaskRunner", DirectRunner)
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(target), "ATMDL/DPW scene (*.atmdl *.dpw)"))
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args: None)
    MainWindow.fileSave(fake)
    assert target.is_file()
    assert "selected annotation" in target.read_text(encoding="utf-8")

    filters = []
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda _parent, _title, _name, available: (filters.append(available) or "", ""))
    external_fake = type("Window", (), {
        "workspace": type("Workspace", (), {"m_data": [annotation]})(),
    })()
    assert not MainWindow._save_external_interactively(external_fake, annotation)
    assert filters and "ATMDL" not in filters[0] and "DPW" not in filters[0]


def test_ordinary_obj_save_as_uses_production_workflow_and_records_custom_label(tmp_path, monkeypatch):
    cloud = PointCloud()
    cloud.label = "custom cloud label"
    cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    target = tmp_path / "cloud.obj"
    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {"m_data": [cloud], "m_currentObject": cloud})()
    fake.dock = {"workspace": type("Dock", (), {"getSelectedObjects": lambda _self: [cloud]})()}
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    fake.taskManager = type("Manager", (), {"_active_by_kind": {}, "_queue": []})()
    fake._save_operation_active = lambda: MainWindow._save_operation_active(fake)

    class DirectRunner:
        def __init__(self, obj, path, parent=None, approved_output_paths=None):
            self.obj, self.path = obj, path
            self.approved_output_paths = approved_output_paths
            self.parser_cls = Parser.get_save_parser_class(obj, path)
            self.save_kwargs = {}

    def run_direct(self, runner, on_success, on_error, **_kwargs):
        worker = _ParserSaveWorker(runner.parser_cls, runner.obj, runner.path,
            runner.save_kwargs, runner.approved_output_paths)
        worker.finished.connect(on_success)
        worker.failed.connect(on_error)
        worker.run()

    from dpVision.gui.taskManager import _ParserSaveWorker
    fake.taskManager.start_runner = run_direct.__get__(fake.taskManager)
    monkeypatch.setattr(main_window_module, "ParserSaveTaskRunner", DirectRunner)
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(target), "OBJ (*.obj)"))
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args: None)
    MainWindow.fileSave(fake)
    assert target.is_file()
    assert not (tmp_path / "cloud.mtl").exists()
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert Parser.get_source_reference(cloud)["path"] == str(target.resolve())


def test_parser_load_records_clean_baseline_then_detects_content_and_label_edits(tmp_path):
    path = tmp_path / "sample.ply"
    cloud = PointCloud()
    cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(cloud, str(path))

    loaded = Parser.load(str(path))
    assert loaded is not None
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN

    loaded.m_vertices[0, 0] = 0.25
    assert loaded.saved_content_state(kind="external") is SavedContentState.MODIFIED
    loaded.m_vertices[0, 0] = 0
    loaded.label += " edited"
    assert loaded.saved_content_state(kind="external") is SavedContentState.MODIFIED


def test_existing_reference_without_verified_file_baseline_is_unknown(tmp_path):
    cloud = PointCloud()
    missing = tmp_path / "missing.ply"
    Parser.mark_loaded_from_path(cloud, missing)
    assert not record_loaded_external_baseline(cloud)
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_external_baseline_becomes_unknown_when_representation_changes(tmp_path):
    path = tmp_path / "sample.ply"
    path.write_bytes(b"first")
    cloud = PointCloud()
    Parser.mark_loaded_from_path(cloud, path)
    assert record_loaded_external_baseline(cloud)
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    path.write_bytes(b"changed size")
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN


@pytest.mark.parametrize("choice,accepted", [
    ("cancel", False),
    ("discard", True),
])
def test_close_unsaved_external_data_cancel_and_discard(monkeypatch, choice, accepted):
    class Event:
        accepted = None
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False

    class Window:
        _close_decision_pending = False
        def _external_objects_needing_save(self): return [object()]
        def _save_external_interactively(self, _obj): raise AssertionError("discard/cancel must not save")

    selected = (main_window_module.QMessageBox.Cancel if choice == "cancel"
                else main_window_module.QMessageBox.Discard)
    monkeypatch.setattr(
        main_window_module.ExternalSaveConfirmationDialog, "exec_", lambda _self: selected)
    event = Event()
    MainWindow.closeEvent(Window(), event)
    assert event.accepted is accepted


def test_close_save_failure_keeps_window_open(monkeypatch):
    class Event:
        accepted = None
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False

    class Window:
        _close_decision_pending = False
        def _external_objects_needing_save(self): return [object()]
        def _save_external_interactively(self, _obj, **_kwargs): return False

    monkeypatch.setattr(
        main_window_module.ExternalSaveConfirmationDialog, "exec_",
        lambda _self: main_window_module.QMessageBox.Save)
    event = Event()
    MainWindow.closeEvent(Window(), event)
    assert event.accepted is False


def test_successful_faithful_external_save_records_new_baseline(tmp_path):
    path = tmp_path / "cloud.ply"
    cloud = PointCloud()
    cloud.label = path.name
    cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert Parser.save(cloud, str(path))
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN


def test_label_omission_does_not_block_stable_export_baseline_and_mutation_is_unknown(tmp_path):
    path = tmp_path / "lossy.ply"
    cloud = PointCloud()
    cloud.label = "a label not represented by the writer"
    cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert Parser.save(cloud, str(path))
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN

    before = cloud.content_fingerprint()
    Parser.mark_saved_to_path(cloud, path)
    cloud.m_vertices[0, 0] = 2
    assert not record_verified_save(cloud, ParserPLY, str(path), before)
    assert cloud.saved_content_state(kind="external") is SavedContentState.MODIFIED


def test_multiple_file_representation_baseline_requires_every_file(tmp_path):
    paths = [tmp_path / "slice-1.dcm", tmp_path / "slice-2.dcm"]
    for path in paths:
        path.write_bytes(b"slice")
    cloud = PointCloud()
    Parser.set_source_reference(cloud, {"kind": "dicom_series", "files": paths})
    assert record_loaded_external_baseline(cloud)
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    paths[1].unlink()
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_cancelled_workspace_external_save_preserves_previous_scene(tmp_path, monkeypatch):
    root = PointCloud()
    destination = tmp_path / "existing.atmdl"
    destination.write_text("previous workspace", encoding="utf-8")
    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {"m_data": [root]})()
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    fake._save_external_interactively = lambda *_args, **_kwargs: False
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(destination), "ATMDL/DPW scene (*.atmdl *.dpw)"))
    monkeypatch.setattr(main_window_module.QMessageBox, "question",
                        lambda *_args: main_window_module.QMessageBox.Yes)
    monkeypatch.setattr(MainWindow, "_save_external_interactively",
                        lambda *_args, **_kwargs: False)
    assert MainWindow.saveWorkspace(fake) is False
    assert destination.read_text(encoding="utf-8") == "previous workspace"


def test_embedded_scene_object_does_not_require_external_save():
    annotation = AnnotationPoint()
    fake = type("Window", (), {"workspace": type("Workspace", (), {"m_data": [annotation]})()})()
    assert MainWindow._external_objects_needing_save(fake) == []


def test_saved_object_reference_does_not_replace_child_reference(tmp_path):
    parent = PointCloud()
    child = PointCloud()
    parent.addChild(child)
    child_path = tmp_path / "child.ply"
    parent_path = tmp_path / "parent.ply"
    Parser.mark_loaded_from_path(child, child_path)
    assert Parser.mark_saved_object_to_path(parent, parent_path)
    assert Parser.get_source_reference(parent)["path"] == str(parent_path.resolve())
    assert Parser.get_source_reference(child)["path"] == str(child_path.resolve())


def test_clean_objects_can_reuse_a_shared_representation(tmp_path, monkeypatch):
    from dpVision import Transform

    shared = tmp_path / "shared.ply"
    separate = tmp_path / "separate.ply"
    scene = tmp_path / "scene.atmdl"
    shared.write_bytes(b"shared")
    separate.write_bytes(b"separate")
    first, second = PointCloud(), PointCloud()
    first.label, second.label = "first", "second"
    for cloud in (first, second):
        cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        Parser.mark_loaded_from_path(cloud, shared)
        assert record_loaded_external_baseline(cloud)
        assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    parent = Transform()
    parent.addChild(first)
    parent.addChild(second)

    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {"m_data": [parent]})()
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    def choose(path_obj, **_kwargs):
        raise AssertionError("clean shared representations must be reused")
    fake._save_external_interactively = choose
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(scene), "ATMDL/DPW scene (*.atmdl *.dpw)"))
    monkeypatch.setattr(main_window_module.QMessageBox, "question",
                        lambda *_args: main_window_module.QMessageBox.Yes)
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args: None)
    assert MainWindow.saveWorkspace(fake)
    text = scene.read_text(encoding="utf-8")
    assert "shared.ply" in text
    assert text.count("shared.ply") == 2
    assert "separate.ply" not in text
    assert shared.read_bytes() == b"shared"


def test_exit_with_unchanged_external_objects_does_not_prompt(monkeypatch):
    root = PointCloud()
    root.saved_content_state = lambda *, kind="scene": SavedContentState.CLEAN
    fake = type("Window", (), {"workspace": type("Workspace", (), {"m_data": [root]})()})()
    assert MainWindow._external_objects_needing_save(fake) == []


def test_polymorphic_saved_state_override_drives_exit_decision():
    class SpecializedCloud(PointCloud):
        def saved_content_state(self, *, kind="scene"):
            return SavedContentState.CLEAN
    root = SpecializedCloud()
    fake = type("Window", (), {"workspace": type("Workspace", (), {"m_data": [root]})()})()
    assert MainWindow._external_objects_needing_save(fake) == []


def test_close_save_success_accepts_close(monkeypatch):
    class Event:
        accepted = None
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False
    class Window:
        _close_decision_pending = False
        def _external_objects_needing_save(self): return [object()]
        def _save_external_interactively(self, _obj, **_kwargs): return True
    monkeypatch.setattr(
        main_window_module.ExternalSaveConfirmationDialog, "exec_",
        lambda _self: main_window_module.QMessageBox.Save)
    event = Event()
    MainWindow.closeEvent(Window(), event)
    assert event.accepted is True


def test_save_worker_does_not_mark_object_clean_if_it_changes_while_saving(tmp_path):
    path = tmp_path / "mutating.ply"
    cloud = PointCloud()
    cloud.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)

    class MutatingWriter(Parser):
        descr = "test"
        @staticmethod
        def supports_save_progress(): return False
        @staticmethod
        def manages_saved_source_reference(): return False
        @staticmethod
        def save(obj, output):
            Path(output).write_bytes(b"written")
            obj.m_vertices[0, 0] = 4
            return True
        @staticmethod
        def load(_output): return None

    results = []
    worker = _ParserSaveWorker(MutatingWriter, cloud, str(path))
    worker.finished.connect(results.append)
    worker.run()
    assert results == [(str(path), False)]
    assert cloud.saved_content_state(kind="external") is SavedContentState.NEW


def test_workspace_shell_baseline_is_established_after_scene_properties(tmp_path):
    geometry = tmp_path / "loaded.ply"
    cloud = PointCloud()
    cloud.label = geometry.name
    cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(cloud, str(geometry))
    scene = tmp_path / "scene.atmdl"
    scene.write_text('shell {\n file "loaded.ply"\n label "scene label"\n}\n', encoding="utf-8")

    roots = Parser.load_document(str(scene), strict=True)
    loaded = roots[0]
    assert loaded.label == "scene label"
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN
    reloaded = Parser.load_document(str(scene), strict=True)[0]
    assert reloaded.saved_content_state(kind="external") is SavedContentState.CLEAN


def test_obj_baseline_inspects_representation_once(tmp_path, monkeypatch):
    from dpVision import Mesh
    mesh = Mesh()
    mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
    path = tmp_path / "mesh.obj"
    assert ParserOBJ.save(mesh, str(path))
    loaded = ParserOBJ.load(str(path))
    Parser.mark_loaded_from_path(loaded, str(path))

    calls = []
    inspect = ParserOBJ._inspect_representation_paths
    monkeypatch.setattr(ParserOBJ, "_inspect_representation_paths",
                        classmethod(lambda cls, obj, source: (
                            calls.append(source), inspect(obj, source))[1]))

    assert record_loaded_external_baseline(loaded)
    assert len(calls) == 1
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN


def _write_translucent_obj(path):
    path.with_suffix(".mtl").write_text(
        "newmtl glass\nKd 0.4 0.5 0.6\nd 0.5\n", encoding="utf-8")
    path.write_text(
        f'mtllib "{path.with_suffix(".mtl").name}"\n'
        "usemtl glass\n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        encoding="utf-8")


def test_render_state_after_direct_obj_load_does_not_prompt_external_save(tmp_path):
    from dpVision import Mesh
    geometry = tmp_path / "direct.obj"
    _write_translucent_obj(geometry)
    loaded = Parser.load(str(geometry))

    assert isinstance(loaded, Mesh)
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert loaded.is_transparent is True
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN

    fake = type("Window", (), {
        "workspace": type("Workspace", (), {"m_data": [loaded]})(),
    })()
    assert MainWindow._external_objects_needing_save(fake) == []

    loaded.materials[loaded.currentMaterial].diffuse[0] = 0.25
    assert loaded.saved_content_state(kind="external") is SavedContentState.MODIFIED
    assert MainWindow._external_objects_needing_save(fake) == [loaded]


def test_workspace_obj_shell_stays_clean_after_render_state_initialization(tmp_path):
    from dpVision import Mesh
    geometry = tmp_path / "workspace-asset.obj"
    _write_translucent_obj(geometry)
    workspace_path = tmp_path / "scene.dpw"
    workspace_path.write_text(
        'shell {\n file "workspace-asset.obj"\n label "shell mesh"\n'
        ' descr "authored shell description"\n}\n', encoding="utf-8")

    loaded_root = Parser.load(str(workspace_path))
    mesh = next(node for node in loaded_root.children() if isinstance(node, Mesh))
    assert mesh.label == "shell mesh"
    assert mesh.description == "authored shell description"
    assert mesh.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert mesh.is_transparent is True
    assert mesh.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert mesh.saved_content_state(kind="external") is SavedContentState.CLEAN

    fake = type("Window", (), {
        "workspace": type("Workspace", (), {"m_data": [loaded_root]})(),
    })()
    assert MainWindow._external_objects_needing_save(fake) == []

    mesh.m_vertices[0, 0] = 0.125
    assert mesh.saved_content_state(kind="external") is SavedContentState.MODIFIED
    assert MainWindow._external_objects_needing_save(fake) == [mesh]


def test_nested_external_baseline_waits_for_workspace_shell_properties(
        tmp_path, monkeypatch):
    from dpVision import Mesh
    import dpVision.externalPersistence as persistence

    mesh = Mesh()
    mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
    geometry = tmp_path / "asset.obj"
    assert ParserOBJ.save(mesh, str(geometry))
    scene = tmp_path / "scene.atmdl"
    scene.write_text('shell {\n file "asset.obj"\n label "workspace label"\n}\n',
                     encoding="utf-8")

    calls = []
    record = persistence.record_loaded_external_baseline
    monkeypatch.setattr(persistence, "record_loaded_external_baseline",
                        lambda obj: (calls.append(obj), record(obj))[1])
    loaded = Parser.load_document(str(scene), strict=True)[0]

    assert len(calls) == 1
    assert loaded.label == "workspace label"
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN


def test_async_parser_load_records_baseline_at_completed_runner_result(tmp_path, monkeypatch):
    from PyQt5.QtCore import QEventLoop, QTimer
    from PyQt5.QtWidgets import QApplication
    from dpVision.gui.taskManager import ParserLoadTaskRunner

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "async.ply"
    source = PointCloud()
    source.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(source, str(path))
    runner = ParserLoadTaskRunner(str(path))
    loop = QEventLoop()
    loaded = []
    failures = []
    runner.finished.connect(lambda obj: (loaded.append(obj), loop.quit()))
    runner.failed.connect(lambda error: (failures.append(error), loop.quit()))
    QTimer.singleShot(10000, loop.quit)
    runner.start()
    loop.exec()
    assert not failures
    assert len(loaded) == 1
    assert loaded[0].saved_content_state(kind="external") is SavedContentState.CLEAN
    assert app is not None


@pytest.mark.parametrize("use_relative", [True, False])
def test_workspace_serializes_and_strictly_reloads_external_path_mode(
        tmp_path, monkeypatch, use_relative):
    geometry = tmp_path / "asset.ply"
    scene = tmp_path / "scene.atmdl"
    source = PointCloud()
    source.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(source, str(geometry))
    loaded = Parser.load(str(geometry))
    loaded.label = "custom workspace label"
    assert record_loaded_external_baseline(loaded)
    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {"m_data": [loaded]})()
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    fake._save_external_interactively = lambda *_args, **_kwargs: False
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(scene), "ATMDL/DPW scene (*.atmdl *.dpw)"))
    answer = main_window_module.QMessageBox.Yes if use_relative else main_window_module.QMessageBox.No
    monkeypatch.setattr(main_window_module.QMessageBox, "question", lambda *_args: answer)
    assert MainWindow.saveWorkspace(fake)
    document_text = scene.read_text(encoding="utf-8")
    expected = "asset.ply" if use_relative else str(geometry.resolve())
    assert expected.replace("\\", "/") in document_text.replace("\\", "/")
    roots = Parser.load_document(str(scene), strict=True)
    assert roots is not None and len(roots) == 1
    assert roots[0].label == "custom workspace label"
    assert roots[0].saved_content_state(kind="external") is SavedContentState.CLEAN


def test_workspace_extension_is_resolved_before_overwrite_confirmation(tmp_path, monkeypatch):
    requested = tmp_path / "scene"
    resolved = tmp_path / "scene.atmdl"
    resolved.write_text("existing document", encoding="utf-8")
    fake = type("Window", (), {})()
    fake.workspace = type("Workspace", (), {"m_data": [AnnotationPoint()]})()
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(requested), "ATMDL/DPW scene (*.atmdl *.dpw)"))
    seen = []
    def answer(_parent, _title, message, *_args):
        seen.append(message)
        return main_window_module.QMessageBox.No
    monkeypatch.setattr(main_window_module.QMessageBox, "question", answer)
    assert MainWindow.saveWorkspace(fake) is False
    assert seen and str(resolved) in seen[0]
    assert resolved.read_text(encoding="utf-8") == "existing document"


def _real_save_window(workspace, parent=None):
    from PyQt5.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    window = QWidget(parent)
    window.workspace = workspace
    window.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    window._save_external_interactively = lambda obj, **kwargs: MainWindow._save_external_interactively(window, obj, **kwargs)
    window._external_objects_needing_save = lambda: MainWindow._external_objects_needing_save(window)
    return app, window


def test_close_event_calls_real_interactive_save_and_records_baseline(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    cloud = PointCloud()
    cloud.label = "exit cloud"
    cloud.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    workspace = type("Workspace", (), {"m_data": [cloud]})()
    app, window = _real_save_window(workspace)
    output = tmp_path / "exit-cloud.ply"
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(output), "PLY (*.ply)"))
    monkeypatch.setattr(
        main_window_module.ExternalSaveConfirmationDialog, "exec_",
        lambda _self: main_window_module.QMessageBox.Save)
    responses = iter([main_window_module.QMessageBox.Yes])
    monkeypatch.setattr(main_window_module.QMessageBox, "question",
                        lambda *_args: next(responses))
    save_errors = []
    monkeypatch.setattr(main_window_module.QMessageBox, "warning",
                        lambda _parent, _title, message: save_errors.append(message))
    class Event:
        accepted = False
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False
    event = Event()
    MainWindow.closeEvent(window, event)
    assert event.accepted, save_errors
    assert not save_errors
    assert output.is_file()
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert MainWindow._external_objects_needing_save(window) == []
    window.close()
    assert app is not None


def test_exit_refuses_shared_destination_through_real_save_helper(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    source = tmp_path / "shared.ply"
    original = PointCloud()
    original.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(original, str(source))
    clouds = [Parser.load(str(source)), Parser.load(str(source))]
    for i, cloud in enumerate(clouds):
        cloud.label = f"cloud-{i}"
        assert record_loaded_external_baseline(cloud)
    clouds[0].m_vertices[0, 0] = 0.5
    workspace = type("Workspace", (), {"m_data": clouds})()
    app, window = _real_save_window(workspace)
    choices = iter([(str(source), "PLY (*.ply)"), ("", "")])
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName", lambda *_args: next(choices))
    monkeypatch.setattr(
        main_window_module.ExternalSaveConfirmationDialog, "exec_",
        lambda _self: main_window_module.QMessageBox.Save)
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args: None)
    class Event:
        accepted = False
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False
    event = Event()
    MainWindow.closeEvent(window, event)
    assert not event.accepted
    assert source.is_file()
    window.close()
    assert app is not None


def test_ordinary_save_as_refuses_shared_source_path(tmp_path, monkeypatch):
    first = PointCloud(); second = PointCloud()
    shared = tmp_path / "shared.ply"
    shared.write_bytes(b"existing")
    for cloud in (first, second):
        cloud.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
        Parser.mark_loaded_from_path(cloud, shared)
    workspace = type("Workspace", (), {"m_data": [first, second], "m_currentObject": first})()
    fake = type("Window", (), {})()
    fake.dock = {"workspace": type("Dock", (), {"getSelectedObjects": lambda _self: [first]})()}
    fake.workspace = workspace
    fake.taskManager = type("Manager", (), {"_active_by_kind": {}, "_queue": []})()
    fake.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(shared), "PLY (*.ply)"))
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args: None)
    started = []
    monkeypatch.setattr(main_window_module, "ParserSaveTaskRunner", lambda *_args, **_kw: started.append(True))
    MainWindow.fileSave(fake)
    assert not started
    assert shared.read_bytes() == b"existing"


def test_path_protection_tracks_all_files_of_shared_multifile_representations(tmp_path):
    from dpVision.externalPersistence import ExternalPathProtection
    from dpVision.parsers.parserDICOM import ParserDICOM
    from dpVision import Volumetric
    paths = [tmp_path / "one.dcm", tmp_path / "two.dcm"]
    first, second = Volumetric(), Volumetric()
    first.m_volume = np.zeros((2, 1, 1), dtype=np.int16)
    second.m_volume = np.zeros((2, 1, 1), dtype=np.int16)
    first.m_dicom_files = [str(path) for path in paths]
    second.source_reference = {"kind": "dicom_series", "files": [str(path) for path in paths]}
    protection = ExternalPathProtection([first, second])
    predicted = parser_output_paths(ParserDICOM, first, tmp_path / "out.dcm")
    assert predicted == tuple(ParserDICOM._generate_output_paths(
        str(tmp_path / "out"), "out_", ".dcm", 2))
    assert len(predicted) == 2
    assert not protection.can_write(first, predicted[:1] + (paths[1],))
    assert protection.reserve_write(first, predicted)
    assert not protection.can_write(second, predicted)


def test_default_atmdl_resolver_falls_back_to_absolute_path_on_cross_drive(monkeypatch, tmp_path):
    from dpVision.gui.mainWindow import _default_shell_path
    path = tmp_path / "asset.ply"
    path.write_bytes(b"asset")
    cloud = PointCloud()
    Parser.mark_loaded_from_path(cloud, path)
    original = os.path.relpath
    def cross_drive_failure(target, base):
        if target == str(path.resolve()):
            raise ValueError("different drives")
        return original(target, base)
    monkeypatch.setattr(os.path, "relpath", cross_drive_failure)
    result = _default_shell_path(cloud, {"base_dir": "X:/workspace", "use_relative_paths": True})
    assert result.replace("\\", "/") == str(path.resolve()).replace("\\", "/")


@pytest.mark.parametrize("approve", [True, False])
def test_interactive_save_uses_shared_stl_polygon_approval(tmp_path, monkeypatch, approve):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication, QWidget
    from dpVision import Mesh
    app = QApplication.instance() or QApplication([])
    mesh = Mesh.createFromPolygons(
        np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
    fake = QWidget()
    fake.workspace = type("Workspace", (), {"m_data": [mesh]})()
    output = tmp_path / ("approved.stl" if approve else "rejected.stl")
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName",
                        lambda *_args: (str(output), "STL (*.stl)"))
    response = main_window_module.QMessageBox.Yes if approve else main_window_module.QMessageBox.Cancel
    monkeypatch.setattr(main_window_module.QMessageBox, "question", lambda *_args: response)
    accepted = MainWindow._save_external_interactively(fake, mesh)
    assert accepted is approve
    assert output.exists() is approve
    if approve:
        assert mesh.saved_content_state(kind="external") is SavedContentState.CLEAN
    else:
        assert mesh.saved_content_state(kind="external") is SavedContentState.NEW
    fake.close()
    assert app is not None


def test_parser_save_failure_preserves_reference_and_invalidates_overwritten_evidence(tmp_path, monkeypatch):
    path = tmp_path / "existing.ply"
    cloud = PointCloud()
    cloud.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(cloud, str(path))
    loaded = Parser.load(str(path))
    old_reference = Parser.get_source_reference(loaded)
    class FailingWriter(Parser):
        @staticmethod
        def canSaveExt(ext): return ext == ".ply"
        @staticmethod
        def manages_saved_source_reference(): return False
        @staticmethod
        def save(obj, output):
            Path(output).write_bytes(b"partial overwrite")
            obj.source_reference = {"kind": "file", "path": str(tmp_path / "wrong.ply")}
            return False
    monkeypatch.setattr(Parser, "parsers", [FailingWriter])
    assert Parser.save(loaded, str(path)) is False
    assert Parser.get_source_reference(loaded) == old_reference
    assert loaded.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_failed_loaded_baseline_registration_logs_reason_without_content(caplog, tmp_path):
    import logging
    from dpVision.externalPersistence import record_loaded_external_baseline

    cloud = PointCloud()
    cloud.label = "Missing source"
    cloud.source_reference = {"kind": "file", "path": str(tmp_path / "absent.ply")}
    with caplog.at_level(logging.DEBUG, logger="dpVision.externalPersistence"):
        assert record_loaded_external_baseline(cloud) is False
    assert "External baseline registration failed" in caplog.text
    assert "file evidence could not be registered" in caplog.text
    assert "absent.ply" in caplog.text
    assert "m_vertices" not in caplog.text


def test_exit_confirmation_uses_cached_state_without_second_fingerprint(tmp_path, monkeypatch):
    cloud_path = tmp_path / "counted.ply"
    source = PointCloud()
    source.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(source, str(cloud_path))
    cloud = Parser.load(str(cloud_path))
    cloud.m_vertices[0, 0] = 1.0
    calls = []
    import dpVision.fingerprint as fingerprint_module
    original = fingerprint_module.external_content_fingerprint
    def counted(obj):
        if obj is cloud:
            calls.append(True)
        return original(obj)
    monkeypatch.setattr(fingerprint_module, "external_content_fingerprint", counted)
    fake = type("Window", (), {"workspace": type("Workspace", (), {"m_data": [cloud]})()})()

    assert MainWindow._external_objects_needing_save(fake) == [cloud]
    assert len(calls) == 1
    rows = MainWindow._external_save_confirmation_rows(fake, [cloud])
    assert rows[0][1] is SavedContentState.MODIFIED
    assert len(calls) == 1


def test_parser_save_collection_still_writes_atmdl_roots(tmp_path):
    roots = [AnnotationPoint()]
    path = tmp_path / "collection.atmdl"
    assert Parser.save(roots, str(path))
    assert path.is_file()


def test_modified_workspace_save_strictly_reloads_written_representation(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    source = tmp_path / "source.ply"
    scene = tmp_path / "modified.atmdl"
    output = tmp_path / "modified-copy.ply"
    original = PointCloud()
    original.label = "source.ply"
    original.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(original, str(source))
    cloud = Parser.load(str(source))
    cloud.label = "custom modified label"
    assert record_loaded_external_baseline(cloud)
    cloud.m_vertices[1, 0] = 2
    window = QWidget()
    window.workspace = type("Workspace", (), {"m_data": [cloud]})()
    window.statusBar = type("Status", (), {"showMessage": lambda *_args: None})()
    window._save_external_interactively = lambda obj, **kwargs: MainWindow._save_external_interactively(window, obj, **kwargs)
    choices = iter([(str(scene), "ATMDL/DPW scene (*.atmdl *.dpw)"), (str(output), "PLY (*.ply)")])
    monkeypatch.setattr(main_window_module.QFileDialog, "getSaveFileName", lambda *_args: next(choices))
    monkeypatch.setattr(main_window_module.QMessageBox, "question", lambda *_args: main_window_module.QMessageBox.Yes)
    assert MainWindow.saveWorkspace(window)
    loaded = Parser.load_document(str(scene), strict=True)[0]
    np.testing.assert_array_equal(loaded.m_vertices, cloud.m_vertices)
    assert loaded.label == "custom modified label"
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    window.close()
    assert app is not None


def test_active_or_queued_save_blocks_workspace_and_exit(monkeypatch):
    root = PointCloud()
    manager = type("Manager", (), {"_active_by_kind": {}, "_queue": [type("Task", (), {"kind": "save"})()]})()
    fake = type("Window", (), {"taskManager": manager, "workspace": type("Workspace", (), {"m_data": [root]})()})()
    fake._save_operation_active = lambda: MainWindow._save_operation_active(fake)
    assert MainWindow._save_operation_active(fake)
    class Event:
        accepted = None
        def accept(self): self.accepted = True
        def ignore(self): self.accepted = False
    event = Event()
    MainWindow.closeEvent(fake, event)
    assert event.accepted is False
    assert MainWindow.saveWorkspace(fake) is False




def test_async_changed_save_restores_previous_accepted_reference(tmp_path):
    source = tmp_path / "source.ply"
    target = tmp_path / "new.ply"
    initial = PointCloud()
    initial.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(initial, str(source))
    cloud = Parser.load(str(source))
    cloud.m_vertices[0, 0] = 0.5
    old_reference = Parser.get_source_reference(cloud)
    class MutatingWriter(Parser):
        descr = "test"
        @staticmethod
        def supports_save_progress(): return False
        @staticmethod
        def manages_saved_source_reference(): return False
        @staticmethod
        def save(obj, output):
            Path(output).write_bytes(b"written")
            obj.m_vertices[0, 0] = 1.5
            return True
    results = []
    worker = _ParserSaveWorker(MutatingWriter, cloud, str(target))
    worker.finished.connect(results.append)
    worker.run()
    assert results == [(str(target), False)]
    assert Parser.get_source_reference(cloud) == old_reference
    assert cloud.saved_content_state(kind="external") is SavedContentState.MODIFIED
    assert target.is_file()


def test_failed_new_external_save_does_not_replace_previous_reference(tmp_path, monkeypatch):
    source = tmp_path / "source.ply"
    target = tmp_path / "failed.ply"
    initial = PointCloud()
    initial.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert ParserPLY.save(initial, str(source))
    cloud = Parser.load(str(source))
    cloud.m_vertices[0, 0] = 0.25
    old_reference = Parser.get_source_reference(cloud)
    class FailingWriter(Parser):
        @staticmethod
        def canSaveExt(ext): return ext == ".ply"
        @staticmethod
        def manages_saved_source_reference(): return False
        @staticmethod
        def save(obj, output):
            Path(output).write_bytes(b"partial new output")
            obj.source_reference = {"kind": "file", "path": str(target)}
            return False
    monkeypatch.setattr(Parser, "parsers", [FailingWriter])
    assert Parser.save(cloud, str(target)) is False
    assert Parser.get_source_reference(cloud) == old_reference
    assert cloud.saved_content_state(kind="external") is SavedContentState.MODIFIED
