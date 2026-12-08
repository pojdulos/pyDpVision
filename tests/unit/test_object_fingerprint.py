"""Production tests for deterministic object-content fingerprints."""
from __future__ import annotations

import copy
from dataclasses import replace
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from PyQt5.QtGui import QColorSpace, QImage

from dpVision import (
    Annotation, AnnotationElipsoide, AnnotationPath, AnnotationPlane,
    AnnotationPoint, AnnotationSphere, AnnotationTriangle, BaseObject,
    DHJoint, DHModel, FingerprintStatus, GridData64, Mesh, Motion, NDimCloud,
    Object, PointCloud, SavedContentKind, SavedContentState, SphereGrid,
    Transform, VirtualTransform, Volumetric,
)
from dpVision.annotationPoints import AnnotationPoints
from dpVision.fingerprint import fingerprint_value, projected_fingerprint


def digest(obj):
    result = obj.content_fingerprint()
    assert result.status is FingerprintStatus.SUPPORTED, result.reason
    assert result.digest
    return result.digest


def assert_same_fingerprint(left, right):
    left_result = fingerprint_value(left)
    right_result = fingerprint_value(right)
    assert left_result.supported, left_result.reason
    assert right_result.supported, right_result.reason
    assert left_result.digest is not None
    assert right_result.digest is not None
    assert left_result.digest == right_result.digest


def assert_not_silently_equal(left, right):
    left_result = fingerprint_value(left)
    right_result = fingerprint_value(right)
    if left_result.supported and right_result.supported:
        assert left_result.digest is not None
        assert right_result.digest is not None
        assert left_result.digest != right_result.digest


def test_image_pixel_fingerprint_in_isolated_process():
    code = (
        "import open3d; from PyQt5.QtWidgets import QApplication; "
        "app=QApplication.instance() or QApplication([]); "
        "from dpVision import Image; from PyQt5.QtGui import QImage; "
        "q=QImage(2,2,QImage.Format_ARGB32); q.fill(0); "
        "image=Image(image=q); before=image.content_fingerprint(); "
        "image.setPixel(1,1,0xffffffff); after=image.content_fingerprint(); "
        "assert before.supported and after.supported and before.digest != after.digest"
    )
    environment = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    subprocess.run([sys.executable, "-c", code], check=True, env=environment)


def test_repeated_equal_instances_and_deepcopy_are_deterministic():
    left = PointCloud()
    left.m_vertices = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    right = PointCloud()
    right.m_vertices = left.m_vertices.copy()
    assert digest(left) == digest(left)
    assert digest(left) == digest(right)
    assert digest(left) == digest(copy.deepcopy(left))


def test_supported_host_object_types_and_explicit_virtual_transform_limit():
    objects = [
        BaseObject(), Object(), PointCloud(), Mesh(), Volumetric(),
        Annotation(), AnnotationPoint(), AnnotationPath(), AnnotationPoints(),
        AnnotationPlane(), AnnotationSphere(), AnnotationTriangle(),
        AnnotationElipsoide(), Transform(), Motion(), GridData64([[1.0]]),
        SphereGrid([[1.0]]), NDimCloud(), DHJoint(), DHModel(),
    ]
    for obj in objects:
        result = obj.content_fingerprint()
        assert result.supported, (type(obj).__name__, result.reason)

    parent, child = Object(), PointCloud()
    virtual = VirtualTransform(parent, child)
    result = virtual.content_fingerprint()
    assert not result.supported
    assert "unsupported" in result.reason.lower() or "weakref" in result.reason.lower()


def test_hierarchy_selection_and_cache_state_are_not_object_content():
    parent = Object()
    child = PointCloud()
    child.m_vertices = np.asarray([[1, 2, 3]], dtype=np.float32)
    before_child = digest(child)
    before_parent = digest(parent)
    parent.addChild(child)
    assert digest(child) == before_child
    assert digest(parent) == before_parent
    parent.getHierarchyBB()
    parent.checked = True
    parent.modified = False
    child.checked = True
    child.getLocalBB()
    assert digest(parent) == before_parent
    assert digest(child) == before_child
    child.m_vertices[0, 0] = 9
    assert digest(child) != before_child
    assert digest(parent) == before_parent


def test_parser_source_reference_bookkeeping_does_not_change_content():
    cloud = PointCloud()
    before = digest(cloud)
    cloud.source_reference = {"kind": "file", "path": "origin.ply"}
    cloud.source_path = "origin.ply"
    assert digest(cloud) == before
    cloud.file_path = "origin.ply"
    assert digest(cloud) != before
    cloud.m_source_path = "origin.ply"


def test_class_exclusions_inherit_and_can_be_restored():
    class ParentPolicy:
        _FINGERPRINT_EXCLUSIONS = frozenset({"transient"})

        def __init__(self):
            self.value = 1
            self.transient = 2

    class ChildPolicy(ParentPolicy):
        pass

    class RestoringPolicy(ParentPolicy):
        _FINGERPRINT_RESTORE = frozenset({"transient"})

    child = ChildPolicy()
    restored = RestoringPolicy()
    assert fingerprint_value(child).supported
    assert fingerprint_value(restored).supported
    first = fingerprint_value(child).digest
    child.transient = 99
    child_after = fingerprint_value(child)
    assert child_after.supported and child_after.digest is not None
    assert child_after.digest == first
    first = fingerprint_value(restored).digest
    restored.transient = 99
    assert fingerprint_value(restored).digest != first


def test_new_fields_are_included_unless_class_declares_them_technical():
    cloud = PointCloud()
    before = digest(cloud)
    cloud.research_measurement = [1, 2, 3]
    after = digest(cloud)
    assert after != before


def test_mesh_transparency_observation_is_renderer_state_not_content(tmp_path):
    from dpVision.fingerprint import FINGERPRINT_ENCODING_VERSION
    from dpVision import Parser
    source = tmp_path / "mesh-transparency.obj"
    source.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    loaded = Parser.load(str(source))
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN
    before = loaded.content_fingerprint()
    assert before.encoding_version == FINGERPRINT_ENCODING_VERSION
    assert loaded.is_transparent is False
    after = loaded.content_fingerprint()
    assert after.digest == before.digest
    assert loaded.saved_content_state(kind="external") is SavedContentState.CLEAN


def test_numpy_logical_content_dtype_shape_and_in_place_mutations():
    contiguous = np.arange(24, dtype=np.float32).reshape(4, 6)
    noncontiguous = contiguous[:, ::2]
    equivalent = np.ascontiguousarray(noncontiguous)
    assert_same_fingerprint(noncontiguous, equivalent)
    before = fingerprint_value(noncontiguous).digest
    noncontiguous[1, 1] += 1
    assert fingerprint_value(noncontiguous).digest != before
    assert fingerprint_value(np.asarray([1], dtype=np.int32)).digest != fingerprint_value(np.asarray([1], dtype=np.int64)).digest
    assert fingerprint_value(np.asarray([1], dtype=np.int32)).digest != fingerprint_value(np.asarray([[1]], dtype=np.int32)).digest


def test_shared_acyclic_values_are_fingerprinted_by_content_not_identity():
    shared = [1, 2]
    aliased = {"a": shared, "b": shared}
    independent = {"a": [1, 2], "b": [1, 2]}
    assert_same_fingerprint(aliased, independent)


def test_cycles_and_unsupported_python_or_numpy_values_are_explicit():
    cycle = []
    cycle.append(cycle)
    assert not fingerprint_value(cycle).supported

    class Slotted:
        __slots__ = ("value",)

    slot_obj = Slotted()
    assert not fingerprint_value(slot_obj).supported
    slot_obj.value = 3
    assert fingerprint_value(slot_obj).supported
    slot_obj.value = object()
    assert not fingerprint_value(slot_obj).supported

    class EmptyNativeLike:
        __slots__ = ()

    assert not fingerprint_value(EmptyNativeLike()).supported
    assert not fingerprint_value(object()).supported
    assert not fingerprint_value(threading.Lock()).supported
    assert not fingerprint_value(np.asarray([object()], dtype=object)).supported
    assert not fingerprint_value(np.asarray([(1, 2)], dtype=[("a", "i4"), ("b", "i4")])).supported
    metadata_dtype = np.dtype("i4", metadata={"meaning": "tagged"})
    assert not fingerprint_value(np.asarray([1], dtype=metadata_dtype)).supported
    assert not fingerprint_value(np.asarray([1]).view(_ArraySubclass)).supported
    assert not fingerprint_value(_ListSubclass([1])).supported

    class DynamicLookup:
        def __getattr__(self, name):
            return 1

    assert not fingerprint_value(DynamicLookup()).supported


@pytest.mark.parametrize("base, values", [
    (int, (3, 7)), (float, (1.25, 9.5)),
    (complex, (1 + 2j, 4 + 8j)), (str, ("one", "two")),
    (bytes, (b"one", b"two")),
])
def test_scalar_subclasses_with_instance_state_are_unsupported(base, values):
    class ScalarSubclass(base):
        pass

    left, right = (ScalarSubclass(value) for value in values)
    left.unit = right.unit = "mm"
    assert_not_silently_equal(left, right)
    assert not fingerprint_value(left).supported
    assert not fingerprint_value(right).supported


def test_hidden_native_duplicate_slot_callable_state_is_unsupported():
    import ctypes

    class NativeInteger(ctypes.c_int):
        pass

    native = NativeInteger(1)
    native.label = "same Python fields"
    native_different = NativeInteger(2)
    native_different.label = native.label
    assert_not_silently_equal(native, native_different)
    assert not fingerprint_value(native).supported
    assert not fingerprint_value(native_different).supported

    import datetime

    class DateSubclass(datetime.date):
        pass

    early = DateSubclass(2020, 1, 1)
    late = DateSubclass(2021, 1, 1)
    early.label = late.label = "same Python fields"
    assert_not_silently_equal(early, late)
    assert not fingerprint_value(early).supported
    assert not fingerprint_value(late).supported

    class SlotParent:
        __slots__ = ("value",)

    class DuplicateSlot(SlotParent):
        __slots__ = ("value",)

    duplicated = DuplicateSlot()
    SlotParent.value.__set__(duplicated, 1)
    DuplicateSlot.value.__set__(duplicated, 2)
    assert not fingerprint_value(duplicated).supported

    def behavior():
        return 1

    class CallableObject:
        def __init__(self):
            self.label = "same fields"

        def __call__(self):
            return 1

    assert not fingerprint_value(behavior).supported
    assert not fingerprint_value(CallableObject()).supported


class _ArraySubclass(np.ndarray):
    pass


class _ListSubclass(list):
    pass


def test_qimage_native_format_palette_metadata_and_image_pixel_changes():
    gray = QImage(2, 2, QImage.Format_Indexed8)
    gray.setColorTable([0xFF000000, 0xFFFFFFFF])
    gray.fill(0)
    gray.setPixel(0, 0, 1)
    same = QImage(gray)
    assert_same_fingerprint(gray, same)
    rgba = gray.convertToFormat(QImage.Format_RGBA8888)
    assert np.array_equal(
        np.asarray([[gray.pixelColor(x, y).rgba() for x in range(2)] for y in range(2)]),
        np.asarray([[rgba.pixelColor(x, y).rgba() for x in range(2)] for y in range(2)]),
    )
    assert fingerprint_value(gray).digest != fingerprint_value(rgba).digest
    rgba.setText("author", "test")
    with_text = fingerprint_value(rgba).digest
    rgba.setText("author", "changed")
    assert fingerprint_value(rgba).digest != with_text
    rgba.setColorSpace(QColorSpace(QColorSpace.SRgb))
    with_profile = fingerprint_value(rgba).digest
    rgba.setColorSpace(QColorSpace(QColorSpace.SRgbLinear))
    assert fingerprint_value(rgba).digest != with_profile

    class TaggedImage(QImage):
        def __init__(self):
            super().__init__(1, 1, QImage.Format_ARGB32)
            self.payload = 1

    tagged = TaggedImage()
    tagged_before = fingerprint_value(tagged).digest
    tagged.payload = 2
    assert fingerprint_value(tagged).digest != tagged_before

    from PyQt5.QtGui import QColor

    class TaggedColor(QColor):
        def __init__(self):
            super().__init__(255, 0, 0)
            self.payload = 1

    color = TaggedColor()
    color_before = fingerprint_value(color).digest
    color.payload = 2
    assert fingerprint_value(color).digest != color_before
def test_mesh_topology_voxels_and_annotation_geometry_are_content():
    mesh = Mesh()
    mesh.m_vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    mesh.m_faces = np.asarray([[0, 1, 2]], dtype=np.uint32)
    before_mesh = digest(mesh)
    mesh.m_faces[0, 1] = 2
    assert digest(mesh) != before_mesh

    volume = Volumetric()
    volume.m_volume = np.zeros((1, 2, 2), dtype=np.uint16)
    before_volume = digest(volume)
    volume.m_volume[0, 0, 0] = 4
    assert digest(volume) != before_volume

    point = AnnotationPoint([0.0, 0.0, 0.0])
    before_point = digest(point)
    point.m_point[0] = 1.0
    assert digest(point) != before_point


def test_grid_data_encodes_delegated_surface_payload_and_ignores_derived_coordinates():
    grid = GridData64(np.asarray([[1.0, 2.0], [3.0, 4.0]]))
    before = digest(grid)
    _ = grid.xi, grid.yi
    assert digest(grid) == before
    grid.height[0, 0] += 1
    assert digest(grid) != before


def test_explicit_projection_requires_exact_type_and_existing_fields():
    cloud = PointCloud()
    projection = projected_fingerprint(
        cloud, object_type=PointCloud, fields=("m_vertices", "m_vcolors"))
    assert projection.supported

    class ExtendedCloud(PointCloud):
        def __init__(self):
            super().__init__()
            self.payload_extension = 1

    extended = ExtendedCloud()
    assert not projected_fingerprint(
        extended, object_type=PointCloud, fields=("m_vertices",)).supported
    with pytest.raises(TypeError):
        extended.projected_content_fingerprint(("m_vertices",))


def test_saved_content_states_never_call_unsupported_content_clean(tmp_path):
    cloud = PointCloud()
    assert cloud.saved_content_state(kind=SavedContentKind.SCENE) is SavedContentState.UNKNOWN
    assert cloud.saved_content_state(kind=SavedContentKind.EXTERNAL) is SavedContentState.NEW
    cloud.source_reference = {"kind": "file", "path": str(tmp_path / "origin.ply")}
    assert cloud.saved_content_state(kind=SavedContentKind.EXTERNAL) is SavedContentState.UNKNOWN
    del cloud.source_reference
    cloud.file_path = str(tmp_path / "legacy-source.ply")
    assert cloud.saved_content_state(kind=SavedContentKind.EXTERNAL) is SavedContentState.UNKNOWN
    del cloud.file_path
    result = cloud.content_fingerprint()
    path = tmp_path / "payload.bin"
    path.write_bytes(b"represented")
    assert cloud.record_saved_content_fingerprint(result, kind="external", paths=path)
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    path.write_bytes(b"externally changed representation")
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN
    assert cloud.record_saved_content_fingerprint(result, kind="external", paths=path)
    cloud.m_vertices = np.asarray([[0, 0, 0]], dtype=np.float32)
    assert cloud.saved_content_state(kind="external") is SavedContentState.MODIFIED
    cloud.m_vertices = np.empty((0, 3), dtype=np.float32)
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN

    cloud.payload = object()
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN
    cloud.clear_saved_content_fingerprint(kind="external")
    assert cloud.saved_content_state(kind="external") is SavedContentState.NEW
    assert cloud.record_saved_content_fingerprint(result, kind="external", paths=path)
    path.unlink()
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_baseline_from_previous_fingerprint_encoding_is_unknown(tmp_path):
    cloud = PointCloud()
    path = tmp_path / "representation.ply"
    path.write_bytes(b"valid source evidence")
    result = cloud.content_fingerprint()
    assert cloud.record_saved_content_fingerprint(
        result, kind=SavedContentKind.EXTERNAL, paths=path)
    baseline = cloud._saved_content_baselines["external"]
    cloud._saved_content_baselines["external"] = replace(
        baseline, encoding_version="object-content-v1")
    assert cloud.saved_content_state(kind=SavedContentKind.EXTERNAL) is SavedContentState.UNKNOWN


def test_payload_saved_state_uses_its_explicit_projection(tmp_path):
    cloud = PointCloud()
    cloud.m_vertices = np.asarray([[1, 2, 3]], dtype=np.float32)
    payload = projected_fingerprint(
        cloud, object_type=PointCloud, fields=("m_vertices", "m_vcolors", "m_vnormals"))
    assert payload.supported and payload.digest is not None
    assert not cloud.record_saved_content_fingerprint(payload, kind="external", paths=tmp_path)
    full = cloud.content_fingerprint()
    path = tmp_path / "payload.ply"
    path.write_bytes(b"external payload")
    assert cloud.record_saved_content_fingerprint(full, kind="external", paths=path)
    cloud.label = "renamed scene node"
    assert cloud.saved_content_state(kind="external") is SavedContentState.MODIFIED
    cloud.m_vertices[0, 0] = 9
    assert cloud.saved_content_state(kind="external") is SavedContentState.MODIFIED


def test_external_file_evidence_detects_replacement_and_stale_copied_baselines(tmp_path):
    cloud = PointCloud()
    result = cloud.content_fingerprint()
    represented = tmp_path / "payload.bin"
    represented.write_bytes(b"first representation")
    assert cloud.record_saved_content_fingerprint(result, kind="external", paths=represented)
    clone = copy.deepcopy(cloud)
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    assert clone.saved_content_state(kind="external") is SavedContentState.CLEAN

    replacement = tmp_path / "replacement.bin"
    replacement.write_bytes(b"a differently sized replacement representation")
    replacement.replace(represented)
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN
    assert clone.saved_content_state(kind="external") is SavedContentState.UNKNOWN

    assert cloud.record_saved_content_fingerprint(result, kind="external", paths=represented)
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    represented.unlink()
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_external_baseline_checks_every_recorded_path(tmp_path):
    cloud = PointCloud()
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    result = cloud.content_fingerprint()
    assert cloud.record_saved_content_fingerprint(
        result, kind="external", paths=(first, second))
    assert cloud.saved_content_state(kind="external") is SavedContentState.CLEAN
    second.write_bytes(b"second changed")
    assert cloud.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_baselines_are_copyable_and_independent_from_source_paths(tmp_path):
    cloud = PointCloud()
    result = cloud.content_fingerprint()
    scene_file = tmp_path / "scene.atmdl"
    scene_file.write_text("scene", encoding="utf-8")
    assert cloud.record_saved_content_fingerprint(result, kind="scene", paths=scene_file)
    clone = copy.deepcopy(cloud)
    assert clone.saved_content_state(kind="scene") is SavedContentState.CLEAN
    cloud.source_path = str(tmp_path / "origin.ply")
    assert cloud.saved_content_state(kind="scene") is SavedContentState.CLEAN
    clone._saved_content_baselines.clear()
    assert cloud.saved_content_state(kind="scene") is SavedContentState.CLEAN
    assert clone.saved_content_state(kind="scene") is SavedContentState.UNKNOWN
    source_only = PointCloud()
    source_only.source_path = str(scene_file)
    assert source_only.saved_content_state(kind="scene") is SavedContentState.UNKNOWN
    assert source_only.saved_content_state(kind="external") is SavedContentState.UNKNOWN
    del source_only.source_path
    source_only.m_dicom_files = [str(scene_file)]
    assert source_only.saved_content_state(kind="external") is SavedContentState.UNKNOWN


def test_unsupported_fingerprint_cannot_be_recorded_as_a_baseline():
    cloud = PointCloud()
    cloud.unknown_native = object()
    result = cloud.content_fingerprint()
    assert not result.supported
    assert not cloud.record_saved_content_fingerprint(result)
    assert cloud.saved_content_state() is SavedContentState.UNKNOWN


def test_standalone_pydicom_dataset_fingerprint_includes_all_tags_and_bulk_data():
    """Generic DICOM fingerprints include writer-derived and bulk elements."""
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset

    dataset = Dataset()
    dataset.PatientName = "Example^Patient"
    dataset.ImagePositionPatient = [0, 0, 0]
    dataset.PixelData = b"first-pixel-payload"
    baseline = fingerprint_value(dataset)
    assert baseline.supported

    dataset.ImagePositionPatient = [0, 0, 1]
    assert fingerprint_value(dataset).digest != baseline.digest
    dataset.ImagePositionPatient = [0, 0, 0]
    assert fingerprint_value(dataset).digest == baseline.digest
    dataset.PixelData = b"other-pixel-payload"
    assert fingerprint_value(dataset).digest != baseline.digest


def test_standalone_pydicom_fingerprint_keeps_tags_formerly_excluded():
    """Tags excluded only by Volumetric projections remain generic content."""
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset

    dataset = Dataset()
    dataset.PatientID = "ID-1"
    first = fingerprint_value(dataset)
    dataset.InstanceNumber = 1
    second = fingerprint_value(dataset)
    assert first.supported and second.supported
    assert first.digest != second.digest


def test_pydicom_fingerprint_failure_reason_does_not_expose_element_values(monkeypatch):
    """Fingerprint diagnostics identify a DICOM tag without echoing its value."""
    pytest.importorskip("pydicom")
    from pydicom.dataelem import DataElement
    from pydicom.dataset import Dataset

    dataset = Dataset()
    dataset.PatientName = "Sensitive^Example"

    def fail_with_value(self, *_args, **_kwargs):
        raise ValueError(str(self.value))

    monkeypatch.setattr(DataElement, "to_json_dict", fail_with_value)
    result = fingerprint_value(dataset)
    assert not result.supported
    assert "Sensitive^Example" not in result.reason
    assert "00100010" in result.reason


def test_pydicom_fingerprint_failure_reason_does_not_expose_element_values(monkeypatch):
    """Fingerprint diagnostics identify a DICOM tag without echoing its value."""
    pytest.importorskip("pydicom")
    from pydicom.dataelem import DataElement
    from pydicom.dataset import Dataset

    dataset = Dataset()
    dataset.PatientName = "Sensitive^Example"

    def fail_with_value(self, *_args, **_kwargs):
        raise ValueError(str(self.value))

    monkeypatch.setattr(DataElement, "to_json_dict", fail_with_value)
    result = fingerprint_value(dataset)
    assert not result.supported
    assert "Sensitive^Example" not in result.reason
    assert "00100010" in result.reason
