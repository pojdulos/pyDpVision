"""Deterministic, read-only fingerprints for in-memory object content.

This module does not inspect scene hierarchies, persistence formats, or files.
Its encoding is versioned; changing canonical semantics requires a new version.
"""
from __future__ import annotations

import enum
import hashlib
import itertools
import logging
import time
import threading
import json
import os
import struct
import stat
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Version 2 changes Mesh's class-owned exclusions to omit renderer diagnostics.
# Version 3 adds deterministic encoding for pydicom datasets retained by volumes.
# Version 4 makes generic DICOM dataset encoding complete and narrows exclusions
# to the Volumetric external-content projection.
FINGERPRINT_ENCODING_VERSION = "object-content-v5"
_CHUNK_BYTES = 1024 * 1024


class FingerprintStatus(enum.Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


class SavedContentKind(enum.Enum):
    """Representation whose known saved content is being compared."""
    SCENE = "scene"
    EXTERNAL = "external"


class SavedContentState(enum.Enum):
    CLEAN = "clean"
    MODIFIED = "modified"
    NEW = "new"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FingerprintResult:
    """A content digest, or a reason why the value could not be fingerprinted."""
    status: FingerprintStatus
    digest: str | None = None
    reason: str | None = None
    encoding_version: str = FINGERPRINT_ENCODING_VERSION
    scope: str = "object"
    projection_fields: tuple[str, ...] | None = None

    @property
    def supported(self) -> bool:
        return self.status is FingerprintStatus.SUPPORTED


@dataclass(frozen=True)
class _SavedBaseline:
    digest: str
    kind: SavedContentKind
    encoding_version: str
    scope: str
    projection_fields: tuple[str, ...] | None = None
    file_stats: tuple[tuple[str, int, int], ...] = ()


class FingerprintUnsupported(TypeError):
    """Raised internally when a value has no safe canonical encoding."""


def _frame(digest, tag: bytes, payload: bytes = b"") -> None:
    digest.update(struct.pack(">I", len(tag)))
    digest.update(tag)
    digest.update(struct.pack(">Q", len(payload)))
    digest.update(payload)


def _type_name(cls: type) -> bytes:
    return f"{cls.__module__}.{cls.__qualname__}".encode("utf-8")


def _dtype_supported(dtype: np.dtype) -> bool:
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or dtype.metadata is not None:
        return False
    if dtype.kind in "SUV":
        return dtype.itemsize > 0
    sizes = {
        "b": {1}, "i": {1, 2, 4, 8}, "u": {1, 2, 4, 8},
        "f": {2, 4, 8}, "c": {4, 8, 16}, "m": {8}, "M": {8},
    }
    return dtype.kind in sizes and dtype.itemsize in sizes[dtype.kind]


def _encode_array(value: np.ndarray, digest) -> None:
    if type(value) is not np.ndarray:
        raise FingerprintUnsupported(
            f"NumPy ndarray subclass is unsupported: {_type_name(type(value)).decode('utf-8')}"
        )
    if not _dtype_supported(value.dtype):
        raise FingerprintUnsupported(f"unsupported NumPy dtype: {value.dtype!r}")
    _frame(digest, b"ndarray-dtype", value.dtype.str.encode("ascii"))
    _frame(digest, b"ndarray-shape", struct.pack(">I", value.ndim)
           + b"".join(struct.pack(">Q", int(size)) for size in value.shape))
    _frame(digest, b"ndarray-order", b"C-logical")
    if value.size == 0:
        return
    if value.flags.c_contiguous:
        raw = memoryview(value).cast("B")
        for start in range(0, len(raw), _CHUNK_BYTES):
            digest.update(raw[start:start + _CHUNK_BYTES])
    elif value.ndim == 0:
        digest.update(memoryview(value.tobytes(order="C")))
    else:
        itemsize = max(1, value.dtype.itemsize)
        for chunk in np.nditer(value, flags=["external_loop", "buffered"],
                               op_flags=["readonly"], order="C",
                               buffersize=max(1, _CHUNK_BYTES // itemsize)):
            digest.update(memoryview(np.asarray(chunk).tobytes(order="C")))


def _encode_qimage(value, digest) -> None:
    """Encode Qt native raster bytes and the metadata exposed by QImage.

    Padding bytes are excluded. Pixel format, palette, color profile, text,
    offset, dots-per-meter and device-pixel ratio are included. Qt's native
    byte layout is retained, so this is not a cross-platform image-file hash.
    """
    from PyQt5.QtGui import QImage

    width, height = QImage.width(value), QImage.height(value)
    image_format = int(QImage.format(value))
    depth = int(QImage.depth(value))
    if image_format == int(QImage.Format_Invalid) and (width or height):
        raise FingerprintUnsupported("non-empty QImage has invalid format")
    _frame(digest, b"qimage-format-depth", struct.pack(">II", image_format, depth))
    _frame(digest, b"qimage-size", struct.pack(">II", width, height))
    _frame(digest, b"qimage-offset", struct.pack(">ii", QImage.offset(value).x(), QImage.offset(value).y()))
    _frame(digest, b"qimage-dots-per-meter", struct.pack(">ii", QImage.dotsPerMeterX(value), QImage.dotsPerMeterY(value)))
    _frame(digest, b"qimage-device-pixel-ratio", struct.pack(">d", QImage.devicePixelRatio(value)))
    row_bytes = (width * depth + 7) // 8
    if width and height:
        ptr = QImage.constBits(value)
        ptr.setsize(QImage.sizeInBytes(value))
        raw = memoryview(ptr)
        stride = QImage.bytesPerLine(value)
        for row in range(height):
            digest.update(raw[row * stride:row * stride + row_bytes])
    if image_format in (QImage.Format_Indexed8, QImage.Format_Mono, QImage.Format_MonoLSB):
        table = QImage.colorTable(value)
        _frame(digest, b"qimage-palette-count", struct.pack(">Q", len(table)))
        for color in table:
            _frame(digest, b"qimage-palette-color", struct.pack(">I", int(color)))
    color_space = QImage.colorSpace(value)
    _frame(digest, b"qimage-color-space-valid", b"1" if color_space.isValid() else b"0")
    if color_space.isValid():
        _frame(digest, b"qimage-color-space-primaries", struct.pack(">i", int(color_space.primaries())))
        _frame(digest, b"qimage-color-space-transfer", struct.pack(">i", int(color_space.transferFunction())))
        _frame(digest, b"qimage-color-space-gamma", struct.pack(">d", float(color_space.gamma())))
    _frame(digest, b"qimage-icc-profile", bytes(color_space.iccProfile()) if color_space.isValid() else b"")
    keys = sorted(QImage.textKeys(value))
    _frame(digest, b"qimage-text-count", struct.pack(">Q", len(keys)))
    for key in keys:
        _frame(digest, b"qimage-text-key", key.encode("utf-8"))
        _frame(digest, b"qimage-text-value", QImage.text(value, key).encode("utf-8"))


def _slot_descriptors(cls):
    descriptors = []
    seen_names = set()
    for base in reversed(cls.__mro__):
        slots = base.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            descriptor_name = name
            if name.startswith("__") and not name.endswith("__"):
                descriptor_name = f"_{base.__name__.lstrip('_')}{name}"
            descriptor = base.__dict__.get(descriptor_name)
            if isinstance(descriptor, types.MemberDescriptorType):
                if descriptor_name in seen_names:
                    raise FingerprintUnsupported(
                        f"duplicate slot name {descriptor_name!r} requires an explicit adapter"
                    )
                seen_names.add(descriptor_name)
                descriptors.append((descriptor_name, descriptor))
    return descriptors


def _instance_attributes(value):
    cls = type(value)
    # An overridden accessor or dictionary descriptor can hide meaningful state.
    for base in cls.__mro__:
        if base is object:
            continue
        if (base.__module__.startswith("PyQt5.")
                or (base.__module__ == "sip" and base.__name__ in ("wrapper", "simplewrapper"))):
            # QObject's extension-level accessors are trusted only as bases of
            # a Python scene object; direct native Qt values need adapters.
            continue
        module = sys.modules.get(base.__module__)
        module_path = getattr(module, "__file__", "") if module is not None else ""
        if module_path.lower().endswith((".pyd", ".dll", ".so", ".dylib")):
            raise FingerprintUnsupported(
                f"native extension base {base.__module__}.{base.__qualname__} has hidden state"
            )
        # Some native types are exposed through a Python shim module (for
        # example datetime.date). CPython marks Python-created types as heap
        # types; a non-heap base has native state that this fallback cannot see.
        if not (getattr(base, "__flags__", 0) & (1 << 9)):
            raise FingerprintUnsupported(
                f"native base {base.__module__}.{base.__qualname__} has hidden state"
            )
        if "__getattribute__" in base.__dict__ and base.__dict__["__getattribute__"] is not object.__getattribute__:
            raise FingerprintUnsupported("custom __getattribute__ requires an explicit adapter")
        if "__dict__" in base.__dict__ and not isinstance(base.__dict__["__dict__"],
                                                           (types.GetSetDescriptorType, types.MemberDescriptorType)):
            raise FingerprintUnsupported("custom __dict__ descriptor requires an explicit adapter")
        if "__getattr__" in base.__dict__ and not base.__dict__.get(
                "_FINGERPRINT_ALLOW_GETATTR", False):
            raise FingerprintUnsupported("custom __getattr__ requires a reviewed state adapter")
    try:
        attributes = object.__getattribute__(value, "__dict__")
    except AttributeError:
        attributes = {}
    if type(attributes) is not dict:
        raise FingerprintUnsupported("instance __dict__ is not a plain dictionary")
    result = dict(attributes)
    slot_names = []
    for name, descriptor in _slot_descriptors(cls):
        slot_names.append(name)
        try:
            result[name] = descriptor.__get__(value, cls)
        except AttributeError as error:
            raise FingerprintUnsupported(f"uninitialized slot {name!r}") from error
    if cls.__module__ == "builtins" or not (result or slot_names):
        raise FingerprintUnsupported("native or empty-state object requires an explicit adapter")
    return result


def _class_exclusions(cls) -> frozenset[str]:
    excluded = set()
    for base in reversed(cls.__mro__):
        excluded.update(base.__dict__.get("_FINGERPRINT_EXCLUSIONS", ()))
        excluded.difference_update(base.__dict__.get("_FINGERPRINT_RESTORE", ()))
    return frozenset(excluded)


def _encode(value, digest, active: set[int], path: str,
            dicom_exclusions: frozenset[int] = frozenset()) -> None:
    typ = type(value)
    if callable(value):
        raise FingerprintUnsupported(f"{path}: callable behavior requires an explicit adapter")
    if value is None:
        _frame(digest, b"none")
    elif typ is bool:
        _frame(digest, b"bool", b"1" if value else b"0")
    elif typ is int:
        _frame(digest, b"int", str(value).encode("ascii"))
    elif typ.__module__ == "OpenGL.constant" and typ.__name__ == "IntConstant":
        _frame(digest, b"opengl-integer-constant-type", _type_name(typ))
        _frame(digest, b"opengl-integer-constant", str(int(value)).encode("ascii"))
    elif typ is float:
        _frame(digest, b"float64", struct.pack(">d", value))
    elif typ is complex:
        _frame(digest, b"complex128", struct.pack(">dd", value.real, value.imag))
    elif typ is str:
        _frame(digest, b"str", value.encode("utf-8"))
    elif typ is bytes:
        _frame(digest, b"bytes", value)
    elif isinstance(value, enum.Enum):
        if typ.__module__ != "builtins" and not isinstance(value.value, (str, int, float, bytes, bool, type(None))):
            raise FingerprintUnsupported(f"{path}: enum value needs an explicit adapter")
        _frame(digest, b"enum-type", _type_name(typ))
        _encode(value.value, digest, active, path + ".value", dicom_exclusions)
    elif typ.__module__ == "dpVision.volumeGeometry" and typ.__name__ in (
            "RegularGridGeometry", "SliceStackGeometry"):
        # These immutable values intentionally override __getattribute__ to
        # expose bytes-backed read-only arrays, so encode their public contract
        # through a reviewed field list rather than generic object inspection.
        names = (("shape_zyx", "origin_xyz", "matrix_xyz", "acquisition_slice_thickness_mm",
                  "frame_of_reference", "coordinate_convention", "provenance")
                 if typ.__name__ == "RegularGridGeometry" else
                 ("shape_zyx", "origins_xyz", "step_x_xyz", "step_y_xyz",
                  "acquisition_slice_thickness_mm", "frame_of_reference",
                  "coordinate_convention", "provenance"))
        _frame(digest, b"volume-geometry-type", _type_name(typ))
        for name in names:
            _frame(digest, b"volume-geometry-field", name.encode("ascii"))
            _encode(getattr(value, name), digest, active, path + "." + name, dicom_exclusions)
    elif isinstance(value, np.generic):
        if typ is not value.dtype.type or not _dtype_supported(value.dtype):
            raise FingerprintUnsupported(f"{path}: unsupported NumPy scalar representation")
        _frame(digest, b"numpy-scalar-dtype", value.dtype.str.encode("ascii"))
        _frame(digest, b"numpy-scalar-value", value.tobytes())
    elif isinstance(value, (int, float, complex, str, bytes)):
        # Subclasses can carry native scalar state that is not represented by
        # their instance dictionary (for example float subclasses with units).
        raise FingerprintUnsupported(
            f"{path}: {typ.__name__} scalar subclass requires an explicit adapter"
        )
    elif isinstance(value, np.ndarray):
        _encode_array(value, digest)
    elif typ in (list, tuple):
        oid = id(value)
        if oid in active:
            raise FingerprintUnsupported(f"{path}: cyclic {typ.__name__}")
        active.add(oid)
        _frame(digest, typ.__name__.encode("ascii"), struct.pack(">Q", len(value)))
        for index, item in enumerate(value):
            _encode(item, digest, active, f"{path}[{index}]", dicom_exclusions)
        active.remove(oid)
    elif typ is dict:
        oid = id(value)
        if oid in active:
            raise FingerprintUnsupported(f"{path}: cyclic dict")
        if any(type(key) is not str for key in value):
            raise FingerprintUnsupported(f"{path}: dictionary keys must be strings")
        active.add(oid)
        keys = sorted(value)
        _frame(digest, b"dict", struct.pack(">Q", len(keys)))
        for key in keys:
            _frame(digest, b"dict-key", key.encode("utf-8"))
            _encode(value[key], digest, active, f"{path}[{key!r}]", dicom_exclusions)
        active.remove(oid)
    elif typ in (set, frozenset):
        # Canonical element digests remove iteration order and ignore aliasing.
        encoded = []
        for item in value:
            subdigest = hashlib.sha256()
            _encode(item, subdigest, set(), path + ".<set-item>")
            encoded.append(subdigest.digest())
        _frame(digest, typ.__name__.encode("ascii"), struct.pack(">Q", len(encoded)))
        for item_digest in sorted(encoded):
            _frame(digest, b"set-item", item_digest)
    elif isinstance(value, (list, tuple, dict, set, frozenset)):
        raise FingerprintUnsupported(f"{path}: container subclass requires an explicit adapter")
    elif typ.__module__.startswith("pydicom."):
        try:
            from pydicom.dataset import Dataset
        except ImportError as error:
            raise FingerprintUnsupported(
                "pydicom is unavailable for DICOM dataset content"
            ) from error
        if isinstance(value, Dataset):
            _frame(digest, b"pydicom-dataset-type", _type_name(typ))
            _encode_dicom_dataset(value, digest, active, path, dicom_exclusions)
        else:
            _encode_object(value, digest, active, path)
    elif typ.__module__ == "scipy.spatial.transform._rotation" and typ.__name__ == "Rotation":
        _frame(digest, b"scipy-rotation-quaternion-f64", np.asarray(value.as_quat(), dtype="<f8").tobytes())
    else:
        qt_bases = {base.__name__ for base in typ.__mro__
                    if base.__module__ == "PyQt5.QtGui"
                    and base.__name__ in ("QColor", "QImage")}
        if qt_bases:
            from PyQt5.QtGui import QColor, QImage
            if isinstance(value, QColor):
                _frame(digest, b"qcolor-type", _type_name(typ))
                _frame(digest, b"qcolor-spec-rgba-f64",
                       struct.pack(">i4d", int(value.spec()), *value.getRgbF()))
                if typ is not QColor:
                    _encode_object_fields(value, digest, active, path)
            elif isinstance(value, QImage):
                _frame(digest, b"qimage-object-type", _type_name(typ))
                _encode_qimage(value, digest)
                if typ is not QImage:
                    _encode_object_fields(value, digest, active, path)
            else:
                _encode_object(value, digest, active, path)
        else:
            _encode_object(value, digest, active, path)


def _encode_object_fields(value, digest, active: set[int], path: str, fields=None,
                          dicom_exclusions_by_field=None) -> None:
    oid = id(value)
    if oid in active:
        raise FingerprintUnsupported(f"{path}: cyclic object reference")
    active.add(oid)
    attributes = _instance_attributes(value)
    if fields is None:
        names = sorted(name for name in attributes if name not in _class_exclusions(type(value)))
    else:
        names = tuple(fields)
        missing = [name for name in names if name not in attributes]
        if missing:
            raise FingerprintUnsupported(f"{path}: projection fields missing: {missing}")
    _frame(digest, b"object-type", _type_name(type(value)))
    _frame(digest, b"field-count", struct.pack(">Q", len(names)))
    for name in names:
        _frame(digest, b"field-name", name.encode("utf-8"))
        exclusions = (dicom_exclusions_by_field or {}).get(name, frozenset())
        _encode(attributes[name], digest, active, f"{path}.{name}", exclusions)
    active.remove(oid)


def _encode_object(value, digest, active: set[int], path: str) -> None:
    # Container subclasses do not reach here: only exact built-in containers
    # are handled above. Slots and a verified plain instance dictionary are
    # encoded together for ordinary Python objects.
    _encode_object_fields(value, digest, active, path)


def _encode_dicom_dataset(value, digest, active: set[int], path: str,
                          excluded_tags: frozenset[int] = frozenset()) -> None:
    """Encode DICOM elements while ignoring FileDataset runtime file handles."""
    oid = id(value)
    if oid in active:
        raise FingerprintUnsupported(f"{path}: cyclic DICOM dataset")
    active.add(oid)
    elements = [element for element in value if int(element.tag) not in excluded_tags]
    _frame(digest, b"pydicom-dataset-element-count", struct.pack(">Q", len(elements)))
    for element in sorted(elements, key=lambda item: int(item.tag)):
        _frame(digest, b"pydicom-tag", int(element.tag).to_bytes(4, "big"))
        _frame(digest, b"pydicom-vr", element.VR.encode("ascii"))
        def bulk_digest(bulk_element):
            raw = bulk_element.value
            if not isinstance(raw, (bytes, bytearray, memoryview)):
                raise FingerprintUnsupported(
                    f"{path}: unsupported DICOM bulk value for tag {int(bulk_element.tag):08X}"
                )
            return "sha256:" + hashlib.sha256(raw).hexdigest()
        try:
            encoded = json.dumps(
                element.to_json_dict(bulk_digest, 0), ensure_ascii=True,
                sort_keys=True, separators=(",", ":"),
            ).encode("ascii")
        except FingerprintUnsupported:
            raise
        except Exception:
            # pydicom exceptions may include the element's value; keep the
            # diagnostic limited to the public tag and VR.
            raise FingerprintUnsupported(
                f"{path}: unsupported DICOM value for tag {int(element.tag):08X} ({element.VR})"
            ) from None
        _frame(digest, b"pydicom-element-json", encoded)
    file_meta = getattr(value, "file_meta", None)
    if file_meta is not None:
        _encode_dicom_dataset(file_meta, digest, active, path + ".file_meta", excluded_tags)
    active.remove(oid)


def _fingerprint(encode, *, scope="object", projection_fields=None) -> FingerprintResult:
    digest = hashlib.sha256()
    _frame(digest, b"fingerprint-encoding-version", FINGERPRINT_ENCODING_VERSION.encode("ascii"))
    _frame(digest, b"fingerprint-scope", scope.encode("ascii"))
    try:
        encode(digest)
    except Exception as error:
        return FingerprintResult(FingerprintStatus.UNSUPPORTED,
                                 reason=f"{type(error).__name__}: {error}", scope=scope,
                                 projection_fields=projection_fields)
    return FingerprintResult(FingerprintStatus.SUPPORTED, digest.hexdigest(),
                             scope=scope, projection_fields=projection_fields)


def fingerprint_value(value) -> FingerprintResult:
    """Fingerprint one supported Python value without using object identity."""
    return _fingerprint(lambda digest: _encode(value, digest, set(), "$value"), scope="value")


_fingerprint_logger = logging.getLogger("dpVision.fingerprint")
_fingerprint_invocations = itertools.count(1)
_fingerprint_local = threading.local()


def _measure_fingerprint(scope):
    """Measure an existing fingerprint call only when DEBUG logging is enabled."""
    def decorate(function):
        def measured(obj, *args, **kwargs):
            enabled = _fingerprint_logger.isEnabledFor(logging.DEBUG)
            started = time.perf_counter() if enabled else None
            invocation = next(_fingerprint_invocations) if enabled else None
            depth = getattr(_fingerprint_local, "depth", 0) if enabled else 0
            if enabled:
                _fingerprint_local.depth = depth + 1
            try:
                return function(obj, *args, **kwargs)
            finally:
                if enabled:
                    _fingerprint_local.depth = depth
                    operation_id = None
                    try:
                        from .performance import object_operation_id
                        operation_id = object_operation_id(obj)
                    except Exception:
                        pass
                    _fingerprint_logger.debug(
                        "FINGERPRINT_PERF %s", {
                            "scope": scope, "object_type": type(obj).__name__,
                            "object_id": id(obj),
                            "object_label": getattr(obj, "label", None),
                            "invocation": invocation, "nesting_depth": depth,
                            "nested": depth > 0, "operation_id": operation_id,
                            "elapsed_seconds": time.perf_counter() - started,
                        })
        measured.__name__ = function.__name__
        measured.__doc__ = function.__doc__
        return measured
    return decorate


@_measure_fingerprint("object")
def content_fingerprint(obj) -> FingerprintResult:
    """Fingerprint one object's own content, excluding declared technical fields.

    Scene parent/child relationships are excluded. No mutation is performed.
    """
    if not hasattr(obj, "__dict__"):
        return FingerprintResult(FingerprintStatus.UNSUPPORTED,
                                 reason="TypeError: object has no supported instance state")
    return _fingerprint(lambda digest: _encode(obj, digest, set(), "$object"), scope="object")


@_measure_fingerprint("external-object")
def external_content_fingerprint(obj) -> FingerprintResult:
    """Fingerprint content represented by an external asset for this object.

    Classes may declare presentation or derived fields in
    ``_EXTERNAL_FINGERPRINT_EXCLUSIONS``. The ordinary object fingerprint
    remains complete and continues to include those fields.
    """
    excluded = set(_class_exclusions(type(obj)))
    for base in reversed(type(obj).__mro__):
        excluded.update(base.__dict__.get("_EXTERNAL_FINGERPRINT_EXCLUSIONS", ()))
    if getattr(obj, "_dicom_generated_headers", False):
        excluded.add("_dicom_original_datasets")
        excluded.add("_dicom_generated_headers")
    if not excluded:
        return content_fingerprint(obj)
    try:
        attributes = _instance_attributes(obj)
        fields = tuple(sorted(name for name in attributes if name not in excluded))
    except Exception as error:
        return FingerprintResult(
            FingerprintStatus.UNSUPPORTED,
            reason=f"{type(error).__name__}: {error}", scope="external-object")
    dicom_exclusions_by_field = {}
    for base in reversed(type(obj).__mro__):
        tags = base.__dict__.get("_EXTERNAL_DICOM_TAG_EXCLUSIONS", ())
        if tags:
            exclusions = set(tags)
            overrides = attributes.get("_dicom_metadata_overrides", {})
            if isinstance(overrides, dict) and overrides:
                try:
                    from pydicom.datadict import tag_for_keyword
                    exclusions.update(
                        int(tag) for keyword in overrides
                        if (tag := tag_for_keyword(keyword)) is not None
                    )
                except ImportError:
                    pass
            dicom_exclusions_by_field["_dicom_original_datasets"] = frozenset(exclusions)
    if dicom_exclusions_by_field and "_dicom_original_datasets" not in fields:
        dicom_exclusions_by_field.clear()
    return _fingerprint(lambda digest: _encode_object_fields(
        obj, digest, set(), "$external-object", fields=fields,
        dicom_exclusions_by_field=dicom_exclusions_by_field),
        scope="external-object")


def projected_fingerprint(obj, *, object_type: type, fields) -> FingerprintResult:
    """Fingerprint an explicit payload field list for exactly one concrete type.

    Exact type matching prevents an incomplete base-type projection from being
    silently reused for an unreviewed subclass. This digest says nothing about
    serializer fidelity or file bytes.
    """
    if type(obj) is not object_type:
        return FingerprintResult(FingerprintStatus.UNSUPPORTED,
                                 reason="TypeError: payload projection requires exact object type")
    fields = tuple(fields)
    if any(type(name) is not str for name in fields) or len(set(fields)) != len(fields):
        return FingerprintResult(FingerprintStatus.UNSUPPORTED,
                                 reason="ValueError: fields must be unique strings")
    fields = tuple(sorted(fields))
    return _fingerprint(lambda digest: _encode_object_fields(
        obj, digest, set(), "$payload", fields=fields), scope="payload",
        projection_fields=fields)


def _normalize_paths(paths) -> tuple[str, ...]:
    if paths is None:
        return ()
    if isinstance(paths, (str, os.PathLike)):
        paths = (paths,)
    normalized = []
    for path in paths:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("saved representation paths must be path-like")
        normalized.append(str(Path(path).expanduser().resolve(strict=False)))
    return tuple(normalized)


def _capture_file_stats(paths):
    """Capture normalized path, size, and highest-resolution mtime evidence."""
    evidence = []
    for path in paths:
        file_stat = Path(path).stat()
        if not stat.S_ISREG(file_stat.st_mode):
            raise OSError(f"saved representation is not a file: {path}")
        evidence.append((path, int(file_stat.st_size), int(file_stat.st_mtime_ns)))
    return tuple(evidence)


def record_saved_content(obj, result: FingerprintResult, *, kind=SavedContentKind.SCENE, paths=None) -> bool:
    """Associate a supported digest with a known representation of this object.

    This does not run after generic saves automatically. External records need
    at least one path to make later file-existence checks possible.
    """
    if isinstance(kind, str):
        try:
            kind = SavedContentKind(kind.lower())
        except ValueError:
            raise ValueError("kind must be 'scene' or 'external'") from None
    if not isinstance(kind, SavedContentKind):
        raise TypeError("kind must be SavedContentKind")
    if (not isinstance(result, FingerprintResult) or not result.supported
            or result.encoding_version != FINGERPRINT_ENCODING_VERSION
            or result.scope not in ({"object"} if kind is SavedContentKind.SCENE
                                    else {"object", "external-object"})
            or not isinstance(result.digest, str) or len(result.digest) != 64
            or any(char not in "0123456789abcdef" for char in result.digest)):
        return False
    normalized_paths = _normalize_paths(paths)
    if kind is SavedContentKind.EXTERNAL and not normalized_paths:
        return False
    try:
        file_stats = _capture_file_stats(normalized_paths) if kind is SavedContentKind.EXTERNAL else ()
    except (OSError, ValueError):
        return False
    baselines = dict(getattr(obj, "_saved_content_baselines", {}))
    baselines[kind.value] = _SavedBaseline(
        result.digest, kind, result.encoding_version, result.scope,
        result.projection_fields, file_stats)
    obj._saved_content_baselines = baselines
    return True


def clear_saved_content(obj, *, kind=None) -> None:
    """Forget one or all saved-content baselines without changing source paths."""
    baselines = dict(getattr(obj, "_saved_content_baselines", {}))
    if kind is None:
        baselines.clear()
    else:
        if isinstance(kind, str):
            kind = SavedContentKind(kind.lower())
        baselines.pop(kind.value, None)
    obj._saved_content_baselines = baselines


def saved_content_diagnostic(obj, *, kind=SavedContentKind.SCENE):
    """Compare current content with one saved representation conservatively.

    An external object with neither a baseline nor a parser source reference is
    NEW. Existing source references without a verified baseline are UNKNOWN.
    External file-stat evidence must still match before a result can be CLEAN.
    """
    if isinstance(kind, str):
        kind = SavedContentKind(kind.lower())
    if not isinstance(kind, SavedContentKind):
        raise TypeError("kind must be SavedContentKind")
    baselines = getattr(obj, "_saved_content_baselines", {})
    baseline = baselines.get(kind.value) if isinstance(baselines, dict) else None
    if baseline is None:
        if kind is not SavedContentKind.EXTERNAL:
            return SavedContentState.UNKNOWN, "No verified scene-content baseline exists."
        try:
            from .parser import Parser
            has_source = Parser.get_source_reference(obj) is not None
        except Exception:
            return SavedContentState.UNKNOWN, "Source reference could not be inspected."
        if has_source:
            return SavedContentState.UNKNOWN, "External source has no valid saved-content baseline."
        return SavedContentState.NEW, "No external representation has been saved."
    if not isinstance(baseline, _SavedBaseline) or baseline.kind is not kind:
        return SavedContentState.UNKNOWN, "Saved-content baseline is invalid."
    if baseline.encoding_version != FINGERPRINT_ENCODING_VERSION:
        return SavedContentState.UNKNOWN, (
            f"Fingerprint encoding mismatch: baseline uses {baseline.encoding_version}; "
            f"current encoding is {FINGERPRINT_ENCODING_VERSION}."
        )
    if kind is SavedContentKind.EXTERNAL and not baseline.file_stats:
        return SavedContentState.UNKNOWN, "External baseline has no file evidence."
    if kind is SavedContentKind.EXTERNAL:
        try:
            current_stats = _capture_file_stats(tuple(item[0] for item in baseline.file_stats))
        except (OSError, ValueError) as error:
            return SavedContentState.UNKNOWN, f"External file evidence is unavailable: {error}"
        if current_stats != baseline.file_stats:
            return SavedContentState.UNKNOWN, "External file evidence changed since baseline registration."
    if baseline.scope == "object":
        current = content_fingerprint(obj)
    elif baseline.scope == "external-object" and kind is SavedContentKind.EXTERNAL:
        current = obj.external_content_fingerprint()
    else:
        return SavedContentState.UNKNOWN, f"Unsupported saved-content scope: {baseline.scope}."
    if not current.supported:
        return SavedContentState.UNKNOWN, current.reason or "Fingerprint content is unsupported."
    if current.digest == baseline.digest:
        return SavedContentState.CLEAN, None
    return SavedContentState.MODIFIED, "Current content digest differs from the saved baseline."


def saved_content_state(obj, *, kind=SavedContentKind.SCENE) -> SavedContentState:
    """Return only the saved-content state from its diagnostic evaluation."""
    return saved_content_diagnostic(obj, kind=kind)[0]
