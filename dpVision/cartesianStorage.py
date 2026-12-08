"""Read-only NumPy storage for organized Cartesian ``SphereGrid`` samples.

This module intentionally supports only the demonstrated per-cell arrays used
by Cartesian SphereGrid. It is not a general scene-object storage framework.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import tempfile
import threading
import time
import weakref
from pathlib import Path

import numpy as np


_MANIFEST = "spheregrid-storage.json"
_ARRAYS = ("xyz", "validity", "source_record_mask", "intensity", "rgb")
logger = logging.getLogger(__name__)
_TEMPORARY_CLEANUP_ATTEMPTS = 100


def _remove_temporary_directory(directory):
    for attempt in range(_TEMPORARY_CLEANUP_ATTEMPTS):
        try:
            shutil.rmtree(directory)
        except FileNotFoundError:
            return True
        except OSError:
            if not Path(directory).exists():
                return True
            time.sleep(0.01)
        else:
            if not Path(directory).exists():
                return True
            time.sleep(0.01)
    logger.warning("Could not remove temporary SphereGrid storage directory %s", directory)
    return False


def _close_mappings(mapped_arrays):
    for mapped in mapped_arrays:
        try:
            mapped._mmap.close()
        except (AttributeError, OSError, BufferError):
            logger.warning("Could not close partially opened SphereGrid mapping", exc_info=True)
    mapped_arrays.clear()


def _release_temporary_mapping(state, directory):
    with state[1]:
        state[0] -= 1
        last_mapping = state[0] == 0
    if last_mapping:
        # Windows invokes weakref finalizers just before releasing the mmap
        # handle. Retry on another thread after ndarray deallocation completes.
        def cleanup():
            _remove_temporary_directory(directory)
        try:
            threading.Thread(target=cleanup, daemon=True).start()
        except RuntimeError:
            logger.warning("Could not start temporary SphereGrid cleanup during shutdown for %s",
                           directory)


class CartesianGridStorage:
    """Validated read-only mapping collection and its explicit ownership.

    ``temporary`` storage is application-owned and removed after normal final
    mapping release when cleanup succeeds. Process termination is not a
    cleanup guarantee.
    external storage is never removed. Mappings are shared by deep-copied
    SphereGrid objects, so scene removal cannot invalidate another reference.
    """

    def __init__(self, directory: Path, arrays: dict, manifest: dict,
                 *, temporary: bool, mapped_arrays=None):
        self.directory = Path(directory)
        self.arrays = arrays
        self.manifest = manifest
        self.temporary = bool(temporary)
        self._mapped_arrays = mapped_arrays or []

    def _close_for_materialization(self):
        """Close non-temporary mappings after a caller has copied all needed arrays."""
        if self.temporary:
            raise RuntimeError("temporary mappings are released by array lifetime")
        self.arrays.clear()
        _close_mappings(self._mapped_arrays)

    @classmethod
    def open(cls, directory, *, temporary=False):
        directory = Path(directory)
        manifest_path = directory / _MANIFEST
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid SphereGrid storage manifest: {error}") from error
        if not isinstance(manifest, dict):
            raise ValueError("SphereGrid storage manifest must be a JSON object")
        if set(manifest) - {"schema", "metadata", "shape", "arrays"}:
            raise ValueError("SphereGrid storage manifest contains unsupported fields")
        if manifest.get("schema") != "spheregrid-cartesian-npy-v1":
            raise ValueError("unsupported SphereGrid storage schema")
        metadata = manifest.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("storage metadata must be an object")
        arrays_manifest = manifest.get("arrays")
        if not isinstance(arrays_manifest, dict):
            raise ValueError("storage arrays must be an object")
        if set(arrays_manifest) - set(_ARRAYS):
            raise ValueError("storage arrays contain unsupported entries")
        if not {"xyz", "validity"}.issubset(arrays_manifest):
            raise ValueError("storage requires xyz and validity arrays")
        if arrays_manifest["xyz"] is None or arrays_manifest["validity"] is None:
            raise ValueError("storage requires xyz and validity backing files")
        _validate_metadata(metadata)
        shape = manifest.get("shape")
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(size) is not int or size < 0 for size in shape)):
            raise ValueError("storage shape must contain two non-negative integers")
        arrays = {}
        mapped_arrays = []
        try:
            for name in _ARRAYS:
                filename = arrays_manifest.get(name)
                if filename is None:
                    arrays[name] = None
                    continue
                if not isinstance(filename, str) or filename != name + ".npy":
                    raise ValueError(f"{name} filename must be {name}.npy")
                path = directory / filename
                try:
                    info = os.lstat(path)
                except OSError as error:
                    raise ValueError(f"cannot access {name} backing file: {error}") from error
                reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & reparse_flag:
                    raise ValueError(f"{name} backing file must not be a symlink or reparse point")
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"{name} backing path must be a regular file")
                mapped = np.load(path, mmap_mode="r", allow_pickle=False)
                mapped_arrays.append(mapped)
                expected_shape = (shape + [3] if name == "xyz" else
                                  tuple(shape) if name != "rgb" else None)
                if name == "rgb":
                    supported_rgb_shapes = (tuple(shape) + (3,),
                                            (max(0, shape[0] - 1), max(0, shape[1] - 1), 3))
                    if mapped.shape not in supported_rgb_shapes:
                        raise ValueError("rgb must match the grid or its between-point cells")
                elif mapped.shape != tuple(expected_shape):
                    raise ValueError(f"{name} has incompatible shape {mapped.shape}")
                if not mapped.flags.c_contiguous:
                    raise ValueError(f"{name} must use C-contiguous NPY storage")
                if name == "xyz" and mapped.dtype not in (np.dtype("float32"), np.dtype("float64")):
                    raise ValueError("xyz must use float32 or float64")
                if name in ("validity", "source_record_mask") and mapped.dtype != np.dtype("bool"):
                    raise ValueError(f"{name} must use boolean storage")
                if name == "intensity" and mapped.dtype != np.dtype("float32"):
                    raise ValueError("intensity must use float32 storage")
                if name == "rgb" and mapped.dtype != np.dtype("uint8"):
                    raise ValueError("rgb must use uint8 storage")
                view = mapped.view(np.ndarray)
                view.setflags(write=False)
                arrays[name] = view
        except BaseException:
            arrays.clear()
            _close_mappings(mapped_arrays)
            raise
        try:
            xyz, validity = arrays["xyz"], arrays["validity"]
            records = arrays["source_record_mask"]
            for row in range(shape[0]):
                finite = np.isfinite(xyz[row]).all(axis=-1)
                if np.any(validity[row] & ~finite):
                    raise ValueError("validity marks non-finite XYZ as valid")
                if records is not None and np.any(validity[row] & ~records[row]):
                    raise ValueError("validity marks absent source records as valid")
        except BaseException:
            arrays.clear()
            _close_mappings(mapped_arrays)
            raise
        if temporary:
            # Each mapping finalizer waits until its ndarray views are also
            # released. The final file is removed only after the final mapping
            # closes, which is safe on Windows and across shared deep copies.
            state = [len(mapped_arrays), threading.Lock()]
            for mapped in mapped_arrays:
                weakref.finalize(mapped, _release_temporary_mapping, state, directory)
        return cls(directory, arrays, manifest, temporary=temporary,
                   mapped_arrays=[] if temporary else mapped_arrays)

    @classmethod
    def create(cls, directory, *, xyz, validity, source_record_mask=None,
               intensity=None, rgb=None, metadata=None, temporary=False):
        """Write explicit NPY copies blockwise and return the mapped owner.

        Input arrays may already be resident (as in the current importer).
        Their memory is not duplicated as a second resident copy; output files
        are written in bounded row blocks before they are mapped read-only.
        """
        if directory is None and not temporary:
            raise ValueError("directory is required for external storage")
        if temporary and directory is not None:
            raise ValueError("temporary storage must use an application-generated directory")
        arrays = {"xyz": np.asarray(xyz),
                  "validity": None if validity is None else np.asarray(validity),
                  "source_record_mask": (None if source_record_mask is None else np.asarray(source_record_mask)),
                  "intensity": None if intensity is None else np.asarray(intensity),
                  "rgb": None if rgb is None else np.asarray(rgb)}
        if arrays["xyz"].ndim != 3 or arrays["xyz"].shape[2] != 3:
            raise ValueError("xyz must have shape (H, W, 3)")
        shape = arrays["xyz"].shape[:2]
        if arrays["validity"] is not None and arrays["validity"].shape != shape:
            raise ValueError("xyz and validity shapes do not describe an organized grid")
        if arrays["xyz"].dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError("xyz must use float32 or float64")
        if arrays["validity"] is not None and arrays["validity"].dtype != np.dtype("bool"):
            raise TypeError("validity must use boolean values")
        records = arrays["source_record_mask"]
        if records is not None and (records.dtype != np.dtype("bool") or records.shape != shape):
            raise ValueError("source_record_mask must be boolean and match the grid")
        if arrays["intensity"] is not None and arrays["intensity"].shape != shape:
            raise ValueError("intensity must match storage shape")
        if arrays["rgb"] is not None and arrays["rgb"].shape not in (
                shape + (3,), (max(0, shape[0] - 1), max(0, shape[1] - 1), 3)):
            raise ValueError("rgb must match the grid or its between-point cells")
        output_dtypes = {"intensity": np.dtype("float32"), "rgb": np.dtype("uint8")}
        manifest_arrays = {}
        if directory is None:
            directory = Path(tempfile.mkdtemp(prefix="pydpvision-spheregrid-"))
        else:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=False)
        try:
            for name, value in arrays.items():
                if value is None and name != "validity":
                    continue
                filename = name + ".npy"
                value_shape = shape if value is None else value.shape
                value_dtype = np.dtype("bool") if value is None else value.dtype
                output = np.lib.format.open_memmap(
                    directory / filename, mode="w+",
                    dtype=output_dtypes.get(name, value_dtype), shape=value_shape)
                try:
                    if name == "validity":
                        for row in range(shape[0]):
                            finite = np.isfinite(arrays["xyz"][row]).all(axis=-1)
                            if value is None:
                                row_validity = finite
                            else:
                                row_validity = value[row] & finite
                            if records is not None:
                                row_validity &= records[row]
                            output[row] = row_validity
                    elif value.ndim >= 2 and value.shape[0] == shape[0]:
                        for row in range(shape[0]):
                            output[row:row + 1] = value[row:row + 1]
                    else:
                        output[...] = value
                    output.flush()
                finally:
                    output._mmap.close()
                    del output
                manifest_arrays[name] = filename
            manifest = {"schema": "spheregrid-cartesian-npy-v1",
                        "shape": list(shape), "arrays": manifest_arrays,
                        "metadata": metadata or {}}
            (directory / _MANIFEST).write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            return cls.open(directory, temporary=temporary)
        except BaseException:
            _remove_temporary_directory(directory)
            raise


def _validate_metadata(metadata):
    allowed = {"acquisition_origin", "unit", "row_index_offset",
               "column_index_offset", "local_coordinate_system"}
    if set(metadata) - allowed:
        raise ValueError("storage metadata contains unsupported fields")
    origin = metadata.get("acquisition_origin", (0.0, 0.0, 0.0))
    if (not isinstance(origin, (list, tuple)) or len(origin) != 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not np.isfinite(value) for value in origin)):
        raise ValueError("acquisition_origin must contain three finite numbers")
    unit = metadata.get("unit", "m")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit metadata must be a non-empty string")
    for key in ("row_index_offset", "column_index_offset"):
        value = metadata.get(key, 0)
        if type(value) is not int:
            raise ValueError(f"{key} metadata must be an integer")
    frame = metadata.get("local_coordinate_system", "scan-local")
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError("local_coordinate_system must be a non-empty string")
