"""Isolated process for opt-in Cartesian E57 decoding (no Qt/OpenGL imports)."""

import json
import os
import sys
import time

import numpy as np


def decode(source, scan_index, output):
    started = time.perf_counter()
    import pye57
    import pye57.libe57 as lib

    e57 = pye57.E57(source)
    try:
        if scan_index < 0 or scan_index >= e57.scan_count:
            raise IndexError("E57 scan index out of range")
        header = e57.get_header(scan_index)
        fields = set(header.point_fields)
        if not {"cartesianX", "cartesianY", "cartesianZ"}.issubset(fields):
            raise NotImplementedError("spherical-only E57 scan is unsupported")
        if not {"rowIndex", "columnIndex"}.issubset(fields):
            raise ValueError("E57 scan lacks explicit rowIndex/columnIndex fields")
        scan = e57.data3d[scan_index]
        cv = lib.CompressedVectorNode(scan.get("points"))
        prototype = lib.StructureNode(cv.prototype())
        for key in ("rowIndex", "columnIndex"):
            field = prototype.get(key)
            if field.type() != lib.E57_INTEGER:
                raise ValueError(f"E57 {key} must use an integer encoding")
            integer_field = lib.IntegerNode(field)
            if integer_field.minimum() < 0 or integer_field.maximum() > 65535:
                raise ValueError(
                    f"E57 {key} encoding exceeds pye57's unsigned 16-bit decoder")
        for key in ("colorRed", "colorGreen", "colorBlue"):
            if key in fields:
                field = prototype.get(key)
                if field.type() != lib.E57_INTEGER:
                    raise ValueError(f"E57 {key} must use an integer encoding")
                channel = lib.IntegerNode(field)
                if channel.minimum() < 0 or channel.maximum() > 255:
                    raise ValueError(f"E57 {key} encoding exceeds supported 8-bit RGB")
        if "intensity" in fields:
            field = prototype.get("intensity")
            if (field.type() != lib.E57_FLOAT or
                    lib.FloatNode(field).precision().name != "E57_SINGLE"):
                raise ValueError("E57 intensity encoding must be E57 single precision")
        precision = []
        for key in ("cartesianX", "cartesianY", "cartesianZ"):
            field = prototype.get(key)
            if field.type() == lib.E57_FLOAT:
                precision.append(lib.FloatNode(field).precision().name)
            else:
                precision.append("SCALED")
        source_precision = "single" if set(precision) == {"E57_SINGLE"} else "double_or_scaled"
        bounds = (int(header.rowMinimum), int(header.rowMaximum),
                  int(header.columnMinimum), int(header.columnMaximum))
        if any(value < 0 or value > 65535 for value in bounds):
            raise ValueError("E57 indexBounds exceed pye57's unsigned 16-bit decoder")
        rmin, rmax, cmin, cmax = bounds
        if rmax < rmin or cmax < cmin:
            raise ValueError("E57 index bounds are inconsistent")
        rows, cols = rmax - rmin + 1, cmax - cmin + 1
        if rows * cols > 64 * 1024 * 1024:
            raise ValueError("E57 organized grid exceeds the 64-million-cell allocation limit")
        if rows * cols > max(1024 * 1024, int(header.point_count) * 64):
            raise ValueError("E57 declared grid is excessively sparse for its record count")
        raw = e57.read_scan_raw(scan_index, ignore_unsupported_fields=True)
        names = ("cartesianX", "cartesianY", "cartesianZ", "rowIndex", "columnIndex")
        lengths = {len(raw[k]) for k in names}
        if len(lengths) != 1:
            raise ValueError("E57 point fields have inconsistent record counts")
        count = lengths.pop()
        for key in ("rowIndex", "columnIndex"):
            if raw[key].dtype.kind not in "iu" or raw[key].dtype.itemsize != 2:
                raise ValueError(f"pye57 {key} decoder did not produce uint16 values")
        rr = raw["rowIndex"].astype(np.int64) - rmin
        cc = raw["columnIndex"].astype(np.int64) - cmin
        if np.any((rr < 0) | (rr >= rows) | (cc < 0) | (cc >= cols)):
            raise ValueError("E57 record index lies outside declared bounds")
        linear = rr * cols + cc
        if np.unique(linear).size != count:
            raise ValueError("duplicate E57 row/column index cannot be organized")
        source_xyz = np.column_stack([raw[k].astype(np.float64, copy=False)
                                      for k in names[:3]])
        use32 = source_precision == "single"
        if use32 and not np.array_equal(source_xyz.astype(np.float32).astype(np.float64),
                                        source_xyz, equal_nan=True):
            use32 = False
        xyz = np.full((rows, cols, 3), np.nan,
                      dtype=np.float32 if use32 else np.float64)
        present = np.zeros((rows, cols), dtype=np.bool_)
        xyz[rr, cc] = source_xyz.astype(xyz.dtype)
        present[rr, cc] = True
        valid = present & np.isfinite(xyz).all(axis=2)
        if "cartesianInvalidState" in raw:
            state = np.asarray(raw["cartesianInvalidState"])
            if state.shape != (count,):
                raise ValueError("E57 invalid-state field length mismatch")
            valid[rr, cc] &= state == 0
        record_valid_count = int(valid[rr, cc].sum())
        np.save(os.path.join(output, "xyz.npy"), xyz, allow_pickle=False)
        np.save(os.path.join(output, "validity.npy"), valid, allow_pickle=False)
        np.save(os.path.join(output, "source_record_mask.npy"), present, allow_pickle=False)
        if "intensity" in raw:
            if not np.isfinite(raw["intensity"]).all():
                raise ValueError("E57 intensity contains nonfinite decoded values")
            intensity = np.zeros((rows, cols), dtype=np.float32)
            intensity[rr, cc] = raw["intensity"].astype(np.float32)
            np.save(os.path.join(output, "intensity.npy"), intensity, allow_pickle=False)
        colors = ("colorRed", "colorGreen", "colorBlue")
        if all(k in raw for k in colors):
            rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
            for channel, key in enumerate(colors):
                if np.any(raw[key] > 255):
                    raise ValueError(f"E57 {key} values exceed supported 8-bit RGB")
                rgb[rr, cc, channel] = raw[key].astype(np.uint8)
            np.save(os.path.join(output, "rgb.npy"), rgb, allow_pickle=False)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = header.rotation_matrix
        pose[:3, 3] = header.translation
        peak_working_set = None
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes
                class Counters(ctypes.Structure):
                    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                                ("PeakWorkingSetSize", ctypes.c_size_t),
                                ("WorkingSetSize", ctypes.c_size_t),
                                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                                ("PagefileUsage", ctypes.c_size_t),
                                ("PeakPagefileUsage", ctypes.c_size_t)]
                counters = Counters(); counters.cb = ctypes.sizeof(counters)
                kernel32 = ctypes.windll.kernel32
                psapi = ctypes.windll.psapi
                kernel32.GetCurrentProcess.restype = wintypes.HANDLE
                psapi.GetProcessMemoryInfo.argtypes = [
                    wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
                psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
                if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                              ctypes.byref(counters), counters.cb):
                    peak_working_set = int(counters.PeakWorkingSetSize)
            except Exception:
                pass
        metadata = {"scan_name": f"Scan {scan_index}", "scan_index": scan_index,
                    "rows": rows, "columns": cols, "row_min": rmin,
                    "column_min": cmin, "record_count": count,
                    "valid_count": record_valid_count,
                    "coordinate_fields": precision,
                    "selected_dtype": str(xyz.dtype),
                    "pose_matrix": pose.tolist(),
                    "point_fields": sorted(fields),
                    "index_decoder_dtypes": {
                        "rowIndex": str(raw["rowIndex"].dtype),
                        "columnIndex": str(raw["columnIndex"].dtype)},
                    "worker_elapsed_seconds": time.perf_counter() - started,
                    "worker_peak_working_set_bytes": peak_working_set}
        with open(os.path.join(output, "metadata.json"), "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, allow_nan=False)
    finally:
        e57.close()


if __name__ == "__main__":
    decode(sys.argv[1], int(sys.argv[2]), sys.argv[3])
