"""Isolated bounded libE57Format decoder for organized Cartesian scans."""

import json
import os
import sys
import time

import numpy as np


DEFAULT_CAPACITY = 65536


def publish_storage_manifest(output_dir, manifest):
    """Atomically publish storage only after the required worker metadata exists."""
    metadata_path = os.path.join(output_dir, "worker-metadata.json")
    if not os.path.isfile(metadata_path):
        raise RuntimeError("worker metadata must be written before storage publication")
    manifest_path = os.path.join(output_dir, "spheregrid-storage.json")
    temporary_manifest = manifest_path + ".tmp"
    try:
        with open(temporary_manifest, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_manifest, manifest_path)
    finally:
        if os.path.exists(temporary_manifest):
            os.unlink(temporary_manifest)
MAX_CELLS = 64 * 1024 * 1024
MAX_CELLS_PER_RECORD = 64


def scatter_block(buffers, output, count, *, rows, columns, row_minimum,
                  column_minimum):
    """Validate and scatter one decoded block into production NPY mappings."""
    row = buffers["rowIndex"][:count].astype(np.int64) - row_minimum
    column = buffers["columnIndex"][:count].astype(np.int64) - column_minimum
    if np.any((row < 0) | (row >= rows) | (column < 0) | (column >= columns)):
        raise ValueError("E57 record index lies outside declared bounds")
    linear = row * columns + column
    if len(linear) > 1 and np.any(np.diff(np.sort(linear)) == 0):
        raise ValueError("duplicate E57 row/column index within decoder block")
    present = output["source_record_mask"].reshape(-1)
    if np.any(present[linear]):
        raise ValueError("duplicate E57 row/column index across decoder blocks")

    xyz = output["xyz"].reshape(-1, 3)
    x, y, z = (buffers[key][:count] for key in
               ("cartesianX", "cartesianY", "cartesianZ"))
    xyz[linear, 0] = x
    xyz[linear, 1] = y
    xyz[linear, 2] = z
    present[linear] = True
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if "cartesianInvalidState" in buffers:
        valid &= buffers["cartesianInvalidState"][:count] == 0
    output["validity"].reshape(-1)[linear] = valid
    if "intensity" in output:
        values = buffers["intensity"][:count]
        if not np.isfinite(values).all():
            raise ValueError("E57 intensity contains nonfinite decoded values")
        output["intensity"].reshape(-1)[linear] = values
    if "rgb" in output:
        rgb = output["rgb"].reshape(-1, 3)
        for channel, key in enumerate(("colorRed", "colorGreen", "colorBlue")):
            rgb[linear, channel] = buffers[key][:count]
    return int(np.count_nonzero(valid))


def validate_record_block_count(records_read, block_capacity, decoded_so_far,
                                declared_count):
    """Reject invalid, overflowing, or inconsistent compressed-vector reads."""
    if (records_read < 0 or records_read > block_capacity or
            decoded_so_far + records_read > declared_count):
        raise ValueError("E57 decoder returned inconsistent record count")


def _peak_working_set():
    if os.name != "nt":
        return None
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
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.windll.psapi
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                      ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    return None


def decode(source, scan_index, output_dir, capacity=DEFAULT_CAPACITY,
           operation_id=None):
    """Decode sequential fixed-size blocks directly into NPY output files."""
    started = time.perf_counter()
    print(f"PERF:WORKER_BEGIN:{operation_id or ''}", flush=True)
    import pye57
    import pye57.libe57 as lib

    if capacity <= 0:
        raise ValueError("buffer capacity must be positive")
    e57 = pye57.E57(source)
    reader = None
    mapped = {}
    phases = {}
    try:
        if scan_index < 0 or scan_index >= e57.scan_count:
            raise IndexError("E57 scan index out of range")
        header = e57.get_header(scan_index)
        fields = set(header.point_fields)
        required = {"cartesianX", "cartesianY", "cartesianZ", "rowIndex", "columnIndex"}
        if not required.issubset(fields):
            raise ValueError(f"E57 scan lacks required fields: {sorted(required - fields)}")
        cv = lib.CompressedVectorNode(e57.data3d[scan_index].get("points"))
        prototype = lib.StructureNode(cv.prototype())
        precision = []
        for key in ("cartesianX", "cartesianY", "cartesianZ"):
            node = prototype.get(key)
            if node.type() == lib.E57_FLOAT:
                precision.append(lib.FloatNode(node).precision().name)
            elif node.type() == lib.E57_SCALED_INTEGER:
                precision.append("SCALED")
            else:
                raise ValueError(f"E57 {key} must use a supported float or scaled-integer encoding")
        for key in ("rowIndex", "columnIndex"):
            node = prototype.get(key)
            if node.type() != lib.E57_INTEGER:
                raise ValueError(f"E57 {key} must use an integer encoding")
            field = lib.IntegerNode(node)
            if field.minimum() < 0 or field.maximum() > 65535:
                raise ValueError(f"E57 {key} encoding exceeds unsigned 16-bit decoder")
        for key in ("colorRed", "colorGreen", "colorBlue"):
            if key in fields:
                node = prototype.get(key)
                if node.type() != lib.E57_INTEGER:
                    raise ValueError(f"E57 {key} must use an integer encoding")
                field = lib.IntegerNode(node)
                if field.minimum() < 0 or field.maximum() > 255:
                    raise ValueError(f"E57 {key} encoding exceeds supported 8-bit RGB")
        if "intensity" in fields:
            node = prototype.get("intensity")
            if (node.type() != lib.E57_FLOAT or
                    lib.FloatNode(node).precision().name != "E57_SINGLE"):
                raise ValueError("E57 intensity encoding must be E57 single precision")
        if "cartesianInvalidState" in fields:
            node = prototype.get("cartesianInvalidState")
            if node.type() != lib.E57_INTEGER:
                raise ValueError("E57 invalid state must use integer encoding")
            field = lib.IntegerNode(node)
            if field.minimum() < 0 or field.maximum() > 255:
                raise ValueError("E57 invalid state exceeds supported uint8 range")

        bounds = tuple(int(getattr(header, name)) for name in
                       ("rowMinimum", "rowMaximum", "columnMinimum", "columnMaximum"))
        if min(bounds) < 0 or max(bounds) > 65535:
            raise ValueError("E57 indexBounds exceed unsigned 16-bit decoder")
        rmin, rmax, cmin, cmax = bounds
        if rmax < rmin or cmax < cmin:
            raise ValueError("E57 index bounds are inconsistent")
        rows, columns = rmax - rmin + 1, cmax - cmin + 1
        declared_count = int(header.point_count)
        if rows * columns > MAX_CELLS:
            raise ValueError("E57 organized grid exceeds the 64-million-cell allocation limit")
        if rows * columns > max(1024 * 1024, declared_count * MAX_CELLS_PER_RECORD):
            raise ValueError("E57 declared grid is excessively sparse for its record count")

        coord_dtype = np.float32 if set(precision) == {"E57_SINGLE"} else np.float64
        dtypes = {"cartesianX": coord_dtype, "cartesianY": coord_dtype,
                  "cartesianZ": coord_dtype, "rowIndex": np.uint16,
                  "columnIndex": np.uint16, "cartesianInvalidState": np.uint8,
                  "intensity": np.float32, "colorRed": np.uint8,
                  "colorGreen": np.uint8, "colorBlue": np.uint8}
        buffer_fields = [key for key in dtypes if key in fields]
        buffers = {}
        vector = lib.VectorSourceDestBuffer()
        phase_start = time.perf_counter()
        for key in buffer_fields:
            buffers[key] = np.empty(capacity, dtype=dtypes[key])
            vector.append(lib.SourceDestBuffer(e57.image_file, key, buffers[key],
                                               capacity, True, True))
        phases["buffer_setup_seconds"] = time.perf_counter() - phase_start

        arrays_manifest = {}
        shapes = {"xyz": (rows, columns, 3), "validity": (rows, columns),
                  "source_record_mask": (rows, columns), "intensity": (rows, columns),
                  "rgb": (rows, columns, 3)}
        array_dtypes = {"xyz": coord_dtype, "validity": np.bool_,
                        "source_record_mask": np.bool_, "intensity": np.float32,
                        "rgb": np.uint8}
        for name in ("xyz", "validity", "source_record_mask"):
            arrays_manifest[name] = name + ".npy"
        if "intensity" in fields:
            arrays_manifest["intensity"] = "intensity.npy"
        if all(key in fields for key in ("colorRed", "colorGreen", "colorBlue")):
            arrays_manifest["rgb"] = "rgb.npy"
        phase_start = time.perf_counter()
        print(f"PERF:STORAGE_PREPARATION_BEGIN:{operation_id or ''}", flush=True)
        for name in arrays_manifest:
            mapped[name] = np.lib.format.open_memmap(
                os.path.join(output_dir, arrays_manifest[name]), mode="w+",
                dtype=array_dtypes[name], shape=shapes[name])
            mapped[name][...] = np.nan if name == "xyz" else False if name in (
                "validity", "source_record_mask") else 0
        phases["output_initialization_seconds"] = time.perf_counter() - phase_start

        reader = cv.reader(vector)
        read_count = valid_count = 0
        block_count = 0
        last_progress = -1
        decoder_seconds = scatter_seconds = 0.0
        decode_start = time.perf_counter()
        while True:
            read_start = time.perf_counter()
            got = int(reader.read())
            decoder_seconds += time.perf_counter() - read_start
            if got == 0:
                break
            validate_record_block_count(got, capacity, read_count, declared_count)
            scatter_start = time.perf_counter()
            valid_count += scatter_block(buffers, mapped, got, rows=rows,
                                         columns=columns, row_minimum=rmin,
                                         column_minimum=cmin)
            scatter_seconds += time.perf_counter() - scatter_start
            read_count += got
            block_count += 1
            progress = min(100, int(read_count * 100 / declared_count))
            if progress != last_progress:
                print(f"PROGRESS:{read_count}:{declared_count}", flush=True)
                last_progress = progress
        phases["decode_loop_seconds"] = time.perf_counter() - decode_start
        print(f"PERF:DECODING_COMPLETE:{operation_id or ''}", flush=True)
        phases["decoder_read_seconds"] = decoder_seconds
        phases["validation_scatter_seconds"] = scatter_seconds
        if read_count != declared_count:
            raise ValueError(f"decoded {read_count} records; header declares {declared_count}")
        phase_start = time.perf_counter()
        for array in mapped.values():
            array.flush()
        reader.close()
        reader = None
        for array in mapped.values():
            array._mmap.close()
        mapped.clear()
        phases["flush_close_seconds"] = time.perf_counter() - phase_start
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = header.rotation_matrix
        pose[:3, 3] = header.translation
        metadata = {"acquisition_origin": [0., 0., 0.], "unit": "m",
                    "row_index_offset": rmin, "column_index_offset": cmin,
                    "local_coordinate_system": "scan-local"}
        manifest = {"schema": "spheregrid-cartesian-npy-v1", "shape": [rows, columns],
                    "arrays": arrays_manifest, "metadata": metadata}
        result = {"scan_name": str(getattr(header, "name", f"Scan {scan_index}")),
                  "rows": rows, "columns": columns,
                  "row_min": rmin, "column_min": cmin,
                  "record_count": read_count, "valid_count": valid_count,
                  "selected_dtype": np.dtype(coord_dtype).name,
                  "coordinate_fields": precision,
                  "index_decoder_dtypes": {"rowIndex": "uint16", "columnIndex": "uint16"},
                  "pose_matrix": pose.tolist(), "block_count": block_count,
                  "worker_elapsed_seconds": time.perf_counter() - started,
                  "worker_peak_working_set_bytes": _peak_working_set(),
                  "operation_id": operation_id,
                  "worker_process_id": os.getpid(),
                  "phase_seconds": phases}
        with open(os.path.join(output_dir, "worker-metadata.json"), "w",
                  encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, allow_nan=False)
        # Publish the manifest last through an atomic same-directory replacement.
        publish_storage_manifest(output_dir, manifest)
        print(f"PERF:STORAGE_READY:{operation_id or ''}", flush=True)
    except BaseException:
        for array in mapped.values():
            try:
                array._mmap.close()
            except (AttributeError, OSError, BufferError):
                pass
        raise
    finally:
        if reader is not None:
            reader.close()
        e57.close()


if __name__ == "__main__":
    decode(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]),
           sys.argv[5] if len(sys.argv) > 5 else None)
