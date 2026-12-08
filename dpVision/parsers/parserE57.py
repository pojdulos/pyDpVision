# -*- coding: utf-8 -*-
"""
Parser plików E57 (ASTM E2807).

Wczytywanie odbywa sie w osobnym procesie (_e57_subprocess.py) â€” izoluje
Xerces-C (libE57Format) od sterownika OpenGL, które mają konflikt DLL.
"""

import os
import sys
import json
import subprocess
import tempfile
import threading
import time
import uuid
import numpy as np

from PyQt5.QtCore import QObject, pyqtSignal
from .. import Parser, Transform, BaseObject
from ..globals import AP
from ..pointCloud import PointCloud
from ..sphereGrid import SphereGrid
from ..performance import PerformanceTrace

# sciezka do worker scriptu (obok tego pliku)
_WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), '_e57_subprocess.py')


# ---------------------------------------------------------------------------
# Budowanie obiektów z danych npz
# ---------------------------------------------------------------------------

def _build_objects_from_npz(npz_path):
    """Wczytuje npz z wynikami subprocess i buduje drzewo obiektĂłw dpVision."""
    data = np.load(npz_path, allow_pickle=True)
    root_meta = json.loads(str(data['meta']))

    label     = root_meta['label']
    scan_meta = root_meta['scans']
    labels    = root_meta['labels']

    root = Transform()
    root.label = label

    for idx, (meta, scan_label) in enumerate(zip(scan_meta, labels)):
        prefix = f"scan_{idx}"
        obj = None

        if meta['type'] == 'sphere_grid':
            range_map  = data[f'{prefix}_range_map']
            intensity  = data[f'{prefix}_intensity'] if meta['has_intensity'] else None
            rgb        = data[f'{prefix}_rgb']       if meta['has_rgb']       else None
            origin     = np.array(meta['origin'], dtype=np.float32)
            az_per_col = np.array(data[f'{prefix}_az_per_col']) if f'{prefix}_az_per_col' in data else None
            el_per_row = np.array(data[f'{prefix}_el_per_row']) if f'{prefix}_el_per_row' in data else None
            obj = SphereGrid(
                range_map,
                azimuth_range=(meta['az_min'], meta['az_max']),
                elevation_range=(meta['el_min'], meta['el_max']),
                intensity=intensity,
                rgb=rgb,
                origin=origin,
                az_per_col=az_per_col,
                el_per_row=el_per_row,
                unit='m',
            )
            obj.e57_color_provenance = meta.get('color_provenance', {
                "source": "embedded_e57_point_rgb" if rgb is not None else "none"})
        elif meta['type'] == 'point_cloud':
            pc = PointCloud()
            pc.m_vertices = data[f'{prefix}_vertices']
            if meta['has_colors']:
                pc.m_vcolors = data[f'{prefix}_colors']
            obj = pc

        if obj is not None:
            obj.label = scan_label
            obj.e57_pose_present = bool(meta.get('pose_present', False))
            if isinstance(obj, PointCloud):
                # read_scan(transform=False) leaves points in scan-local coordinates;
                # their local acquisition origin is known even without an external pose.
                obj.e57_acquisition_origin = np.zeros(3, dtype=np.float64)
                obj.e57_acquisition_origin_known = True

            scan_tra = Transform()
            scan_tra.label = scan_label
            pose_4x4 = np.array(meta.get('pose_matrix', np.eye(4)), dtype=np.float64).reshape(4, 4)
            obj.pose_matrix = pose_4x4.copy()  # Original E57 pose remains in meters.
            # E57 scan coordinates and pose translations are meters, while Workspace
            # object coordinates are millimeters. Apply the conversion in this
            # existing per-scan Transform without copying the large geometry arrays.
            pose_workspace = pose_4x4.copy()
            pose_workspace[:3, :3] *= 1000.0
            pose_workspace[:3, 3] *= 1000.0
            scan_tra.fromNumPy(pose_workspace)
            scan_tra.addChild(obj)
            root.addChild(scan_tra)

    return root


def _iter_sphere_grids(node):
    if node is None:
        return
    if isinstance(node, SphereGrid):
        yield node
    for child in node.children():
        yield from _iter_sphere_grids(child)


def _validate_cartesian_export_hierarchy(root, grids):
    """Reject transforms or hierarchy content the E57 writer cannot represent."""
    from ..transform import Transform
    if not isinstance(root, Transform):
        raise ValueError("Cartesian E57 export requires the original root Transform")
    root_children = root.children()
    if len(root_children) != len(grids):
        raise ValueError("Cartesian E57 export cannot omit additional root hierarchy content")
    for scan in root_children:
        if (not isinstance(scan, Transform) or len(scan.children()) != 1
                or not isinstance(scan.children()[0], SphereGrid)):
            raise ValueError("Cartesian E57 export supports only root/scan Transform and SphereGrid nodes")
    if {id(scan.children()[0]) for scan in root_children} != {id(grid) for grid in grids}:
        raise ValueError("Cartesian E57 export hierarchy does not match the selected scans")
    identity = np.eye(4, dtype=np.float64)
    for grid in grids:
        parent_ref = getattr(grid, "_parent", None)
        scan_transform = parent_ref() if callable(parent_ref) else None
        root_ref = getattr(scan_transform, "_parent", None)
        root_transform = root_ref() if callable(root_ref) else None
        if scan_transform is None or root_transform is not root:
            raise ValueError("Cartesian E57 export requires the original root/scan Transform hierarchy")
        expected = np.asarray(grid.e57_pose_matrix, dtype=np.float64).copy()
        expected[:3, :] *= 1000.0
        if (not np.allclose(root.matrix, identity, rtol=0.0, atol=1e-10)
                or not np.allclose(scan_transform.matrix, expected,
                                   rtol=0.0, atol=1e-8)):
            raise ValueError("E57 export cannot represent user-modified scene transforms")


def _sphere_grid_to_e57_scan(grid):
    if grid.is_cartesian:
        raise NotImplementedError(
            "E57 export for Cartesian-backed SphereGrid is not implemented")
    rows, cols = grid.shape
    row_idx, col_idx = np.where(grid.mask)
    if len(row_idx) == 0:
        return None

    ranges = np.asarray(grid.range_map[row_idx, col_idx], dtype=np.float64)

    if getattr(grid, '_az_per_col', None) is not None:
        az_deg = np.asarray(grid._az_per_col, dtype=np.float64)[col_idx]
    else:
        az_deg = grid.azimuth_range[0] + (col_idx.astype(np.float64) + 0.5) * (
            (grid.azimuth_range[1] - grid.azimuth_range[0]) / cols
        )

    if getattr(grid, '_el_per_row', None) is not None:
        el_deg = np.asarray(grid._el_per_row, dtype=np.float64)[row_idx]
    else:
        el_deg = grid.elevation_range[0] + (row_idx.astype(np.float64) + 0.5) * (
            (grid.elevation_range[1] - grid.elevation_range[0]) / rows
        )

    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    cos_el = np.cos(el)
    origin = np.asarray(grid.origin, dtype=np.float64)

    x = ranges * cos_el * np.cos(az) + origin[0]
    y = ranges * cos_el * np.sin(az) + origin[1]
    z = ranges * np.sin(el) + origin[2]

    scan = {
        'name': getattr(grid, 'label', 'SphereGrid'),
        'cartesianX': x.astype(np.float64),
        'cartesianY': y.astype(np.float64),
        'cartesianZ': z.astype(np.float64),
        'rowIndex': row_idx.astype(np.uint16),
        'columnIndex': col_idx.astype(np.uint16),
    }

    if grid.intensity is not None:
        intensity = np.asarray(grid.intensity[row_idx, col_idx], dtype=np.float32)
        scan['intensity'] = intensity.astype(np.float32)

    if grid.rgb is not None:
        rgb = np.asarray(grid.rgb)
        if rgb.shape[:2] == grid.shape:
            rgb_valid = rgb[row_idx, col_idx]
        elif rgb.shape[0] == rows - 1 and rgb.shape[1] == cols - 1:
            rr = np.clip(row_idx, 0, rgb.shape[0] - 1)
            cc = np.clip(col_idx, 0, rgb.shape[1] - 1)
            rgb_valid = rgb[rr, cc]
        else:
            rgb_valid = None

        if rgb_valid is not None:
            scan['colorRed'] = np.asarray(rgb_valid[:, 0], dtype=np.uint8)
            scan['colorGreen'] = np.asarray(rgb_valid[:, 1], dtype=np.uint8)
            scan['colorBlue'] = np.asarray(rgb_valid[:, 2], dtype=np.uint8)

    return scan


def _walk_scene_objects(node):
    """Yield a parser result hierarchy without retaining it beyond the caller."""
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_scene_objects(item)
        return
    yield node
    children = getattr(node, "children", None)
    if callable(children):
        for child in children():
            yield from _walk_scene_objects(child)


# ---------------------------------------------------------------------------
# Worker (subprocess w osobnym Python thread)
# ---------------------------------------------------------------------------

class E57LoaderWorker(QObject):
    progressStarted = pyqtSignal(int, int, int, str)
    progressChanged = pyqtSignal(int)
    statusChanged   = pyqtSignal(str)
    loadingFinished = pyqtSignal(object)
    errorOccurred   = pyqtSignal(str)

    def __init__(self, path, mode="spherical", use_associated_color_image=True):
        super().__init__()
        self.path = path
        self.mode = mode
        self.use_associated_color_image = bool(use_associated_color_image)
        self._is_running = True
        self._thread = None
        self._proc = None

    def stop(self):
        self._is_running = False
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def run(self):
        if not self._is_running:
            self.errorOccurred.emit("Przerwano przed uruchomieniem E57 worker")
            return
        npz_fd, npz_path = tempfile.mkstemp(suffix='.npz')
        os.close(npz_fd)
        try:
            trace = PerformanceTrace(source=self.path, mode=self.mode)
            self.operation_id = trace.operation_id
            trace.event("IMPORT_BEGIN", source_size_bytes=(
                os.path.getsize(self.path) if trace.enabled else None))
            if self.mode in ("cartesian_resident", "cartesian_disk"):
                self._run_cartesian(trace)
                return
            trace.event("WORKER_BEGIN", scan_index=0)
            cmd = [sys.executable, _WORKER_SCRIPT, self.path, npz_path]
            if not self.use_associated_color_image:
                cmd.append("--no-associated-color-image")
            settings = getattr(AP, "settings", None)
            if settings is not None and settings.value(
                    "diagnostics/performanceDebug", False, type=bool):
                cmd.append("--debug-color-source")
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8',
            )

            stderr_lines = []
            for line in self._proc.stdout:
                line = line.rstrip()
                if not self._is_running:
                    self._proc.terminate()
                    break
                if line.startswith('PROGRESS:'):
                    try:
                        self.progressChanged.emit(int(line[9:]))
                    except ValueError:
                        pass
                elif line.startswith('STATUS:'):
                    status = line[7:]
                    if status.startswith('COLOR_SOURCE:'):
                        try:
                            color_source = json.loads(status[len('COLOR_SOURCE:'):])
                            trace.event("LEGACY_COLOR_SOURCE",
                                        color_source=color_source.pop("source", "unknown"),
                                        **color_source)
                        except (TypeError, ValueError):
                            trace.event("LEGACY_COLOR_SOURCE_PARSE_ERROR")
                    self.statusChanged.emit(status)
                    print(f"[E57] {status}", flush=True)
                elif line.startswith('PERF:'):
                    try:
                        payload = json.loads(line[len('PERF:'):])
                        event_name = payload.pop("event", "WORKER_PHASE")
                        if "source" in payload:
                            payload["color_source"] = payload.pop("source")
                        trace.event(event_name, scan_index=payload.pop(
                            "scan_index", None), process="legacy-decoder",
                            **payload)
                    except (TypeError, ValueError) as exc:
                        trace.event("LEGACY_WORKER_EVENT_PARSE_ERROR",
                                    error_type=type(exc).__name__,
                                    error=str(exc))
                elif line.startswith('ERROR:'):
                    stderr_lines.append(line[6:])
                elif line == 'DONE':
                    pass

            _, stderr_out = self._proc.communicate()
            if stderr_out:
                stderr_lines.append(stderr_out)

            if not self._is_running:
                self.errorOccurred.emit("Przerwano")
                return

            if self._proc.returncode != 0:
                err = '\n'.join(stderr_lines) or f"exit code {self._proc.returncode}"
                self.errorOccurred.emit(err)
                return

            self.statusChanged.emit("BudujÄ™ obiekty...")
            trace.event("DECODING_COMPLETE")
            object_started = time.perf_counter()
            obj = _build_objects_from_npz(npz_path)
            trace.event("OBJECT_READY", object_build_seconds=time.perf_counter() - object_started)
            if trace.enabled:
                from ..performance import register_object_operation
                nodes = list(_walk_scene_objects(obj))
                for node in nodes:
                    register_object_operation(node, trace.operation_id)
                scan_count = sum(node.__class__.__name__ == "SphereGrid" for node in nodes)
                trace.event("WORKER_COMPLETE", scan_count=scan_count)
            self.loadingFinished.emit(obj)

        except Exception as e:
            import traceback; traceback.print_exc()
            self.errorOccurred.emit(str(e))
        finally:
            try:
                os.unlink(npz_path)
            except Exception:
                pass

    def _run_cartesian(self, trace):
        """Import every scan atomically through the accepted isolated decoder."""
        from .e57_geometry import _xml_metadata, import_cartesian_scan_gui
        from .. import Transform
        grids = []
        try:
            index = 0
            while True:
                if not self._is_running:
                    raise InterruptedError("E57 import cancelled")
                self.progressStarted.emit(0, 0, 0,
                                          f"Reading metadata for Cartesian scan {index + 1}")
                try:
                    self._on_cartesian_phase(index, "Preparing scan metadata")
                    metadata = _xml_metadata(self.path, index)
                except IndexError:
                    break
                trace.event("METADATA_READY", scan_index=index,
                            scan_name=metadata["scan_name"])
                self.statusChanged.emit(f"Decoding Cartesian scan {index + 1}: {metadata['scan_name'] or 'unnamed'}")
                self.progressStarted.emit(0, 100, 0,
                                          f"Decoding scan {index + 1} of {metadata['scan_name'] or 'unnamed'}")
                trace.event("WORKER_BEGIN", scan_index=index)
                grid = import_cartesian_scan_gui(
                    self.path, index, disk_backed=self.mode == "cartesian_disk",
                    use_associated_color_image=self.use_associated_color_image,
                    is_running=lambda: self._is_running,
                    operation_id=trace.operation_id,
                    progress_callback=lambda done, total: self.progressChanged.emit(
                        min(100, int(done * 100 / total)) if total else 0),
                    phase_callback=lambda phase: self._on_cartesian_phase(
                        index, phase))
                grids.append(grid)
                trace.event("OBJECT_READY", scan_index=index, grid_shape=grid.shape,
                            source_records=grid.e57_import_measurements.get("source_record_count"),
                            valid_records=grid.e57_import_measurements.get("source_valid_count"),
                            coordinate_dtype=grid.cartesian_xyz.dtype.name,
                            storage_mode=self.mode)
                if not self._is_running:
                    raise InterruptedError("E57 import cancelled")
                index += 1
            if not grids:
                raise ValueError("E57 file contains no Data3D scans")
            root = Transform()
            root.label = os.path.basename(self.path)
            from ..performance import register_object_operation
            register_object_operation(root, trace.operation_id)
            for grid in grids:
                scan = Transform()
                scan.label = grid.label
                register_object_operation(scan, trace.operation_id)
                pose = np.asarray(grid.e57_pose_matrix, dtype=np.float64).copy()
                pose[:3, :] *= 1000.0
                scan.fromNumPy(pose)
                grid.pose_matrix = np.asarray(grid.e57_pose_matrix).copy()
                scan.addChild(grid)
                root.addChild(scan)
            trace.event("WORKER_COMPLETE", scan_count=len(grids))
            self.loadingFinished.emit(root)
        except Exception as exc:
            # Dropping the only references lets mapped temporary storage clean up.
            grids.clear()
            trace.event("IMPORT_CANCELLED" if isinstance(exc, InterruptedError) else "IMPORT_FAILED",
                        error_type=type(exc).__name__)
            self.errorOccurred.emit(str(exc))

    def _on_cartesian_phase(self, scan_index, phase):
        """Show indeterminate progress during substantial unmeasured phases."""
        from ..performance import log_event
        if hasattr(self, "operation_id"):
            log_event(self.operation_id, "IMPORT_PHASE", scan_index=int(scan_index),
                      phase=str(phase), progress="indeterminate")
        self.progressStarted.emit(0, 0, 0,
                                  f"Scan {scan_index + 1}: {phase}")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class ParserE57(Parser):
    loadingFinished = pyqtSignal(BaseObject)
    errorOccurred   = pyqtSignal()

    descr     = 'E57 3D scan files'
    load_exts = ['.e57']
    save_exts = ['.e57']

    def __init__(self, path, mode="spherical",
             use_associated_color_image=True):
        super().__init__()
        self.path = path
        self.mode = mode
        # Keep the option explicit on every parser instance. MainWindow and
        # non-GUI callers may set it after construction; the default preserves
        # the historical associated-image behavior.
        self.use_associated_color_image = bool(use_associated_color_image)
        self._worker = None
        self._last_import_operation_id = None

    @staticmethod
    def load_cartesian_scan(path, scan_index=0, *, disk_backed=False,
                            buffer_capacity=65536):
        """Explicitly import one Cartesian E57 scan as authoritative XYZ.

        This opt-in Python API leaves the GUI/default spherical importer
        unchanged. See ``docs/e57_organized_geometry.md`` for supported source
        fields, validity, indexing, pose and precision rules.
        """
        from .e57_geometry import import_cartesian_scan
        return import_cartesian_scan(path, scan_index, disk_backed=disk_backed,
                                     buffer_capacity=buffer_capacity)

    @staticmethod
    def save_organized_scans(grids, path):
        """Export explicit spherical/Cartesian SphereGrid scans to E57."""
        from .e57_geometry import export_cartesian_scans
        return export_cartesian_scans(grids, path)

    @classmethod
    def is_not_static(cls):
        return True

    @classmethod
    def canSaveObject(cls, obj):
        return any(True for _ in _iter_sphere_grids(obj))

    def _on_finished(self, obj):
        self._last_import_operation_id = getattr(self._worker, "operation_id", None)
        self._emit_progress_finished()
        self.loadingFinished.emit(obj)

    def _on_error(self, msg):
        self._emit_progress_finished()
        print(f"B\u0142\u0105d wczytywania E57: {msg}", flush=True)
        self.errorOccurred.emit()

    def on_stop_loading(self):
        if self._worker:
            self._worker.stop()
        self._emit_progress_finished()

    def load_async(self, progressBar=None):
        print(f"parserE57.load_async() dla '{self.path}'", flush=True)
        self._worker = E57LoaderWorker(
            self.path, self.mode, self.use_associated_color_image)
        if self.mode == "spherical":
            self._emit_progress_started(0, 0, 0, "Wczytywanie pliku E57 (progress is indeterminate)")
        else:
            self._emit_progress_started(0, 100, 0, "Cartesian E57 decode; progress is per scan")
        self._connect_worker_progress(self._worker)
        self._worker.progressStarted.connect(self.progressStarted)
        self._worker.loadingFinished.connect(self._on_finished)
        self._worker.errorOccurred.connect(self._on_error)
        self._worker.start()

    @staticmethod
    def load(path):
        """Synchroniczny fallback â€” uruchamia subprocess i czeka."""
        print(f"parserE57.load() dla '{path}'", flush=True)
        npz_fd, npz_path = tempfile.mkstemp(suffix='.npz')
        os.close(npz_fd)
        try:
            cmd = [sys.executable, _WORKER_SCRIPT, path, npz_path]
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
            if result.returncode != 0:
                print(result.stderr, flush=True)
                return None
            for line in result.stdout.splitlines():
                if line.startswith('STATUS:COLOR_SOURCE:'):
                    print(f"[E57] {line[7:]}", flush=True)
            return _build_objects_from_npz(npz_path)
        except Exception as e:
            import traceback; traceback.print_exc()
            return None
        finally:
            try:
                os.unlink(npz_path)
            except Exception:
                pass

    @staticmethod
    def save(obj, path):
        grids = list(_iter_sphere_grids(obj))
        if any(getattr(grid, "e57_color_provenance", {}).get("source") ==
               "associated_external_jpeg" for grid in grids):
            raise ValueError(
                "E57 export is disabled because active colors came from an external image; "
                "the image-to-point mapping is not original E57 point RGB")
        if any(grid.is_cartesian for grid in grids):
            if not all(grid.is_cartesian for grid in grids):
                raise NotImplementedError(
                    "E57 export for mixed spherical and Cartesian-backed scans is unsupported")
            _validate_cartesian_export_hierarchy(obj, grids)
            ParserE57.save_organized_scans(grids, path)
            return True
        scans = []
        for grid in grids:
            scan = _sphere_grid_to_e57_scan(grid)
            if scan is not None:
                scans.append(scan)

        if not scans:
            print("ParserE57.save: brak SphereGrid do zapisu")
            return False

        npz_fd, npz_path = tempfile.mkstemp(suffix='.npz')
        os.close(npz_fd)
        try:
            arrays = {
                'meta': np.array(json.dumps({
                    'label': getattr(obj, 'label', os.path.basename(path)),
                    'scans': [{'name': scan['name']} for scan in scans],
                }), dtype=object)
            }
            for idx, scan in enumerate(scans):
                prefix = f'scan_{idx}'
                for key, value in scan.items():
                    if key == 'name':
                        continue
                    arrays[f'{prefix}_{key}'] = value

            np.savez_compressed(npz_path, **arrays)

            cmd = [sys.executable, _WORKER_SCRIPT, '--write', npz_path, path]
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
            if result.returncode != 0:
                print(result.stdout, flush=True)
                print(result.stderr, flush=True)
                return False
            return True
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ParserE57.save: {e}", flush=True)
            return False
        finally:
            try:
                os.unlink(npz_path)
            except Exception:
                pass

    @staticmethod
    def inPlugin():
        return False

ParserE57.regParser()
