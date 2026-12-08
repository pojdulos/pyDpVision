"""Opt-in Cartesian E57 import helpers.

This module keeps E57 record decoding separate from the legacy GUI reader. It
requires explicit row and column fields and never derives organization from
record order. Coordinates remain scan-local metres; the E57 pose is metadata.
"""

from __future__ import annotations

import struct
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np

from ..sphereGrid import SphereGrid
from ..cartesianStorage import _remove_temporary_directory


_MAX_ORGANIZED_CELLS = 64 * 1024 * 1024
_MAX_CELLS_PER_RECORD = 64
_MIN_SPARSE_GRID_CELL_LIMIT = 1024 * 1024
_POSE_ORTHONORMAL_TOLERANCE = 1e-8
_POSE_HOMOGENEOUS_TOLERANCE = 1e-12
_ANGLE_ESTIMATION_MAX_PROFILES = 256
_ANGLE_ESTIMATION_MAX_INDEX_GAP = 8


def _xml_metadata(path, scan_index):
    """Read coordinate field encoding from the E57 XML section."""
    with open(path, "rb") as stream:
        header = stream.read(48)
        if len(header) != 48 or header[:8] != b"ASTM-E57":
            raise ValueError("invalid E57 header")
        _, _, _, _, xml_offset, xml_length, page_size, _ = struct.unpack("<8sIIQQQII", header)
        chunks = []
        remaining, position = xml_length, xml_offset
        while remaining:
            page_start = (position // page_size) * page_size
            data_end = page_start + page_size - 4
            take = min(remaining, data_end - position)
            if take <= 0:
                position = page_start + page_size
                continue
            stream.seek(position)
            chunk = stream.read(take)
            if len(chunk) != take:
                raise ValueError("truncated E57 XML section")
            chunks.append(chunk)
            remaining -= take
            position += take
            if position == data_end:
                position += 4
    ns = {"e": "http://www.astm.org/COMMIT/E57/2010-e57-v1.0"}
    root = ET.fromstring(b"".join(chunks))
    scans = root.findall(".//e:data3D/e:vectorChild", ns)
    if scan_index < 0 or scan_index >= len(scans):
        raise IndexError("E57 scan index out of range")
    scan = scans[scan_index]
    prototype = scan.find("e:points/e:prototype", ns)
    fields = {} if prototype is None else {
        node.tag.rsplit("}", 1)[-1]: dict(node.attrib) for node in list(prototype)}
    def integer(name):
        node = scan.find(f"e:indexBounds/e:{name}", ns)
        if node is None:
            return None
        return int(node.text) if node.text is not None else 0
    bounds = {key: integer(key) for key in
              ("rowMinimum", "rowMaximum", "columnMinimum", "columnMaximum")}
    if any(v is None for v in bounds.values()):
        bounds = None
    name = scan.find("e:name", ns)
    cartesian_bounds_node = scan.find("e:cartesianBounds", ns)
    cartesian_bounds = None
    if cartesian_bounds_node is not None:
        cartesian_bounds = {}
        for key in ("xMinimum", "xMaximum", "yMinimum", "yMaximum",
                    "zMinimum", "zMaximum"):
            node = cartesian_bounds_node.find(f"e:{key}", ns)
            cartesian_bounds[key] = (None if node is None else
                                     float(node.text) if node.text is not None else 0.0)
    def scalar(parent, path):
        node = parent.find(path, ns)
        if node is None:
            return None
        return float(node.text) if node.text is not None else 0.0
    pose_node = scan.find("e:pose", ns)
    pose = None
    if pose_node is not None:
        pose = {
            "translation": [scalar(pose_node, f"e:translation/e:{key}")
                            for key in ("x", "y", "z")],
            "rotation_wxyz": [scalar(pose_node, f"e:rotation/e:{key}")
                              for key in ("w", "x", "y", "z")],
        }
    optional_metadata = {
        key: scan.find(f"e:{key}", ns) is not None
        for key in ("temperature", "relativeHumidity", "atmosphericPressure",
                    "acquisitionStart", "acquisitionEnd")
    }
    return {"scan_name": name.text if name is not None else None,
            "fields": fields,
            "coordinate_fields": {key: fields[key] for key in
                ("cartesianX", "cartesianY", "cartesianZ", "sphericalRange",
                 "sphericalAzimuth", "sphericalElevation") if key in fields},
            "index_bounds": bounds, "cartesian_bounds": cartesian_bounds,
            "pose": pose, "optional_metadata": optional_metadata}


def estimate_cartesian_acquisition_angles(grid, *, max_profiles=256,
                                          max_index_gap=_ANGLE_ESTIMATION_MAX_INDEX_GAP):
    """Estimate nominal scanner angle increments from bounded XYZ profiles.

    This is a visualization-only inference for E57 Cartesian grids. It samples
    representative rows and columns, compares wrapped direction changes over
    their source-index separation, and rejects grids whose two index axes do
    not show a regular azimuth/elevation acquisition pattern. It never uses
    point-to-point distance, and does not change scientific geometry.
    """
    if not getattr(grid, "is_cartesian", False):
        raise TypeError("acquisition-angle estimation requires Cartesian XYZ")
    if (isinstance(max_profiles, bool) or int(max_profiles) != max_profiles or
            max_profiles < 2):
        raise ValueError("max_profiles must be an integer >= 2")
    if (isinstance(max_index_gap, bool) or int(max_index_gap) != max_index_gap or
            max_index_gap < 1):
        raise ValueError("max_index_gap must be a positive integer")

    started = time.perf_counter()
    xyz = grid.cartesian_xyz
    # SphereGrid validity already excludes missing and nonfinite source cells.
    # Keep it as a view; do not make a full-grid mask or coordinate traversal.
    valid = np.asarray(grid.validity, dtype=np.bool_)
    rows, columns = grid.shape
    if rows < 2 or columns < 2:
        return {"method": "bounded_xyz_profile_differences", "accepted": False,
                "reason": "grid axis has fewer than two samples",
                "azimuth_step_deg": None, "elevation_step_deg": None,
                "sample_count": 0, "elapsed_seconds": time.perf_counter() - started}

    origin = np.asarray(grid.acquisition_origin, dtype=np.float64)
    profile_rows = np.unique(np.linspace(
        0, rows - 1, min(int(max_profiles), rows), dtype=np.int64))
    profile_columns = np.unique(np.linspace(
        0, columns - 1, min(int(max_profiles), columns), dtype=np.int64))
    azimuth_deltas = []
    elevation_deltas = []

    def profile_steps(axis, profiles, component):
        samples = []
        for profile in profiles:
            if axis == 1:
                points = np.asarray(xyz[profile, :, :], dtype=np.float64)
                keep = valid[profile]
            else:
                points = np.asarray(xyz[:, profile, :], dtype=np.float64)
                keep = valid[:, profile]
            indices = np.flatnonzero(keep)
            if indices.size < 2:
                continue
            points = points[indices] - origin
            finite = np.isfinite(points).all(axis=1)
            indices, points = indices[finite], points[finite]
            if indices.size < 2:
                continue
            horizontal = np.hypot(points[:, 0], points[:, 1])
            radius = np.hypot(horizontal, points[:, 2])
            if component == "azimuth":
                usable = horizontal > np.maximum(radius * 1e-6, 1e-12)
                angle = np.arctan2(points[:, 1], points[:, 0])
            else:
                usable = radius > 1e-12
                angle = np.arctan2(points[:, 2], horizontal)
            indices, angle = indices[usable], angle[usable]
            if indices.size < 2:
                continue
            separation = np.diff(indices)
            within_gap = separation <= int(max_index_gap)
            delta = np.diff(angle)
            delta = np.arctan2(np.sin(delta), np.cos(delta))
            candidate = np.abs(np.rad2deg(delta[within_gap] /
                                            separation[within_gap]))
            candidate = candidate[np.isfinite(candidate) & (candidate > 1e-9)]
            if candidate.size:
                samples.append(candidate)
        return np.concatenate(samples) if samples else np.empty(0, dtype=np.float64)

    # Columns should primarily advance azimuth; rows should primarily advance
    # elevation. Cross-axis variation is retained as a regularity diagnostic.
    azimuth_deltas = profile_steps(1, profile_rows, "azimuth")
    elevation_deltas = profile_steps(0, profile_columns, "elevation")
    cross_elevation = profile_steps(1, profile_rows, "elevation")
    cross_azimuth = profile_steps(0, profile_columns, "azimuth")

    def statistics(values):
        if values.size == 0:
            return {"count": 0, "median_deg": None, "mad_deg": None,
                    "p90_relative_deviation": None}
        median = float(np.median(values))
        deviations = np.abs(values - median)
        return {"count": int(values.size), "median_deg": median,
                "mad_deg": float(np.median(deviations)),
                "p90_relative_deviation": float(np.quantile(deviations, .90) /
                                                  max(median, 1e-12))}

    az_stats, el_stats = statistics(azimuth_deltas), statistics(elevation_deltas)
    cross_az_stats = statistics(cross_azimuth)
    cross_el_stats = statistics(cross_elevation)
    reasons = []
    for label, stats in (("azimuth", az_stats), ("elevation", el_stats)):
        if stats["count"] < 32:
            reasons.append(f"insufficient {label} profile pairs")
        if stats["median_deg"] is None or stats["median_deg"] < 1e-6:
            reasons.append(f"no measurable {label} increment")
        elif stats["p90_relative_deviation"] > 0.25:
            reasons.append(f"irregular {label} increments")
    if (az_stats["median_deg"] is not None and cross_az_stats["median_deg"] is not None
            and cross_az_stats["median_deg"] > az_stats["median_deg"] * 0.5):
        reasons.append("column axis is not predominantly azimuthal")
    if (el_stats["median_deg"] is not None and cross_el_stats["median_deg"] is not None
            and cross_el_stats["median_deg"] > el_stats["median_deg"] * 0.5):
        reasons.append("row axis is not predominantly elevational")
    accepted = not reasons
    cross_el_ratio = (
        cross_el_stats["median_deg"] / el_stats["median_deg"]
        if (el_stats["median_deg"] is not None and
            cross_el_stats["median_deg"] is not None) else None)
    cross_az_ratio = (
        cross_az_stats["median_deg"] / az_stats["median_deg"]
        if (az_stats["median_deg"] is not None and
            cross_az_stats["median_deg"] is not None) else None)
    high_confidence = accepted and max(
        az_stats["p90_relative_deviation"],
        el_stats["p90_relative_deviation"]) <= 0.05 and max(
            cross_el_ratio or 0.0, cross_az_ratio or 0.0) <= 0.1
    return {
        "method": "bounded_xyz_profile_differences",
        "accepted": accepted,
        "confidence": ("high" if high_confidence else
                       "moderate" if accepted else "low"),
        "reason": None if accepted else "; ".join(reasons),
        "azimuth_step_deg": az_stats["median_deg"] if accepted else None,
        "elevation_step_deg": el_stats["median_deg"] if accepted else None,
        "sample_count": az_stats["count"] + el_stats["count"],
        "profile_count": {"rows": int(profile_rows.size),
                          "columns": int(profile_columns.size)},
        "index_gap_max": int(max_index_gap),
        "azimuth_statistics": az_stats,
        "elevation_statistics": el_stats,
        "cross_axis_statistics": {"azimuth_on_rows": cross_az_stats,
                                  "elevation_on_columns": cross_el_stats},
        "cross_axis_to_primary_median_ratio": {
            "azimuth_on_rows_to_columns": cross_az_ratio,
            "elevation_on_columns_to_rows": cross_el_ratio},
        "elapsed_seconds": time.perf_counter() - started,
    }


def _apply_cartesian_angle_estimate(grid):
    """Attach accepted renderer-only angle estimates and their provenance."""
    result = estimate_cartesian_acquisition_angles(grid)
    grid.e57_acquisition_angle_provenance = {
        "source": "cartesian_xyz_bounded_estimate" if result["accepted"] else "fallback",
        **result,
    }
    if result["accepted"]:
        grid._acquisition_azimuth_step_deg = result["azimuth_step_deg"]
        grid._acquisition_elevation_step_deg = result["elevation_step_deg"]
    return result


def organize_cartesian_records(records, *, row_minimum, row_maximum,
                               column_minimum, column_maximum,
                               coordinate_precision="unknown", invalid_key=None,
                               acquisition_origin=(0.0, 0.0, 0.0)):
    """Map explicit E57 record indices to one dense authoritative XYZ grid.

    Duplicate, missing-index, and out-of-bounds correspondence is rejected.
    Missing grid cells are NaN with ``source_record_mask=False``; present but
    invalid records retain their decoded coordinates and have validity false.
    """
    required = ("cartesianX", "cartesianY", "cartesianZ", "rowIndex", "columnIndex")
    missing = [key for key in required if key not in records]
    if missing:
        raise ValueError(f"organized Cartesian E57 requires fields: {missing}")
    bounds = (row_minimum, row_maximum, column_minimum, column_maximum)
    if any(isinstance(v, bool) or int(v) != v for v in bounds):
        raise ValueError("E57 index bounds must be integers")
    if any(v < 0 or v > 65535 for v in bounds):
        raise ValueError("E57 index bounds exceed pye57's unsigned 16-bit decoder")
    if row_maximum < row_minimum or column_maximum < column_minimum:
        raise ValueError("E57 index bounds are inconsistent")
    names = ("cartesianX", "cartesianY", "cartesianZ", "rowIndex", "columnIndex")
    arrays = [np.asarray(records[k]) for k in names]
    count = len(arrays[0])
    if any(a.ndim != 1 or len(a) != count for a in arrays):
        raise ValueError("E57 record fields must be equal-length vectors")
    rows = int(row_maximum - row_minimum + 1)
    cols = int(column_maximum - column_minimum + 1)
    if rows * cols > _MAX_ORGANIZED_CELLS:
        raise ValueError("E57 organized grid exceeds the 64-million-cell allocation limit")
    if rows * cols > max(_MIN_SPARSE_GRID_CELL_LIMIT, count * _MAX_CELLS_PER_RECORD):
        raise ValueError("E57 declared grid is excessively sparse for its record count")
    for label, index_array in (("rowIndex", arrays[3]), ("columnIndex", arrays[4])):
        if index_array.dtype.kind not in "iu":
            raise TypeError(f"E57 {label} must use an integer representation")
        if index_array.size and (np.any(index_array < 0) or np.any(index_array > 65535)):
            raise ValueError(f"E57 {label} is outside supported [0,65535] decoder range")
    row = arrays[3].astype(np.int64, copy=False) - int(row_minimum)
    col = arrays[4].astype(np.int64, copy=False) - int(column_minimum)
    if np.any((row < 0) | (row >= rows) | (col < 0) | (col >= cols)):
        raise ValueError("E57 record index lies outside declared index bounds")
    linear = row * cols + col
    if np.unique(linear).size != count:
        raise ValueError("duplicate E57 row/column index cannot be organized")

    source64 = np.column_stack([a.astype(np.float64, copy=False) for a in arrays[:3]])
    use32 = coordinate_precision == "single"
    if use32:
        as32 = source64.astype(np.float32)
        if not np.array_equal(as32.astype(np.float64), source64, equal_nan=True):
            use32 = False
    dtype = np.float32 if use32 else np.float64
    xyz = np.full((rows, cols, 3), np.nan, dtype=dtype)
    present = np.zeros((rows, cols), dtype=np.bool_)
    xyz[row, col] = source64.astype(dtype)
    present[row, col] = True
    finite = np.isfinite(xyz).all(axis=2)
    if invalid_key and invalid_key in records:
        state = np.asarray(records[invalid_key])
        if state.shape != (count,):
            raise ValueError("E57 invalid-state field length mismatch")
        state_valid = state == 0
        validity = np.zeros((rows, cols), dtype=np.bool_)
        validity[row, col] = state_valid
        validity &= finite
    else:
        validity = present & finite
    intensity = None
    if "intensity" in records:
        values = np.asarray(records["intensity"])
        if values.shape != (count,):
            raise ValueError("E57 intensity field length mismatch")
        if values.dtype.kind not in "fiu" or values.dtype.kind == "b":
            raise TypeError("E57 intensity must use a supported numeric field")
        values64 = values.astype(np.float64, copy=False)
        if not np.isfinite(values64).all():
            raise ValueError("E57 intensity contains nonfinite values")
        values32 = values64.astype(np.float32)
        if not np.array_equal(values32.astype(np.float64), values64):
            raise ValueError("E57 intensity cannot be represented exactly as float32")
        intensity = np.zeros((rows, cols), dtype=np.float32)
        intensity[row, col] = values32
    rgb = None
    color_keys = ("colorRed", "colorGreen", "colorBlue")
    if all(key in records for key in color_keys):
        rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
        for channel, key in enumerate(color_keys):
            values = np.asarray(records[key])
            if (values.shape != (count,) or values.dtype.kind not in "iu" or
                    np.any((values < 0) | (values > 255))):
                raise ValueError(f"E57 {key} field is malformed")
            rgb[row, col, channel] = values.astype(np.uint8)
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=present,
        row_index_offset=int(row_minimum), column_index_offset=int(column_minimum),
        acquisition_origin=acquisition_origin, unit="m", intensity=intensity,
        rgb=rgb)
    # E57 may carry angular records alongside Cartesian coordinates. Reduce
    # them to separable scan-axis increments without retaining per-point angles.
    explicit_angle_model = False
    if all(key in records for key in ("sphericalAzimuth", "sphericalElevation")):
        azimuth = np.asarray(records["sphericalAzimuth"], dtype=np.float64)
        elevation = np.asarray(records["sphericalElevation"], dtype=np.float64)
        if azimuth.shape == (count,) and elevation.shape == (count,):
            col_count = np.bincount(col, minlength=cols)
            row_count = np.bincount(row, minlength=rows)
            col_angle = np.full(cols, np.nan, dtype=np.float64)
            row_angle = np.full(rows, np.nan, dtype=np.float64)
            col_sin = np.bincount(col, weights=np.sin(azimuth), minlength=cols)
            col_cos = np.bincount(col, weights=np.cos(azimuth), minlength=cols)
            col_angle[col_count > 0] = np.arctan2(
                col_sin[col_count > 0], col_cos[col_count > 0])
            np.divide(np.bincount(row, weights=elevation, minlength=rows), row_count,
                      out=row_angle, where=row_count > 0)
            az_delta = np.diff(col_angle)
            az_step = np.abs(np.arctan2(np.sin(az_delta), np.cos(az_delta)))
            el_step = np.abs(np.diff(row_angle))
            az_step = az_step[np.isfinite(az_step)]
            el_step = el_step[np.isfinite(el_step)]
            if (az_step.size and el_step.size
                    and np.max(np.abs(az_step - np.median(az_step)))
                    <= max(np.median(az_step) * 0.1, 1e-8)
                    and np.max(np.abs(el_step - np.median(el_step)))
                    <= max(np.median(el_step) * 0.1, 1e-8)):
                grid._acquisition_azimuth_step_deg = float(np.rad2deg(np.median(az_step)))
                grid._acquisition_elevation_step_deg = float(np.rad2deg(np.median(el_step)))
                explicit_angle_model = True
                grid.e57_acquisition_angle_provenance = {
                    "source": "explicit_spherical_point_fields",
                    "azimuth_step_deg": grid._acquisition_azimuth_step_deg,
                    "elevation_step_deg": grid._acquisition_elevation_step_deg,
                }
    if not explicit_angle_model:
        _apply_cartesian_angle_estimate(grid)
    return grid


def spherical_to_cartesian(grid):
    """Return a new XYZ-backed grid from spherical data without mutating input."""
    if grid.is_cartesian:
        raise ValueError("spherical_to_cartesian requires a spherical SphereGrid")
    ranges = grid.range_map
    validity = np.asarray(grid.validity, dtype=np.bool_).copy()
    validity &= np.isfinite(ranges) & (ranges >= 0.0)
    xyz = np.full((grid.h, grid.w, 3), np.nan, dtype=np.float32)
    for rows, columns, points, _ in grid.iter_xyz_blocks(block_size=65536):
        local_rows = rows - grid.row_index_offset
        local_columns = columns - grid.column_index_offset
        local_ranges = ranges[local_rows, local_columns]
        keep = np.isfinite(local_ranges) & (local_ranges >= 0.0)
        keep &= np.isfinite(points).all(axis=1)
        xyz[local_rows[keep], local_columns[keep]] = points[keep]
    result = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, row_index_offset=grid.row_index_offset,
        column_index_offset=grid.column_index_offset,
        acquisition_origin=grid.acquisition_origin,
        local_coordinate_system=grid.local_coordinate_system,
        intensity=grid.intensity, rgb=grid.rgb, unit=grid.unit)
    # Preserve the source scanner model as renderer-only metadata. These
    # increments use the same max-angle circular footprint as spherical data.
    azimuth_angles = np.asarray(
        grid._az_per_col if grid._az_per_col is not None else
        np.linspace(grid.azimuth_range[0], grid.azimuth_range[1], grid.w,
                    endpoint=False), dtype=np.float64)
    azimuth_steps = np.abs(np.arctan2(
        np.sin(np.deg2rad(np.diff(azimuth_angles))),
        np.cos(np.deg2rad(np.diff(azimuth_angles))))) * (180.0 / np.pi)
    elevation_steps = np.abs(np.diff(np.asarray(
        grid._el_per_row if grid._el_per_row is not None else
        np.linspace(grid.elevation_range[0], grid.elevation_range[1], grid.h,
                    endpoint=False), dtype=np.float64)))
    azimuth_step = (float(np.nanmedian(azimuth_steps)) if azimuth_steps.size else
                    float(abs(grid.d_azimuth)))
    elevation_step = (float(np.nanmedian(elevation_steps)) if elevation_steps.size else
                      float(abs(grid.d_elevation)))
    azimuth_regular = (not azimuth_steps.size or np.nanmax(np.abs(
        azimuth_steps - azimuth_step)) <= max(azimuth_step * 0.1, 1e-8))
    elevation_regular = (not elevation_steps.size or np.nanmax(np.abs(
        elevation_steps - elevation_step)) <= max(elevation_step * 0.1, 1e-8))
    if azimuth_regular and elevation_regular:
        result._acquisition_azimuth_step_deg = azimuth_step
        result._acquisition_elevation_step_deg = elevation_step
    for attribute in ("e57_pose_matrix", "pose_matrix"):
        if hasattr(grid, attribute):
            setattr(result, attribute, np.array(getattr(grid, attribute), copy=True))
    return result


def _validate_export_pose(pose):
    """Accept only finite proper rigid homogeneous transforms for E57 pose."""
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("E57 pose must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], (0., 0., 0., 1.), rtol=0.0,
                       atol=_POSE_HOMOGENEOUS_TOLERANCE):
        raise ValueError("E57 pose must have a valid homogeneous last row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0,
                       atol=_POSE_ORTHONORMAL_TOLERANCE):
        raise ValueError("E57 pose rotation must be orthonormal without scale or shear")
    determinant = float(np.linalg.det(rotation))
    if determinant <= 0.0 or abs(determinant - 1.0) > _POSE_ORTHONORMAL_TOLERANCE:
        raise ValueError("E57 pose rotation must be proper with positive unit determinant")
    return matrix


def export_cartesian_scans(grids, path):
    """Write supported spherical/Cartesian grids to E57 atomically.

    Invalid finite samples in imported grids are emitted with
    ``cartesianInvalidState=1``; absent cells are omitted. For programmatic
    grids without source-record metadata, only valid cells are emitted.
    """
    grids = list(grids)
    if not grids:
        raise ValueError("at least one SphereGrid is required")
    scans = []
    for source_grid in grids:
        if (getattr(source_grid, "e57_color_provenance", {}).get("source")
                == "associated_external_jpeg"):
            raise ValueError(
                "E57 export cannot encode associated-image colors as original point-record RGB")
        if np.any(source_grid.acquisition_origin != 0.0):
            raise ValueError("E57 export cannot represent nonzero acquisition_origin metadata")
        grid = spherical_to_cartesian(source_grid) if not source_grid.is_cartesian else source_grid
        if grid.unit != "m":
            raise ValueError("E57 export requires scan geometry in metres")
        record_mask = grid.source_record_mask
        record_mask = (np.asarray(record_mask, dtype=np.bool_) if record_mask is not None
                       else np.asarray(grid.validity, dtype=np.bool_))
        rows, cols = np.nonzero(record_mask)
        xyz = np.asarray(grid.cartesian_xyz[rows, cols])
        if not len(xyz):
            raise ValueError("cannot export an empty E57 scan")
        if not np.isfinite(xyz).all():
            raise ValueError("E57 cannot represent nonfinite coordinates")
        source_rows = rows.astype(np.int64) + int(grid.row_index_offset)
        source_cols = cols.astype(np.int64) + int(grid.column_index_offset)
        declared_rows = (int(grid.row_index_offset), int(grid.row_index_offset + grid.h - 1))
        declared_cols = (int(grid.column_index_offset), int(grid.column_index_offset + grid.w - 1))
        if (source_rows.min() < 0 or source_cols.min() < 0 or
                source_rows.max() > 65535 or source_cols.max() > 65535 or
                declared_rows[0] < 0 or declared_cols[0] < 0 or
                declared_rows[1] > 65535 or declared_cols[1] > 65535):
            raise ValueError("E57 row/column index is outside supported [0,65535] range")
        valid = np.asarray(grid.validity[rows, cols], dtype=np.bool_)
        intensity = None
        if grid.intensity is not None:
            if grid.intensity.shape != grid.shape:
                raise ValueError("between-point intensity is unsupported for E57 export")
            intensity = np.asarray(grid.intensity[rows, cols], dtype=np.float32)
        rgb = None
        if grid.rgb is not None:
            if grid.rgb.shape != (grid.h, grid.w, 3):
                raise ValueError("between-point RGB is unsupported for E57 export")
            rgb = np.asarray(grid.rgb[rows, cols], dtype=np.uint8)
        pose = _validate_export_pose(getattr(grid, "e57_pose_matrix",
                                             getattr(grid, "pose_matrix", np.eye(4))))
        scans.append({"name": str(getattr(grid, "label", "SphereGrid")),
                      "xyz": xyz, "row": source_rows, "column": source_cols,
                      "valid": valid, "intensity": intensity, "rgb": rgb,
                      "pose": pose,
                      "index_bounds": [int(grid.row_index_offset),
                                       int(grid.row_index_offset + grid.h - 1),
                                       int(grid.column_index_offset),
                                       int(grid.column_index_offset + grid.w - 1)]})

    target = os.path.abspath(os.fspath(path))
    target_dir = os.path.dirname(target) or os.curdir
    if not os.path.isdir(target_dir):
        raise FileNotFoundError(target_dir)
    writer = os.path.join(os.path.dirname(__file__), "_e57_cartesian_writer.py")
    with tempfile.TemporaryDirectory(prefix="pydpvision-e57-export-") as temp_dir:
        payload_path = os.path.join(temp_dir, "scans.npz")
        arrays = {"metadata": np.asarray(json.dumps([
            {"name": s["name"], "pose": s["pose"].tolist(),
             "index_bounds": s["index_bounds"]} for s in scans]))}
        for i, scan in enumerate(scans):
            prefix = f"scan_{i}_"
            arrays[prefix + "xyz"] = scan["xyz"]
            arrays[prefix + "row"] = scan["row"]
            arrays[prefix + "column"] = scan["column"]
            arrays[prefix + "valid"] = scan["valid"]
            if scan["intensity"] is not None:
                arrays[prefix + "intensity"] = scan["intensity"]
            if scan["rgb"] is not None:
                arrays[prefix + "rgb"] = scan["rgb"]
        np.savez(payload_path, **arrays)
        fd, staged_path = tempfile.mkstemp(prefix=".e57-stage-", suffix=".e57",
                                           dir=target_dir)
        os.close(fd)
        os.unlink(staged_path)
        try:
            result = subprocess.run([sys.executable, writer, payload_path, staged_path],
                                    capture_output=True, text=True, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip()
                                   or "E57 export worker failed")
            if not os.path.isfile(staged_path) or os.path.getsize(staged_path) == 0:
                raise RuntimeError("E57 export worker did not produce an output file")
            os.replace(staged_path, target)
        finally:
            if os.path.exists(staged_path):
                os.unlink(staged_path)
    return target


def import_cartesian_scan_reference(path, scan_index=0):
    """Import one explicitly indexed Cartesian E57 scan as a SphereGrid.

    This programmatic API does not change ``ParserE57`` GUI defaults. Only
    cartesian coordinate scans with explicit row/column fields and consistent
    unique indices are supported. Spherical-only sources are rejected rather
    than reconstructed and mislabeled as original Cartesian data.
    """
    metadata = _xml_metadata(path, scan_index)
    encoding = metadata["coordinate_fields"]
    if not all(name in encoding for name in ("cartesianX", "cartesianY", "cartesianZ")):
        raise NotImplementedError("spherical-only E57 scan has no source Cartesian coordinates")
    worker = os.path.join(os.path.dirname(__file__), "_e57_cartesian_worker.py")
    with tempfile.TemporaryDirectory(prefix="pydpvision-e57-cartesian-") as temp_dir:
        result = subprocess.run([sys.executable, worker, os.fspath(path),
                                 str(int(scan_index)), temp_dir],
                               capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip()
                               or f"E57 worker exited with {result.returncode}")
        with open(os.path.join(temp_dir, "metadata.json"), "r", encoding="utf-8") as stream:
            worker_meta = json.load(stream)
        def load_array(name):
            filename = os.path.join(temp_dir, name + ".npy")
            return np.load(filename, mmap_mode="r", allow_pickle=False) if os.path.exists(filename) else None
        intensity = load_array("intensity")
        rgb = load_array("rgb")
        if intensity is not None:
            intensity = np.array(intensity, copy=True)
        if rgb is not None:
            rgb = np.array(rgb, copy=True)
        grid = SphereGrid.from_cartesian_xyz(
            load_array("xyz"), validity=load_array("validity"),
            source_record_mask=load_array("source_record_mask"),
            row_index_offset=worker_meta["row_min"],
            column_index_offset=worker_meta["column_min"],
            intensity=intensity, rgb=rgb, unit="m")
        grid.label = metadata["scan_name"] or worker_meta["scan_name"] or f"Scan {scan_index}"
        grid.e57_source_metadata = metadata
        grid.e57_scan_index = scan_index
        grid.e57_pose_matrix = np.asarray(worker_meta["pose_matrix"], dtype=np.float64)
        _apply_cartesian_angle_estimate(grid)
        grid.e57_import_measurements = {
            "worker_elapsed_seconds": worker_meta["worker_elapsed_seconds"],
            "worker_peak_working_set_bytes": worker_meta["worker_peak_working_set_bytes"],
            "source_record_count": worker_meta["record_count"],
            "source_valid_count": worker_meta["valid_count"],
            "selected_dtype": worker_meta["selected_dtype"],
            "index_decoder_dtypes": worker_meta["index_decoder_dtypes"],
        }
    return grid


def import_cartesian_scan(path, scan_index=0, *, disk_backed=False,
                          buffer_capacity=65536, progress_callback=None,
                          is_running=None, operation_id=None,
                          phase_callback=None):
    """Faithfully import an E57 scan without applying external color images."""
    return _import_cartesian_scan_impl(
        path, scan_index, disk_backed=disk_backed,
        buffer_capacity=buffer_capacity, progress_callback=progress_callback,
        is_running=is_running, operation_id=operation_id,
        phase_callback=phase_callback, use_associated_color_image=False)


def import_cartesian_scan_gui(path, scan_index=0, *, disk_backed=False,
                              buffer_capacity=65536, progress_callback=None,
                              is_running=None, operation_id=None,
                              phase_callback=None,
                              use_associated_color_image=True):
    """GUI-only Cartesian import with optional legacy JPEG sidecar colors."""
    return _import_cartesian_scan_impl(
        path, scan_index, disk_backed=disk_backed,
        buffer_capacity=buffer_capacity, progress_callback=progress_callback,
        is_running=is_running, operation_id=operation_id,
        phase_callback=phase_callback,
        use_associated_color_image=use_associated_color_image)


def _import_cartesian_scan_impl(path, scan_index=0, *, disk_backed=False,
                                buffer_capacity=65536, progress_callback=None,
                                is_running=None, operation_id=None,
                                phase_callback=None,
                                use_associated_color_image=False):
    """Import an explicitly indexed Cartesian E57 scan with bounded decoding.

    Existing calls return resident arrays. Set ``disk_backed=True`` to retain
    read-only temporary NPY mappings owned by the returned grid. The optional
    sidecar flag is reserved for GUI imports; its default preserves source RGB.
    """
    if isinstance(buffer_capacity, bool) or int(buffer_capacity) != buffer_capacity:
        raise ValueError("buffer_capacity must be a positive integer")
    buffer_capacity = int(buffer_capacity)
    if buffer_capacity <= 0:
        raise ValueError("buffer_capacity must be a positive integer")
    from ..performance import PerformanceTrace, log_event
    if operation_id is None:
        trace = PerformanceTrace(source=os.fspath(path), mode=(
            "disk" if disk_backed else "resident"))
        operation_id = trace.operation_id
        trace.event("IMPORT_BEGIN", scan_index=int(scan_index))
    else:
        trace = None
    metadata = _xml_metadata(path, scan_index)
    log_event(operation_id, "SOURCE_METADATA_READY", scan_index=int(scan_index),
              source=os.path.abspath(os.fspath(path)),
              scan_name=metadata.get("scan_name"),
              point_count=metadata.get("point_count"), mode=(
                  "cartesian_disk" if disk_backed else "cartesian_resident"))
    if trace is not None:
        trace.event("METADATA_READY", scan_index=int(scan_index),
                    scan_name=metadata["scan_name"])
    encoding = metadata["coordinate_fields"]
    if not all(name in encoding for name in ("cartesianX", "cartesianY", "cartesianZ")):
        raise NotImplementedError("spherical-only E57 scan has no source Cartesian coordinates")
    worker = os.path.join(os.path.dirname(__file__), "_e57_cartesian_bounded_worker.py")
    output = tempfile.mkdtemp(prefix="pydpvision-e57-bounded-")
    try:
        import_started = time.perf_counter()
        worker_started = time.perf_counter()
        command = [sys.executable, worker, os.fspath(path),
                   str(int(scan_index)), output, str(buffer_capacity),
                   operation_id]
        if progress_callback is None and is_running is None:
            # Keep the established programmatic execution seam stable.
            result = subprocess.run(command, capture_output=True, text=True,
                                    encoding="utf-8")
            worker_wait_seconds = time.perf_counter() - worker_started
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip()
                                   or f"bounded E57 worker exited with {result.returncode}")
        else:
            if is_running is not None and not is_running():
                raise InterruptedError("bounded E57 import cancelled before worker startup")
            process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True,
                                       encoding="utf-8", bufsize=1)
            stdout_lines, stderr_lines = [], []
            def drain(stream, destination, parse_progress=False):
                for line in stream:
                    line = line.rstrip()
                    destination.append(line)
                    if parse_progress and line.startswith("PERF:"):
                        try:
                            _prefix, event, worker_operation = line.split(":", 2)
                            if ((progress_callback is not None or phase_callback is not None)
                                    and logging.getLogger("dpVision.performance").isEnabledFor(
                                        logging.DEBUG)):
                                log_event(worker_operation or operation_id,
                                          "WORKER_EVENT_RECEIVED",
                                          worker_event=event, scan_index=int(scan_index),
                                          process="worker",
                                          timestamp=time.perf_counter())
                            if phase_callback is not None and event == "STORAGE_PREPARATION_BEGIN":
                                phase_callback("Preparing mapped storage")
                            if phase_callback is not None and event == "DECODING_COMPLETE":
                                phase_callback("Decoder complete; flushing and publishing storage")
                            elif phase_callback is not None and event == "STORAGE_READY":
                                phase_callback("Storage published; " + (
                                    "opening read-only mappings" if disk_backed else
                                    "mapping and materializing resident arrays"))
                        except (ValueError, TypeError):
                            pass
                    elif parse_progress and line.startswith("PROGRESS:") and progress_callback:
                        try:
                            _tag, decoded, total = line.split(":", 2)
                            if logging.getLogger("dpVision.performance").isEnabledFor(
                                    logging.DEBUG):
                                log_event(operation_id, "RECORDS_DECODED",
                                          scan_index=int(scan_index),
                                          decoded_records=int(decoded),
                                          total_records=int(total),
                                          process="bounded-decoder")
                            progress_callback(int(decoded), int(total))
                        except (ValueError, TypeError):
                            pass
            out_thread = threading.Thread(target=drain, args=(process.stdout, stdout_lines, True), daemon=True)
            err_thread = threading.Thread(target=drain, args=(process.stderr, stderr_lines), daemon=True)
            out_thread.start()
            err_thread.start()
            while process.poll() is None:
                if is_running is not None and not is_running():
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    break
                time.sleep(0.05)
            out_thread.join()
            err_thread.join()
            worker_wait_seconds = time.perf_counter() - worker_started
            if is_running is not None and not is_running():
                raise InterruptedError("bounded E57 import cancelled")
            if process.returncode:
                detail = "\n".join(stderr_lines or stdout_lines)
                raise RuntimeError(detail or f"bounded E57 worker exited with {process.returncode}")
        with open(os.path.join(output, "worker-metadata.json"), "r",
                  encoding="utf-8") as stream:
            worker_meta = json.load(stream)
        log_event(operation_id, "RECORD_DECODING_AND_STORAGE_COMPLETE",
                  scan_index=int(scan_index),
                  source_records=int(worker_meta["record_count"]),
                  worker_phase_seconds=worker_meta["phase_seconds"],
                  worker_process_id=worker_meta.get("worker_process_id"),
                  storage_representation="disk-backed" if disk_backed else "resident")
        color_rgb = None
        color_provenance = {
            "source": "embedded_e57_point_rgb" if all(
                key in metadata["fields"] for key in
                ("colorRed", "colorGreen", "colorBlue")) else "none",
            "mapping_policy": "source_record_indices"}
        external_image_applied = False
        if use_associated_color_image:
            if phase_callback is not None:
                phase_callback("Looking up and decoding associated color image")
            image_started = time.perf_counter()
            from .e57_color_image import load_associated_color_jpeg
            color_rgb, sidecar_info = load_associated_color_jpeg(
                path, scan_index, worker_meta["rows"], worker_meta["columns"])
            log_event(operation_id, "ASSOCIATED_IMAGE_LOOKUP_DECODE_COMPLETE",
                      scan_index=int(scan_index),
                      image_seconds=time.perf_counter() - image_started,
                      color_source=sidecar_info.get("source"),
                      filename=sidecar_info.get("filename"),
                      layout=sidecar_info.get("layout"),
                      decoded=bool(color_rgb is not None))
            if color_rgb is not None:
                color_provenance = sidecar_info
                color_provenance["embedded_point_rgb_present"] = all(
                    key in metadata["fields"] for key in
                    ("colorRed", "colorGreen", "colorBlue"))
                color_provenance["embedded_point_rgb_retained"] = False
                _publish_associated_rgb(output, color_rgb)
                external_image_applied = True
                del color_rgb
            elif sidecar_info.get("errors"):
                color_provenance["image_errors"] = sidecar_info["errors"]
        _validate_bounded_worker_metadata(worker_meta, metadata)
        if disk_backed:
            if phase_callback is not None:
                phase_callback("Opening read-only mappings")
            mapping_started = time.perf_counter()
            grid = SphereGrid._from_temporary_cartesian_npy(output, unit="m")
            # From here the grid owns the temporary mappings and their directory.
            output = None
            if external_image_applied:
                _validate_bounded_storage_metadata(
                    grid._storage.manifest, worker_meta, metadata,
                    grid.cartesian_xyz.dtype, allow_external_rgb=True)
            else:
                _validate_bounded_storage_metadata(
                    grid._storage.manifest, worker_meta, metadata,
                    grid.cartesian_xyz.dtype)
            parent_mapping_seconds = time.perf_counter() - mapping_started
            materialization_seconds = 0.0
        else:
            if phase_callback is not None:
                phase_callback("Mapping and materializing resident arrays")
            materialize_started = time.perf_counter()
            from dpVision.cartesianStorage import CartesianGridStorage
            storage = CartesianGridStorage.open(output, temporary=False)
            try:
                if external_image_applied:
                    _validate_bounded_storage_metadata(
                        storage.manifest, worker_meta, metadata,
                        storage.arrays["xyz"].dtype, allow_external_rgb=True)
                else:
                    _validate_bounded_storage_metadata(
                        storage.manifest, worker_meta, metadata,
                        storage.arrays["xyz"].dtype)
                # Display attributes are retained by reference, so detach them
                # before the temporary source mappings are closed.
                intensity = (None if storage.arrays["intensity"] is None else
                             np.array(storage.arrays["intensity"], dtype=np.float32, copy=True))
                rgb = (None if storage.arrays["rgb"] is None else
                       np.array(storage.arrays["rgb"], dtype=np.uint8, copy=True))
                grid = SphereGrid.from_cartesian_xyz(
                    storage.arrays["xyz"], validity=storage.arrays["validity"],
                    source_record_mask=storage.arrays["source_record_mask"],
                    row_index_offset=worker_meta["row_min"],
                    column_index_offset=worker_meta["column_min"],
                    intensity=intensity, rgb=rgb, unit="m")
            finally:
                storage._close_for_materialization()
            _remove_temporary_directory(output)
            output = None
            parent_mapping_seconds = 0.0
            materialization_seconds = time.perf_counter() - materialize_started
        grid.label = metadata["scan_name"] or worker_meta["scan_name"] or f"Scan {scan_index}"
        grid.e57_source_metadata = metadata
        grid.e57_scan_index = scan_index
        grid.e57_pose_matrix = np.asarray(worker_meta["pose_matrix"], dtype=np.float64)
        grid.e57_import_measurements = {
            "worker_elapsed_seconds": worker_meta["worker_elapsed_seconds"],
            "worker_peak_working_set_bytes": worker_meta["worker_peak_working_set_bytes"],
            "source_record_count": worker_meta["record_count"],
            "source_valid_count": worker_meta["valid_count"],
            "selected_dtype": worker_meta["selected_dtype"],
            "index_decoder_dtypes": worker_meta["index_decoder_dtypes"],
            "buffer_capacity": buffer_capacity,
            "block_count": worker_meta["block_count"],
            "disk_backed": bool(disk_backed),
            "worker_wait_seconds": worker_wait_seconds,
            "parent_mapping_seconds": parent_mapping_seconds,
            "resident_materialization_seconds": materialization_seconds,
            "total_api_seconds": time.perf_counter() - import_started,
            "worker_phase_seconds": worker_meta["phase_seconds"],
        }
        grid.e57_color_provenance = color_provenance
        grid.e57_source_path = os.path.abspath(os.fspath(path))
        if (grid._acquisition_azimuth_step_deg is None or
                grid._acquisition_elevation_step_deg is None):
            angle_estimate = _apply_cartesian_angle_estimate(grid)
            log_event(operation_id, "ACQUISITION_ANGLE_ESTIMATE",
                      scan_index=int(scan_index), **angle_estimate)
        grid.e57_original_point_rgb_present = all(
            key in metadata["fields"] for key in
            ("colorRed", "colorGreen", "colorBlue"))
        _log_rgb_statistics(grid.rgb, color_provenance, operation_id=operation_id,
                            enabled=logging.getLogger("dpVision.performance").isEnabledFor(
                                logging.DEBUG), path=os.path.abspath(os.fspath(path)))
        from ..performance import register_object_operation
        register_object_operation(grid, operation_id)
        if disk_backed:
            log_event(operation_id, "PARENT_MAPPING_COMPLETE",
                      scan_index=int(scan_index),
                      parent_mapping_seconds=parent_mapping_seconds,
                      storage_representation="disk-backed")
        else:
            log_event(operation_id, "RESIDENT_MATERIALIZATION_COMPLETE",
                      scan_index=int(scan_index),
                      resident_materialization_seconds=materialization_seconds,
                      storage_representation="resident")
        payload_bytes = int(grid.cartesian_xyz.nbytes + grid.validity.nbytes
                            + grid.source_record_mask.nbytes)
        if grid.intensity is not None:
            payload_bytes += int(grid.intensity.nbytes)
        if grid.rgb is not None:
            payload_bytes += int(grid.rgb.nbytes)
        log_event(operation_id, "SCAN_WORKER_COMPLETE", scan_index=int(scan_index),
                  grid_shape=grid.shape, source_records=worker_meta["record_count"],
                  valid_records=worker_meta["valid_count"],
                  coordinate_dtype=grid.cartesian_xyz.dtype.name,
                  scientific_array_payload_bytes=payload_bytes,
                  storage_mode="disk" if disk_backed else "resident",
                  worker_phase_seconds=worker_meta["phase_seconds"])
        return grid
    except BaseException:
        if output is not None:
            _remove_temporary_directory(output)
        raise


def _validate_bounded_worker_metadata(worker_meta, source_metadata):
    """Reject incomplete bounded-worker output before opening its arrays."""
    required = {"scan_name", "rows", "columns", "row_min", "column_min",
                "record_count", "valid_count", "selected_dtype", "coordinate_fields",
                "index_decoder_dtypes", "pose_matrix", "block_count",
                "worker_elapsed_seconds", "worker_peak_working_set_bytes", "phase_seconds"}
    if not isinstance(worker_meta, dict) or not required.issubset(worker_meta):
        raise ValueError("bounded E57 worker metadata is incomplete")
    for key in ("rows", "columns", "record_count", "valid_count", "block_count"):
        if type(worker_meta[key]) is not int or worker_meta[key] < 0:
            raise ValueError(f"bounded E57 worker {key} must be a non-negative integer")
    peak_working_set = worker_meta["worker_peak_working_set_bytes"]
    if (peak_working_set is not None
            and (type(peak_working_set) is not int or peak_working_set < 0)):
        raise ValueError("bounded E57 worker peak working set must be None or a non-negative integer")
    for key in ("row_min", "column_min"):
        if type(worker_meta[key]) is not int:
            raise ValueError(f"bounded E57 worker {key} must be an integer")
    if worker_meta["rows"] <= 0 or worker_meta["columns"] <= 0:
        raise ValueError("bounded E57 worker dimensions must be positive")
    if worker_meta["valid_count"] > worker_meta["record_count"]:
        raise ValueError("bounded E57 worker valid count exceeds record count")
    if worker_meta["selected_dtype"] not in ("float32", "float64"):
        raise ValueError("bounded E57 worker selected dtype is unsupported")
    coordinate_fields = worker_meta["coordinate_fields"]
    if (not isinstance(coordinate_fields, list) or len(coordinate_fields) != 3
            or any(value not in ("E57_SINGLE", "E57_DOUBLE", "SCALED")
                   for value in coordinate_fields)):
        raise ValueError("bounded E57 worker coordinate descriptors are invalid")
    expected_dtype = "float32" if set(coordinate_fields) == {"E57_SINGLE"} else "float64"
    if worker_meta["selected_dtype"] != expected_dtype:
        raise ValueError("bounded E57 worker coordinate dtype conflicts with its descriptors")
    if worker_meta["index_decoder_dtypes"] != {"rowIndex": "uint16",
                                                "columnIndex": "uint16"}:
        raise ValueError("bounded E57 worker index descriptors are invalid")
    if worker_meta["record_count"] > worker_meta["rows"] * worker_meta["columns"]:
        raise ValueError("bounded E57 worker record count exceeds grid dimensions")
    elapsed = worker_meta["worker_elapsed_seconds"]
    if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
            or not np.isfinite(elapsed) or elapsed < 0):
        raise ValueError("bounded E57 worker elapsed time is invalid")
    pose = np.asarray(worker_meta["pose_matrix"], dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("bounded E57 worker pose matrix is invalid")
    phases = worker_meta["phase_seconds"]
    if (not isinstance(phases, dict)
            or any(not isinstance(key, str) or isinstance(value, bool)
                   or not isinstance(value, (int, float)) or not np.isfinite(value)
                   or value < 0 for key, value in phases.items())):
        raise ValueError("bounded E57 worker phase timings are invalid")
    if not isinstance(worker_meta["scan_name"], str):
        raise ValueError("bounded E57 worker scan name is invalid")
    source_bounds = source_metadata["index_bounds"]
    if source_bounds is not None:
        expected_shape = (source_bounds["rowMaximum"] - source_bounds["rowMinimum"] + 1,
                          source_bounds["columnMaximum"] - source_bounds["columnMinimum"] + 1)
        if ((worker_meta["row_min"], worker_meta["column_min"])
                != (source_bounds["rowMinimum"], source_bounds["columnMinimum"])
                or (worker_meta["rows"], worker_meta["columns"]) != expected_shape):
            raise ValueError("bounded E57 worker dimensions conflict with source index bounds")


def _publish_associated_rgb(directory, rgb):
    """Publish an external RGB NPY and manifest update without touching XYZ."""
    manifest_path = os.path.join(directory, "spheregrid-storage.json")
    with open(manifest_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    shape = tuple(rgb.shape)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("associated color image must decode to uint8 RGB")
    expected = tuple(manifest["shape"])
    if shape not in (expected + (3,),
                     (max(0, expected[0] - 1), max(0, expected[1] - 1), 3)):
        raise ValueError("associated image shape does not match point or between-point layout")
    filename = "rgb.npy"
    temporary_data = os.path.join(directory, "rgb_associated.tmp")
    output = np.lib.format.open_memmap(temporary_data, mode="w+",
                                      dtype=np.uint8, shape=shape)
    try:
        for row in range(shape[0]):
            output[row:row + 1] = rgb[row:row + 1]
        output.flush()
    finally:
        output._mmap.close()
    os.replace(temporary_data, os.path.join(directory, filename))
    if manifest["arrays"].get("rgb") is None:
        manifest["arrays"]["rgb"] = filename
        temporary_manifest = manifest_path + ".tmp"
        try:
            with open(temporary_manifest, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(manifest, stream, allow_nan=False)
                stream.write("\n")
            os.replace(temporary_manifest, manifest_path)
        finally:
            if os.path.exists(temporary_manifest):
                os.unlink(temporary_manifest)


def _log_rgb_statistics(rgb, provenance, *, operation_id, enabled, path):
    """Log RGB source selection and optional bounded-block channel statistics."""
    from ..performance import log_event
    event = {"source": provenance.get("source", "unknown"),
             "rgb_shape": None if rgb is None else tuple(rgb.shape),
             "rgb_dtype": None if rgb is None else str(rgb.dtype),
             "filename": provenance.get("filename"), "source_path": path,
             "image_dimensions": provenance.get("source_dimensions"),
             "image_layout": provenance.get("layout"),
             "mapping_policy": provenance.get("mapping_policy"),
             "image_errors": provenance.get("image_errors", []),
             "embedded_point_rgb_present": provenance.get(
                 "embedded_point_rgb_present")}
    print("[E57] COLOR_SOURCE " + json.dumps(event, sort_keys=True), flush=True)
    if enabled and rgb is not None:
        low = np.full(3, 255, dtype=np.uint8)
        high = np.zeros(3, dtype=np.uint8)
        chromatic = total = 0
        for start in range(0, rgb.shape[0], 256):
            samples = np.asarray(rgb[start:start + 256]).reshape(-1, 3)
            if not len(samples):
                continue
            low = np.minimum(low, samples.min(axis=0))
            high = np.maximum(high, samples.max(axis=0))
            chromatic += int(np.count_nonzero(np.logical_or(
                samples[:, 0] != samples[:, 1], samples[:, 0] != samples[:, 2])))
            total += len(samples)
        event.update({"minimum": low.astype(int).tolist() if total else None,
                      "maximum": high.astype(int).tolist() if total else None,
                      "chromatic_samples": chromatic, "sample_count": total})
    log_payload = dict(event)
    log_payload["color_source"] = log_payload.pop("source")
    log_event(operation_id, "COLOR_SOURCE", **log_payload)


def _validate_bounded_storage_metadata(manifest, worker_meta, source_metadata,
                                       xyz_dtype, allow_external_rgb=False):
    metadata = manifest["metadata"]
    arrays = manifest["arrays"]
    if (manifest["shape"] != [worker_meta["rows"], worker_meta["columns"]]
            or metadata.get("row_index_offset") != worker_meta["row_min"]
            or metadata.get("column_index_offset") != worker_meta["column_min"]
            or metadata.get("unit") != "m"
            or arrays.get("source_record_mask") != "source_record_mask.npy"):
        raise ValueError("bounded E57 storage metadata conflicts with worker metadata")
    if np.dtype(xyz_dtype).name != worker_meta["selected_dtype"]:
        raise ValueError("bounded E57 XYZ storage dtype conflicts with worker metadata")
    origin = metadata.get("acquisition_origin")
    if (not isinstance(origin, (list, tuple)) or len(origin) != 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not np.isfinite(value) or value != 0 for value in origin)
            or metadata.get("local_coordinate_system") != "scan-local"):
        raise ValueError("bounded E57 storage must preserve scan-local zero-origin semantics")
    source_fields = source_metadata["fields"]
    has_rgb = all(name in source_fields for name in
                  ("colorRed", "colorGreen", "colorBlue"))
    if ((arrays.get("intensity") is not None) != ("intensity" in source_fields)
            or ((arrays.get("rgb") is not None) != has_rgb
                and not (allow_external_rgb and arrays.get("rgb") is not None))):
        raise ValueError("bounded E57 storage channels conflict with source metadata")
