"""End-to-end E57 RGB correspondence checks across production import routes."""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pye57

from dpVision.parsers.e57_geometry import import_cartesian_scan_reference
from dpVision.parsers import parserE57 as parser_e57
from dpVision.parsers.parserE57 import E57LoaderWorker, _iter_sphere_grids
from dpVision.performance import PerformanceTrace


def _fixture_generator():
    script = Path(__file__).parents[2] / "tests" / "fixtures" / "e57_color_fixture.py"
    spec = importlib.util.spec_from_file_location("r03_e57_color_fixture", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _worker_import(path, mode):
    worker = E57LoaderWorker(str(path), mode)
    emitted, failed = [], []
    worker.loadingFinished.connect(emitted.append)
    worker.errorOccurred.connect(failed.append)
    worker._is_running = True
    worker._run_cartesian(PerformanceTrace(source=str(path), mode=mode))
    assert not failed
    assert len(emitted) == 1
    return next(_iter_sphere_grids(emitted[0]))


def _grid_rgb_by_source_index(grid, row, column):
    rgb = grid.rgb
    assert rgb is not None
    local_row = row - int(getattr(grid, "row_index_offset", 0))
    local_column = column - int(getattr(grid, "column_index_offset", 0))
    return rgb[local_row, local_column]


def test_e57_point_rgb_matches_independent_expectations_in_all_import_paths(
        tmp_path, capsys, monkeypatch):
    fixture = _fixture_generator()
    source = tmp_path / "r03-point-rgb-chart.e57"
    expectation = fixture.write_fixture(source)
    assert [path.name for path in tmp_path.iterdir()] == [source.name]

    height, width = expectation["shape"]
    rows = np.repeat(np.arange(expectation["row_index_offset"],
                               expectation["row_index_offset"] + height), width)
    columns = np.tile(np.arange(expectation["column_index_offset"],
                                expectation["column_index_offset"] + width), height)
    expected_rgb = np.asarray(expectation["rgb_by_column"], dtype=np.uint8)[
        (columns - expectation["column_index_offset"]) % 3]
    expected_valid = np.ones(rows.shape, dtype=bool)
    expected_valid[0] = False

    # Read source point fields independently and match by the declared E57 indices.
    with pye57.E57(str(source)) as e57:
        raw = e57.read_scan_raw(0, ignore_unsupported_fields=True)
        assert np.array_equal(raw["rowIndex"], rows)
        assert np.array_equal(raw["columnIndex"], columns)
        raw_rgb = np.column_stack((raw["colorRed"], raw["colorGreen"],
                                   raw["colorBlue"]))
        assert np.array_equal(raw_rgb, expected_rgb)
        assert np.array_equal(raw["cartesianInvalidState"] == 0, expected_valid)

        legacy_records = e57.read_scan(
            0, colors=True, row_column=True, transform=False)
        assert len(legacy_records["rowIndex"]) == int(expected_valid.sum())
        legacy_keys = (legacy_records["rowIndex"].astype(np.int64) << 16)
        legacy_keys |= legacy_records["columnIndex"].astype(np.int64)
        expected_keys = (rows[expected_valid].astype(np.int64) << 16)
        expected_keys |= columns[expected_valid].astype(np.int64)
        assert np.array_equal(np.sort(legacy_keys), np.sort(expected_keys))
        legacy_colors = np.column_stack((legacy_records["colorRed"],
                                         legacy_records["colorGreen"],
                                         legacy_records["colorBlue"]))
        by_key = {int(key): color for key, color in zip(legacy_keys, legacy_colors)}
        for key, color in zip(expected_keys, expected_rgb[expected_valid]):
            assert np.array_equal(by_key[int(key)], color)

    # The legacy production GUI route runs its isolated subprocess with this
    # directory containing only the E57 file: no color sidecar can participate.
    trace_instances = []

    class _Trace:
        def __init__(self, **_kwargs):
            self.operation_id = "r03-test-operation"
            self.enabled = False
            self.events = []
            trace_instances.append(self)

        def event(self, name, **details):
            self.events.append((name, details))

    monkeypatch.setattr(parser_e57, "PerformanceTrace", _Trace)
    legacy_worker = E57LoaderWorker(str(source), "spherical")
    legacy_results, legacy_errors = [], []
    legacy_worker.loadingFinished.connect(legacy_results.append)
    legacy_worker.errorOccurred.connect(legacy_errors.append)
    legacy_worker.run()
    assert not legacy_errors
    assert len(legacy_results) == 1
    legacy_root = legacy_results[0]
    legacy_grid = next(_iter_sphere_grids(legacy_root))
    logged_sources = [line.split("COLOR_SOURCE:", 1)[1]
                      for line in capsys.readouterr().out.splitlines()
                      if "COLOR_SOURCE:" in line]
    assert len(logged_sources) == 2  # decoded point colors, then final selected source
    point_report, final_report = (json.loads(value) for value in logged_sources)
    assert point_report["source"] == "e57_point_records"
    assert point_report["channels"]["shape"] == list(legacy_grid.rgb.shape)
    assert final_report["source"] == "e57_point_records"
    assert final_report["external_jpeg_found"] is False
    source_events = [details for name, details in trace_instances[0].events
                     if name == "LEGACY_COLOR_SOURCE"]
    assert [event["color_source"] for event in source_events] == [
        "e57_point_records", "e57_point_records"]
    assert source_events[0]["channels"]["shape"] == list(legacy_grid.rgb.shape)

    reference_grid = import_cartesian_scan_reference(str(source), 0)
    resident_grid = _worker_import(source, "cartesian_resident")
    disk_grid = _worker_import(source, "cartesian_disk")

    grids = (reference_grid, resident_grid, disk_grid)
    for grid in grids:
        assert grid.is_cartesian
        assert grid.row_index_offset == expectation["row_index_offset"]
        assert grid.column_index_offset == expectation["column_index_offset"]
        assert int(grid.source_record_mask.sum()) == len(rows)
        assert int(grid.validity.sum()) == int(expected_valid.sum())
        for index in np.flatnonzero(expected_valid):
            color = _grid_rgb_by_source_index(grid, rows[index], columns[index])
            assert np.array_equal(color, expected_rgb[index])

    # The legacy parser retains its historical zero-based dense grid; this
    # fixture's declared offsets remain representable at their source indices.
    for index in np.flatnonzero(expected_valid):
        assert np.array_equal(legacy_grid.rgb[rows[index], columns[index]],
                              expected_rgb[index])

    del legacy_root, legacy_grid, reference_grid, resident_grid, disk_grid
    gc.collect()
