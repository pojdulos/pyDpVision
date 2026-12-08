import numpy as np
import pytest
import subprocess
import sys
import textwrap

from dpVision.parsers.e57_geometry import organize_cartesian_records, spherical_to_cartesian
from dpVision.parsers.e57_geometry import export_cartesian_scans, import_cartesian_scan
from dpVision.parsers.e57_geometry import _xml_metadata, import_cartesian_scan_reference
from dpVision.sphereGrid import SphereGrid


def _write_scaled_integer_e57(path, *, wide_row_prototype=False,
                              wide_rgb_prototype=False, double_intensity=False,
                              sparse_bounds=False, double_coordinates=False,
                              scan_count=1):
    code = textwrap.dedent(r"""
        import sys
        import numpy as np
        import pye57
        import pye57.libe57 as lib
        path = sys.argv[1]
        mode = sys.argv[2]
        scan_count = int(sys.argv[3])
        wide = "wide-row" in mode
        wide_rgb = "wide-rgb" in mode
        double_intensity = "double-intensity" in mode
        sparse = "sparse" in mode
        double_coordinates = "double-coordinates" in mode
        with pye57.E57(path, mode="w") as e:
            imf = e.image_file
            for scan_index in range(scan_count):
                scan = lib.StructureNode(imf)
                scan.set("guid", lib.StringNode(imf, f"{{12345678-1234-1234-1234-{scan_index:012d}}}"))
                scan.set("name", lib.StringNode(imf,
                    "scaled-integer-fixture" if scan_count == 1 else
                    f"scaled-integer-fixture-{scan_index}"))
                bounds = lib.StructureNode(imf)
                row_bounds = (0, 1500) if sparse else (5, 6)
                column_bounds = (0, 1500) if sparse else (9, 11)
                for key, value in (("rowMinimum", row_bounds[0]), ("rowMaximum", row_bounds[1]),
                                   ("columnMinimum", column_bounds[0]),
                                   ("columnMaximum", column_bounds[1]),
                                   ("returnMinimum", 0), ("returnMaximum", 0)):
                    bounds.set(key, lib.IntegerNode(imf, value))
                scan.set("indexBounds", bounds)
                pose = lib.StructureNode(imf)
                rotation = lib.StructureNode(imf)
                for key, value in zip(("w", "x", "y", "z"), (1., 0., 0., 0.)):
                    rotation.set(key, lib.FloatNode(imf, value))
                pose.set("rotation", rotation)
                translation = lib.StructureNode(imf)
                for key, value in zip(("x", "y", "z"), (0., 0., 0.)):
                    translation.set(key, lib.FloatNode(imf, value))
                pose.set("translation", translation)
                scan.set("pose", pose)
                cartesian_bounds = lib.StructureNode(imf)
                for key, value in (("xMinimum", 0.), ("xMaximum", 4.),
                                   ("yMinimum", 0.), ("yMaximum", 8.),
                                   ("zMinimum", 0.), ("zMaximum", 10.)):
                    cartesian_bounds.set(key, lib.FloatNode(imf, value))
                scan.set("cartesianBounds", cartesian_bounds)
                prototype = lib.StructureNode(imf)
                for key in ("cartesianX", "cartesianY", "cartesianZ"):
                    if double_coordinates:
                        prototype.set(key, lib.FloatNode(imf, 0., lib.E57_DOUBLE,
                                                         -1000., 1000.))
                    else:
                        prototype.set(key, lib.ScaledIntegerNode(
                            imf, 0., -1000., 1000., .01, 0.))
                prototype.set("rowIndex", lib.IntegerNode(imf, 5, 5, 70000 if wide else 6))
                prototype.set("columnIndex", lib.IntegerNode(imf, 9, 9, 11))
                prototype.set("cartesianInvalidState", lib.IntegerNode(imf, 0, 0, 1))
                intensity_precision = lib.E57_DOUBLE if double_intensity else lib.E57_SINGLE
                prototype.set("intensity", lib.FloatNode(imf, .5, intensity_precision, 0., 1.))
                for key in ("colorRed", "colorGreen", "colorBlue"):
                    maximum = 1000 if wide_rgb and key == "colorRed" else 255
                    prototype.set(key, lib.IntegerNode(imf, 0, 0, maximum))
                codecs = lib.VectorNode(imf, True)
                points = lib.CompressedVectorNode(imf, prototype, codecs)
                scan.set("points", points)
                e.data3d.append(scan)
                names = ["cartesianX", "cartesianY", "cartesianZ", "rowIndex",
                         "columnIndex", "cartesianInvalidState", "intensity",
                         "colorRed", "colorGreen", "colorBlue"]
                arrays, buffers = e.make_buffers(names, 3)
                values = {
                    "cartesianX": [1.23, 2.34, 3.45],
                    "cartesianY": [4.56, 5.67, 6.78],
                    "cartesianZ": [7.89, 8.90, 9.01],
                    "rowIndex": [5, 5, 6], "columnIndex": [9, 11, 9],
                    "cartesianInvalidState": [0, 1, 0], "intensity": [.125, .5, 1.],
                    "colorRed": [12, 128, 255], "colorGreen": [34, 129, 254],
                    "colorBlue": [56, 130, 253],
                }
                for key, value in values.items():
                    arrays[key][:] = value
                writer = points.writer(buffers)
                writer.write(3)
                writer.close()
    """)
    modes = []
    if wide_row_prototype:
        modes.append("wide-row")
    if wide_rgb_prototype:
        modes.append("wide-rgb")
    if double_intensity:
        modes.append("double-intensity")
    if sparse_bounds:
        modes.append("sparse")
    if double_coordinates:
        modes.append("double-coordinates")
    mode = ",".join(modes) if modes else "normal"
    subprocess.run([sys.executable, "-c", code, str(path), mode, str(scan_count)],
                   check=True, capture_output=True, text=True)


def _records():
    # Deliberately shuffled and includes valid zero plus an explicitly invalid
    # finite source sample. Grid rows/columns have nonzero minima.
    return {
        "cartesianX": np.asarray([2., 0., 8.], dtype=np.float64),
        "cartesianY": np.asarray([0., 0., 9.], dtype=np.float64),
        "cartesianZ": np.asarray([0., 0., 10.], dtype=np.float64),
        "rowIndex": np.asarray([5, 4, 5], dtype=np.uint16),
        "columnIndex": np.asarray([9, 8, 8], dtype=np.uint16),
        "cartesianInvalidState": np.asarray([0, 0, 1], dtype=np.uint8),
    }


def test_organized_import_preserves_index_offsets_zero_and_invalid_record():
    grid = organize_cartesian_records(
        _records(), row_minimum=4, row_maximum=5, column_minimum=8,
        column_maximum=9, coordinate_precision="single",
        invalid_key="cartesianInvalidState")
    assert grid.shape == (2, 2)
    assert (grid.row_index_offset, grid.column_index_offset) == (4, 8)
    assert grid.is_valid(0, 0) and grid.get_xyz(0, 0).tolist() == [0., 0., 0.]
    assert grid.is_valid(1, 0) is False
    assert grid.get_xyz(1, 0).tolist() == [8., 9., 10.]
    assert grid.source_record_mask.tolist() == [[True, False], [True, True]]


def test_organized_import_uses_xyz64_when_single_precision_loses_decoded_value():
    records = _records()
    records["cartesianX"][0] = 2.0000000001
    grid = organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                      column_minimum=8, column_maximum=9,
                                      coordinate_precision="single")
    assert grid.cartesian_xyz.dtype == np.float64
    assert grid.get_xyz(1, 1)[0] == 2.0000000001


def test_real_e57_scaled_integer_import_preserves_offsets_missing_invalid_and_channels(tmp_path):
    path = tmp_path / "scaled-integer.e57"
    _write_scaled_integer_e57(path)
    grid = import_cartesian_scan(path)
    assert grid.shape == (2, 3)
    reference = import_cartesian_scan_reference(path)
    assert grid.label == reference.label == "scaled-integer-fixture"
    assert grid.e57_source_metadata == reference.e57_source_metadata
    assert grid.e57_scan_index == reference.e57_scan_index == 0
    assert grid.unit == reference.unit == "m"
    assert (grid.row_index_offset, grid.column_index_offset) == (
        reference.row_index_offset, reference.column_index_offset)
    np.testing.assert_array_equal(grid.e57_pose_matrix, reference.e57_pose_matrix)
    assert (grid.row_index_offset, grid.column_index_offset) == (5, 9)
    assert grid.cartesian_xyz.dtype == np.float64
    assert grid.source_record_mask.tolist() == [[True, False, True],
                                                [True, False, False]]
    assert grid.validity.tolist() == [[True, False, False],
                                      [True, False, False]]
    np.testing.assert_allclose(grid.get_xyz(0, 0), [1.23, 4.56, 7.89], atol=1e-14)
    np.testing.assert_allclose(grid.get_xyz(0, 2), [2.34, 5.67, 8.90], atol=1e-14)
    np.testing.assert_allclose(grid.get_xyz(1, 0), [3.45, 6.78, 9.01], atol=1e-14)
    assert grid.intensity[0, 0] == pytest.approx(.125)
    assert grid.rgb[1, 0].tolist() == [255, 254, 253]
    assert grid.e57_import_measurements["index_decoder_dtypes"] == {
        "rowIndex": "uint16", "columnIndex": "uint16"}
    mapped = import_cartesian_scan(path, disk_backed=True, buffer_capacity=2)
    assert mapped.label == reference.label
    assert mapped._storage.temporary
    assert mapped.e57_import_measurements["block_count"] == 2
    np.testing.assert_array_equal(mapped.cartesian_xyz, grid.cartesian_xyz)
    np.testing.assert_array_equal(mapped.validity, grid.validity)
    np.testing.assert_array_equal(mapped.source_record_mask, grid.source_record_mask)
    np.testing.assert_array_equal(mapped.intensity, grid.intensity)
    np.testing.assert_array_equal(mapped.rgb, grid.rgb)
    assert isinstance(mapped.intensity, np.ndarray)
    assert not isinstance(mapped.intensity, np.memmap)
    fingerprints = [item.content_fingerprint() for item in (reference, grid, mapped)]
    assert all(fingerprint.supported for fingerprint in fingerprints)
    assert len({fingerprint.digest for fingerprint in fingerprints}) == 1
    resident = import_cartesian_scan(path)
    assert getattr(resident, "_storage", None) is None
    for channel in ("cartesian_xyz", "validity", "source_record_mask",
                    "intensity", "rgb"):
        value = getattr(resident, channel)
        if value is not None:
            assert not isinstance(value, np.memmap)
            base = value
            while getattr(base, "base", None) is not None:
                base = base.base
            assert not isinstance(base, np.memmap)
            assert base.flags.owndata
    exported = tmp_path / "bounded-roundtrip.e57"
    export_cartesian_scans([mapped], exported)
    reimported = import_cartesian_scan(exported, disk_backed=True)
    np.testing.assert_array_equal(reimported.cartesian_xyz, mapped.cartesian_xyz)
    np.testing.assert_array_equal(reimported.validity, mapped.validity)
    np.testing.assert_array_equal(reimported.source_record_mask,
                                  mapped.source_record_mask)
    np.testing.assert_array_equal(reimported.intensity, mapped.intensity)
    np.testing.assert_array_equal(reimported.rgb, mapped.rgb)


def test_real_e57_double_coordinates_use_xyz64(tmp_path):
    path = tmp_path / "double-coordinate.e57"
    _write_scaled_integer_e57(path, double_coordinates=True)
    grid = import_cartesian_scan(path, buffer_capacity=2)
    assert grid.cartesian_xyz.dtype == np.float64
    assert grid.cartesian_xyz[0, 0].tolist() == [1.23, 4.56, 7.89]
    assert grid.e57_import_measurements["block_count"] == 2


def test_production_bounded_scatter_handles_blocks_and_rejects_duplicates(tmp_path):
    from dpVision.parsers._e57_cartesian_bounded_worker import (
        scatter_block, validate_record_block_count)

    output = {
        "xyz": np.lib.format.open_memmap(tmp_path / "xyz.npy", mode="w+",
                                          dtype=np.float32, shape=(2, 3, 3)),
        "validity": np.lib.format.open_memmap(tmp_path / "valid.npy", mode="w+",
                                              dtype=np.bool_, shape=(2, 3)),
        "source_record_mask": np.lib.format.open_memmap(
            tmp_path / "present.npy", mode="w+", dtype=np.bool_, shape=(2, 3)),
    }
    output["xyz"][:] = np.nan
    output["validity"][:] = False
    output["source_record_mask"][:] = False

    def block(rows, cols, x):
        n = len(rows)
        return {"rowIndex": np.asarray(rows, dtype=np.uint16),
                "columnIndex": np.asarray(cols, dtype=np.uint16),
                "cartesianX": np.asarray(x, dtype=np.float32),
                "cartesianY": np.zeros(n, dtype=np.float32),
                "cartesianZ": np.zeros(n, dtype=np.float32)}

    assert scatter_block(block([6, 5], [12, 10], [2, 0]), output, 2,
                         rows=2, columns=3, row_minimum=5, column_minimum=10) == 2
    assert scatter_block(block([6], [10], [4]), output, 1,
                         rows=2, columns=3, row_minimum=5, column_minimum=10) == 1
    assert output["source_record_mask"].tolist() == [[True, False, False],
                                                    [True, False, True]]
    assert output["xyz"][0, 0].tolist() == [0., 0., 0.]
    with pytest.raises(ValueError, match="within decoder block"):
        scatter_block(block([5, 5], [11, 11], [1, 2]), output, 2,
                      rows=2, columns=3, row_minimum=5, column_minimum=10)
    with pytest.raises(ValueError, match="across decoder blocks"):
        scatter_block(block([5], [10], [1]), output, 1,
                      rows=2, columns=3, row_minimum=5, column_minimum=10)
    with pytest.raises(ValueError, match="outside declared bounds"):
        scatter_block(block([4], [10], [1]), output, 1,
                      rows=2, columns=3, row_minimum=5, column_minimum=10)
    for array in output.values():
        array._mmap.close()
    validate_record_block_count(2, 2, 1, 3)
    with pytest.raises(ValueError, match="inconsistent record count"):
        validate_record_block_count(3, 2, 0, 3)
    with pytest.raises(ValueError, match="inconsistent record count"):
        validate_record_block_count(2, 2, 2, 3)


def test_storage_manifest_publication_is_last_and_atomic(tmp_path, monkeypatch):
    from dpVision.parsers import _e57_cartesian_bounded_worker as worker

    manifest = {"schema": "spheregrid-cartesian-npy-v1"}
    with pytest.raises(RuntimeError, match="metadata must be written"):
        worker.publish_storage_manifest(tmp_path, manifest)
    (tmp_path / "worker-metadata.json").write_text("{}", encoding="utf-8")
    original_replace = worker.os.replace

    def fail_replace(_source, _target):
        raise OSError("injected atomic publication failure")

    monkeypatch.setattr(worker.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected atomic publication"):
        worker.publish_storage_manifest(tmp_path, manifest)
    assert not (tmp_path / "spheregrid-storage.json").exists()
    assert not (tmp_path / "spheregrid-storage.json.tmp").exists()
    monkeypatch.setattr(worker.os, "replace", original_replace)
    worker.publish_storage_manifest(tmp_path, manifest)
    assert (tmp_path / "spheregrid-storage.json").is_file()


def test_real_e57_unsupported_index_prototype_is_rejected_before_decode(tmp_path):
    path = tmp_path / "wide-row-index.e57"
    _write_scaled_integer_e57(path, wide_row_prototype=True)
    with pytest.raises(RuntimeError, match="unsigned 16-bit decoder"):
        import_cartesian_scan(path)


def test_bounded_import_removes_staging_when_parent_mapping_fails(tmp_path, monkeypatch):
    from dpVision.parsers import e57_geometry

    path = tmp_path / "mapping-failure.e57"
    _write_scaled_integer_e57(path)
    staging = tmp_path / "bounded-staging"
    staging.mkdir()
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp",
                        lambda **_kwargs: str(staging))

    def fail_mapping(*_args, **_kwargs):
        raise ValueError("simulated parent mapping failure")

    monkeypatch.setattr(SphereGrid, "_from_temporary_cartesian_npy", fail_mapping)
    with pytest.raises(ValueError, match="simulated parent mapping failure"):
        import_cartesian_scan(path, disk_backed=True)
    assert not staging.exists()


def test_resident_import_closes_all_storage_before_constructor_failure(tmp_path, monkeypatch):
    from dpVision.parsers import e57_geometry

    path = tmp_path / "resident-constructor-failure.e57"
    _write_scaled_integer_e57(path)
    staging = tmp_path / "resident-staging"
    staging.mkdir()
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp",
                        lambda **_kwargs: str(staging))

    def fail_constructor(*_args, **_kwargs):
        raise MemoryError("injected constructor allocation failure")

    monkeypatch.setattr(SphereGrid, "from_cartesian_xyz", fail_constructor)
    with pytest.raises(MemoryError, match="injected constructor"):
        import_cartesian_scan(path)
    assert not staging.exists()


def test_resident_import_closes_prior_mapping_when_next_backing_open_fails(tmp_path, monkeypatch):
    from dpVision.parsers import e57_geometry
    from dpVision import cartesianStorage

    path = tmp_path / "resident-open-failure.e57"
    _write_scaled_integer_e57(path)
    staging = tmp_path / "resident-open-staging"
    staging.mkdir()
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp",
                        lambda **_kwargs: str(staging))
    original_lstat = cartesianStorage.os.lstat
    original_load = cartesianStorage.np.load
    opened = []

    def fail_second_backing(path_value):
        if str(path_value).endswith("validity.npy"):
            raise FileNotFoundError("injected second backing open failure")
        return original_lstat(path_value)

    def track_mapping(file, *args, **kwargs):
        mapped = original_load(file, *args, **kwargs)
        opened.append(mapped)
        return mapped

    monkeypatch.setattr(cartesianStorage.os, "lstat", fail_second_backing)
    monkeypatch.setattr(cartesianStorage.np, "load", track_mapping)
    with pytest.raises(ValueError, match="cannot access validity backing file"):
        import_cartesian_scan(path)
    assert opened and opened[0]._mmap.closed
    assert not staging.exists()


def test_resident_import_cleans_up_after_parent_metadata_validation_failure(tmp_path, monkeypatch):
    from dpVision.parsers import e57_geometry

    path = tmp_path / "resident-metadata-failure.e57"
    _write_scaled_integer_e57(path)
    staging = tmp_path / "resident-metadata-staging"
    staging.mkdir()
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp",
                        lambda **_kwargs: str(staging))
    monkeypatch.setattr(e57_geometry, "_validate_bounded_worker_metadata",
                        lambda *_args: (_ for _ in ()).throw(ValueError("injected metadata failure")))
    with pytest.raises(ValueError, match="injected metadata failure"):
        import_cartesian_scan(path)
    assert not staging.exists()


def test_mapped_failure_after_transfer_keeps_live_views_valid(tmp_path, monkeypatch):
    import gc
    import time
    from dpVision.parsers import e57_geometry

    path = tmp_path / "mapped-post-transfer-failure.e57"
    _write_scaled_integer_e57(path)
    staging = tmp_path / "mapped-transferred"
    staging.mkdir()
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp",
                        lambda **_kwargs: str(staging))
    original = SphereGrid._from_temporary_cartesian_npy
    retained = {}

    def capture(*args, **kwargs):
        grid = original(*args, **kwargs)
        retained["grid"] = grid
        retained["view"] = grid.cartesian_xyz[0, 0]
        return grid

    monkeypatch.setattr(SphereGrid, "_from_temporary_cartesian_npy", capture)
    monkeypatch.setattr(e57_geometry, "_validate_bounded_storage_metadata",
                        lambda *_args: (_ for _ in ()).throw(ValueError("injected post-map failure")))
    with pytest.raises(ValueError, match="injected post-map failure"):
        import_cartesian_scan(path, disk_backed=True)
    assert staging.exists()
    assert retained["view"].shape == (3,)
    np.testing.assert_allclose(retained["view"], [1.23, 4.56, 7.89])
    retained.clear()
    gc.collect()
    deadline = time.monotonic() + 2.0
    while staging.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not staging.exists()


@pytest.mark.parametrize("disk_backed", [False, True])
def test_missing_native_memory_telemetry_does_not_reject_import(
        tmp_path, monkeypatch, disk_backed):
    import json
    from pathlib import Path
    from dpVision.parsers import e57_geometry

    path = tmp_path / "missing-memory-telemetry.e57"
    _write_scaled_integer_e57(path)
    run = e57_geometry.subprocess.run

    def report_unavailable_memory_counter(command, *args, **kwargs):
        result = run(command, *args, **kwargs)
        if result.returncode == 0 and "_e57_cartesian_bounded_worker.py" in command[1]:
            record_path = Path(command[4]) / "worker-metadata.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["worker_peak_working_set_bytes"] = None
            record_path.write_text(json.dumps(record), encoding="utf-8")
        return result

    monkeypatch.setattr(e57_geometry.subprocess, "run",
                        report_unavailable_memory_counter)
    grid = import_cartesian_scan(path, disk_backed=disk_backed)
    assert grid.e57_import_measurements["worker_peak_working_set_bytes"] is None


@pytest.mark.parametrize("disk_backed", [False, True])
def test_bounded_import_rejects_xyz_dtype_conflicting_with_worker_metadata(
        tmp_path, monkeypatch, disk_backed):
    from pathlib import Path
    from dpVision.parsers import e57_geometry

    path = tmp_path / "xyz-worker-dtype-conflict.e57"
    _write_scaled_integer_e57(path)
    run = e57_geometry.subprocess.run

    def replace_xyz_with_other_valid_dtype(command, *args, **kwargs):
        result = run(command, *args, **kwargs)
        if result.returncode == 0 and "_e57_cartesian_bounded_worker.py" in command[1]:
            output = Path(command[4])
            xyz = np.load(output / "xyz.npy", mmap_mode="r", allow_pickle=False)
            changed = np.asarray(xyz, dtype=np.float32)
            xyz._mmap.close()
            np.save(output / "xyz.npy", changed, allow_pickle=False)
        return result

    monkeypatch.setattr(e57_geometry.subprocess, "run",
                        replace_xyz_with_other_valid_dtype)
    with pytest.raises(ValueError, match="XYZ storage dtype conflicts"):
        import_cartesian_scan(path, disk_backed=disk_backed)


@pytest.mark.parametrize("metadata_change", [
    {"acquisition_origin": [1.0, 0.0, 0.0]},
    {"local_coordinate_system": "world"},
])
def test_bounded_import_rejects_non_scan_local_storage_metadata(
        tmp_path, monkeypatch, metadata_change):
    import json
    from pathlib import Path
    from dpVision.parsers import e57_geometry

    path = tmp_path / "non-local-storage-metadata.e57"
    _write_scaled_integer_e57(path)
    run = e57_geometry.subprocess.run

    def change_storage_metadata(command, *args, **kwargs):
        result = run(command, *args, **kwargs)
        if result.returncode == 0 and "_e57_cartesian_bounded_worker.py" in command[1]:
            manifest_path = Path(command[4]) / "spheregrid-storage.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["metadata"].update(metadata_change)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return result

    monkeypatch.setattr(e57_geometry.subprocess, "run", change_storage_metadata)
    with pytest.raises(ValueError, match="scan-local zero-origin semantics"):
        import_cartesian_scan(path)


def test_bounded_import_removes_staging_after_worker_failure(tmp_path, monkeypatch):
    from dpVision.parsers import e57_geometry

    path = tmp_path / "worker-failure.e57"
    _write_scaled_integer_e57(path, wide_row_prototype=True)
    staging = tmp_path / "failed-worker-staging"
    staging.mkdir()
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp",
                        lambda **_kwargs: str(staging))
    with pytest.raises(RuntimeError, match="unsigned 16-bit decoder"):
        import_cartesian_scan(path)
    assert not staging.exists()


def test_real_e57_excessively_sparse_declared_extent_is_rejected_before_allocation(tmp_path):
    path = tmp_path / "sparse-bounds.e57"
    _write_scaled_integer_e57(path, sparse_bounds=True)
    with pytest.raises(RuntimeError, match="excessively sparse"):
        import_cartesian_scan(path)


@pytest.mark.parametrize("options, message", [
    ({"wide_rgb_prototype": True}, "8-bit RGB"),
    ({"double_intensity": True}, "intensity encoding"),
])
def test_real_e57_unsupported_channel_encodings_are_rejected(tmp_path, options, message):
    path = tmp_path / "unsupported-channel.e57"
    _write_scaled_integer_e57(path, **options)
    with pytest.raises(RuntimeError, match=message):
        import_cartesian_scan(path)


@pytest.mark.parametrize("changes, message", [
    ({"rowIndex": None}, "requires fields"),
    ({"columnIndex": None}, "requires fields"),
])
def test_organized_import_rejects_missing_index_field(changes, message):
    records = _records()
    for key, value in changes.items():
        if value is None:
            records.pop(key)
    with pytest.raises(ValueError, match=message):
        organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                   column_minimum=8, column_maximum=9)


def test_organized_import_rejects_duplicate_out_of_range_and_bad_bounds():
    records = _records()
    records["rowIndex"][2] = 5
    records["columnIndex"][2] = 9
    with pytest.raises(ValueError, match="duplicate"):
        organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                   column_minimum=8, column_maximum=9)
    records = _records()
    records["rowIndex"][0] = 6
    with pytest.raises(ValueError, match="outside"):
        organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                   column_minimum=8, column_maximum=9)
    with pytest.raises(ValueError, match="inconsistent"):
        organize_cartesian_records(_records(), row_minimum=5, row_maximum=4,
                                   column_minimum=8, column_maximum=9)


def test_organized_import_rejects_indices_outside_decoder_width_and_dense_guard():
    records = _records()
    records["rowIndex"] = records["rowIndex"].astype(np.uint64)
    records["rowIndex"][0] = 65536
    with pytest.raises(ValueError, match="decoder range"):
        organize_cartesian_records(records, row_minimum=0, row_maximum=65535,
                                   column_minimum=0, column_maximum=9)
    with pytest.raises(ValueError, match="64-million-cell"):
        organize_cartesian_records({key: value[:0] for key, value in _records().items()},
                                   row_minimum=0, row_maximum=8192,
                                   column_minimum=0, column_maximum=8192)
    with pytest.raises(ValueError, match="excessively sparse"):
        organize_cartesian_records(_records(), row_minimum=0, row_maximum=1500,
                                   column_minimum=0, column_maximum=1500)


def test_empty_organized_scan_preserves_declared_grid_shape():
    records = {key: value[:0] for key, value in _records().items()}
    grid = organize_cartesian_records(records, row_minimum=3, row_maximum=5,
                                      column_minimum=6, column_maximum=9)
    assert grid.shape == (3, 4)
    assert not grid.validity.any()
    assert not grid.source_record_mask.any()


def test_organized_import_preserves_rgb_and_intensity_alignment():
    records = _records()
    records["intensity"] = np.asarray([11., 22., 33.])
    records["colorRed"] = np.asarray([10, 20, 30], dtype=np.uint8)
    records["colorGreen"] = np.asarray([40, 50, 60], dtype=np.uint8)
    records["colorBlue"] = np.asarray([70, 80, 90], dtype=np.uint8)
    grid = organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                      column_minimum=8, column_maximum=9)
    assert grid.intensity[1, 1] == 11.
    assert grid.rgb[1, 1].tolist() == [10, 40, 70]
    assert grid.intensity[0, 0] == 22.
    assert grid.rgb[0, 0].tolist() == [20, 50, 80]


@pytest.mark.parametrize("field, values", [
    ("intensity", np.asarray([.1, .2, .3], dtype=np.float64)),
    ("colorRed", np.asarray([1.5, 2.5, 3.5], dtype=np.float32)),
    ("colorGreen", np.asarray([0, 256, 1], dtype=np.uint16)),
])
def test_record_organizer_rejects_lossy_or_wrapping_channel_values(field, values):
    records = _records()
    if field == "intensity":
        records[field] = values
        with pytest.raises(ValueError, match="represented exactly"):
            organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                       column_minimum=8, column_maximum=9)
    else:
        records["colorRed"] = np.asarray([10, 20, 30], dtype=np.uint8)
        records["colorGreen"] = np.asarray([10, 20, 30], dtype=np.uint8)
        records["colorBlue"] = np.asarray([10, 20, 30], dtype=np.uint8)
        records[field] = values
        with pytest.raises(ValueError, match=field):
            organize_cartesian_records(records, row_minimum=4, row_maximum=5,
                                       column_minimum=8, column_maximum=9)


def test_source_record_mask_is_read_only_and_clone_preserves_it():
    grid = organize_cartesian_records(_records(), row_minimum=4, row_maximum=5,
                                      column_minimum=8, column_maximum=9)
    clone = grid.deep_copy()
    assert clone.source_record_mask.tolist() == grid.source_record_mask.tolist()
    assert not np.shares_memory(clone.source_record_mask, grid.source_record_mask)
    with pytest.raises(ValueError):
        clone.source_record_mask[0, 0] = False


def test_import_measurements_do_not_change_content_fingerprint():
    grid = SphereGrid.from_cartesian_xyz(np.asarray([[[1., 2., 3.]]]))
    fingerprint = grid.content_fingerprint()
    grid.e57_import_measurements = {"worker_elapsed_seconds": 1.0}
    assert grid.content_fingerprint() == fingerprint


def test_spherical_conversion_is_explicit_nonmutating_and_preserves_valid_points():
    spherical = SphereGrid([[1., 0.], [2., -1.]], az_per_col=[0., 90.],
                           el_per_row=[0., 30.],
                           validity=np.asarray([[True, True], [True, True]]))
    converted = spherical_to_cartesian(spherical)
    assert converted.is_cartesian and converted.cartesian_xyz.dtype == np.float32
    assert spherical.geometry_mode == SphereGrid.SEPARABLE_SPHERICAL
    assert converted.validity.tolist() == [[True, True], [True, False]]
    for row, column in ((0, 0), (0, 1), (1, 0)):
        np.testing.assert_allclose(converted.get_xyz(row, column),
                                   spherical.get_xyz(row, column), atol=1e-6)


def test_spherical_conversion_maps_source_indices_across_blocks_and_mixed_export(tmp_path):
    height, width = 257, 259
    validity = np.ones((height, width), dtype=np.bool_)
    validity[3, 5] = False
    validity[-1, -2] = False
    spherical = SphereGrid(np.ones((height, width), dtype=np.float32),
                           azimuth_range=(-40., 70.), elevation_range=(-30., 50.),
                           validity=validity, row_index_offset=11,
                           column_index_offset=23)
    pose = np.eye(4)
    pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    pose[:3, 3] = [3., 4., 5.]
    spherical.e57_pose_matrix = pose

    source_rows, source_columns, _, _ = next(spherical.iter_xyz_blocks(65536))
    assert source_rows.min() == 11 and source_columns.min() == 23
    converted = spherical_to_cartesian(spherical)
    assert converted.shape == (height, width)
    assert converted.row_index_offset == 11 and converted.column_index_offset == 23
    np.testing.assert_array_equal(converted.e57_pose_matrix, pose)
    np.testing.assert_array_equal(converted.validity, validity)
    for row, column in ((0, 0), (3, 5), (256, 258), (256, 257)):
        np.testing.assert_allclose(converted.get_xyz(row, column),
                                   spherical.get_xyz(row, column), atol=2e-6)
    cartesian = SphereGrid.from_cartesian_xyz(
        np.asarray([[[8., 9., 10.]]], dtype=np.float64))
    cartesian_pose = np.eye(4)
    cartesian_pose[:3, 3] = [-3., 2., 1.]
    cartesian.e57_pose_matrix = cartesian_pose
    output = tmp_path / "offset-mixed.e57"
    export_cartesian_scans([spherical, cartesian], output)
    first = import_cartesian_scan(output, 0)
    second = import_cartesian_scan(output, 1)
    assert first.shape == (height, width)
    assert (first.row_index_offset, first.column_index_offset) == (11, 23)
    np.testing.assert_array_equal(first.validity, validity)
    np.testing.assert_allclose(first.e57_pose_matrix, pose, atol=1e-14)
    np.testing.assert_allclose(first.cartesian_xyz[validity],
                               converted.cartesian_xyz[validity], atol=0.)
    np.testing.assert_allclose(second.e57_pose_matrix, cartesian_pose, atol=1e-14)


def test_explicit_presence_mask_constrains_validity_everywhere(tmp_path):
    xyz = np.asarray([[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]],
                     dtype=np.float64)
    presence = np.asarray([[False, True, True]])
    supplied = np.asarray([[True, False, True]])
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=supplied, source_record_mask=presence)
    assert grid.validity.tolist() == [[False, False, True]]
    grid.set_geometry_validity(np.ones((1, 3), dtype=np.bool_))
    assert grid.validity.tolist() == [[False, True, True]]
    grid.replace_cartesian_geometry(xyz, validity=np.ones((1, 3), dtype=np.bool_))
    assert grid.validity.tolist() == [[False, True, True]]
    clone = grid.deep_copy()
    np.testing.assert_array_equal(clone.validity, grid.validity)
    np.testing.assert_array_equal(clone.source_record_mask, presence)
    assert clone.getLocalBB() == (True, [1.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    assert clone.to_point_cloud().m_vertices.tolist() == [[1., 0., 0.], [2., 0., 0.]]

    output = tmp_path / "presence.e57"
    export_cartesian_scans([clone], output)
    result = import_cartesian_scan(output)
    assert result.source_record_mask.tolist() == presence.tolist()
    assert result.validity.tolist() == [[False, True, True]]
    np.testing.assert_array_equal(result.cartesian_xyz[0, 1:], xyz[0, 1:])


def test_spherical_validity_mutation_keeps_negative_range_invalid_and_zero_valid():
    grid = SphereGrid([[-1., 0., 1.]])
    grid.set_geometry_validity(np.ones((1, 3), dtype=np.bool_))
    assert grid.validity.tolist() == [[False, True, True]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cartesian_e57_export_preserves_precision_indices_validity_and_pose(tmp_path, dtype):
    xyz = np.asarray([[[1., 2., 3.], [4.123456789, 5., 6.]],
                      [[7., 8., 9.], [10., 11., 12.]]], dtype=dtype)
    validity = np.asarray([[True, False], [True, True]])
    records = np.asarray([[True, True], [True, False]])
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=records,
        row_index_offset=3, column_index_offset=7)
    pose = np.eye(4)
    pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    pose[:3, 3] = [1.25, -2.5, 0.5]
    grid.e57_pose_matrix = pose
    output = tmp_path / "roundtrip.e57"
    export_cartesian_scans([grid], output)
    fields = _xml_metadata(output, 0)["coordinate_fields"]
    assert fields["cartesianX"].get("precision", "double") == (
        "single" if dtype is np.float32 else "double")
    result = import_cartesian_scan(output)
    assert result.cartesian_xyz.dtype == np.dtype(dtype)
    assert result.shape == (2, 2)
    assert (result.row_index_offset, result.column_index_offset) == (3, 7)
    np.testing.assert_array_equal(result.source_record_mask, records)
    np.testing.assert_array_equal(result.validity, validity & records)
    np.testing.assert_array_equal(result.cartesian_xyz[records], xyz[records])
    np.testing.assert_allclose(result.e57_pose_matrix, pose, atol=1e-14)
    local_h = np.asarray([1., 2., 3., 1.])
    expected_world_mm = (pose @ local_h)[:3] * 1000.0
    np.testing.assert_allclose(expected_world_mm, [-750., -1500., 3500.], atol=1e-10)


def test_e57_header_bounds_are_local_and_exclude_invalid_points(tmp_path):
    xyz = np.asarray([[[1., 2., 3.], [4., 5., 6.], [900., -800., 700.]]],
                     dtype=np.float64)
    validity = np.asarray([[True, True, False]])
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=np.ones((1, 3), dtype=np.bool_))
    pose = np.eye(4)
    pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    pose[:3, 3] = [100., -200., 300.]
    grid.e57_pose_matrix = pose
    output = tmp_path / "local-bounds.e57"
    export_cartesian_scans([grid], output)
    header = _xml_metadata(output, 0)
    assert header["cartesian_bounds"] == {
        "xMinimum": 1., "xMaximum": 4., "yMinimum": 2., "yMaximum": 5.,
        "zMinimum": 3., "zMaximum": 6.,
    }
    np.testing.assert_allclose(header["pose"]["translation"], pose[:3, 3], atol=0.)
    assert not any(header["optional_metadata"].values())


@pytest.mark.parametrize("mutation", ["scale", "shear", "reflection", "last_row", "nonfinite"])
def test_export_rejects_nonrigid_pose_before_touching_target(tmp_path, mutation):
    grid = SphereGrid.from_cartesian_xyz(np.asarray([[[1., 2., 3.]]]))
    pose = np.eye(4)
    if mutation == "scale":
        pose[0, 0] = 2.
    elif mutation == "shear":
        pose[0, 1] = 0.2
    elif mutation == "reflection":
        pose[0, 0] = -1.
    elif mutation == "last_row":
        pose[3, 0] = 1.
    else:
        pose[1, 2] = np.inf
    grid.e57_pose_matrix = pose
    output = tmp_path / "existing.e57"
    output.write_bytes(b"old-output")
    with pytest.raises(ValueError, match="pose|rotation"):
        export_cartesian_scans([grid], output)
    assert output.read_bytes() == b"old-output"


@pytest.mark.parametrize("geometry", ["spherical", "cartesian"])
def test_export_rejects_nonzero_acquisition_origin_atomically(tmp_path, geometry):
    if geometry == "spherical":
        grid = SphereGrid([[1.]], origin=(1., 0., 0.))
    else:
        grid = SphereGrid.from_cartesian_xyz(
            np.asarray([[[1., 2., 3.]]]), acquisition_origin=(1., 0., 0.))
    output = tmp_path / "existing-origin.e57"
    output.write_bytes(b"old-output")
    with pytest.raises(ValueError, match="acquisition_origin"):
        export_cartesian_scans([grid], output)
    assert output.read_bytes() == b"old-output"


def test_mixed_spherical_and_cartesian_multiple_scan_export_and_atomic_rejection(tmp_path):
    cart = SphereGrid.from_cartesian_xyz(np.asarray([[[1., 2., 3.]]], dtype=np.float64))
    spherical = SphereGrid([[2.]], azimuth_range=(-10., 10.),
                           elevation_range=(-5., 5.))
    output = tmp_path / "multi.e57"
    export_cartesian_scans([spherical, cart], output)
    assert _xml_metadata(output, 0)["scan_name"]
    assert _xml_metadata(output, 1)["scan_name"]
    existing = tmp_path / "preserve.e57"
    existing.write_bytes(b"old-output")
    invalid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[np.nan, 0., 0.]]]),
        source_record_mask=np.asarray([[True]]))
    with pytest.raises(ValueError, match="nonfinite"):
        export_cartesian_scans([cart, invalid], existing)
    assert existing.read_bytes() == b"old-output"


def test_export_preserves_declared_grid_extent_with_empty_edge_row_and_column(tmp_path):
    xyz = np.asarray([[[1., 0., 0.], [2., 0., 0.], [np.nan, np.nan, np.nan]],
                      [[3., 0., 0.], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]],
                      [[np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]]],
                     dtype=np.float64)
    present = np.isfinite(xyz).all(axis=2)
    grid = SphereGrid.from_cartesian_xyz(xyz, source_record_mask=present,
                                         row_index_offset=11, column_index_offset=21)
    output = tmp_path / "trailing-empty-cells.e57"
    export_cartesian_scans([grid], output)
    imported = import_cartesian_scan(output)
    assert imported.shape == (3, 3)
    assert (imported.row_index_offset, imported.column_index_offset) == (11, 21)
    np.testing.assert_array_equal(imported.source_record_mask, present)


def test_export_rejects_nonmetric_scan_before_touching_target(tmp_path):
    grid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[1., 2., 3.]]], dtype=np.float64), unit="mm")
    output = tmp_path / "existing.e57"
    output.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="metres"):
        export_cartesian_scans([grid], output)
    assert output.read_bytes() == b"preserve"


def test_cartesian_import_reports_decoded_record_progress_and_prestart_cancel(tmp_path, monkeypatch):
    from pathlib import Path
    from dpVision.parsers import e57_geometry

    path = tmp_path / "progress.e57"
    _write_scaled_integer_e57(path)
    progress = []
    grid = import_cartesian_scan(
        path, progress_callback=lambda done, total: progress.append((done, total)),
        is_running=lambda: True)
    assert progress
    assert progress[-1][0] == progress[-1][1] == grid.e57_import_measurements["source_record_count"]

    created = []
    original_mkdtemp = e57_geometry.tempfile.mkdtemp
    def record_mkdtemp(*args, **kwargs):
        result = original_mkdtemp(*args, **kwargs)
        created.append(Path(result))
        return result
    monkeypatch.setattr(e57_geometry.tempfile, "mkdtemp", record_mkdtemp)
    with pytest.raises(InterruptedError, match="before worker startup"):
        import_cartesian_scan(path, is_running=lambda: False)
    assert len(created) == 1
    assert not created[0].exists()


def test_gui_e57_export_reuses_cartesian_exporter_and_rejects_transform_edits(monkeypatch):
    from dpVision.parsers.parserE57 import ParserE57
    from dpVision.sphereGrid import SphereGrid
    from dpVision.transform import Transform

    xyz = np.asarray([[[1.0, 2.0, 3.0]]], dtype=np.float32)
    grid = SphereGrid.from_cartesian_xyz(xyz, unit="m")
    grid.e57_pose_matrix = np.eye(4, dtype=np.float64)
    scan = Transform()
    expected_pose = np.eye(4, dtype=np.float64)
    expected_pose[:3, :] *= 1000.0
    scan.fromNumPy(expected_pose)
    scan.addChild(grid)
    root = Transform()
    root.addChild(scan)
    exported = []
    monkeypatch.setattr(ParserE57, "save_organized_scans",
                        staticmethod(lambda grids, path: exported.append((list(grids), path))))

    assert ParserE57.save(root, "accepted.e57")
    assert exported == [([grid], "accepted.e57")]
    scan.matrix[0, 3] = 5.0
    with pytest.raises(ValueError, match="user-modified scene transforms"):
        ParserE57.save(root, "edited.e57")
    assert len(exported) == 1


def test_cartesian_properties_hide_angular_values_and_disable_uncertainty():
    from PyQt5.QtWidgets import QApplication
    from dpVision.gui.propSphereGrid import PropSphereGrid
    from dpVision.sphereGrid import DisplayMode, SphereGrid

    app = QApplication.instance() or QApplication([])
    grid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[1.0, 0.0, 0.0]]], dtype=np.float32), unit="m")
    properties = PropSphereGrid(grid)
    properties.updateProperties()
    assert properties.lbl_az_label.isHidden()
    assert properties.lbl_el_label.isHidden()
    uncertainty_index = next(i for i, item in enumerate(
        [properties.mode_combo.itemText(i) for i in range(properties.mode_combo.count())])
        if "Uncertainty" in item)
    assert not properties.mode_combo.model().item(uncertainty_index).isEnabled()
    assert properties.lbl_pts.text() == "1"
    properties.close()
    del app


def test_color_source_provenance_tooltip_does_not_expand_properties_panel():
    from PyQt5.QtWidgets import QApplication, QSizePolicy
    from dpVision.gui.propSphereGrid import PropSphereGrid
    from dpVision.sphereGrid import SphereGrid

    app = QApplication.instance() or QApplication([])
    grid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[1.0, 0.0, 0.0]]], dtype=np.float32), unit="m")
    full_path = "C:/" + "very-long-folder-name/" * 20 + "scan-color.jpeg"
    grid.e57_color_provenance = {
        "source": "associated_external_jpeg",
        "filename": full_path,
        "source_dimensions": [8192, 4096],
        "layout": "column-major mirrored image association",
        "mapping_policy": "bilinear_resize_to_point_grid",
    }
    properties = PropSphereGrid(grid)
    try:
        properties.updateProperties()
        assert properties.lbl_color_source.text() == "External image"
        assert full_path in properties.lbl_color_source.toolTip()
        assert "column-major mirrored image association" in properties.lbl_color_source.toolTip()
        assert "bilinear_resize_to_point_grid" in properties.lbl_color_source.toolTip()
        assert properties.lbl_color_source.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
        assert properties.minimumSizeHint().width() < 500
    finally:
        properties.close()
        app.processEvents()
