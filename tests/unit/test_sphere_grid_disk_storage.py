import copy
import gc
import os
import time

import numpy as np
import pytest

from dpVision.sphereGrid import SphereGrid


def _fixture():
    xyz = np.arange(6 * 5 * 3, dtype=np.float32).reshape(6, 5, 3)
    xyz[1, 2] = np.nan
    presence = np.ones((6, 5), dtype=np.bool_)
    presence[4, 3] = False
    validity = np.isfinite(xyz).all(axis=-1) & presence
    intensity = np.linspace(0, 1, 30, dtype=np.float32).reshape(6, 5)
    rgb = np.arange(6 * 5 * 3, dtype=np.uint8).reshape(6, 5, 3)
    return xyz, validity, presence, intensity, rgb


def test_disk_storage_preserves_geometry_attributes_and_metadata(tmp_path):
    xyz, validity, presence, intensity, rgb = _fixture()
    resident = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=presence,
        intensity=intensity, rgb=rgb, acquisition_origin=(1, 2, 3),
        row_index_offset=17, column_index_offset=29, unit="mm")
    mapped = SphereGrid.create_cartesian_npy(
        xyz, directory=tmp_path / "arrays", validity=validity,
        source_record_mask=presence, intensity=intensity, rgb=rgb,
        acquisition_origin=(1, 2, 3), row_index_offset=17,
        column_index_offset=29, unit="mm")

    assert mapped.cartesian_xyz.dtype == np.float32
    assert np.array_equal(mapped.cartesian_xyz, xyz, equal_nan=True)
    assert np.array_equal(mapped.validity, resident.validity)
    assert np.array_equal(mapped.source_record_mask, presence)
    assert np.array_equal(mapped.intensity, intensity)
    assert np.array_equal(mapped.rgb, rgb)
    assert mapped.get_xyz(1, 2).dtype == np.float32
    assert mapped.get_grid_indices(2, 3) == (19, 32)
    assert mapped.unit == resident.unit == "mm"
    assert mapped.get_range(0, 0) == resident.get_range(0, 0)
    assert mapped.getLocalBB() == resident.getLocalBB()
    assert mapped.content_fingerprint().digest == resident.content_fingerprint().digest
    assert not mapped.cartesian_xyz.flags.writeable


def test_disk_storage_derives_validity_in_row_blocks_when_omitted(tmp_path):
    xyz, _validity, presence, _, _ = _fixture()
    mapped = SphereGrid.create_cartesian_npy(
        xyz, directory=tmp_path / "arrays", source_record_mask=presence)
    expected = np.isfinite(xyz).all(axis=-1) & presence
    np.testing.assert_array_equal(mapped.validity, expected)


def test_disk_blocks_and_selected_reads_match_resident(tmp_path):
    xyz, validity, presence, intensity, rgb = _fixture()
    resident = SphereGrid.from_cartesian_xyz(xyz, validity=validity,
        source_record_mask=presence, intensity=intensity, rgb=rgb)
    mapped = SphereGrid.create_cartesian_npy(xyz, directory=tmp_path / "arrays",
        validity=validity, source_record_mask=presence, intensity=intensity, rgb=rgb)
    for left, right in zip(resident.iter_xyz_blocks(7), mapped.iter_xyz_blocks(7)):
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(left, right))
    rows = np.array([0, 2, 5])
    cols = np.array([1, 3, 4])
    assert np.array_equal(mapped.get_xyz_at_indices(rows, cols),
                          resident.get_xyz_at_indices(rows, cols), equal_nan=True)
    assert mapped._bake_cartesian_vbo().shape == resident._bake_cartesian_vbo().shape
    assert np.array_equal(mapped._bake_cartesian_vbo(),
                          resident._bake_cartesian_vbo(), equal_nan=True)


def test_disk_c_order_blocks_share_xyz_and_validity_mappings(tmp_path):
    xyz, validity, *_ = _fixture()
    grid = SphereGrid.create_cartesian_npy(
        xyz, directory=tmp_path / "arrays", validity=validity)
    for array in (grid.cartesian_xyz, grid.validity):
        assert array.flags.c_contiguous
    blocks = list(grid.iter_xyz_blocks(7))
    assert all(np.shares_memory(block[2], grid.cartesian_xyz) for block in blocks)
    assert all(np.shares_memory(block[3], grid.validity) for block in blocks)
    assert all(len(block[2]) < grid.cartesian_xyz.shape[0] * grid.cartesian_xyz.shape[1]
               for block in blocks)


def test_disk_opener_rejects_external_fortran_order_arrays(tmp_path):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / "fortran"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    np.save(directory / "xyz.npy", np.asfortranarray(xyz))
    with pytest.raises(ValueError, match="C-contiguous"):
        SphereGrid.from_cartesian_npy(directory)


def test_between_cell_rgb_interpolation_and_vbo_match_resident(tmp_path):
    xyz = np.arange(6 * 5 * 3, dtype=np.float32).reshape(6, 5, 3)
    rgb = np.arange(5 * 4 * 3, dtype=np.uint8).reshape(5, 4, 3)
    validity = np.ones((6, 5), dtype=np.bool_)
    resident = SphereGrid.from_cartesian_xyz(xyz, validity=validity, rgb=rgb)
    mapped = SphereGrid.create_cartesian_npy(
        xyz, directory=tmp_path / "arrays", validity=validity, rgb=rgb)
    rows = np.array([0, 1, 2, 5])
    columns = np.array([0, 1, 3, 4])
    np.testing.assert_array_equal(mapped.get_rgb_at_indices(rows, columns),
                                  resident.get_rgb_at_indices(rows, columns))
    assert mapped._bake_cartesian_vbo().dtype == resident._bake_cartesian_vbo().dtype
    np.testing.assert_array_equal(mapped._bake_cartesian_vbo(),
                                  resident._bake_cartesian_vbo())


def test_disk_storage_rejects_incompatible_rgb_dimensions(tmp_path):
    xyz = np.zeros((4, 5, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="RGB|rgb"):
        SphereGrid.create_cartesian_npy(
            xyz, directory=tmp_path / "bad-rgb", rgb=np.zeros((3, 3, 3), np.uint8))


def test_disk_unit_argument_is_an_assertion_not_an_override(tmp_path):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / "unit"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity, unit="m")
    with pytest.raises(ValueError, match="does not match stored unit"):
        SphereGrid.from_cartesian_npy(directory, unit="mm")


@pytest.mark.parametrize("manifest", ["[]", "null", "{\"schema\":\"spheregrid-cartesian-npy-v1\",\"shape\":[1,1],\"arrays\":[],\"metadata\":{}}"])
def test_manifest_json_roots_and_collections_must_be_objects(tmp_path, manifest):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / "manifest"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    (directory / "spheregrid-storage.json").write_text(manifest, encoding="utf-8")
    with pytest.raises(ValueError, match="manifest|arrays"):
        SphereGrid.from_cartesian_npy(directory)


@pytest.mark.parametrize("metadata", [
    {"unit": []}, {"acquisition_origin": [0, 0, float("nan")]},
    {"row_index_offset": True}, {"local_coordinate_system": 2},
])
def test_manifest_metadata_is_validated(tmp_path, metadata):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / "metadata"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    path = directory / "spheregrid-storage.json"
    record = __import__("json").loads(path.read_text(encoding="utf-8"))
    record["metadata"].update(metadata)
    path.write_text(__import__("json").dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata|unit|origin|offset|coordinate"):
        SphereGrid.from_cartesian_npy(directory)


def test_disk_storage_is_read_only_and_deepcopy_shares_mapping(tmp_path):
    xyz, validity, presence, intensity, rgb = _fixture()
    mapped = SphereGrid.create_cartesian_npy(xyz, directory=tmp_path / "arrays",
        validity=validity, source_record_mask=presence, intensity=intensity, rgb=rgb)
    clone = copy.deepcopy(mapped)
    assert clone.cartesian_xyz is mapped.cartesian_xyz or np.shares_memory(
        clone.cartesian_xyz, mapped.cartesian_xyz)
    for action in (lambda: mapped.replace_cartesian_geometry(xyz),
                   lambda: mapped.set_geometry_validity(validity),
                   lambda: mapped.set_acquisition_origin((0, 0, 0)),
                   lambda: setattr(mapped, "intensity", intensity),
                   lambda: setattr(mapped, "unit", "mm"),
                   lambda: setattr(mapped, "row_index_offset", 3),
                   mapped.mark_attributes_changed):
        with pytest.raises(NotImplementedError, match="read-only disk-backed"):
            action()


def test_disk_render_preparation_does_not_copy_authoritative_xyz(tmp_path, monkeypatch):
    xyz, validity, presence, intensity, rgb = _fixture()
    mapped = SphereGrid.create_cartesian_npy(xyz, directory=tmp_path / "arrays",
        validity=validity, source_record_mask=presence, intensity=intensity, rgb=rgb)
    assert isinstance(mapped._xyz.base, np.memmap)
    original_array = np.array

    def reject_geometry_copy(value, *args, **kwargs):
        if isinstance(value, np.ndarray) and value.shape == mapped._xyz.shape and np.shares_memory(value, mapped._xyz):
            raise AssertionError("render preparation copied full authoritative XYZ")
        return original_array(value, *args, **kwargs)

    monkeypatch.setattr(np, "array", reject_geometry_copy)
    output = mapped._bake_cartesian_vbo()
    assert output.shape[1] == 9
    assert not np.shares_memory(output, mapped._xyz)


def test_disk_backing_is_never_deleted_when_externally_owned(tmp_path):
    xyz, validity, _, _, _ = _fixture()
    directory = tmp_path / "external"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    grid = SphereGrid.from_cartesian_npy(directory)
    del grid
    gc.collect()
    assert directory.exists()


def test_temporary_storage_cannot_claim_a_caller_owned_directory(tmp_path):
    xyz, validity, _, _, _ = _fixture()
    directory = tmp_path / "caller-owned"
    directory.mkdir()
    sentinel = directory / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="caller-owned directory"):
        SphereGrid.create_cartesian_npy(
            xyz, directory=directory, validity=validity, temporary=True)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_disk_backed_cartesian_e57_export_round_trip(tmp_path):
    from dpVision.parsers.e57_geometry import export_cartesian_scans, import_cartesian_scan

    xyz = np.asarray([[[1., 2., 3.], [4.25, 5., 6.]],
                      [[7., 8., 9.], [10., 11., 12.]]], dtype=np.float64)
    validity = np.asarray([[True, False], [True, True]])
    presence = np.asarray([[True, True], [True, False]])
    mapped = SphereGrid.create_cartesian_npy(
        xyz, directory=tmp_path / "backing", validity=validity,
        source_record_mask=presence)
    output = tmp_path / "mapped-roundtrip.e57"
    export_cartesian_scans([mapped], output)
    result = import_cartesian_scan(output)
    assert result.geometry_mode == SphereGrid.CARTESIAN_XYZ64
    np.testing.assert_array_equal(result.source_record_mask, presence)
    np.testing.assert_array_equal(result.validity, validity & presence)
    np.testing.assert_array_equal(result.cartesian_xyz[presence], xyz[presence])


def test_temporary_storage_waits_for_outstanding_array_views(tmp_path):
    xyz, validity, presence, intensity, rgb = _fixture()
    grid = SphereGrid.create_cartesian_npy(
        xyz, validity=validity, source_record_mask=presence,
        intensity=intensity, rgb=rgb, temporary=True)
    clone = copy.deepcopy(grid)
    directory = grid._storage.directory
    view = grid.get_xyz(0, 0)
    del grid, clone
    gc.collect()
    assert directory.exists()
    assert np.array_equal(view, xyz[0, 0])
    del view
    gc.collect()
    deadline = time.monotonic() + 2.0
    while directory.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not directory.exists()


def test_temporary_storage_waits_for_shared_deep_copy(tmp_path):
    xyz, validity, *_ = _fixture()
    grid = SphereGrid.create_cartesian_npy(xyz, validity=validity, temporary=True)
    clone = copy.deepcopy(grid)
    directory = grid._storage.directory
    del grid
    gc.collect()
    assert directory.exists()
    assert np.array_equal(clone.cartesian_xyz, xyz, equal_nan=True)
    del clone
    gc.collect()
    deadline = time.monotonic() + 2.0
    while directory.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not directory.exists()


def test_temporary_creation_failure_removes_partial_collection(tmp_path, monkeypatch):
    from dpVision import cartesianStorage

    xyz, validity, *_ = _fixture()
    created = tmp_path / "temporary-output"
    monkeypatch.setattr(cartesianStorage.tempfile, "mkdtemp",
                        lambda **_kwargs: str(created.mkdir() or created))
    original_dumps = cartesianStorage.json.dumps
    monkeypatch.setattr(cartesianStorage.json, "dumps",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("write failed")))
    with pytest.raises(RuntimeError, match="write failed"):
        SphereGrid.create_cartesian_npy(xyz, validity=validity, temporary=True)
    assert not created.exists()
    monkeypatch.setattr(cartesianStorage.json, "dumps", original_dumps)


def test_temporary_cleanup_failure_is_logged(monkeypatch, caplog, tmp_path):
    from dpVision import cartesianStorage

    monkeypatch.setattr(cartesianStorage, "_TEMPORARY_CLEANUP_ATTEMPTS", 1)
    directory = tmp_path / "still-here"
    directory.mkdir()
    monkeypatch.setattr(cartesianStorage.shutil, "rmtree", lambda _path: None)
    assert not cartesianStorage._remove_temporary_directory(directory)
    assert "Could not remove temporary SphereGrid storage directory" in caplog.text


@pytest.mark.parametrize("bad", ["missing", "truncated", "wrong-shape", "wrong-schema"])
def test_malformed_disk_storage_fails_clearly(tmp_path, bad):
    xyz, validity, _, _, _ = _fixture()
    directory = tmp_path / bad
    grid = SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    del grid
    if bad == "missing":
        (directory / "xyz.npy").unlink()
    elif bad == "truncated":
        (directory / "xyz.npy").write_bytes(b"not an npy")
    elif bad == "wrong-shape":
        np.save(directory / "xyz.npy", np.zeros((2, 2, 3), dtype=np.float32))
    else:
        (directory / "spheregrid-storage.json").write_text(
            '{"schema":"unknown"}', encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        SphereGrid.from_cartesian_npy(directory)
    if bad == "wrong-shape":
        (directory / "xyz.npy").rename(directory / "xyz-released.npy")


@pytest.mark.parametrize("filename", [None, [], "../xyz.npy", "other.npy"])
def test_manifest_backing_filename_must_be_fixed_string(tmp_path, filename):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / "filename"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    path = directory / "spheregrid-storage.json"
    record = __import__("json").loads(path.read_text(encoding="utf-8"))
    record["arrays"]["xyz"] = filename
    path.write_text(__import__("json").dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="xyz|filename"):
        SphereGrid.from_cartesian_npy(directory)


def test_manifest_symlink_backing_file_is_rejected(tmp_path):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / "linked"
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    outside = tmp_path / "outside.npy"
    np.save(outside, xyz)
    backing = directory / "xyz.npy"
    backing.unlink()
    try:
        os.symlink(outside, backing)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlink creation unavailable: {error}")
    with pytest.raises(ValueError, match="symlink or reparse"):
        SphereGrid.from_cartesian_npy(directory)


@pytest.mark.parametrize("change, message", [
    ("missing-arrays", "arrays"),
    ("missing-xyz", "xyz and validity"),
    ("unsupported-array", "unsupported entries"),
    ("missing-metadata", "metadata"),
    ("unsupported-root", "unsupported fields"),
])
def test_manifest_rejects_missing_or_incompatible_fields(tmp_path, change, message):
    xyz, validity, *_ = _fixture()
    directory = tmp_path / change
    SphereGrid.create_cartesian_npy(xyz, directory=directory, validity=validity)
    path = directory / "spheregrid-storage.json"
    record = __import__("json").loads(path.read_text(encoding="utf-8"))
    if change == "missing-arrays":
        del record["arrays"]
    elif change == "missing-xyz":
        del record["arrays"]["xyz"]
    elif change == "unsupported-array":
        record["arrays"]["faces"] = "faces.npy"
    elif change == "missing-metadata":
        del record["metadata"]
    else:
        record["version"] = 1
    path.write_text(__import__("json").dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        SphereGrid.from_cartesian_npy(directory)
