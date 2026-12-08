"""Regression tests for the production legacy organized E57 importer and rendering."""
import json
from pathlib import Path

import numpy as np

from dpVision.parsers._e57_subprocess import _process_cartesian, _process_spherical
from dpVision.parsers.parserE57 import _sphere_grid_to_e57_scan
from dpVision.sphereGrid import SphereGrid



class Header:
    rowMaximum = 1
    columnMaximum = 2
    intensityMinimum = 0
    intensityMaximum = 1


def xyz_from_spherical(r, az_rad, el_rad, dtype=np.float64):
    """Independent E57 coordinate convention used as a test oracle."""
    r, az, el = (np.asarray(v, dtype=dtype) for v in (r, az_rad, el_rad))
    with np.errstate(invalid="ignore", over="ignore"):
        ce = np.cos(el)
        return np.stack((r * ce * np.cos(az), r * ce * np.sin(az), r * np.sin(el)), axis=-1)


def test_cartesian_processing_characterizes_duplicate_and_arithmetic_angles():
    raw = {
        "cartesianX": np.array([-1., -1., 1.]),
        "cartesianY": np.array([.001, -.001, 0.]),
        "cartesianZ": np.array([0., 0., 0.]),
        "rowIndex": np.array([0, 0, 1]),
        "columnIndex": np.array([0, 0, 2]),
    }
    arrays = {}
    meta = _process_cartesian(Header(), raw, "s", arrays)
    assert meta["type"] == "sphere_grid"
    assert arrays["s_range_map"][0, 0] == np.float32(np.hypot(1., .001))  # last duplicate wins
    # Arithmetic averaging around the seam is near zero, not near +/-180.
    assert abs(float(arrays["s_az_per_col"][0])) < 1.


def test_spherical_processor_does_not_apply_invalid_state_before_averaging():
    raw = {"sphericalRange": np.array([1., 1., 1.]),
           "sphericalAzimuth": np.deg2rad(np.array([0., 90., 9999.])),
           "sphericalElevation": np.deg2rad(np.array([0., 0., 9999.])),
           "sphericalInvalidState": np.array([0, 0, 1]),
           "rowIndex": np.array([0, 1, 1]), "columnIndex": np.array([0, 1, 2])}
    arrays = {}
    _process_spherical(Header(), raw, "s", arrays)
    assert arrays["s_az_per_col"][2] > 1000  # characterized production behavior


def test_shuffled_explicit_records_preserve_grid_correspondence():
    data = {"cartesianX": np.array([1., 2., 3., 4., 5., 6.]),
            "cartesianY": np.zeros(6), "cartesianZ": np.zeros(6),
            "rowIndex": np.array([0, 0, 0, 1, 1, 1]),
            "columnIndex": np.array([0, 1, 2, 0, 1, 2])}
    a = {}; _process_cartesian(Header(), {k: v.copy() for k, v in data.items()}, "s", a)
    order = np.array([5, 2, 0, 4, 1, 3])
    b = {}; _process_cartesian(Header(), {k: v[order].copy() for k, v in data.items()}, "s", b)
    np.testing.assert_array_equal(a["s_range_map"], b["s_range_map"])


def test_nonzero_index_minimum_leaves_leading_cells_and_out_of_bounds_fails():
    class LargerHeader(Header):
        rowMaximum = 2
    data = {"cartesianX": np.array([1., 2.]), "cartesianY": np.zeros(2),
            "cartesianZ": np.zeros(2), "rowIndex": np.array([1, 2]),
            "columnIndex": np.array([1, 2])}
    arrays = {}; _process_cartesian(LargerHeader(), data, "s", arrays)
    assert np.isnan(arrays["s_range_map"][0]).all()
    data["rowIndex"] = np.array([1, 3])
    data.update({"cartesianX": np.array([1., 2.]), "cartesianY": np.zeros(2),
                 "cartesianZ": np.zeros(2), "columnIndex": np.array([1, 2])})
    try:
        _process_cartesian(LargerHeader(), data, "o", {})
    except IndexError:
        pass
    else:
        raise AssertionError("production indexing should expose out-of-bounds indices")


def test_cartesian_missing_indices_use_record_order_fallback_and_incomplete_is_ambiguous():
    complete = {"cartesianX": np.ones(6), "cartesianY": np.zeros(6), "cartesianZ": np.zeros(6)}
    arrays = {}
    _process_cartesian(Header(), complete.copy(), "s", arrays)
    assert np.all(np.isfinite(arrays["s_range_map"]))
    partial = {"cartesianX": np.ones(3), "cartesianY": np.zeros(3), "cartesianZ": np.zeros(3)}
    arrays = {}
    _process_cartesian(Header(), partial.copy(), "s", arrays)
    assert np.isfinite(arrays["s_range_map"]).sum() == 3


def test_importer_does_not_normalize_nonzero_index_minima_or_remove_cartesian_invalids():
    data = {"cartesianX": np.array([1., 999.]), "cartesianY": np.zeros(2),
            "cartesianZ": np.zeros(2), "rowIndex": np.array([0, 1]),
            "columnIndex": np.array([0, 1]), "cartesianInvalidState": np.array([0, 1])}
    arrays = {}
    _process_cartesian(Header(), data, "s", arrays)
    assert arrays["s_range_map"][1, 1] == 999.


def test_empty_rows_and_columns_remain_nan_in_averaged_angle_vectors():
    raw = {"cartesianX": np.array([1.]), "cartesianY": np.array([0.]),
           "cartesianZ": np.array([0.]), "rowIndex": np.array([0]),
           "columnIndex": np.array([0])}
    arrays = {}
    _process_cartesian(Header(), raw, "s", arrays)
    assert np.isnan(arrays["s_el_per_row"][1])
    assert np.isnan(arrays["s_az_per_col"][1:]).all()


def test_nontrivial_pose_and_meter_to_millimeter_transform_is_applied_once():
    from dpVision.parsers.parserE57 import _build_objects_from_npz
    import json
    import tempfile
    pose = np.eye(4); pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    pose[:3, 3] = [1.25, -2.5, 0.75]
    arrays = {"meta": np.array(json.dumps({"label": "x", "labels": ["s"], "scans": [
        {"type": "sphere_grid", "rows": 1, "cols": 1, "az_min": 0, "az_max": 1,
         "el_min": 0, "el_max": 1, "origin": [0, 0, 0], "has_intensity": False,
         "has_rgb": False, "pose_matrix": pose.ravel().tolist()}]}), dtype=object),
        "scan_0_range_map": np.ones((1, 1), dtype=np.float32)}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "fixture.npz"; np.savez(path, **arrays)
        root = _build_objects_from_npz(path)
    grid = root.children()[0].children()[0]
    np.testing.assert_allclose(grid.getGlobalTransformation()[:3, 3], [1250, -2500, 750])
    np.testing.assert_allclose(grid.pose_matrix[:3, 3], [1.25, -2.5, .75])
    local = grid.to_point_cloud().m_vertices[0].astype(np.float64)
    expected = (pose[:3, :3] @ local + pose[:3, 3]) * 1000.
    actual = grid.getGlobalTransformation()[:3, :3] @ local + grid.getGlobalTransformation()[:3, 3]
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_vbo_and_export_match_stored_angle_reconstruction():
    grid = SphereGrid([[2., 3.], [4., 5.]], azimuth_range=(-180, 180),
                      elevation_range=(-90, 90), az_per_col=[-120., 75.],
                      el_per_row=[-35., 42.], origin=(1., 2., 3.))
    vbo = grid._bake_vbo()
    exported = _sphere_grid_to_e57_scan(grid)
    np.testing.assert_allclose(vbo[:, :3], np.column_stack((exported["cartesianX"],
                                                           exported["cartesianY"],
                                                           exported["cartesianZ"])),
                               rtol=2e-6, atol=2e-6)
    rows, cols = np.indices(grid.shape)
    expected = xyz_from_spherical(grid.range_map.astype(np.float64),
                                       np.deg2rad(grid._az_per_col.astype(np.float64)[cols]),
                                       np.deg2rad(grid._el_per_row.astype(np.float64)[rows])) + grid.origin
    np.testing.assert_allclose(vbo[:, :3], expected.reshape(-1, 3), rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(np.column_stack((exported["cartesianX"], exported["cartesianY"],
                                                exported["cartesianZ"])),
                               expected.reshape(-1, 3), rtol=1e-14, atol=1e-14)


def test_regular_subsample_uses_original_vbo_angle_indices():
    grid = SphereGrid(np.ones((5, 7)), azimuth_range=(-180, 180), elevation_range=(-90, 90),
                      az_per_col=np.linspace(-150, 150, 7), el_per_row=np.linspace(-60, 60, 5))
    import dpVision.sphereGrid as module
    old = module._GPU_MAX_PIXELS
    try:
        module._GPU_MAX_PIXELS = 3
        vbo = grid._bake_vbo()
    finally:
        module._GPU_MAX_PIXELS = old
    # Stored vectors are subsampled at source indices 0, step, ... .
    step = max(2, int(np.ceil(np.sqrt(35 / 3))))
    first = xyz_from_spherical(np.float32(1), np.deg2rad(np.float32(-150)),
                                    np.deg2rad(np.float32(-60)), dtype=np.float32)
    np.testing.assert_allclose(vbo[0, :3], first, atol=1e-7)
