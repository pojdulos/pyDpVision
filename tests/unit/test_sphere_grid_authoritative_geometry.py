from __future__ import annotations

import numpy as np
import pytest

from dpVision.parsers.parserE57 import ParserE57, _sphere_grid_to_e57_scan
from dpVision.object import Object
from dpVision.sphereGrid import DisplayMode, SphereGrid
from dpVision.fingerprint import FingerprintStatus


@pytest.mark.parametrize("dtype,mode", [
    (np.float32, SphereGrid.CARTESIAN_XYZ32),
    (np.float64, SphereGrid.CARTESIAN_XYZ64),
])
def test_cartesian_factory_preserves_owned_dtype_and_zero_coordinates(dtype, mode):
    source = np.asarray([[[0, 0, 0], [1.25, -2.5, 3.75]]], dtype=dtype)
    grid = SphereGrid.from_cartesian_xyz(source, acquisition_origin=(100, 200, 300))

    assert grid.geometry_mode == mode
    assert grid.shape == (1, 2)
    assert grid.cartesian_xyz.dtype == np.dtype(dtype)
    assert grid.cartesian_xyz.nbytes == source.nbytes
    assert grid.validity.tolist() == [[True, True]]
    np.testing.assert_array_equal(grid.get_xyz(0, 0), source[0, 0])
    assert grid.get_xyz(0, 0).dtype == np.dtype(dtype)
    np.testing.assert_array_equal(grid.get_xyz(0, 1), source[0, 1])
    indexed = grid.get_xyz_at_indices(np.array([0, 0]), np.array([0, 1]))
    assert indexed.dtype == np.dtype(dtype)
    assert not indexed.flags.writeable
    np.testing.assert_array_equal(indexed, source[0])
    bounds = grid.getLocalBB()
    assert bounds[0]
    assert bounds[1] == pytest.approx([0., -2.5, 0.])
    assert bounds[2] == pytest.approx([1.25, 0., 3.75])
    assert not np.shares_memory(source, grid.cartesian_xyz)

    source[0, 1, 0] = 77
    assert grid.get_xyz(0, 1)[0] == dtype(1.25)
    with pytest.raises(ValueError):
        grid.cartesian_xyz[0, 0, 0] = 1
    assert set(("_xyz", "_mask")).issubset(grid.__dict__)
    assert grid.__dict__["_range"] is None
    assert grid.__dict__["_az_per_col"] is None
    assert grid.__dict__["_el_per_row"] is None


def test_indexed_accessors_reject_negative_and_out_of_bounds_grid_indices():
    grid = SphereGrid.from_cartesian_xyz(
        np.arange(18, dtype=np.float32).reshape(2, 3, 3),
        intensity=np.arange(6, dtype=np.float32).reshape(2, 3),
        rgb=np.zeros((2, 3, 3), dtype=np.uint8),
        source_record_mask=np.ones((2, 3), dtype=np.bool_))
    accessors = (grid.get_xyz_at_indices, grid.get_validity_at_indices,
                 grid.get_source_record_presence_at_indices,
                 grid.get_intensity_at_indices, grid.get_rgb_at_indices)
    for accessor in accessors:
        with pytest.raises(IndexError):
            accessor([-1], [0])
        with pytest.raises(IndexError):
            accessor([0], [3])
    assert grid.get_xyz_at_indices([1], [2]).shape == (1, 3)


def test_cartesian_manual_range_skips_global_statistics(monkeypatch):
    grid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[0., 0., 0.], [1., 0., 0.]]], dtype=np.float32),
        intensity=np.asarray([[0.1, 0.9]], dtype=np.float32))
    grid.vmin, grid.vmax = 0.25, 0.75
    monkeypatch.setattr(grid, "_get_cartesian_color_bounds",
                        lambda _channel: pytest.fail("manual range initialized automatic statistics"))
    assert grid.get_colormap_range() == (0.25, 0.75)


def test_spherical_cached_color_range_does_not_rescan_sample_arrays(monkeypatch):
    grid = SphereGrid(np.asarray([[1., 2.], [3., 4.]], dtype=np.float32))
    grid.display_mode = DisplayMode.RANGE_COLOR
    assert grid.get_colormap_range() == (1., 4.)
    monkeypatch.setattr(grid, "_range", None)
    monkeypatch.setattr(grid, "_mask", None)
    assert grid.get_colormap_range() == (1., 4.)


def test_cartesian_color_statistics_read_only_requested_channel(monkeypatch):
    grid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[0., 0., 0.], [3., 4., 0.]]], dtype=np.float32),
        intensity=np.asarray([[0.2, 0.8]], dtype=np.float32),
        rgb=np.zeros((1, 2, 3), dtype=np.uint8))
    monkeypatch.setattr(grid, "get_rgb_at_indices",
                        lambda *_: pytest.fail("unused RGB channel was read"))
    monkeypatch.setattr(grid, "get_xyz_at_indices",
                        lambda *_: pytest.fail("intensity statistics read XYZ"))
    grid.display_mode = DisplayMode.INTENSITY
    assert grid.get_colormap_range() == pytest.approx((0.2, 0.8))
    monkeypatch.undo()
    monkeypatch.setattr(grid, "get_rgb_at_indices",
                        lambda *_: pytest.fail("range statistics read RGB"))
    grid.display_mode = DisplayMode.RANGE_COLOR
    assert grid.get_colormap_range() == pytest.approx((0., 5.))


def test_cartesian_blocks_preserve_original_index_correspondence_and_validity():
    xyz = np.arange(30, dtype=np.float64).reshape(2, 5, 3)
    validity = np.ones((2, 5), dtype=np.bool_)
    validity[0, 2] = False
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, row_index_offset=11, column_index_offset=27)

    blocks = list(grid.iter_xyz_blocks(block_size=3))
    assert [len(block[2]) for block in blocks] == [3, 3, 3, 1]
    rows = np.concatenate([block[0] for block in blocks])
    columns = np.concatenate([block[1] for block in blocks])
    points = np.concatenate([block[2] for block in blocks])
    masks = np.concatenate([block[3] for block in blocks])
    np.testing.assert_array_equal(rows, [11] * 5 + [12] * 5)
    np.testing.assert_array_equal(columns, list(range(27, 32)) * 2)
    np.testing.assert_array_equal(points, xyz.reshape(-1, 3))
    np.testing.assert_array_equal(masks, validity.reshape(-1))
    assert grid.get_grid_indices(1, 4) == (12, 31)
    assert not grid.is_valid(0, 2)
    assert grid.get_range(1, 4) == pytest.approx(np.linalg.norm(xyz[1, 4]))


def test_cartesian_explicit_validity_nonfinite_and_zero_rules():
    xyz = np.asarray([[[0., 0., 0.], [np.nan, 1., 2.], [3., 4., 5.]]],
                     dtype=np.float64)
    validity = np.asarray([[True, True, False]], dtype=np.bool_)
    grid = SphereGrid.from_cartesian_xyz(xyz, validity=validity)
    assert grid.validity.tolist() == [[True, False, False]]
    assert grid.get_xyz(0, 0).tolist() == [0., 0., 0.]
    assert grid.get_range(0, 0) == 0.0
    grid.set_geometry_validity(np.asarray([[False, True, True]], dtype=np.bool_))
    assert grid.validity.tolist() == [[False, False, True]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cartesian_range_is_acquisition_relative_and_stable(dtype):
    origin = np.asarray([10.25, -20.5, 30.75], dtype=np.float64)
    xyz = np.asarray([[origin, origin + [3., 4., 12.],
                       origin + [1.e-320, 1.e-320, 1.e-320]]], dtype=dtype)
    grid = SphereGrid.from_cartesian_xyz(xyz, acquisition_origin=origin)
    assert grid.get_range(0, 0) == 0.0
    assert grid.get_range(0, 1) == pytest.approx(13.0)
    if dtype is np.float64:
        tiny = SphereGrid.from_cartesian_xyz(
            np.asarray([[[1.e-320, 1.e-320, 1.e-320]]], dtype=np.float64))
        assert tiny.get_range(0, 0) > 0.0
        huge = SphereGrid.from_cartesian_xyz(
            np.asarray([[[1.e308, 1.e308, 1.e308]]], dtype=np.float64))
        assert huge.get_range(0, 0) == pytest.approx(np.sqrt(3) * 1.e308)


def test_equivalent_spherical_and_cartesian_samples_have_equal_ranges():
    origin = np.asarray([10., -4., 2.], dtype=np.float64)
    azimuth = np.asarray([-45., 20., 135.], dtype=np.float32)
    elevation = np.asarray([-30., 0., 45.], dtype=np.float32)
    radius = np.asarray([[2., 3., 5.], [7., 11., 13.], [17., 19., 23.]],
                        dtype=np.float32)
    spherical = SphereGrid(radius, az_per_col=azimuth, el_per_row=elevation,
                           origin=origin)
    xyz = np.stack([
        spherical.get_xyz(r, c) for r in range(3) for c in range(3)
    ]).reshape(3, 3, 3).astype(np.float64)
    cartesian = SphereGrid.from_cartesian_xyz(xyz, acquisition_origin=origin)
    for row in range(3):
        for column in range(3):
            assert cartesian.get_range(row, column) == pytest.approx(
                spherical.get_range(row, column), rel=2e-7, abs=2e-7)


def test_cartesian_validity_replacement_preserves_or_explicitly_changes_mask():
    xyz = np.asarray([[[0., 0., 0.], [1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]])
    validity = np.asarray([[True, False, True, True]])
    grid = SphereGrid.from_cartesian_xyz(xyz, validity=validity)
    replacement = xyz.copy()
    replacement[0, 2, 0] = np.nan
    grid.replace_cartesian_geometry(replacement)
    assert grid.validity.tolist() == [[True, False, False, True]]
    # Finite zero-filled missing samples and explicitly invalid finite samples
    # retain their prior validity state unless a mask is supplied.
    grid.replace_cartesian_geometry(np.zeros_like(xyz))
    assert grid.validity.tolist() == [[True, False, False, True]]
    grid.replace_cartesian_geometry(np.zeros_like(xyz), validity=np.ones((1, 4), bool))
    assert grid.validity.tolist() == [[True, True, True, True]]


def test_cartesian_replacement_rejects_malformed_input_atomically():
    grid = SphereGrid.from_cartesian_xyz(np.ones((1, 2, 3), dtype=np.float32),
                                         acquisition_origin=(1.123456789, 0, 0))
    before_xyz = grid.cartesian_xyz.copy()
    before_mask = grid.validity.copy()
    before_origin = grid.acquisition_origin.copy()
    before_fingerprint = grid.content_fingerprint().digest
    with pytest.raises(ValueError):
        grid.replace_cartesian_geometry(np.zeros((2, 2, 3), dtype=np.float64),
                                        validity=np.ones((1, 2), bool))
    with pytest.raises(ValueError):
        grid.replace_cartesian_geometry(np.zeros((1, 2, 3), dtype=np.float64),
                                        validity=np.ones((2, 1), bool))
    np.testing.assert_array_equal(grid.cartesian_xyz, before_xyz)
    np.testing.assert_array_equal(grid.validity, before_mask)
    np.testing.assert_array_equal(grid.acquisition_origin, before_origin)
    assert grid.content_fingerprint().digest == before_fingerprint


def test_cartesian_acquisition_origin_keeps_float64_precision_across_replacement():
    origin = np.asarray([1.123456789123, -2.000000000123, 3.000000000321])
    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32),
                                         acquisition_origin=origin)
    assert grid.acquisition_origin.dtype == np.float64
    np.testing.assert_array_equal(grid.acquisition_origin, origin)
    grid.set_acquisition_origin(origin + [1.e-12, 0, 0])
    np.testing.assert_array_equal(grid.acquisition_origin, origin + [1.e-12, 0, 0])
    grid.replace_cartesian_geometry(np.zeros((1, 1, 3), dtype=np.float64))
    assert grid.acquisition_origin.dtype == np.float64
    np.testing.assert_array_equal(grid.acquisition_origin, origin + [1.e-12, 0, 0])


def test_spherical_negative_range_is_invalid_even_with_explicit_validity():
    valid_negative = SphereGrid([[-2.]], validity=np.asarray([[True]], bool))
    assert not valid_negative.is_valid(0, 0)
    assert valid_negative.get_range(0, 0) == -2.
    default_negative = SphereGrid([[-2.]])
    assert not default_negative.is_valid(0, 0)
    with pytest.raises(ValueError, match="finite"):
        SphereGrid([[-2.]], azimuth_range=(np.nan, 1.),
                   validity=np.asarray([[True]], bool))
    with pytest.raises(ValueError, match="finite"):
        valid_negative.elevation_range = (-np.inf, 1.)


def test_acquisition_origin_rejects_nonfinite_values_atomically():
    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32),
                                         acquisition_origin=(1., 2., 3.))
    before = grid.acquisition_origin.copy()
    with pytest.raises(ValueError, match="finite"):
        grid.set_acquisition_origin((4., np.inf, 6.))
    np.testing.assert_array_equal(grid.acquisition_origin, before)
    with pytest.raises(ValueError, match="finite"):
        SphereGrid([ [1.] ], origin=(0., np.nan, 0.))


def test_spherical_angular_mutation_invalidates_bounds_fingerprint_and_gpu_revision():
    grid = SphereGrid(np.ones((2, 3)), azimuth_range=(-10., 10.),
                      elevation_range=(-20., 20.))
    initial_bounds = grid.getHierarchyBB()
    initial_fingerprint = grid.content_fingerprint().digest
    initial_revision = grid._geometry_revision
    grid._uploaded_geometry_revision = initial_revision
    grid.azimuth_range = (80., 100.)
    assert grid._geometry_revision == initial_revision + 1
    assert grid._uploaded_geometry_revision != grid._geometry_revision
    assert grid.content_fingerprint().digest != initial_fingerprint
    assert grid.getHierarchyBB() != initial_bounds
    revision = grid._geometry_revision
    grid.elevation_range = (30., 50.)
    assert grid._geometry_revision == revision + 1
    with pytest.raises(ValueError, match="finite"):
        grid.azimuth_range = (0., np.inf)


def test_spherical_bounds_contain_exact_reconstructed_float32_samples():
    cases = [
        (np.asarray([179.999, -179.999, 180., -180.]),
         np.asarray([-90., 89.999, 0.]), (1.e6, -2.e6, 3.e6)),
        (np.asarray([10.00001, 10.00002, 10.00003]),
         np.asarray([44.99999, 45.00001]), (-1.e5, 2.e5, -3.e5)),
        (np.asarray([-0.001, 0., 0.001]), np.asarray([89.999, 90.]), (0.1, 0.2, 0.3)),
    ]
    for azimuth, elevation, origin in cases:
        grid = SphereGrid(np.full((len(elevation), len(azimuth)), 123.456789),
                          az_per_col=azimuth, el_per_row=elevation, origin=origin)
        points = grid.to_point_cloud().m_vertices
        _, lower, upper = grid.getLocalBB()
        assert np.all(points >= np.asarray(lower))
        assert np.all(points <= np.asarray(upper))


def test_cartesian_single_block_and_point_cloud_access_preserve_xyz64():
    xyz = np.asarray([[[1.000000000123, 2., 3.], [4., 5., 6.]]], dtype=np.float64)
    grid = SphereGrid.from_cartesian_xyz(xyz)
    single = grid.get_xyz(0, 0)
    blocks = list(grid.iter_xyz_blocks(block_size=1))
    cloud = grid.to_point_cloud()
    assert cloud.m_vertices.dtype == np.float64
    np.testing.assert_array_equal(single, blocks[0][2][0])
    np.testing.assert_array_equal(single, cloud.m_vertices[0])
    assert cloud.m_vertices[0, 0] == xyz[0, 0, 0]
    with pytest.raises(ValueError):
        single[0] = 9.


def test_spherical_vbo_avoids_full_meshgrid_index_allocations(monkeypatch):
    grid = SphereGrid(np.ones((128, 128), dtype=np.float32))
    monkeypatch.setattr(np, "meshgrid", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("full index meshgrid must not be allocated")))
    assert grid._bake_vbo().shape == (128 * 128, 8)


@pytest.mark.parametrize("xyz", [
    np.zeros((2, 3), dtype=np.float32),
    np.zeros((2, 3, 2), dtype=np.float32),
])
def test_cartesian_factory_rejects_inconsistent_xyz_shape(xyz):
    with pytest.raises(ValueError, match="shape"):
        SphereGrid.from_cartesian_xyz(xyz)


@pytest.mark.parametrize("dtype", [np.int32, np.float16])
def test_cartesian_factory_rejects_unsupported_coordinate_dtype(dtype):
    with pytest.raises(TypeError, match="float32 or float64"):
        SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=dtype))


def test_cartesian_factory_rejects_bad_validity_and_offsets():
    xyz = np.zeros((1, 2, 3), dtype=np.float32)
    with pytest.raises(TypeError, match="boolean"):
        SphereGrid.from_cartesian_xyz(xyz, validity=np.ones((1, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        SphereGrid.from_cartesian_xyz(xyz, validity=np.ones((2, 1), dtype=np.bool_))
    with pytest.raises(TypeError, match="integer"):
        SphereGrid.from_cartesian_xyz(xyz, row_index_offset=1.5)


def test_empty_cartesian_and_spherical_grids_have_empty_bounds_and_blocks():
    cartesian = SphereGrid.from_cartesian_xyz(np.empty((0, 4, 3), dtype=np.float64))
    assert cartesian.shape == (0, 4)
    assert list(cartesian.iter_xyz_blocks()) == []
    assert cartesian.getLocalBB() == (False, None, None)
    assert cartesian.to_point_cloud().m_vertices.shape == (0, 3)

    spherical = SphereGrid(np.empty((2, 0), dtype=np.float32))
    assert spherical.shape == (2, 0)
    assert list(spherical.iter_xyz_blocks()) == []
    assert spherical.getLocalBB() == (False, None, None)


def test_regular_and_separable_spherical_access_use_cell_centers_and_stored_angles():
    regular = SphereGrid(np.ones((2, 4), dtype=np.float32),
                         azimuth_range=(-180, 180), elevation_range=(-90, 90))
    assert regular.geometry_mode == SphereGrid.REGULAR_SPHERICAL
    expected_az = np.deg2rad(-180 + (3 + 0.5) * 90)
    expected_el = np.deg2rad(-90 + (1 + 0.5) * 90)
    expected = np.asarray([np.cos(expected_el) * np.cos(expected_az),
                           np.cos(expected_el) * np.sin(expected_az),
                           np.sin(expected_el)], dtype=np.float32)
    np.testing.assert_allclose(regular.get_xyz(1, 3), expected, atol=1e-7)

    separable = SphereGrid(
        np.ones((2, 3), dtype=np.float32), az_per_col=[179., -179., 12.],
        el_per_row=[-90., 90.], origin=(1., 2., 3.))
    assert separable.geometry_mode == SphereGrid.SEPARABLE_SPHERICAL
    seam_expected = np.asarray([
        np.cos(np.deg2rad(-90.)) * np.cos(np.deg2rad(-179.)) + 1,
        np.cos(np.deg2rad(-90.)) * np.sin(np.deg2rad(-179.)) + 2,
        np.sin(np.deg2rad(-90.)) + 3,
    ], dtype=np.float32)
    np.testing.assert_allclose(separable.get_xyz(0, 1), seam_expected, atol=2e-7)
    np.testing.assert_allclose(separable.to_point_cloud().m_vertices[1],
                               separable.get_xyz(0, 1), atol=2e-7)
    assert separable.geometry_mode == SphereGrid.SEPARABLE_SPHERICAL


def test_explicit_spherical_validity_can_retain_zero_range():
    grid = SphereGrid([[0.]], validity=np.asarray([[True]], dtype=np.bool_))
    assert grid.is_valid(0, 0)
    np.testing.assert_array_equal(grid.get_xyz(0, 0), [0., 0., 0.])


def test_vbo_uses_common_spherical_geometry_and_marks_nonfinite_angles_invalid():
    grid = SphereGrid([[1., 2., 3.], [4., 5., 6.]],
                      az_per_col=[179., -179., np.nan], el_per_row=[0., 90.])
    vbo = grid._bake_vbo()
    assert len(vbo) == 4
    expected = np.asarray([grid.get_xyz(row, column)
                           for row in range(grid.h) for column in range(grid.w)
                           if grid.is_valid(row, column)])
    np.testing.assert_allclose(vbo[:, :3], expected, atol=2e-7)


def test_cartesian_clone_fingerprint_and_mutation_are_independent():
    source = np.arange(18, dtype=np.float64).reshape(2, 3, 3)
    grid = SphereGrid.from_cartesian_xyz(source, row_index_offset=5)
    grid.shader_program = 11
    grid.fast_shader = 12
    grid.splat_shader = 13
    grid.wboit_splat_shader = 14
    grid.tex = 15
    grid.palette_tex = 16
    grid._fast_vbo = 17
    grid._gl_share_group = object()
    grid._gl_context_ids = {101}
    clone = grid.deep_copy()
    assert clone.geometry_mode == grid.geometry_mode
    original_fingerprint = grid.content_fingerprint()
    clone_fingerprint = clone.content_fingerprint()
    assert original_fingerprint.status is FingerprintStatus.SUPPORTED
    assert clone_fingerprint.status is FingerprintStatus.SUPPORTED
    assert clone_fingerprint.digest == original_fingerprint.digest
    assert not np.shares_memory(clone.cartesian_xyz, grid.cartesian_xyz)
    assert not np.shares_memory(clone.validity, grid.validity)
    assert clone.shader_program is None and clone.fast_shader is None
    assert clone.splat_shader is None and clone.wboit_splat_shader is None
    assert clone.tex is None and clone.palette_tex is None and clone._fast_vbo is None
    assert clone._gl_share_group is None and clone._gl_context_ids == set()
    with pytest.raises(ValueError):
        clone.cartesian_xyz[0, 0, 0] = 100.
    with pytest.raises(ValueError):
        clone.validity[0, 0] = False

    before = original_fingerprint.digest
    clone.replace_cartesian_geometry(np.full((2, 3, 3), -4., dtype=np.float64))
    clone_after = clone.content_fingerprint()
    source_after = grid.content_fingerprint()
    assert clone_after.status is FingerprintStatus.SUPPORTED
    assert source_after.status is FingerprintStatus.SUPPORTED
    assert clone_after.digest != before
    assert source_after.digest == before
    assert grid.get_xyz(0, 0)[0] == 0.
    assert clone.cartesian_xyz[0, 0, 0] == -4.


def test_cartesian_bounds_follow_valid_authoritative_points_and_invalidate_cache():
    xyz = np.asarray([[[1., 2., 3.], [1000., 1000., 1000.]],
                      [[-4., 5., 6.], [0., 0., 0.]]], dtype=np.float64)
    validity = np.asarray([[True, False], [True, True]], dtype=np.bool_)
    grid = SphereGrid.from_cartesian_xyz(xyz, validity=validity)
    before = grid.getHierarchyBB()
    assert before == (True, [-4., 0., 0.], [1., 5., 6.])

    grid.replace_cartesian_geometry(np.full_like(xyz, 12.))
    after = grid.getHierarchyBB()
    assert after == (True, [12., 12., 12.], [12., 12., 12.])

    extreme = SphereGrid.from_cartesian_xyz(
        np.asarray([[[1., 2., 3.], [1.e12, -1.e12, 1.e12]]], dtype=np.float64))
    extreme_bounds = extreme.getLocalBB()
    assert extreme_bounds[2] == [1.e12, 2., 1.e12]
    assert extreme_bounds[1] == [1., -1.e12, 3.]


def test_spherical_bounds_contain_stored_seam_and_pole_geometry_after_mutation():
    grid = SphereGrid(np.ones((2, 3)), az_per_col=[179., -179., 5.],
                      el_per_row=[-90., 90.], origin=(2., -3., 4.))
    before = grid.getHierarchyBB()
    xyz = grid.to_point_cloud().m_vertices
    assert np.all(xyz >= np.asarray(before[1]) - 1e-6)
    assert np.all(xyz <= np.asarray(before[2]) + 1e-6)

    grid.range_map = np.full((2, 3), 5., dtype=np.float32)
    after = grid.getHierarchyBB()
    assert after != before


def test_cartesian_mode_fails_explicitly_for_unsupported_range_render_and_e57_export():
    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32))
    with pytest.raises(NotImplementedError, match="range_map"):
        _ = grid.range_map
    with pytest.raises(NotImplementedError, match="texture rendering"):
        grid._build_texture_data()
    assert grid._bake_vbo().shape == (1, 9)
    grid.display_mode = 6
    with pytest.raises(NotImplementedError, match="angular sampling model"):
        grid.get_colormap_range()
    with pytest.raises(NotImplementedError, match="E57 export"):
        _sphere_grid_to_e57_scan(grid)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cartesian_vbo_preserves_selected_geometry_validity_and_attributes(dtype):
    xyz = np.asarray([
        [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]],
        [[0., 1., 0.], [1., 1., 0.], [2., 1., 0.]],
    ], dtype=dtype)
    validity = np.asarray([[True, False, True], [True, True, True]])
    presence = np.asarray([[True, True, True], [True, False, True]])
    intensity = np.arange(6, dtype=np.float32).reshape(2, 3)
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=presence,
        acquisition_origin=(0., 0., 1.), row_index_offset=10,
        column_index_offset=20, intensity=intensity, rgb=rgb)
    before = grid.content_fingerprint().digest
    authoritative = grid.cartesian_xyz.copy()
    vbo = grid._bake_vbo()

    expected_cells = [(r, c) for r in range(2) for c in range(3)
                      if validity[r, c] and presence[r, c]]
    assert vbo.shape == (len(expected_cells), 9)
    for i, (row, column) in enumerate(expected_cells):
        np.testing.assert_array_equal(
            vbo[i, :3], (xyz[row, column].astype(np.float64)
                         - grid._cartesian_render_anchor).astype(np.float32))
        assert vbo[i, 3] == pytest.approx(np.linalg.norm(
            xyz[row, column].astype(np.float64) - [0., 0., 1.]))
        assert vbo[i, 4] == intensity[row, column]
        np.testing.assert_allclose(vbo[i, 6:9], rgb[row, column] / 255.0)
        assert grid.get_grid_indices(row, column) == (row + 10, column + 20)
    np.testing.assert_array_equal(grid.cartesian_xyz, authoritative)
    assert grid.content_fingerprint().digest == before
    assert grid._fast_vbo_stride == 36
    assert grid._cartesian_footprint_policy.startswith("range*max(azimuth_step")


def test_cartesian_vbo_matches_exactly_equivalent_spherical_coordinates():
    ranges = np.asarray([[2., 3., 4.], [5., 6., 7.]], dtype=np.float32)
    azimuth = np.asarray([-80., -10., 55.], dtype=np.float32)
    elevation = np.asarray([-25., 35.], dtype=np.float32)
    spherical = SphereGrid(ranges, az_per_col=azimuth, el_per_row=elevation)
    xyz = np.stack([spherical.get_xyz(r, c) for r in range(2) for c in range(3)])
    cartesian = SphereGrid.from_cartesian_xyz(xyz.reshape(2, 3, 3))

    spherical_vbo = spherical._bake_vbo()
    cartesian_vbo = cartesian._bake_vbo()
    np.testing.assert_allclose(
        cartesian_vbo[:, :3] + cartesian._cartesian_render_anchor,
        spherical_vbo[:, :3], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(cartesian_vbo[:, 3], spherical_vbo[:, 3], atol=1e-6)


def test_cartesian_vbo_handles_nonspherical_zero_invalid_and_isolated_cells():
    xyz = np.asarray([[[0., 0., 0.], [0., 0., 0.], [9., 2., 1.]],
                      [[1., 4., 7.], [np.nan, 0., 0.], [2., -3., 5.]]],
                     dtype=np.float64)
    validity = np.asarray([[True, False, True], [True, True, True]])
    presence = np.asarray([[True, True, False], [True, True, True]])
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=presence,
        acquisition_origin=(0.5, 0., 0.))
    vbo = grid._bake_vbo()
    expected = xyz[grid.validity]
    np.testing.assert_array_equal(
        vbo[:, :3] + grid._cartesian_render_anchor, expected)
    assert grid.validity[0, 0]
    assert vbo[0, 3] == pytest.approx(0.5)
    assert len(vbo) == 3
    assert np.isfinite(vbo).all()


def test_cartesian_vbo_samples_before_coordinate_gather_and_bounds_preparation(monkeypatch):
    import dpVision.sphereGrid as module

    rows, columns = np.indices((9, 11))
    xyz = np.stack((columns, rows, rows * 0.25), axis=-1).astype(np.float64)
    grid = SphereGrid.from_cartesian_xyz(xyz)
    monkeypatch.setattr(module, "_GPU_MAX_PIXELS", 25)
    monkeypatch.setattr(module, "_CARTESIAN_PREP_BLOCK_CELLS", 8)
    observed = []
    original = grid._iter_cartesian_selected_indices

    def observe(*args, **kwargs):
        for sample_rows, sample_columns in original(**kwargs):
            observed.append(len(sample_rows))
            assert len(sample_rows) <= 8
            yield sample_rows, sample_columns

    monkeypatch.setattr(grid, "_iter_cartesian_selected_indices", observe)
    before = grid.content_fingerprint().digest
    vbo = grid._bake_vbo()
    assert grid._cartesian_sample_step == 2
    assert len(vbo) == int(grid.validity[::2, ::2].sum())
    assert observed and max(observed) <= 8
    assert grid.content_fingerprint().digest == before


def test_spherical_angular_footprint_accounts_for_render_stride(monkeypatch):
    import dpVision.sphereGrid as module

    grid = SphereGrid(np.ones((9, 11), dtype=np.float32),
                      azimuth_range=(0.0, 360.0),
                      elevation_range=(-45.0, 45.0))
    monkeypatch.setattr(module, "_GPU_MAX_PIXELS", 25)
    grid._bake_vbo()
    assert grid._spherical_sample_step == 2
    expected = 2.0 * max(abs(grid.d_azimuth), abs(grid.d_elevation))
    assert np.deg2rad(expected) == pytest.approx(
        np.deg2rad(max(abs(grid.d_azimuth), abs(grid.d_elevation)))
        * grid._spherical_sample_step)


def test_cartesian_footprint_uses_safe_fallback_without_acquisition_angles():
    xyz = np.zeros((3, 5, 3), dtype=np.float64)
    rows, cols = np.indices(xyz.shape[:2])
    xyz[..., 0] = cols + rows * 0.1
    xyz[..., 1] = rows
    xyz[..., 2] = np.where(cols < 2, 10.0, 1000.0)
    grid = SphereGrid.from_cartesian_xyz(xyz)
    assert np.all(grid._bake_vbo()[:, 5] == 0.0)
    assert "acquisition angles are unavailable" in grid._cartesian_footprint_policy


def test_cartesian_angular_footprint_matches_spherical_model_and_stride():
    grid = SphereGrid.from_cartesian_xyz(np.zeros((2, 2, 3), dtype=np.float32))
    grid._acquisition_azimuth_step_deg = 0.1
    grid._acquisition_elevation_step_deg = 0.2
    center = np.array([[10.0, 0.0, 0.0]])
    rows = columns = np.array([0])
    footprint = grid._cartesian_neighbor_footprints(rows, columns, center, 1)
    assert footprint[0] == pytest.approx(10.0 * np.deg2rad(0.2))
    assert grid._cartesian_neighbor_footprints(rows, columns, center, 2)[0] == pytest.approx(
        footprint[0] * 2.0)
    grid._acquisition_elevation_step_deg = None
    assert grid._cartesian_neighbor_footprints(rows, columns, center, 1)[0] == 0.0


def test_cartesian_e57_import_retains_separable_embedded_acquisition_angles():
    from dpVision.parsers.e57_geometry import organize_cartesian_records

    rows, columns = np.indices((3, 4))
    azimuth = np.broadcast_to(np.deg2rad(np.arange(4) * 0.5), rows.shape)
    elevation = np.broadcast_to(np.deg2rad(np.arange(3) * 0.25)[:, None], rows.shape)
    radius = np.full(rows.shape, 10.0)
    records = {
        "cartesianX": (radius * np.cos(elevation) * np.cos(azimuth)).ravel(),
        "cartesianY": (radius * np.cos(elevation) * np.sin(azimuth)).ravel(),
        "cartesianZ": (radius * np.sin(elevation)).ravel(),
        "rowIndex": rows.ravel().astype(np.uint16),
        "columnIndex": columns.ravel().astype(np.uint16),
        "sphericalAzimuth": azimuth.ravel(),
        "sphericalElevation": elevation.ravel(),
    }
    grid = organize_cartesian_records(
        records, row_minimum=0, row_maximum=2,
        column_minimum=0, column_maximum=3)
    assert grid._acquisition_azimuth_step_deg == pytest.approx(0.5)
    assert grid._acquisition_elevation_step_deg == pytest.approx(0.25)
    packed = grid._bake_vbo()
    assert np.all(packed[:, 5] > 0.0)


def test_cartesian_e57_recovers_angles_from_xyz_with_wrap_gaps_and_depth_edge():
    from dpVision.parsers.e57_geometry import organize_cartesian_records

    rows, columns = np.indices((41, 61))
    azimuth = np.deg2rad(170.0 + columns * 0.25)
    elevation = np.deg2rad(-12.0 + rows * 0.2)
    radius = np.where(columns < 35, 8.0, 800.0)
    xyz = np.stack((radius * np.cos(elevation) * np.cos(azimuth),
                    radius * np.cos(elevation) * np.sin(azimuth),
                    radius * np.sin(elevation)), axis=-1)
    valid = np.ones(rows.shape, dtype=np.bool_)
    valid[::5, 7::9] = False
    selected = valid.ravel()
    records = {
        "cartesianX": xyz[..., 0].ravel()[selected],
        "cartesianY": xyz[..., 1].ravel()[selected],
        "cartesianZ": xyz[..., 2].ravel()[selected],
        "rowIndex": (rows.ravel()[selected] + 30).astype(np.uint16),
        "columnIndex": (columns.ravel()[selected] + 100).astype(np.uint16),
        "cartesianInvalidState": np.zeros(int(selected.sum()), dtype=np.uint8),
    }
    grid = organize_cartesian_records(
        records, row_minimum=30, row_maximum=70,
        column_minimum=100, column_maximum=160,
        invalid_key="cartesianInvalidState")

    assert grid.row_index_offset == 30
    assert grid.column_index_offset == 100
    assert grid.e57_acquisition_angle_provenance["accepted"]
    assert grid.e57_acquisition_angle_provenance["source"] == "cartesian_xyz_bounded_estimate"
    assert grid._acquisition_azimuth_step_deg == pytest.approx(0.25, rel=1e-5)
    assert grid._acquisition_elevation_step_deg == pytest.approx(0.2, rel=1e-5)
    assert int(grid.source_record_mask.sum()) == int(selected.sum())
    assert np.isfinite(grid._bake_vbo()[:, 5]).all()
    assert np.all(grid._bake_vbo()[:, 5] > 0.0)
    edge_xyz = np.asarray(grid.get_xyz_at_indices(
        np.asarray([21, 21]), np.asarray([34, 36])), dtype=np.float64)
    edge_footprints = grid._cartesian_neighbor_footprints(
        np.asarray([21, 21]), np.asarray([34, 36]), edge_xyz, step=2)
    edge_ranges = np.linalg.norm(edge_xyz - grid.acquisition_origin, axis=1)
    expected_footprints = edge_ranges * np.deg2rad(0.5)
    assert edge_footprints == pytest.approx(expected_footprints, rel=1e-6)
    assert np.linalg.norm(edge_xyz[1] - edge_xyz[0]) > edge_footprints[1] * 100.0
    stride_three = grid._cartesian_neighbor_footprints(
        np.asarray([21]), np.asarray([36]), edge_xyz[1:2], step=3)
    assert stride_three[0] == pytest.approx(edge_footprints[1] * 1.5, rel=1e-6)


def test_cartesian_acquisition_estimator_rejects_nonangular_organized_geometry():
    from dpVision.parsers.e57_geometry import estimate_cartesian_acquisition_angles

    rows, columns = np.indices((40, 50))
    xyz = np.stack((columns.astype(float), rows.astype(float),
                    (columns * rows).astype(float)), axis=-1)
    grid = SphereGrid.from_cartesian_xyz(xyz.astype(np.float64))
    result = estimate_cartesian_acquisition_angles(grid)

    assert not result["accepted"]
    assert result["azimuth_step_deg"] is None
    assert result["elevation_step_deg"] is None
    assert grid._acquisition_azimuth_step_deg is None

def test_cartesian_footprint_is_zero_without_valid_neighbors_and_scales_by_units():
    xyz = np.zeros((1, 3, 3), dtype=np.float64)
    xyz[0, :, 0] = [0., 2., 4.]
    validity = np.asarray([[False, True, False]])
    presence = np.asarray([[True, True, False]])
    metre = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=presence, unit="m")
    millimetre = SphereGrid.from_cartesian_xyz(
        xyz * 1000., validity=validity, source_record_mask=presence, unit="mm")
    m_vbo, mm_vbo = metre._bake_vbo(), millimetre._bake_vbo()
    assert m_vbo.shape == (1, 9)
    assert m_vbo[0, 5] == 0.0

    # One surviving neighbor may be a depth edge, not local sample spacing.
    edge = SphereGrid.from_cartesian_xyz(
        np.asarray([[[0., 0., 0.], [10000., 0., 0.]]]))
    assert np.all(edge._bake_vbo()[:, 5] == 0.0)
    assert mm_vbo[0, 5] == 0.0

    plane = np.zeros((3, 4, 3), dtype=np.float64)
    plane[..., 0] = np.arange(4)[None, :]
    plane[..., 1] = np.arange(3)[:, None]
    m = SphereGrid.from_cartesian_xyz(plane, unit="m")._bake_vbo()
    mm = SphereGrid.from_cartesian_xyz(plane * 1000., unit="mm")._bake_vbo()
    np.testing.assert_allclose(mm[:, 5], m[:, 5] * 1000.)


def test_cartesian_preparation_bounds_flat_blocks_for_wide_sparse_grids(monkeypatch):
    import dpVision.sphereGrid as module

    height, width = 3, 17
    rows, columns = np.indices((height, width))
    xyz = np.stack((columns, rows, rows * 2 + columns), axis=-1).astype(np.float64)
    validity = np.ones((height, width), dtype=np.bool_)
    presence = np.ones_like(validity)
    validity[1, 3::2] = False
    presence[2, 1::3] = False
    intensity = (rows * 100 + columns).astype(np.float32)
    rgb = np.stack((columns, rows, columns + rows), axis=-1).astype(np.uint8)
    grid = SphereGrid.from_cartesian_xyz(
        xyz, validity=validity, source_record_mask=presence,
        row_index_offset=30, column_index_offset=70,
        intensity=intensity, rgb=rgb)
    monkeypatch.setattr(module, "_GPU_MAX_PIXELS", 10_000)
    monkeypatch.setattr(module, "_CARTESIAN_PREP_BLOCK_CELLS", 4)
    observed = {"xyz": [], "valid": [], "presence": [], "intensity": [], "rgb": []}
    for method, name in (
            ("get_xyz_at_indices", "xyz"),
            ("get_validity_at_indices", "valid"),
            ("get_source_record_presence_at_indices", "presence"),
            ("get_intensity_at_indices", "intensity"),
            ("get_rgb_at_indices", "rgb")):
        original = getattr(grid, method)

        def watch(r, c, _original=original, _name=name):
            observed[_name].append(np.broadcast_arrays(r, c)[0].size)
            return _original(r, c)
        monkeypatch.setattr(grid, method, watch)

    vbo = grid._bake_vbo()
    expected = validity & presence
    assert len(vbo) == int(expected.sum())
    assert all(sizes and max(sizes) <= 4 for sizes in observed.values())
    expected_xyz = xyz[expected]
    np.testing.assert_array_equal(
        vbo[:, :3] + grid._cartesian_render_anchor, expected_xyz)
    expected_intensity = intensity[expected]
    np.testing.assert_array_equal(vbo[:, 4], expected_intensity)
    np.testing.assert_allclose(vbo[:, 6:9], rgb[expected] / 255.0)
    assert grid.get_grid_indices(2, 16) == (32, 86)


def test_cartesian_auto_ranges_use_all_valid_samples_and_ignore_nonfinite_intensity(
        monkeypatch):
    import dpVision.sphereGrid as module

    xyz = np.zeros((3, 3, 3), dtype=np.float64)
    xyz[..., 0] = np.arange(3)[None, :]
    xyz[..., 1] = np.arange(3)[:, None]
    validity = np.ones((3, 3), dtype=np.bool_)
    validity[2, 1] = False
    validity[2, 0] = False
    intensity = np.asarray([[np.nan, 2., 3.], [4., 100., np.inf],
                            [-50., 9., 10.]], dtype=np.float32)
    grid = SphereGrid.from_cartesian_xyz(xyz, validity=validity, intensity=intensity)
    monkeypatch.setattr(module, "_GPU_MAX_PIXELS", 1)
    grid.display_mode = DisplayMode.INTENSITY
    assert grid.get_colormap_range() == (2.0, 100.0)
    intensity_vbo = grid._bake_vbo()
    assert grid._cartesian_sample_step == 3
    assert intensity_vbo[0, 4] == 0.0
    assert grid.get_colormap_range() == (2.0, 100.0)

    grid.display_mode = DisplayMode.RANGE_COLOR
    range_bounds = grid.get_colormap_range()
    assert range_bounds == pytest.approx((0.0, np.sqrt(8.0)))
    monkeypatch.setattr(module, "_GPU_MAX_PIXELS", 100)
    grid._bake_vbo()
    assert grid.get_colormap_range() == pytest.approx(range_bounds)


def test_attribute_replacement_and_in_place_notification_invalidate_only_data(
        monkeypatch):
    grid = SphereGrid.from_cartesian_xyz(
        np.asarray([[[0., 0., 0.], [1., 0., 0.]]], dtype=np.float32),
        intensity=np.asarray([[0.1, 0.9]], dtype=np.float32),
        rgb=np.asarray([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8))
    grid._bake_vbo()
    grid._fast_vbo = 123
    grid._uploaded_geometry_revision = grid._geometry_revision
    grid.display_mode = DisplayMode.INTENSITY
    assert grid.get_colormap_range() == pytest.approx((0.1, 0.9))
    revision = grid._geometry_revision
    replacement = np.asarray([[0.4, 0.6]], dtype=np.float32)
    grid.intensity = replacement
    assert grid._geometry_revision == revision + 1
    assert grid._uploaded_geometry_revision != grid._geometry_revision
    assert grid._cartesian_intensity_bounds is None
    assert grid.get_colormap_range() == pytest.approx((0.4, 0.6))

    grid.vmin, grid.vmax = 0.25, 0.75
    grid.intensity[0, 0] = -20.0
    grid.mark_attributes_changed()
    assert grid.get_colormap_range() == (0.25, 0.75)
    assert grid._geometry_revision == revision + 2

    revision = grid._geometry_revision
    grid.rgb = np.zeros((1, 2, 3), dtype=np.uint8)
    assert grid._geometry_revision == revision + 1
    revision = grid._geometry_revision
    grid.display_mode = DisplayMode.RGB
    grid.splat_scale = 3.0
    grid.set_colormap("gray")
    assert grid._geometry_revision == revision


def test_cartesian_render_rebase_preserves_large_xyz64_detail_and_nested_units(monkeypatch):
    import dpVision.sphereGrid as module

    anchor = np.asarray([1.0e6, -2.0e6, 3.0e6], dtype=np.float64)
    xyz = np.asarray([[anchor, anchor + [0.125, 0.25, 0.5]]], dtype=np.float64)
    grid = SphereGrid.from_cartesian_xyz(xyz)
    vbo = grid._bake_vbo()
    np.testing.assert_array_equal(vbo[:, :3], [[0., 0., 0.], [0.125, 0.25, 0.5]])

    modelview = np.eye(4, dtype=np.float64)
    modelview[:3, 3] = -anchor
    projection = np.eye(4, dtype=np.float64)
    monkeypatch.setattr(module, "glGetFloatv", lambda key: (
        modelview.T.astype(np.float32) if key == module.GL_MODELVIEW_MATRIX
        else projection.T.astype(np.float32)))
    mvp, adjusted_mv = grid._render_matrices()
    np.testing.assert_allclose(adjusted_mv, np.eye(4), atol=0.0)
    np.testing.assert_allclose(mvp, np.eye(4), atol=0.0)

    # A nested 1000x display transform maps metre and millimetre geometry alike.
    metres = SphereGrid.from_cartesian_xyz(np.asarray([[[0., 0., 0.], [1., 2., 3.]]]))
    millimetres = SphereGrid.from_cartesian_xyz(
        np.asarray([[[0., 0., 0.], [1000., 2000., 3000.]]]))
    mv_m = np.diag([1000., 1000., 1000., 1.]).astype(np.float32)
    mv_mm = np.eye(4, dtype=np.float32)
    monkeypatch.setattr(module, "glGetFloatv", lambda key: (
        mv_m.T if key == module.GL_MODELVIEW_MATRIX else projection.T))
    mvp_m, _ = metres._render_matrices()
    monkeypatch.setattr(module, "glGetFloatv", lambda key: (
        mv_mm.T if key == module.GL_MODELVIEW_MATRIX else projection.T))
    mvp_mm, _ = millimetres._render_matrices()
    point_m = np.append(metres._bake_vbo()[1, :3], 1.0)
    point_mm = np.append(millimetres._bake_vbo()[1, :3], 1.0)
    np.testing.assert_allclose(mvp_m @ point_m, mvp_mm @ point_mm, atol=0.0)


def test_sphere_grid_resource_release_requires_owning_share_group(monkeypatch):
    from PyQt5 import sip
    from PyQt5.QtGui import QOpenGLContext
    import dpVision.sphereGrid as module

    class Group:
        def shares(self):
            return []

    class Context:
        def __init__(self, group):
            self.group = group

        def isValid(self):
            return True

        def shareGroup(self):
            return self.group

    owner_group, other_group = Group(), Group()
    current = [Context(other_group)]
    monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: current[0])
    monkeypatch.setattr(module, "glDeleteBuffers", lambda *args: deleted.append(("buffer", args)))
    monkeypatch.setattr(module, "glDeleteTextures", lambda *args: deleted.append(("texture", args)))
    monkeypatch.setattr(module, "glDeleteProgram", lambda *args: deleted.append(("program", args)))
    deleted = []
    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32))
    grid._gl_share_group = owner_group
    grid._fast_vbo = 11
    grid.tex = 12
    grid.palette_tex = 13
    grid.shader_program = 14
    grid.fast_shader = 15
    grid.splat_shader = 16
    grid.wboit_splat_shader = 17

    assert not grid.release_gl_resources()
    assert deleted == []
    current[0] = Context(owner_group)
    assert grid.release_gl_resources()
    assert deleted == [
        ("buffer", (1, [11])), ("texture", (2, [12, 13])),
        ("program", (14,)), ("program", (15,)),
        ("program", (16,)), ("program", (17,)),
    ]
    assert grid._fast_vbo is None and grid.palette_tex is None
    assert grid._gl_share_group is None


def test_sphere_grid_context_teardown_keeps_resources_until_last_sharer(monkeypatch):
    from PyQt5.QtGui import QOpenGLContext
    from PyQt5 import sip

    class Context:
        def __init__(self, identity):
            self.identity = identity

        def isValid(self):
            return True

        def shareGroup(self):
            return self.group

    class Group:
        contexts = []

        def shares(self):
            return self.contexts

    group = Group()
    first, second = Context(101), Context(202)
    first.group = second.group = group
    group.contexts = [first, second]
    monkeypatch.setattr(sip, "isdeleted", lambda _context: False)
    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32))
    monkeypatch.setattr(grid, "_native_context_id", lambda context: context.identity)
    grid._gl_share_group = group
    grid._gl_context_ids = {101, 202}
    grid._fast_vbo = 11

    grid._forget_context_resources(999)
    assert grid._fast_vbo == 11
    assert grid._gl_context_ids == {101, 202}

    grid._forget_context_resources(101)
    assert grid._fast_vbo == 11
    assert grid._gl_context_ids == {202}
    group.contexts = [second]
    grid._forget_context_resources(202)
    assert grid._fast_vbo is None
    assert grid._uploaded_geometry_revision == -1
    assert grid._gl_share_group is None

    # A recreated viewer context can claim fresh resources in a new group.
    recreated_group = Group()
    recreated = Context(303)
    recreated.group = recreated_group
    recreated_group.contexts = [recreated]
    monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: recreated)
    monkeypatch.setattr(grid, "_native_context_id", lambda context: context.identity)
    assert grid._track_current_gl_context()
    assert grid._gl_share_group is recreated_group
    assert grid._gl_context_ids == {303}


def test_sphere_grid_context_teardown_ignores_deleted_wrapper_with_live_sharer(
        monkeypatch):
    from PyQt5 import sip

    class Context:
        def __init__(self, identity, deleted=False):
            self.identity = identity
            self.deleted = deleted

        def isValid(self):
            if self.deleted:
                raise RuntimeError("deleted context wrapper")
            return True

    class Group:
        def __init__(self, contexts):
            self.contexts = contexts

        def shares(self):
            return self.contexts

    dead, live = Context(101, deleted=True), Context(202)
    group = Group([dead, live])
    monkeypatch.setattr(sip, "isdeleted", lambda context: context.deleted)
    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32))

    def native_id(context):
        if context.deleted:
            raise RuntimeError("deleted context wrapper")
        return context.identity

    monkeypatch.setattr(grid, "_native_context_id", native_id)
    grid._gl_share_group = group
    grid._gl_context_ids = {101, 202}
    grid._fast_vbo = 11

    grid._forget_context_resources(101)
    assert grid._fast_vbo == 11
    assert grid._gl_context_ids == {202}

    group.contexts = [live]
    grid._forget_context_resources(202)
    assert grid._fast_vbo is None
    assert grid._gl_context_ids == set()


def test_scene_resource_release_visits_removed_object_subtree(monkeypatch):
    from types import SimpleNamespace
    from dpVision.globals import Globals

    events = []

    class Viewer:
        def makeCurrent(self):
            events.append("make-current")

        def doneCurrent(self):
            events.append("done-current")

    root = Object()
    child = Object()
    leaf = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float32))
    root.addChild(child)
    child.addChild(leaf)
    monkeypatch.setattr(leaf, "release_gl_resources",
                        lambda: events.append("release-leaf") or True)
    globals_service = Globals()
    previous_main_window = globals_service.mainWin
    globals_service.mainWin = SimpleNamespace(allGLViewers=lambda: [Viewer(), Viewer()])
    try:
        globals_service._release_object_render_resources(child)
    finally:
        globals_service.mainWin = previous_main_window

    assert events == ["make-current", "release-leaf", "done-current",
                      "make-current", "release-leaf", "done-current"]


def test_cartesian_e57_export_rejects_before_touching_existing_output(tmp_path):
    root = Object()
    root.addChild(SphereGrid([[1.]]))
    root.addChild(SphereGrid.from_cartesian_xyz(
        np.zeros((1, 1, 3), dtype=np.float32)))
    target = tmp_path / "existing.e57"
    target.write_bytes(b"preserve-existing-output")
    with pytest.raises(NotImplementedError, match="Cartesian-backed"):
        ParserE57.save(root, str(target))
    assert target.read_bytes() == b"preserve-existing-output"


def test_cartesian_scene_persistence_capabilities_reject_before_output_write(tmp_path):
    from dpVision.parsers.parserATMDL import ParserATMDL
    from dpVision.parsers.parserDPV import ParserDPV

    grid = SphereGrid.from_cartesian_xyz(np.zeros((1, 1, 3), dtype=np.float64))
    assert not ParserATMDL.canSaveObject(grid)
    assert not ParserDPV.canSaveObject(grid)
    for suffix, save in (
            (".atmdl", lambda path: ParserATMDL.save(grid, str(path))),
            (".dpvision", lambda path: ParserDPV.save(grid, str(path)))):
        target = tmp_path / ("existing" + suffix)
        target.write_bytes(b"preserve-existing-output")
        result = save(target)
        assert result is False
        assert target.read_bytes() == b"preserve-existing-output"


def test_wboit_direct_path_refreshes_stale_geometry_before_dispatch(monkeypatch):
    grid = SphereGrid([[1.]])
    grid.tex = 7
    grid._geometry_revision = 3
    grid._uploaded_geometry_revision = 2
    uploaded = []
    monkeypatch.setattr(grid, "upload_to_gpu", lambda: uploaded.append("refresh"))
    grid.render_wboit(0)
    assert uploaded == ["refresh"]


def test_persistent_cartesian_array_bytes_have_no_full_range_or_angle_copies():
    grid = SphereGrid.from_cartesian_xyz(np.zeros((7, 11, 3), dtype=np.float32))
    assert grid.cartesian_xyz.nbytes == 7 * 11 * 3 * 4
    assert grid.validity.nbytes == 7 * 11
    assert grid._range is None
    assert grid._az_per_col is None
    assert grid._el_per_row is None
    assert not any(isinstance(value, np.ndarray) and value.shape == grid.shape
                   and value is not grid.validity
                   for name, value in grid.__dict__.items()
                   if name not in ("_mask", "_intensity", "_rgb"))


def test_existing_intensity_and_rgb_point_conversion_semantics_are_preserved():
    ranges = np.asarray([[1., 2.], [3., 4.]], dtype=np.float32)
    intensity = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    rgb = np.asarray([[[10, 20, 30], [40, 50, 60]],
                      [[70, 80, 90], [100, 110, 120]]], dtype=np.uint8)
    grid = SphereGrid(ranges, intensity=intensity, rgb=rgb,
                      az_per_col=[-45., 45.], el_per_row=[-20., 20.])
    cloud = grid.to_point_cloud()
    assert cloud.m_vertices.shape == (4, 3)
    assert cloud.m_vcolors.shape == (4, 4)
    np.testing.assert_array_equal(cloud.m_vcolors[:, :3], rgb.reshape(-1, 3))
    assert grid.display_mode == 0

    intensity_grid = SphereGrid(ranges, intensity=intensity,
                                az_per_col=[-45., 45.], el_per_row=[-20., 20.])
    intensity_cloud = intensity_grid.to_point_cloud()
    gray = (intensity.reshape(-1) * 255).astype(np.uint8)
    np.testing.assert_array_equal(intensity_cloud.m_vcolors[:, :3],
                                  np.repeat(gray[:, None], 3, axis=1))
