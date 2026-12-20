"""Numerical contract checks for bounded Volumetric sampling allocations."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates as scipy_map_coordinates

from dpVision import Volumetric
from dpVision.volumeGeometry import GeometryProvenance, RegularGridGeometry
import dpVision.volumetric as volumetric_module


def _volume(values):
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	volume.replace_geometry(RegularGridGeometry(
		shape_zyx=values.shape,
		origin_xyz=np.zeros(3, dtype=np.float64),
		matrix_xyz=np.eye(3, dtype=np.float64),
		coordinate_convention="unit-grid test fixture",
		provenance=GeometryProvenance.DECLARED,
	))
	volume.m_min = float(np.nanmin(values))
	volume.m_max = float(np.nanmax(values))
	volume.m_minDisplWin = volume.m_min
	volume.m_maxDisplWin = volume.m_max
	return volume


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
@pytest.mark.parametrize("interpolation", ["nearest", "linear", "cubic"])
def test_resample_matches_legacy_float32_source_and_scipy_prefilter(
		monkeypatch, dtype, layout, interpolation):
	"""The optimized sampler keeps source narrowing and SciPy boundary results."""
	rng = np.random.default_rng(1083)
	values = rng.normal(3.0, 17.0, size=(9, 11, 13)).astype(dtype)
	if np.issubdtype(dtype, np.integer):
		values = np.rint(values).astype(dtype)
	values[0, 0, 0] = 0
	values[-1, -1, -1] = np.nan if np.issubdtype(dtype, np.floating) else values[-1, -1, -1]
	if layout == "strided":
		values = np.pad(values, ((0, 0), (0, 0), (0, 13)))[:, :, ::2]
	volume = _volume(values)
	angle = np.deg2rad(17.0)
	basis = np.asarray([
		[np.cos(angle), -np.sin(angle), 0.0],
		[np.sin(angle), np.cos(angle), 0.0],
		[0.0, 0.0, 1.0],
	], dtype=np.float32)
	args = dict(
		target_origin_world=np.asarray([1.25, 2.5, 1.0], dtype=np.float32),
		target_basis_world=basis,
		target_spacing_xyz=np.asarray([0.75, 1.25, 1.5], dtype=np.float32),
		target_shape_zyx=(4, 7, 8),
		interpolation=interpolation,
		fill_value=-23.0,
		return_valid_mask=True,
	)
	prefilter_calls = []
	original_spline_filter = volumetric_module.spline_filter
	def counted_spline_filter(*args, **kwargs):
		prefilter_calls.append((args[0].dtype, kwargs.get("output")))
		return original_spline_filter(*args, **kwargs)
	monkeypatch.setattr(volumetric_module, "spline_filter", counted_spline_filter)
	actual, actual_valid = volume.resample_to_grid(**args)
	assert len(prefilter_calls) == (1 if interpolation == "cubic" else 0)
	if interpolation == "cubic":
		assert prefilter_calls == [(np.dtype(np.float32), np.float64)]
	assert actual.m_volume.shape == args["target_shape_zyx"]
	assert actual.m_volume.dtype == np.float32
	assert actual_valid.dtype == np.bool_

	# Re-run the exact coordinates from the production geometry path using the
	# accepted call pattern: float32 source and automatic per-layer prefilter.
	def legacy_map(source, coordinates, **kwargs):
		legacy_source = np.asarray(values).astype(np.float32, copy=False)
		return scipy_map_coordinates(
			legacy_source, coordinates,
			order=kwargs["order"], mode=kwargs["mode"], cval=kwargs["cval"],
		)

	monkeypatch.setattr(volumetric_module, "map_coordinates", legacy_map)
	expected, expected_valid = volume.resample_to_grid(**args)
	assert np.array_equal(actual_valid, expected_valid)
	assert np.array_equal(actual.m_volume, expected.m_volume, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("mode", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("plane", ["XY", "ZX", "YZ"])
def test_projection_matches_float32_conversion_for_adversarial_values(dtype, mode, plane):
	"""Projection outputs retain conversion-before-reduction results."""
	if np.issubdtype(dtype, np.integer):
		pattern = [-32768, 32767, 1, 0] if dtype == np.int16 else [0, 65535, 1, 32768]
		base = np.resize(np.asarray(pattern, dtype=dtype), 257 * 7 * 9)
	else:
		base = np.resize(np.asarray([1e8, 1.0, -1e8, -1.0, np.nan, np.inf, -np.inf], dtype=dtype),
		                 257 * 7 * 9)
	values = base.reshape(257, 7, 9)
	values = values[:, :, ::-1]
	volume = _volume(values)
	converted = values.astype(np.float32, copy=False)
	stack = (np.transpose(converted, (2, 1, 0)) if plane == "YZ" else
	         np.transpose(converted, (1, 0, 2)) if plane == "ZX" else converted)
	with np.errstate(invalid="ignore", over="ignore"):
		expected = getattr(np, mode)(stack, axis=0).astype(np.float32, copy=False)
		actual = volume.get_projection_array(plane=plane, projection_mode=mode)
	assert actual.dtype == np.float32
	assert np.array_equal(actual, expected, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32])
def test_draw_promotion_skips_full_roundtrip_for_at_most_32_bit_integers(dtype):
	"""Compact integer values promote losslessly without a restored full copy."""
	values = np.asarray([[[np.iinfo(dtype).min if np.issubdtype(dtype, np.signedinteger) else 0,
	                       np.iinfo(dtype).max]]], dtype=dtype)
	volume = _volume(values)
	volume._promote_integer_volume_for_draw_color(0.5)
	assert volume.m_volume.dtype == np.float64
	assert np.array_equal(volume.m_volume, values.astype(np.float64))
	assert not np.shares_memory(volume.m_volume, values)


def test_draw_promotion_keeps_bounded_exactness_check_for_uint64():
	"""An inexact uint64 source still fails without replacing its source buffer."""
	values = np.asarray([[[2 ** 64 - 1]]], dtype=np.uint64)
	volume = _volume(values)
	with pytest.raises(OverflowError, match="without losing voxel values"):
		volume._promote_integer_volume_for_draw_color(0.5)
	assert volume.m_volume is values


@pytest.mark.parametrize("dtype,values", [
	(np.int64, [-2 ** 53, 2 ** 53]),
	(np.uint64, [2 ** 53, 2 ** 53 + 2]),
])
def test_draw_promotion_accepts_exact_64_bit_values(dtype, values):
	"""The bounded exactness scan accepts values exactly representable in float64."""
	source = np.asarray(values, dtype=dtype).reshape(1, 1, 2)
	volume = _volume(source)
	volume._promote_integer_volume_for_draw_color(0.5)
	assert volume.m_volume.dtype == np.float64
	assert np.array_equal(volume.m_volume, source.astype(np.float64))


def test_draw_promotion_rejects_an_inexact_integer_drawing_value():
	"""A promoted float64 volume cannot silently round the requested integer."""
	volume = _volume(np.zeros((1, 1, 1), dtype=np.int16))
	with pytest.raises(OverflowError, match="requested drawing value"):
		volume._promote_integer_volume_for_draw_color(2 ** 53 + 1)
	assert volume.m_volume.dtype == np.int16


@pytest.mark.parametrize("operation", ["orthogonal_slab", "oblique_slice", "oblique_slab"])
@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
def test_native_source_interpolation_matches_legacy_float32_sampling(
		monkeypatch, operation, dtype):
	"""Ordinary sampling avoids full compact-source conversion without changing samples."""
	rng = np.random.default_rng(83)
	values = rng.integers(0, 1000, size=(17, 19, 21), dtype=np.int16).astype(dtype)
	values = values[:, :, ::-1]
	volume = _volume(values)
	if operation == "orthogonal_slab":
		call = lambda: volume.get_slice_array_slab(
			8, "XY", slab_thickness_mm=5.0, slab_samples=5, slab_mode="mean")
	else:
		call = lambda: volume.get_oblique_slice_array(
			[10.0, 9.0, 8.0], yaw_degrees=19.0, pitch_degrees=-12.0,
			output_size=(27, 23), slab_thickness_mm=4.0 if operation == "oblique_slab" else 0.0,
			slab_samples=3 if operation == "oblique_slab" else 1)
	actual = call()
	legacy_calls = []

	def legacy_map(source, coordinates, **kwargs):
		legacy_source = np.asarray(values).astype(np.float32, copy=False)
		legacy_calls.append(1)
		return scipy_map_coordinates(
			legacy_source, coordinates,
			order=kwargs["order"], mode=kwargs["mode"], cval=kwargs["cval"])

	monkeypatch.setattr(volumetric_module, "map_coordinates", legacy_map)
	expected = call()
	assert len(legacy_calls) >= 1
	assert np.array_equal(actual, expected, equal_nan=True)
	assert actual.dtype == np.float32
