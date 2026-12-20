import math
from fractions import Fraction

import numpy as np
import pytest

from dpVision.binaryVolume import BinaryVolume
from dpVision.volumeops import closing, dilate, erode, opening
from dpVision.volumeops.morphology import _apply_backend


def _reference(mask, spacing_xyz, radius_mm, operation):
	spacing = tuple(Fraction.from_float(float(v)) for v in spacing_xyz)
	radius = Fraction.from_float(float(radius_mm))
	limits_xyz = tuple(int(radius // s) for s in spacing)
	offsets = []
	for dz in range(-limits_xyz[2], limits_xyz[2] + 1):
		for dy in range(-limits_xyz[1], limits_xyz[1] + 1):
			for dx in range(-limits_xyz[0], limits_xyz[0] + 1):
				if sum((d * s) ** 2 for d, s in zip((dx, dy, dz), spacing)) <= radius**2:
					offsets.append((dz, dy, dx))
	shape = mask.shape
	if operation in ("opening", "closing"):
		pad = tuple(2 * max(abs(o[i]) for o in offsets) for i in range(3))
		work = np.pad(mask, tuple((v, v) for v in pad))
		first, second = (("erosion", "dilation") if operation == "opening" else ("dilation", "erosion"))
		work = _reference(work, spacing_xyz, radius_mm, first)
		work = _reference(work, spacing_xyz, radius_mm, second)
		return work[tuple(slice(pad[i], pad[i] + shape[i]) for i in range(3))]
	result = np.zeros_like(mask) if operation == "dilation" else np.ones_like(mask)
	for dz, dy, dx in offsets:
		shifted = np.zeros_like(mask)
		dst, src = [], []
		for length, delta in zip(shape, (dz, dy, dx)):
			lo, hi = max(0, delta), min(length, length + delta)
			dst.append(slice(lo, hi)); src.append(slice(lo-delta, hi-delta))
		if all(a.stop > a.start for a in dst):
			shifted[tuple(dst)] = mask[tuple(src)]
		if operation == "dilation":
			result |= shifted
		else:
			result &= shifted
	return result


@pytest.mark.parametrize("operation,func", [("dilation", dilate), ("erosion", erode),
	("opening", opening), ("closing", closing)])
def test_public_operations_match_exact_rational_reference(operation, func):
	rng = np.random.default_rng(18601)
	data = rng.random((7, 9, 13)) > 0.62
	volume = BinaryVolume.from_array(data, origin_xyz=(4, -2, 8),
		spacing_xyz=(0.6598203235198219, 2.2304011666119687, 0.5501176780791636))
	volume.label = "source"
	result = func(volume, 2.0544817336017935)
	assert isinstance(result, BinaryVolume)
	assert np.array_equal(result.to_numpy(), _reference(data, volume.spacing_xyz,
		2.0544817336017935, operation))
	assert np.array_equal(volume.to_numpy(), data)
	assert result is not volume and result.parent is None
	assert result.origin_xyz == volume.origin_xyz
	assert result.spacing_xyz == volume.spacing_xyz
	assert result.basis_xyz == volume.basis_xyz
	assert result.data_revision == 1
	assert result._packed.flags.owndata and not np.shares_memory(result._packed, volume._packed)
	assert result._surface_render_cache is None


@pytest.mark.parametrize("radius,expected_count", [(math.sqrt(3), 19), (1.0, 7)])
def test_exact_boundary_and_sqrt_three_policy(radius, expected_count):
	data = np.zeros((11, 11, 11), dtype=bool); data[5, 5, 5] = True
	volume = BinaryVolume.from_array(data)
	result = dilate(volume, radius)
	assert result.occupied_count() == expected_count


def test_anisotropic_reviewer_counterexample_is_axis_permutation_invariant():
	spacing = (0.6598203235198219, 2.2304011666119687, 0.5501176780791636)
	radius = 2.0544817336017935
	data = np.zeros((11, 11, 11), dtype=bool); data[5, 5, 5] = True
	base = dilate(BinaryVolume.from_array(data, spacing_xyz=spacing), radius).to_numpy()
	for perm in ((1, 0, 2), (2, 1, 0)):
		permuted_data = np.transpose(data, perm)
		permuted_spacing = tuple(reversed(tuple(spacing[::-1][i] for i in perm)))
		got = dilate(BinaryVolume.from_array(permuted_data, spacing_xyz=permuted_spacing), radius).to_numpy()
		assert np.array_equal(got, np.transpose(base, perm))


@pytest.mark.parametrize("shape", [(0, 3, 5), (2, 0, 5), (2, 3, 0)])
def test_zero_sized_axes_return_empty_owned_results(shape):
	volume = BinaryVolume(shape)
	for func in (dilate, erode, opening, closing):
		result = func(volume, 1e300)
		assert result.shape_zyx == shape
		assert result._packed.size == 0
		assert result is not volume


def test_identity_and_validation():
	data = np.zeros((3, 4, 9), dtype=bool); data[1, 1, 7] = True
	volume = BinaryVolume.from_array(data)
	for func in (dilate, erode, opening, closing):
		assert np.array_equal(func(volume, 0).to_numpy(), data)
		with pytest.raises(TypeError): func(volume, True)
		for radius in (-1, float("inf"), float("nan")):
			with pytest.raises(ValueError): func(volume, radius)
	with pytest.raises(TypeError): dilate(data, 1)


def test_forced_edt_diagnostic_is_correctness_preserving_fallback():
	data = np.zeros((5, 7, 9), dtype=bool); data[2, 3, 4] = True
	volume = BinaryVolume.from_array(data, spacing_xyz=(0.7, 1.1, 1.3))
	expected = dilate(volume, 1.8).to_numpy()
	actual, backend = _apply_backend(volume, 1.8, "dilation", "edt", block_shape=(2, 3, 4))
	actual = actual.to_numpy()
	assert np.array_equal(actual, expected)
	assert backend == "packed_fallback"


def test_closing_nonzero_bytes_are_not_mistaken_for_full_mask():
	data = np.ones((5, 5, 16), dtype=bool)
	data[:, :, 7] = False
	volume = BinaryVolume.from_array(data)
	assert volume.occupied_count() == 375
	assert np.all(volume._packed != 0)
	result = closing(volume, 1)
	expected = _reference(data, volume.spacing_xyz, 1, "closing")
	assert int(expected.sum()) == 384
	assert np.array_equal(result.to_numpy(), expected)


@pytest.mark.parametrize("width", [8, 13, 16, 19])
def test_closing_full_masks_respect_logical_padding_bits(width):
	data = np.ones((4, 5, width), dtype=bool)
	volume = BinaryVolume.from_array(data)
	assert np.array_equal(closing(volume, 1).to_numpy(), data)


@pytest.mark.parametrize("operation,func", [("dilation", dilate), ("erosion", erode),
	("opening", opening), ("closing", closing)])
def test_isotropic_edt_matches_exact_backend_and_traversal_orders(operation, func):
	rng = np.random.default_rng(18602)
	data = rng.random((21, 23, 25)) > 0.58
	volume = BinaryVolume.from_array(data, spacing_xyz=(0.288, 0.288, 0.288))
	packed, packed_backend = _apply_backend(volume, 1.0, operation, "packed")
	fast, backend = _apply_backend(volume, 1.0, operation, "edt", block_shape=(7, 9, 11))
	reversed_result, reverse_backend = _apply_backend(volume, 1.0, operation, "edt",
		block_shape=(7, 9, 11), reverse_order=True)
	assert packed_backend == "packed"
	assert backend == reverse_backend == "block_edt"
	assert np.array_equal(fast.to_numpy(), packed.to_numpy())
	assert np.array_equal(fast.to_numpy(), reversed_result.to_numpy())
	assert fast.parent is None and fast is not volume
	assert fast.spacing_xyz == volume.spacing_xyz
	assert not np.shares_memory(fast._packed, volume._packed)
	assert np.array_equal(func(volume, 1.0).to_numpy(), fast.to_numpy())


def test_isotropic_edt_squared_shell_thresholds_and_exact_radius_ratio():
	from dpVision.volumeops import _packed
	assert _packed._isotropic_squared_radius((0.288,) * 3, 0.288) == 1
	assert _packed._isotropic_squared_radius((1.0,) * 3, math.sqrt(3)) == 2
	for radius, expected in ((np.nextafter(1.0, 0.0), 0), (1.0, 1),
		(np.nextafter(1.0, math.inf), 1), (np.nextafter(math.sqrt(2), 0.0), 1),
		(math.sqrt(2), 2), (np.nextafter(math.sqrt(2), math.inf), 2),
		(math.sqrt(3), 2), (np.nextafter(math.sqrt(3), math.inf), 3)):
		assert _packed._isotropic_squared_radius((1.0,) * 3, radius) == expected


def test_edt_exact_lattice_equivalence_thresholds_and_axis_permutations():
	from dpVision.volumeops import _packed
	below = 0.28799999999999987
	above = np.nextafter(0.288, math.inf)
	assert _packed._isotropic_squared_radius((0.288,) * 3, 0.288) == 1
	assert _packed._isotropic_squared_radius((0.288, 0.288, below), 0.288) == 1
	assert _packed._isotropic_squared_radius((above, 0.288, 0.288), 1.0) is not None
	assert _packed._isotropic_squared_radius((0.288, 0.288, below),
		np.nextafter(0.288, 0.0)) is None
	for spacing in ((0.288, 0.288, below), (above, 0.288, 0.288)):
		for permuted in (spacing, spacing[::-1], (spacing[1], spacing[2], spacing[0])):
			assert _packed._isotropic_squared_radius(permuted, 1.0) == \
				_packed._isotropic_squared_radius(spacing, 1.0)


@pytest.mark.parametrize("operation", ["dilation", "erosion", "opening", "closing"])
@pytest.mark.parametrize("spacing", [
	(0.288, 0.288, 0.28799999999999987),
	(0.28799999999999987, 0.288, 0.288),
])
def test_nearly_isotropic_edt_exactly_matches_packed(operation, spacing):
	rng = np.random.default_rng(18604)
	data = rng.random((21, 23, 25)) > 0.58
	volume = BinaryVolume.from_array(data, spacing_xyz=spacing)
	packed, packed_backend = _apply_backend(volume, 1.0, operation, "packed")
	fast, backend = _apply_backend(volume, 1.0, operation, "edt", block_shape=(7, 9, 11))
	assert packed_backend == "packed"
	assert backend == "block_edt"
	assert np.array_equal(fast.to_numpy(), packed.to_numpy())


def test_isotropic_edt_handles_empty_and_boundary_masks():
	data = np.zeros((17, 18, 19), dtype=bool)
	volume = BinaryVolume.from_array(data, spacing_xyz=(0.288,) * 3)
	result, backend = _apply_backend(volume, 1.0, "dilation", "edt")
	assert backend == "block_edt"
	assert not np.any(result._packed)
	data[0, 0, 0] = True
	volume = BinaryVolume.from_array(data, spacing_xyz=(0.288,) * 3)
	for operation in ("dilation", "erosion", "opening", "closing"):
		result, backend = _apply_backend(volume, 1.0, operation, "edt", block_shape=(6, 8, 9))
		assert backend == "block_edt"
		assert np.array_equal(result.to_numpy(), _reference(data, volume.spacing_xyz, 1.0, operation))


def test_anisotropic_backend_reports_exact_packed_fallback():
	data = np.zeros((21, 23, 25), dtype=bool); data[10, 11, 12] = True
	volume = BinaryVolume.from_array(data, spacing_xyz=(0.288, 0.288, 0.289))
	from dpVision.volumeops import _packed
	assert _packed._isotropic_squared_radius(volume.spacing_xyz, 1.0) is None
	assert _packed._edt_eligible(volume.shape_zyx, volume.spacing_xyz, 1.0) is None
	result, backend = _apply_backend(volume, 1.0, "dilation", "edt")
	assert backend == "packed_fallback"
	assert np.array_equal(result.to_numpy(), _reference(data, volume.spacing_xyz, 1.0, "dilation"))


def test_edt_selection_precedes_offset_guard_and_rejects_unsafe_dimensions():
	from dpVision.volumeops import _packed
	assert _packed._edt_eligible((64, 64, 64), (0.288,) * 3, 10.0,
		block_shape=(16, 16, 16)) is not None
	with pytest.raises(MemoryError):
		_packed._integer_ball_offsets((0.288,) * 3, 10.0)
	assert _packed._edt_eligible((5000, 5000, 5000), (0.288,) * 3, 6.0) is not None
	assert _packed._edt_eligible((5000, 5000, 5000), (0.288,) * 3, 6.0,
		block_shape=(5000, 5000, 5000)) is None


@pytest.mark.parametrize("radius", [3.0, 6.0])
def test_large_radius_public_edt_matches_exact_single_voxel_ball(radius):
	from dpVision.volumeops import _packed
	data = np.zeros((65, 65, 65), dtype=bool)
	center = (32, 32, 32)
	data[center] = True
	volume = BinaryVolume.from_array(data, spacing_xyz=(0.288,) * 3)
	result = dilate(volume, radius).to_numpy()
	assert _packed._edt_eligible(volume.shape_zyx, volume.spacing_xyz, radius) is not None
	offsets = _packed._integer_ball_offsets(volume.spacing_xyz, radius)
	expected = np.zeros_like(data)
	for dz, dy, dx in offsets:
		expected[center[0]+dz, center[1]+dy, center[2]+dx] = True
	assert np.array_equal(result, expected)


@pytest.mark.parametrize("operation,func", [("dilation", dilate), ("erosion", erode),
	("opening", opening), ("closing", closing)])
def test_public_selector_runs_edt_for_each_operation(operation, func):
	from dpVision.volumeops import _packed
	rng = np.random.default_rng(18603)
	data = rng.random((17, 18, 19)) > 0.6
	volume = BinaryVolume.from_array(data, spacing_xyz=(1.0, 1.0, 1.0))
	assert _packed._edt_eligible(volume.shape_zyx, volume.spacing_xyz, 6.0) is not None
	result = func(volume, 6.0).to_numpy()
	assert np.array_equal(result, _reference(data, volume.spacing_xyz, 6.0, operation))
