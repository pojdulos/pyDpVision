"""Correctness tests for optional seeded 6-connected volume extraction."""
import importlib.util

import numpy as np
import pytest
from scipy import ndimage

from dpVision.binaryVolume import BinaryVolume
from dpVision.volumeops import seeded_component


def reference(data, seed_xyz, threshold=None, voi=None):
	region = data if voi is None else data[voi]
	foreground = region if threshold is None else region <= threshold
	seed = tuple(reversed(seed_xyz))
	if voi is not None:
		seed = tuple(seed[i] - voi[i].indices(data.shape[i])[0] for i in range(3))
	labels, _ = ndimage.label(foreground, structure=ndimage.generate_binary_structure(3, 1))
	result = np.zeros(data.shape, dtype=bool)
	local_out = result if voi is None else result[voi]
	local_out[...] = labels == labels[seed]
	return result


def have_numba():
	return importlib.util.find_spec("numba") is not None


def test_scipy_matches_selected_component_for_thin_branched_and_disconnected_mask():
	mask = np.zeros((15, 17, 19), dtype=bool)
	mask[1:14, 8, 3] = True
	mask[7, 3:14, 3] = True
	mask[7, 8, 3:16] = True
	mask[2, 2, 2] = True  # diagonal-only contact is not 6-connected
	mask[12:14, 14:16, 15:17] = True
	before = mask.copy()
	result = seeded_component(mask, (3, 8, 7), backend="scipy")
	assert np.array_equal(result, reference(mask, (3, 8, 7)))
	assert result.dtype == np.bool_ and result.flags.owndata and result.flags.writeable
	assert np.array_equal(mask, before)
	assert not result[2, 2, 2]
	assert np.array_equal(seeded_component(mask, (3, 8, 7), backend="scipy"), result)
	assert np.array_equal(BinaryVolume.from_array(result).to_numpy(), result)


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
def test_inclusive_threshold_matches_scipy_and_preserves_input(dtype):
	data = np.arange(8 * 9 * 10, dtype=dtype).reshape(8, 9, 10)
	threshold = 500 if dtype is np.uint16 else -500
	data[1:7, 4, 4] = threshold
	data[3, 4, 5] = threshold
	before = data.copy()
	result = seeded_component(data, (4, 4, 3), threshold=threshold, backend="scipy")
	assert np.array_equal(result, reference(data, (4, 4, 3), threshold))
	assert np.array_equal(data, before)


def test_nan_infinity_empty_threshold_and_exact_integer_comparisons():
	data = np.array([[[np.nan, -np.inf, -1.0, 0.0, np.inf]]], dtype=np.float64)
	assert np.array_equal(seeded_component(data, (1, 0, 0), threshold=-np.inf),
		reference(data, (1, 0, 0), -np.inf))
	with pytest.raises(ValueError, match="foreground"):
		seeded_component(data, (0, 0, 0), threshold=np.inf)
	integer = np.array([[[2**53, 2**53 + 1, 2**53 + 2]]], dtype=np.int64)
	result = seeded_component(integer, (1, 0, 0), threshold=2**53 + 1)
	assert result.tolist() == [[[True, True, False]]]


@pytest.mark.parametrize("backend", ["scipy", "numba"])
@pytest.mark.parametrize("threshold", [0.1, np.float64(0.1)])
def test_float32_threshold_uses_numpy_elementwise_scalar_promotion(backend, threshold):
	if backend == "numba" and not have_numba():
		pytest.skip("Numba is an optional backend")
	center = np.float32(threshold)
	values = np.array([
		np.nextafter(center, np.float32(-np.inf)),
		center,
		np.nextafter(center, np.float32(np.inf)),
	], dtype=np.float32)
	data = values.reshape(1, 1, 3)
	# Use NumPy's array operation as the oracle, including its scalar promotion.
	foreground = data <= threshold
	assert bool(foreground[0, 0, 0])
	assert bool(foreground[0, 0, 1]) is (not isinstance(threshold, np.float64))
	assert not foreground[0, 0, 2]
	expected = reference(data, (0, 0, 0), threshold)
	actual = seeded_component(data, (0, 0, 0), threshold=threshold, backend=backend)
	assert np.array_equal(actual, expected)


@pytest.mark.parametrize("backend", ["scipy", "numba"])
@pytest.mark.parametrize("dtype,values,threshold", [
	(np.int64, [2**53, 2**53 + 1, 2**53 + 2], 2**53 + 1),
	(np.uint64, [0, 2**63, 2**64 - 1], -1),
	(np.uint64, [2**63, 2**63 + 1, 2**64 - 1], 2**63 + 1),
	(np.int64, [-2, -1, 0, 1], np.int64(-1)),
])
def test_large_signed_unsigned_integer_comparisons_match_numpy(
	backend, dtype, values, threshold
):
	if backend == "numba" and not have_numba():
		pytest.skip("Numba is an optional backend")
	data = np.asarray(values, dtype=dtype).reshape(1, 1, -1)
	foreground = data <= threshold
	if not foreground[0, 0, 0]:
		with pytest.raises(ValueError, match="foreground"):
			seeded_component(data, (0, 0, 0), threshold=threshold, backend=backend)
		return
	expected = reference(data, (0, 0, 0), threshold)
	actual = seeded_component(data, (0, 0, 0), threshold=threshold, backend=backend)
	assert np.array_equal(actual, expected)


@pytest.mark.parametrize("backend", ["scipy", "numba"])
def test_numpy_threshold_predicate_is_shared_by_seed_validation_and_voi_fill(backend):
	if backend == "numba" and not have_numba():
		pytest.skip("Numba is an optional backend")
	data = np.full((4, 3, 10), 1.0, dtype=np.float32)
	view = data[:, :, ::2]
	view[1, 1, 1:4] = np.float32(0.1)
	threshold = 0.1
	voi = (slice(1, 3), slice(1, 2), slice(1, 5))
	assert (view[1:3, 1:2, 1:5] <= threshold)[0, 0, 0]
	expected = reference(view, (2, 1, 1), threshold, voi)
	actual = seeded_component(view, (2, 1, 1), threshold=threshold, voi=voi, backend=backend)
	assert np.array_equal(actual, expected)
	# The same NumPy predicate rejects this seed even though a widened scalar
	# comparison can differ for float32 data and a Python float threshold.
	with pytest.raises(ValueError, match="foreground"):
		seeded_component(view, (4, 1, 1), threshold=threshold, voi=voi, backend=backend)


def test_voi_uses_parent_index_frame_clips_connectivity_and_returns_full_shape():
	mask = np.zeros((9, 11, 13), dtype=bool)
	mask[2:7, 5, 6] = True
	voi = (slice(3, 7), slice(3, 8), slice(4, 10))
	result = seeded_component(mask, (6, 5, 4), voi=voi, backend="scipy")
	assert np.array_equal(result, reference(mask, (6, 5, 4), voi=voi))
	assert result.shape == mask.shape
	assert not result[:3].any() and not result[7:].any()
	assert result.sum() == 4


def test_noncontiguous_input_is_supported():
	base = np.zeros((5, 8, 10), dtype=bool)
	base[:, 2:6, 1:9] = True
	view = base[:, ::2, ::2]
	result = seeded_component(view, (1, 1, 2))
	assert np.array_equal(result, reference(view, (1, 1, 2)))


@pytest.mark.parametrize("seed", [(-1, 0, 0), (3, 0, 0), (0, 0), (0.0, 0, 0), (True, 0, 0)])
def test_invalid_seeds_raise_without_fallback(seed):
	mask = np.ones((2, 3, 3), dtype=bool)
	with pytest.raises(ValueError):
		seeded_component(mask, seed)


def test_background_seed_and_seed_outside_voi_raise():
	mask = np.zeros((3, 3, 3), dtype=bool)
	mask[1, 1, 1] = True
	with pytest.raises(ValueError, match="foreground"):
		seeded_component(mask, (0, 0, 0))
	with pytest.raises(ValueError, match="voi"):
		seeded_component(mask, (1, 1, 1), voi=(slice(0, 1), slice(0, 3), slice(0, 3)))


def test_invalid_types_voi_and_backend_are_explicit():
	with pytest.raises(TypeError):
		seeded_component(np.ones((2, 2, 2), dtype=np.uint8), (0, 0, 0))
	with pytest.raises(TypeError):
		seeded_component(np.ones((2, 2, 2), dtype=complex), (0, 0, 0), threshold=0)
	with pytest.raises(ValueError, match="unit-step"):
		seeded_component(np.ones((2, 2, 2), dtype=bool), (0, 0, 0), voi=(slice(None, None, 2),) * 3)
	with pytest.raises(ValueError, match="backend"):
		seeded_component(np.ones((2, 2, 2), dtype=bool), (0, 0, 0), backend="other")


@pytest.mark.skipif(not have_numba(), reason="Numba is an optional backend")
@pytest.mark.parametrize("threshold", [None, -500, 2**53 + 1])
def test_numba_backend_matches_scipy(threshold):
	if threshold is None:
		data = np.zeros((12, 14, 16), dtype=bool)
		data[1:11, 7, 5] = True
		data[5, 2:12, 5] = True
		data[5, 7, 5:15] = True
		data[3, 3, 3] = True
	else:
		dtype = np.int64 if threshold > 1000 else np.int16
		data = np.full((12, 14, 16), 0 if threshold > 1000 else 0, dtype=dtype)
		if threshold > 1000:
			data[1:11, 7, 5] = threshold
			data[5, 2:12, 5] = threshold
		else:
			data[1:11, 7, 5] = -500
			data[5, 2:12, 5] = -500
	seed = (5, 7, 5)
	voi = (slice(1, 11), slice(2, 12), slice(3, 15))
	expected = seeded_component(data, seed, threshold=threshold, voi=voi, backend="scipy")
	actual = seeded_component(data, seed, threshold=threshold, voi=voi, backend="numba")
	assert np.array_equal(actual, expected)


@pytest.mark.skipif(not have_numba(), reason="Numba is an optional backend")
@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
def test_numba_threshold_comparison_matches_numpy_for_other_dtypes(dtype):
	values = [0, 1, 2, 3, 4, 5]
	threshold = 3
	if dtype in (np.float32, np.float64):
		values = [-np.inf, -1.0, np.nan, 0.0, 1.0, np.inf]
		threshold = 0
	data = np.asarray(values, dtype=dtype).reshape(1, 2, 3)
	seed = (0, 0, 0) if dtype in (np.float32, np.float64) else (1, 0, 0)
	expected = seeded_component(data, seed, threshold=threshold, backend="scipy")
	actual = seeded_component(data, seed, threshold=threshold, backend="numba")
	assert np.array_equal(actual, expected)


def test_scipy_is_the_default_and_does_not_load_numba(monkeypatch):
	import dpVision.volumeops as volumeops
	def fail_if_loaded():
		raise AssertionError("the default backend must not load Numba")
	monkeypatch.setattr(volumeops, "_numba_kernel", fail_if_loaded)
	mask = np.ones((2, 3, 4), dtype=bool)
	assert np.array_equal(seeded_component(mask, (1, 1, 1)),
		seeded_component(mask, (1, 1, 1), backend="scipy"))


def test_explicit_numba_request_reports_missing_optional_dependency(monkeypatch):
	import dpVision.volumeops as volumeops
	def unavailable():
		raise ImportError("Numba unavailable")
	monkeypatch.setattr(volumeops, "_numba_kernel", unavailable)
	with pytest.raises(ImportError, match="Numba unavailable"):
		seeded_component(np.ones((2, 3, 4), dtype=bool), (1, 1, 1), backend="numba")
