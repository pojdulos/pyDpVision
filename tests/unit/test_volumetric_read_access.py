"""Tests for zero-copy Volumetric read access."""

import numpy as np
import pytest

from dpVision import Volumetric


def test_as_numpy_returns_read_only_alias_without_changing_source_flags():
	"""The public view aliases voxels and leaves m_volume writable."""
	volume = Volumetric()
	volume.m_volume = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)

	view = volume.as_numpy()

	assert view.dtype == np.uint16
	assert view.shape == (2, 3, 4)
	assert view.flags.c_contiguous
	assert not view.flags.writeable
	assert volume.m_volume.flags.writeable
	assert np.shares_memory(view, volume.m_volume)
	with pytest.raises(ValueError):
		view[0, 0, 0] = 100
	volume.m_volume[0, 0, 0] = 100
	assert view[0, 0, 0] == 100


def test_as_numpy_preserves_memmap_storage_and_source_read_only_state(tmp_path):
	"""A read-only mapping remains mapped and read-only through its view."""
	path = tmp_path / "volume.bin"
	values = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
	values.tofile(path)
	mapped = np.memmap(path, dtype=np.float64, mode="r", shape=values.shape)
	volume = Volumetric()
	volume.m_volume = mapped

	view = volume.as_numpy()

	assert isinstance(view.base, np.memmap)
	assert view.dtype == np.float64
	assert np.shares_memory(view, mapped)
	assert not view.flags.writeable
	assert not mapped.flags.writeable
	assert np.array_equal(view, values)


def test_as_numpy_rejects_legacy_list_storage_without_materializing():
	"""List-backed legacy storage is never copied implicitly by the read API."""
	volume = Volumetric()
	volume.m_volume = [np.zeros((2, 3), dtype=np.int16)]

	with pytest.raises(TypeError, match="requires ndarray"):
		volume.as_numpy()


def test_as_numpy_preserves_strides_dtype_lifetime_and_source_writability():
	"""The read view aliases non-contiguous storage without changing its flags."""
	volume = Volumetric()
	backing = np.arange(120, dtype=np.uint32).reshape(4, 5, 6)
	volume.m_volume = backing[:, ::2, :]
	view = volume.as_numpy()
	assert view.dtype == np.dtype(np.uint32)
	assert view.strides == backing[:, ::2, :].strides
	assert np.shares_memory(view, backing)
	assert not view.flags.writeable
	assert backing.flags.writeable

	del volume, backing
	assert int(view[1, 1, 2]) == 44
