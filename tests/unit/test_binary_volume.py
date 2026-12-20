"""Correctness tests for the row-aligned BinaryVolume scene object."""
import numpy as np
import pytest

from dpVision import BinaryVolume, Object


WIDTHS = (1, 7, 8, 9, 15, 16, 17, 511, 512, 513)


@pytest.mark.parametrize("width", WIDTHS)
def test_roundtrip_padding_access_and_copy_independence(width):
    rng = np.random.default_rng(width)
    source = rng.random((3, 2, width)) < 0.37
    expected = source.copy()
    volume = BinaryVolume.from_array(source)
    assert isinstance(volume, Object)
    assert volume.shape_zyx == source.shape
    assert volume.packed_payload_size == 3 * 2 * ((width + 7) // 8)
    assert np.array_equal(volume.to_numpy(), expected)
    source[:] = False
    assert np.array_equal(volume.to_numpy(), expected)
    dense = volume.to_numpy()
    dense[:] = False
    assert np.array_equal(volume.to_numpy(), expected)
    assert volume._padding_is_zero()
    clone = volume.copy()
    clone.fill(False)
    assert np.array_equal(volume.to_numpy(), expected)
    assert clone.data_revision == volume.data_revision + 1


def test_empty_full_and_zero_sized_grid_are_distinct():
    empty_mask = BinaryVolume((2, 3, 9))
    full_mask = BinaryVolume((2, 3, 9), fill=True)
    zero_grid = BinaryVolume((0, 3, 9))
    assert empty_mask.voxel_count == 54 and empty_mask.occupied_count() == 0
    assert full_mask.occupied_count() == 54
    assert np.all(full_mask.to_numpy()) and full_mask._padding_is_zero()
    assert zero_grid.voxel_count == zero_grid.packed_payload_size == 0
    assert zero_grid.to_numpy().shape == (0, 3, 9)
    with pytest.raises(IndexError):
        empty_mask.get_voxel(-1, 0, 0)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 3, 8), (2, 1, 9), (3, 2, 1)])
def test_singleton_axis_shapes(shape):
	mask = (np.arange(np.prod(shape)).reshape(shape) % 2 == 0)
	volume = BinaryVolume.from_array(mask)
	assert np.array_equal(volume.to_numpy(), mask)
	assert volume.occupied_count() == int(mask.sum())


def test_batch_writes_byte_row_slice_boundaries_and_last_duplicate_wins():
    shape = (3, 2, 17)
    ref = np.zeros(shape, dtype=bool)
    volume = BinaryVolume(shape)
    coords = np.array([[7, 0, 0], [6, 0, 0], [8, 0, 1], [16, 1, 0], [7, 0, 0], [7, 0, 0]], dtype=np.int64)
    values = np.array([True, True, True, True, False, True], dtype=bool)
    volume.set_voxels(coords, values)
    for (x, y, z), value in zip(coords, values):
        ref[z, y, x] = value
    assert np.array_equal(volume.to_numpy(), ref)
    expected_reads = np.array([ref[z, y, x] for x, y, z in coords], dtype=bool)
    assert np.array_equal(volume.get_voxels(coords), expected_reads)
    assert volume._padding_is_zero()
    assert volume.data_revision == 1


def test_invalid_batch_is_atomic_and_rejects_negative_or_float_coordinates():
    volume = BinaryVolume((2, 3, 9))
    before = volume.to_numpy()
    revision = volume.data_revision
    with pytest.raises(IndexError):
        volume.set_voxels(np.array([[0, 0, 0], [-1, 0, 0]]), np.array([True, True]))
    with pytest.raises(ValueError):
        volume.set_voxels(np.array([[0.5, 0, 0]]), np.array([True]))
    with pytest.raises(ValueError):
        volume.set_voxels(np.array([[0, 0, 0]]), np.array([1]))
    assert np.array_equal(volume.to_numpy(), before)
    assert volume.data_revision == revision


def test_planes_and_unaligned_region_read_write_match_dense_reference():
    rng = np.random.default_rng(42)
    ref = rng.random((4, 5, 19)) < 0.4
    volume = BinaryVolume.from_array(ref)
    assert np.array_equal(volume.get_xy_slice(2), ref[2])
    assert np.array_equal(volume.get_xz_slice(3), ref[:, 3, :])
    assert np.array_equal(volume.get_yz_slice(9), ref[:, :, 9])
    bounds = (slice(3, 17), slice(1, 5), slice(1, 4))
    assert np.array_equal(volume.get_region(*bounds), ref[1:4, 1:5, 3:17])
    replacement = rng.random((3, 4, 14)) < 0.7
    volume.set_region(*bounds, replacement)
    ref[1:4, 1:5, 3:17] = replacement
    assert np.array_equal(volume.to_numpy(), ref)
    assert volume._padding_is_zero()


@pytest.mark.parametrize("start,width", [(0, 1), (3, 8), (5, 10), (7, 17), (8, 9)])
def test_region_bit_carries_preserve_outside_voxels(start, width):
    ref = np.ones((2, 3, 33), dtype=bool)
    volume = BinaryVolume.from_array(ref)
    update = np.zeros((2, 3, width), dtype=bool)
    update[:, :, ::2] = True
    volume.set_region(slice(start, start + width), slice(0, 3), slice(0, 2), update)
    ref[:, :, start:start + width] = update
    assert np.array_equal(volume.to_numpy(), ref)
    assert volume._padding_is_zero()


def test_random_region_updates_match_dense_reference():
	rng = np.random.default_rng(1842)
	ref = np.zeros((3, 4, 41), dtype=bool)
	volume = BinaryVolume(ref.shape)
	for _ in range(100):
		x0 = int(rng.integers(0, 41)); x1 = int(rng.integers(x0, 42))
		y0 = int(rng.integers(0, 4)); y1 = int(rng.integers(y0, 5))
		z0 = int(rng.integers(0, 3)); z1 = int(rng.integers(z0, 4))
		region = rng.random((z1-z0, y1-y0, x1-x0)) < 0.5
		volume.set_region(slice(x0, x1), slice(y0, y1), slice(z0, z1), region)
		ref[z0:z1, y0:y1, x0:x1] = region
		assert np.array_equal(volume.to_numpy(), ref)
		assert volume._padding_is_zero()


def test_all_boolean_operations_and_aliasing_match_numpy():
    a = np.array([[[True, False, True, False, True, False, True, False, True]]], dtype=bool)
    b = np.array([[[False, True, True, False, False, True, True, False, False]]], dtype=bool)
    left = BinaryVolume.from_array(a)
    right = BinaryVolume.from_array(b)
    operations = (("union", np.logical_or), ("intersection", np.logical_and),
                  ("difference", lambda x, y: x & ~y), ("xor", np.logical_xor))
    for name, reference in operations:
        out = getattr(left, name)(right)
        assert np.array_equal(out.to_numpy(), reference(a, b))
        assert np.array_equal(left.to_numpy(), a)
        assert np.array_equal(right.to_numpy(), b)
        inplace = left.copy()
        getattr(inplace, name + "_inplace")(right)
        assert np.array_equal(inplace.to_numpy(), reference(a, b))
        assert inplace._padding_is_zero()
    assert np.array_equal(left.complement().to_numpy(), ~a)
    self_difference = left.copy()
    self_difference.difference_inplace(self_difference)
    assert self_difference.occupied_count() == 0
    self_union = left.copy()
    self_union.union_inplace(self_union)
    assert np.array_equal(self_union.to_numpy(), a)
    self_intersection = left.copy()
    self_intersection.intersection_inplace(self_intersection)
    assert np.array_equal(self_intersection.to_numpy(), a)
    self_xor = left.copy()
    self_xor.xor_inplace(self_xor)
    assert self_xor.occupied_count() == 0


def test_geometry_validation_roundtrips_bounds_volume_and_left_handed_basis():
    angle = 0.43
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    basis = rotation @ np.diag([1.0, 1.0, -1.0])
    volume = BinaryVolume((4, 5, 6), origin_xyz=(10, -2, 3), spacing_xyz=(0.5, 2, 3), basis_xyz=basis)
    points = np.array([[0, 0, 0], [5, 4, 3], [1.25, 2.5, 3.5]])
    assert np.allclose(volume.coordinate_to_voxel(volume.voxel_to_coordinate(points)), points, atol=1e-12)
    assert volume.voxel_volume == 3.0
    low, high = volume.geometric_bounds()
    corners = volume.voxel_to_coordinate(np.array([
        [x, y, z] for x in (-0.5, 5.5) for y in (-0.5, 4.5) for z in (-0.5, 3.5)]))
    assert np.allclose(low, np.min(corners, axis=0))
    assert np.allclose(high, np.max(corners, axis=0))
    assert np.linalg.det(np.asarray(volume.basis_xyz)) < 0


@pytest.mark.parametrize("kwargs", [
    {"spacing_xyz": (1, 0, 1)},
    {"spacing_xyz": (1, np.inf, 1)},
    {"origin_xyz": (0, np.nan, 0)},
    {"basis_xyz": ((1, 0, 0), (0.2, 1, 0), (0, 0, 1))},
    {"basis_xyz": ((1, 0, 0), (0, 0, 0), (0, 0, 1))},
])
def test_invalid_geometry_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BinaryVolume((2, 3, 4), **kwargs)


def test_geometry_change_is_atomic_and_incompatible_grids_are_rejected():
    volume = BinaryVolume((2, 3, 9))
    other = BinaryVolume((2, 3, 9), origin_xyz=(1e-3, 0, 0))
    assert not volume.is_grid_compatible(other)
    with pytest.raises(ValueError):
        volume.union_inplace(other)
    revision = volume.geometry_revision
    previous = (volume.origin_xyz, volume.spacing_xyz, volume.basis_xyz)
    with pytest.raises(ValueError):
        volume.set_geometry(origin_xyz=(5, 6, 7), spacing_xyz=(1, -1, 1))
    assert (volume.origin_xyz, volume.spacing_xyz, volume.basis_xyz) == previous
    assert volume.geometry_revision == revision
    volume.set_geometry(origin_xyz=(1e-7, 0, 0))
    assert volume.geometry_revision == revision + 1
    assert volume.is_grid_compatible(BinaryVolume((2, 3, 9)))


def test_fill_regions_slices_and_boolean_mutations_advance_data_revision():
    volume = BinaryVolume((2, 3, 9))
    volume.fill(True)
    assert volume.data_revision == 1 and volume._padding_is_zero()
    volume.set_region(slice(1, 8), slice(1, 2), slice(0, 1), np.zeros((1, 1, 7), bool))
    assert volume.data_revision == 2 and volume._padding_is_zero()
    volume.complement_inplace()
    assert volume.data_revision == 3 and volume._padding_is_zero()


def test_from_slices_and_scene_deep_copy_own_storage():
    source = np.arange(2 * 3 * 9).reshape(2, 3, 9) % 2 == 0
    volume = BinaryVolume.from_slices((source[z] for z in range(source.shape[0])), source.shape)
    assert np.array_equal(volume.to_numpy(), source)
    clone = volume.deep_copy()
    assert isinstance(clone, BinaryVolume)
    clone.fill(False)
    assert np.array_equal(volume.to_numpy(), source)


def test_scene_parenting_and_local_bounds_use_grid_domain():
	parent = Object()
	volume = BinaryVolume((2, 3, 4), origin_xyz=(5, 6, 7), spacing_xyz=(2, 1, 3), parent=parent)
	assert volume.parent is parent
	added = Object.addChild(parent, volume)
	assert added and volume in parent.children()
	valid, low, high = volume.getLocalBB()
	assert valid
	assert low == [4.0, 5.5, 5.5]
	assert high == [12.0, 8.5, 11.5]
