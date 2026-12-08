import numpy as np
from dpVision.volumetric import (
    SliceMetadata,
    Volumetric,
    _splat_eye_space_z,
    _splat_slice_sort_indices,
    _hq_splat_selection_mask,
)


def test_hq_depth_matches_gl_false_shader_matrix_and_sorts_far_to_near():
    modelview = np.array([
        [0.7, -0.5, 0.4, 9.0],
        [0.6, 0.8, -0.3, -4.0],
        [-0.2, 0.7, 0.9, -180.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    points = np.array([[8, 32, 8], [40, 8, 8]], dtype=np.float32)
    actual_shader_z = np.array([
        (modelview.T @ np.r_[point, 1.0])[2] for point in points
    ])
    assert np.allclose(_splat_eye_space_z(points, modelview), actual_shader_z)

    ordered = points[np.argsort(_splat_eye_space_z(points, modelview), kind="stable")]
    ordered_z = _splat_eye_space_z(ordered, modelview)
    assert np.all(np.diff(ordered_z) >= 0)


def test_slice_sort_uses_factor_scaled_sample_centers_per_slice():
    modelview = np.eye(4, dtype=np.float32)
    modelview[0, 2] = 0.1
    origins = [[0, 0, -5], [0, 0, -6]]
    spacings = [[1, 1], [4, 1]]
    plane_shape_yx = (3, 5)

    assert _splat_slice_sort_indices(
        origins, spacings, plane_shape_yx, 1, modelview) == [1, 0]
    assert _splat_slice_sort_indices(
        origins, spacings, plane_shape_yx, 4, modelview) == [0, 1]


def test_hq_builder_preserves_filtered_points_and_stable_slice_order():
    volume = Volumetric()
    volume.m_volume = np.array([
        [[0, 10, 20], [30, 40, 50]],
        [[60, 70, 80], [90, 100, 110]],
    ], dtype=np.uint16)
    volume.m_minSlice, volume.m_maxSlice = 0, 1
    volume.m_minRow, volume.m_maxRow = 0, 1
    volume.m_minColumn, volume.m_maxColumn = 0, 2
    volume.m_minDisplWin, volume.m_maxDisplWin = 20, 90
    volume.metadata = [SliceMetadata(), SliceMetadata()]
    volume.metadata[1].image_position_patient[2] = 1.0

    actual = volume._build_hq_splat_points(1, np.eye(4, dtype=np.float32))

    expected = np.array([
        [2, 0, 0, 20], [0, 1, 0, 30], [1, 1, 0, 40], [2, 1, 0, 50],
        [0, 0, 1, 60], [1, 0, 1, 70], [2, 0, 1, 80], [0, 1, 1, 90],
    ], dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)


def test_hq_selection_matches_shader_fallback_and_enabled_filter_union():
	values = np.array([[0, 9, 10, 15, 20, 21]], dtype=np.float32)
	window = (0, 20)
	filters = [[0, 10, 15] for _ in range(7)]

	# With shader filter 6 disabled, the grayscale fallback accepts all values
	# in the display window, including zero and values outside filter ranges.
	mask = _hq_splat_selection_mask(values, *window, filters)
	np.testing.assert_array_equal(mask, [[True, True, True, True, True, False]])

	filters[0][0] = 1
	filters[0][1:] = [9, 10]
	filters[2][0] = 1
	filters[2][1:] = [20, 21]
	filters[6][0] = 1
	filters[6][1:] = [10, 15]
	mask = _hq_splat_selection_mask(values, *window, filters)
	np.testing.assert_array_equal(mask, [[False, True, True, True, True, False]])

	# The display window remains the shader's first rejection test.
	mask = _hq_splat_selection_mask(values, 11, 19, filters)
	np.testing.assert_array_equal(mask, [[False, False, False, True, False, False]])
