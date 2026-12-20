"""Geometry, thresholding, and bounded mask interoperability contracts."""
import numpy as np
import pytest

from dpVision import BinaryVolume, SliceMetadata, Transform, Volumetric
from dpVision.workspace import Workspace
from dpVision.parsers.parserDPV import ParserDPV
from dpVision.volumeInterop import binary_from_threshold, mask_volumetric
from dpVision.gui.propVolumetric import (_collect_binary_volume_choices,
	_parse_numeric_text, _selected_binary_volume)


def make_volume(data, *, origin=(1, 2, 3), spacing=(0.5, 1.5, 2.0), basis=None, parent=None):
	volume = Volumetric(parent=parent)
	volume.m_volume = np.asarray(data)
	volume.shape = volume.m_volume.shape
	basis = np.eye(3) if basis is None else np.asarray(basis, dtype=float)
	volume.metadata = []
	for z in range(volume.shape[0]):
		item = SliceMetadata()
		item.image_position_patient = (np.asarray(origin) + basis[:, 2] * spacing[2] * z).tolist()
		item.axis_x, item.axis_y, item.axis_z = [basis[:, i].tolist() for i in range(3)]
		item.voxel_spacing = list(spacing)
		item.pixel_spacing = list(spacing[:2])
		item.slice_distance = spacing[2]
		item.geometry_declared = True
		volume.metadata.append(item)
	volume.finalize_geometry()
	return volume


def test_inclusive_threshold_nonfinite_and_non_aligned_width():
	data = np.array([[[0, 1, 2, 3, 4, np.nan, np.inf, -np.inf, 2]]], dtype=np.float64)
	volume = make_volume(data)
	mask = binary_from_threshold(volume, 1, 3)
	assert np.array_equal(mask.to_numpy(), np.isfinite(data) & (data >= 1) & (data <= 3))
	assert mask.shape_zyx[-1] == 9
	assert mask._padding_is_zero()
	assert mask._packed.flags.owndata


def test_threshold_comparisons_preserve_exact_integer_and_float_boundaries():
	float_volume = make_volume(np.array([[[1.0]]], dtype=np.float32))
	assert binary_from_threshold(float_volume, 1.00000001, 2).occupied_count() == 0
	integer_volume = make_volume(np.array([[[2**53 + 1]]], dtype=np.int64))
	assert binary_from_threshold(integer_volume, 0, float(2**53)).occupied_count() == 0
	assert binary_from_threshold(integer_volume, 2**53 + 1, 2**53 + 1).occupied_count() == 1


def test_irregular_source_voi_with_regular_subset_keeps_stack_authority():
	from dpVision.volumeGeometry import GeometryError, SliceStackGeometry
	volume = make_volume(np.arange(3 * 2 * 2, dtype=np.int16).reshape(3, 2, 2),
		origin=(0, 0, 0), spacing=(1, 1, 1))
	stack = SliceStackGeometry(volume.shape,
		[[0, 0, 0], [0, 0, 1], [0, 0, 3]], [1, 0, 0], [0, 1, 0])
	volume.replace_geometry(stack)
	volume.set_voi_bounds(((0, 1), (0, 1), (0, 1)))
	voi = volume.extract_voi()
	assert voi.geometry_status.value == "G1"
	assert isinstance(voi.volume_geometry, SliceStackGeometry)
	with pytest.raises(GeometryError, match="authoritative regular G1"):
		binary_from_threshold(voi, 0, 20)


def test_gui_numeric_parser_keeps_large_integer_thresholds_exact():
	assert _parse_numeric_text("9007199254740993", True) == 2**53 + 1
	assert _parse_numeric_text("1.00000001", False) == float("1.00000001")
	with pytest.raises(ValueError):
		_parse_numeric_text("nan", False)


@pytest.mark.parametrize("bounds", [(2, 1), (np.nan, 2), (0, np.inf), (True, 1)])
def test_invalid_thresholds_rejected(bounds):
	volume = make_volume(np.zeros((1, 2, 3), dtype=np.int16))
	with pytest.raises(ValueError):
		binary_from_threshold(volume, *bounds)


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("inside", [True, False])
def test_mask_direction_dtype_independence(dtype, inside):
	data = np.arange(2 * 3 * 9, dtype=dtype).reshape(2, 3, 9)
	volume = make_volume(data)
	logical = np.indices(data.shape).sum(axis=0) % 2 == 0
	mask = BinaryVolume.from_array(logical, origin_xyz=(1, 2, 3), spacing_xyz=(0.5, 1.5, 2))
	result = mask_volumetric(volume, mask, 7 if np.issubdtype(dtype, np.integer) else 7.25, inside=inside)
	expected = np.where(logical if inside else ~logical, data, 7 if np.issubdtype(dtype, np.integer) else 7.25)
	assert result.m_volume.dtype == data.dtype
	assert np.array_equal(result.m_volume, expected)
	result.m_volume[0, 0, 0] = 100
	assert np.array_equal(volume.m_volume, data)


@pytest.mark.parametrize("replacement", [1.5, 1e100, np.nan, True])
def test_replacement_must_be_exactly_representable(replacement):
	volume = make_volume(np.zeros((1, 2, 3), dtype=np.int16))
	mask = BinaryVolume((1, 2, 3), origin_xyz=(1, 2, 3), spacing_xyz=(0.5, 1.5, 2))
	with pytest.raises(ValueError):
		mask_volumetric(volume, mask, replacement)


def test_mask_preserves_nonfinite_voxels_and_reports_finite_extrema():
	data = np.array([[[np.nan, np.inf, -np.inf, 8.0]]], dtype=np.float32)
	volume = make_volume(data)
	mask = BinaryVolume.from_array(np.array([[[True, True, True, False]]]),
		origin_xyz=(1, 2, 3), spacing_xyz=(0.5, 1.5, 2))
	result = mask_volumetric(volume, mask, -5, inside=True)
	assert np.array_equal(result.m_volume, np.array([[[np.nan, np.inf, -np.inf, -5]]], dtype=np.float32), equal_nan=True)
	assert result.m_min == -5 and result.m_max == -5
	assert np.isfinite(result.m_minDisplWin) and np.isfinite(result.m_maxDisplWin)


def test_mask_dicom_state_keeps_headers_without_pixel_payload():
	from pydicom.dataset import Dataset
	volume = make_volume(np.arange(6, dtype=np.int16).reshape(1, 2, 3))
	dataset = Dataset()
	dataset.PatientID = "synthetic"
	dataset.PixelData = b"private pixel payload"
	volume.set_original_dicom_series([dataset], ["source.dcm"], preserve_original_tags=True)
	mask = BinaryVolume((1, 2, 3), origin_xyz=(1, 2, 3), spacing_xyz=(0.5, 1.5, 2))
	result = mask_volumetric(volume, mask, -1)
	header = result.get_original_dicom_datasets()[0]
	assert header.PatientID == "synthetic"
	assert "PixelData" not in header
	assert result.has_dicom_pixel_data_modifications()
	assert len(result.m_dicom_files) == len(volume.m_dicom_files)
	assert not np.shares_memory(result.m_volume, volume.m_volume)


def test_duplicate_named_masks_are_distinguished_in_nested_scene():
	from dpVision import Object
	root, nested = Object(), Object()
	first, second = BinaryVolume((1, 2, 3)), BinaryVolume((1, 2, 3))
	first.label = second.label = "same label"
	root.addChild(first)
	root.addChild(nested)
	nested.addChild(second)
	choices = _collect_binary_volume_choices(root)
	assert len(choices) == 2
	assert choices[0][0] != choices[1][0]
	assert choices[0][1] is first
	assert choices[1][1] is second


def test_workspace_discovers_top_level_and_nested_duplicate_masks_and_applies_selected_identity():
	from PyQt5.QtWidgets import QApplication, QComboBox
	from dpVision import Object
	app = QApplication.instance() or QApplication([])
	workspace = Workspace()
	parent = Object()
	first_mask_data = np.array([[[True, False]]])
	second_mask_data = np.array([[[False, True]]])
	first = BinaryVolume.from_array(first_mask_data)
	first.label = "duplicate"
	second = BinaryVolume.from_array(second_mask_data)
	second.label = "duplicate"
	parent.addChild(second)
	workspace.m_data.extend([first, parent])
	choices = _collect_binary_volume_choices(workspace)
	assert [mask for _, mask in choices] == [first, second]
	assert choices[0][0] != choices[1][0]

	combo = QComboBox()
	by_identity = {}
	for label, mask in choices:
		combo.addItem(label, id(mask))
		by_identity[id(mask)] = mask
	combo.setCurrentIndex(1)
	selected = _selected_binary_volume(combo, by_identity)
	assert selected is second
	volume = make_volume(np.array([[[11, 22]]], dtype=np.int16), origin=(0, 0, 0), spacing=(1, 1, 1))
	result = mask_volumetric(volume, selected, -9)
	assert np.array_equal(result.m_volume, np.array([[[-9, 22]]], dtype=np.int16))
	combo.deleteLater()
	app.processEvents()


@pytest.mark.parametrize("reason", ["shape", "origin", "spacing", "basis", "transform"])
def test_geometry_mismatches_rejected(reason):
	data = np.zeros((2, 3, 4), dtype=np.int16)
	volume = make_volume(data)
	kwargs = {}
	shape = data.shape
	origin, spacing, basis = (1, 2, 3), (0.5, 1.5, 2), np.eye(3)
	parent = None
	if reason == "shape":
		shape = (2, 3, 5)
	elif reason == "origin":
		origin = (1.001, 2, 3)
	elif reason == "spacing":
		spacing = (0.5, 1.5, 2.001)
	elif reason == "basis":
		basis = np.diag([-1, 1, 1])
	elif reason == "transform":
		transform = Transform()
		transform.setTranslation(1, 0, 0)
		parent = transform
	mask = BinaryVolume(shape, origin_xyz=origin, spacing_xyz=spacing, basis_xyz=basis, parent=parent)
	with pytest.raises(ValueError):
		mask_volumetric(volume, mask, 0)


def test_all_slice_positions_are_checked_for_irregularity():
	volume = make_volume(np.zeros((4, 2, 3), dtype=np.uint8))
	metadata = [SliceMetadata() for _ in range(4)]
	for index, item in enumerate(metadata):
		item.image_position_patient = [1.0, 2.0, 3.0 + 2.0 * index]
		item.pixel_spacing = [0.5, 1.5]
		item.voxel_spacing = [0.5, 1.5, 2.0]
		item.geometry_declared = True
	metadata[3].image_position_patient[0] += 0.01
	volume.metadata = []
	volume.metadata.extend(metadata)
	volume.finalize_geometry()
	with pytest.raises(ValueError, match="G3|slice-center step|slice 3"):
		binary_from_threshold(volume, 0, 1)


def test_full_sequence_fit_tolerates_accumulated_center_rounding():
	volume = make_volume(np.zeros((24, 2, 3), dtype=np.uint8))
	metadata = [SliceMetadata() for _ in range(24)]
	for index, item in enumerate(metadata):
		item.image_position_patient = [1.0, 2.0, 3.0 + 2.0 * index + (0.00004 if index % 2 else -0.00004)]
		item.pixel_spacing = [0.5, 1.5]
		item.voxel_spacing = [0.5, 1.5, 2.0]
		item.geometry_declared = True
	volume.metadata = []
	volume.metadata.extend(metadata)
	volume.finalize_geometry(adopt_regular_fit=True, regular_fit_tolerance_mm=1e-4,
		regular_fit_corner_tolerance_mm=1e-4)
	mask = binary_from_threshold(volume, 0, 1)
	assert mask.shape_zyx == volume.shape


def test_rotated_left_handed_grid_and_empty_full_masks():
	basis = np.array([[0, -1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)
	data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
	volume = make_volume(data, basis=basis)
	empty = binary_from_threshold(volume, 100, 200)
	full = binary_from_threshold(volume, data.min(), data.max())
	assert empty.occupied_count() == 0
	assert full.occupied_count() == data.size
	assert np.allclose(full.basis_xyz, basis)


def test_conversion_inherits_scene_parent_and_mask_persistence(tmp_path):
	transform = Transform()
	transform.setTranslation(12, -3, 5)
	data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
	volume = make_volume(data, parent=transform)
	mask = binary_from_threshold(volume, 4, 17)
	assert np.allclose(mask.getGlobalTransformation(), volume.getGlobalTransformation())
	path = tmp_path / "mask.dpvision"
	assert ParserDPV.save(mask, str(path))
	loaded = ParserDPV.load(str(path))
	assert isinstance(loaded, BinaryVolume)
	assert np.array_equal(loaded.to_numpy(), mask.to_numpy())
	assert loaded.origin_xyz == mask.origin_xyz


def test_slice_backed_volumetric_storage_is_processed_without_stacking():
	data = np.arange(2 * 3 * 9, dtype=np.int16).reshape(2, 3, 9)
	volume = make_volume(data)
	volume.m_volume = [plane for plane in data]
	mask = binary_from_threshold(volume, 5, 28)
	assert np.array_equal(mask.to_numpy(), (data >= 5) & (data <= 28))
	mask_result = mask_volumetric(volume, mask, -10)
	assert mask_result.m_volume.dtype == data.dtype
	assert np.array_equal(mask_result.m_volume, np.where(mask.to_numpy(), data, -10))
