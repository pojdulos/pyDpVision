import numpy as np
import pytest
import SimpleITK as sitk
import importlib
from pathlib import Path
import sys

from dpVision.parsers.parserNRRD import ParserNRRD


def test_nrrd_load_registers_external_baseline_and_tracks_voxel_edits(tmp_path):
	"""A NRRD load is clean before scene use and detects direct voxel edits."""
	from dpVision import Parser, SavedContentState

	data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
	path = tmp_path / "saved-state.nrrd"
	sitk.WriteImage(sitk.GetImageFromArray(data), str(path))
	volume = Parser.load(str(path))

	assert volume is not None
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN
	volume.m_minDisplWin += 1.0
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN
	volume.m_volume[0, 0, 0] += 1
	assert volume.saved_content_state(kind="external") is SavedContentState.MODIFIED


@pytest.mark.parametrize("extension", [".nii.gz", ".nrrd"])
@pytest.mark.parametrize("geometry", [
	("identity", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
	("anisotropic", [12.5, -4.0, 8.25], [0.7, 1.3, 2.4]),
	("oblique", [-3.0, 5.0, 11.0], [0.6, 1.7, 3.2]),
	("permuted", [4.0, -8.0, 2.0], [1.2, 0.8, 2.5]),
])
def test_import_preserves_simpleitk_physical_geometry(tmp_path, extension, geometry):
	name, origin, spacing = geometry
	if name == "identity":
		basis = np.eye(3)
	elif name == "anisotropic":
		basis = np.eye(3)
	elif name == "oblique":
		a, b = np.deg2rad([31.0, 23.0])
		rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
		ry_ = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
		basis = ry_ @ rx
	else:
		basis = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=float)

	data = np.arange(4 * 3 * 5, dtype=np.int16).reshape(4, 3, 5)
	image = sitk.GetImageFromArray(data)
	image.SetOrigin(tuple(origin))
	image.SetSpacing(tuple(spacing))
	image.SetDirection(tuple(basis.ravel()))
	path = tmp_path / (name + extension)
	sitk.WriteImage(image, str(path))

	loaded_image = sitk.ReadImage(str(path))
	volume = ParserNRRD.load(str(path))
	assert volume.shape == data.shape
	np.testing.assert_array_equal(volume.m_volume, data)
	loaded_origin = np.asarray(loaded_image.GetOrigin())
	loaded_spacing = np.asarray(loaded_image.GetSpacing())
	loaded_basis = np.asarray(loaded_image.GetDirection()).reshape(3, 3)
	for z, metadata in enumerate(volume.metadata):
		expected = np.asarray(loaded_image.TransformIndexToPhysicalPoint((0, 0, z)))
		np.testing.assert_allclose(metadata.image_position_patient, expected, atol=1e-5)
		assert metadata.pixel_spacing == pytest.approx(loaded_spacing[:2])
		assert metadata.voxel_spacing == pytest.approx(loaded_spacing)
		assert metadata.slice_thickness == pytest.approx(loaded_spacing[2])
		assert metadata.slice_distance == pytest.approx(loaded_spacing[2])
		assert metadata.slice_location == pytest.approx(np.dot(expected, loaded_basis[:, 2]))
		np.testing.assert_allclose(np.column_stack((metadata.axis_x, metadata.axis_y, metadata.axis_z)), loaded_basis)

	for index in ([0, 0, 0], [4, 2, 3], [2, 1, 1]):
		world = volume.voxel_to_world(index)
		np.testing.assert_allclose(world, loaded_image.TransformIndexToPhysicalPoint(tuple(index)), atol=1e-5)
		np.testing.assert_allclose(volume.world_to_voxel(world), index, atol=1e-5)
	origin_out, basis_out, spacing_out = volume.get_volume_geometry()
	np.testing.assert_allclose(origin_out, loaded_origin, atol=1e-5)
	np.testing.assert_allclose(basis_out, loaded_basis, atol=1e-5)
	np.testing.assert_allclose(spacing_out, loaded_spacing, atol=1e-5)
	plugin_root = str(Path(__file__).parents[2] / "plugins")
	if plugin_root not in sys.path:
		sys.path.insert(0, plugin_root)
	adapter = importlib.import_module("volumeToCAD.native_volume")
	from_native_volumetric = adapter.from_native_volumetric
	scalar, bounds, _transform = from_native_volumetric(volume, use_voi=False)
	assert bounds == ((0, 4), (0, 2), (0, 3))
	np.testing.assert_array_equal(scalar.hu, data)
	np.testing.assert_allclose(scalar.voxel_to_physical([4, 2, 3]), volume.voxel_to_world([4, 2, 3]), atol=1e-5)


def test_import_rejects_non_3d_image(tmp_path):
	path = tmp_path / "two-d.nrrd"
	sitk.WriteImage(sitk.GetImageFromArray(np.zeros((2, 3), dtype=np.int16)), str(path))
	with pytest.raises(ValueError, match="Expected a 3D"):
		ParserNRRD.load(str(path))


@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.float32, np.float64])
@pytest.mark.parametrize("extension", [".nrrd", ".nii.gz"])
def test_sitk_import_preserves_native_scalar_dtype_and_values(tmp_path, dtype, extension):
	"""NRRD and NIfTI import keep native values, including fine float detail."""
	if np.issubdtype(dtype, np.floating):
		extra_values = ([np.nan, np.inf, -np.inf, 5.0] if extension == ".nrrd"
			else [9.0, 10.0, 5.0, 6.0])
		data = np.array([
			0.125, 1.0e9, 1.0e9 + 0.125, -3.75, 2.5, 7.0, -0.0, 11.25,
			*extra_values,
		], dtype=dtype).reshape(2, 2, 3)
	elif dtype == np.uint16:
		data = np.array([0, 1, 65535, 32768, 32767, 40000, 7, 9],
			dtype=dtype).reshape(2, 2, 2)
	else:
		data = np.array([0, 1, 65535, 32768, 2147483647, -2147483648, 7, 9],
			dtype=dtype).reshape(2, 2, 2)
	path = tmp_path / ("native-dtype" + extension)
	sitk.WriteImage(sitk.GetImageFromArray(data), str(path))

	volume = ParserNRRD.load(str(path))

	assert volume.m_volume.dtype == data.dtype
	assert np.array_equal(volume.m_volume, data, equal_nan=True)
