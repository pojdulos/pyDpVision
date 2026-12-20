from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset

from dpVision import Parser, SliceMetadata, Volumetric
from dpVision.parsers.parserDICOM import ParserDICOM
from dpVision.volumeInterop import binary_from_threshold, mask_volumetric
from dpVision.volumeGeometry import GeometryError, RegularGridGeometry


def _write_source_series(base_dir: Path, slice_count=2) -> list[Path]:
	"""Create a small two-slice DICOM series used by save/load tests."""
	base_dir.mkdir(parents=True, exist_ok=True)
	series_uid = pydicom.uid.generate_uid()
	study_uid = pydicom.uid.generate_uid()
	frame_uid = pydicom.uid.generate_uid()
	orientation = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
	pixel_spacing = [0.7, 0.8]
	paths = []

	for idx in range(slice_count):
		file_path = base_dir / f"source_{idx:04d}.dcm"
		file_meta = FileMetaDataset()
		file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
		file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
		file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
		file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID

		ds = FileDataset(str(file_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
		ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
		ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
		ds.StudyInstanceUID = study_uid
		ds.FrameOfReferenceUID = frame_uid
		ds.SeriesInstanceUID = series_uid
		ds.PatientName = "Test^Patient"
		ds.PatientID = "P001"
		ds.Modality = "CT"
		ds.SeriesDescription = "Source series"
		ds.Rows = 3
		ds.Columns = 4
		ds.SamplesPerPixel = 1
		ds.PhotometricInterpretation = "MONOCHROME2"
		ds.BitsAllocated = 16
		ds.BitsStored = 16
		ds.HighBit = 15
		ds.PixelRepresentation = 0
		ds.RescaleIntercept = -1024.0
		ds.RescaleSlope = 1.0
		ds.PixelSpacing = pixel_spacing
		ds.SliceThickness = 1.5
		ds.SpacingBetweenSlices = 1.5
		ds.ImageOrientationPatient = orientation
		ds.ImagePositionPatient = [10.0, 20.0, 30.0 + 1.5 * idx]
		ds.SliceLocation = 30.0 + 1.5 * idx
		ds.InstanceNumber = idx + 1
		ds.PixelData = (np.arange(12, dtype=np.uint16).reshape(3, 4) + 1000 + idx).tobytes()
		ds.save_as(str(file_path), enforce_file_format=True)
		paths.append(file_path)

	return paths


def _rewrite_pixel_series(paths, slices, *, signed, slope, intercept,
		bits_allocated=16):
	"""Rewrite test slices with controlled decoded scalar and rescale values."""
	dtype = np.dtype(('int' if signed else 'uint') + str(bits_allocated))
	for path, pixels, slice_slope, slice_intercept in zip(
			paths, slices, slope, intercept):
		pixels = np.asarray(pixels, dtype=dtype)
		dataset = pydicom.dcmread(str(path), force=True)
		dataset.Rows, dataset.Columns = pixels.shape
		dataset.BitsAllocated = bits_allocated
		dataset.BitsStored = bits_allocated
		dataset.HighBit = bits_allocated - 1
		dataset.PixelRepresentation = int(signed)
		dataset.RescaleSlope = float(slice_slope)
		dataset.RescaleIntercept = float(slice_intercept)
		dataset.PixelData = pixels.tobytes()
		dataset.save_as(str(path), enforce_file_format=True)
	return paths


def _make_generated_volume(values):
	"""Create one small in-memory volume with explicit geometry metadata."""
	vol = Volumetric()
	volume = np.asarray(values, dtype=np.float32)
	vol.m_volume = volume
	vol.shape = volume.shape
	for idx in range(volume.shape[0]):
		metadata = SliceMetadata()
		metadata.image_position_patient = [0.0, 0.0, float(idx) * 2.0]
		metadata.pixel_spacing = [0.8, 0.7]
		metadata.axis_x = [1.0, 0.0, 0.0]
		metadata.axis_y = [0.0, 1.0, 0.0]
		metadata.axis_z = [0.0, 0.0, 1.0]
		metadata.voxel_spacing = [0.7, 0.8, 2.0]
		metadata.slice_thickness = 2.0
		metadata.slice_distance = 2.0
		metadata.slice_location = metadata.image_position_patient[2]
		metadata.geometry_declared = True
		vol.metadata.append(metadata)
	vol.finalize_geometry()
	return vol


def test_parser_dicom_save_cropped_voi(tmp_path):
	"""A VOI saves as a derived series with cropped pixels and shifted geometry."""
	paths = _write_source_series(tmp_path / 'source')
	vol = Parser.load(str(paths[0]))
	vol.set_voi_bounds(((1, 2), (1, 2), (1, 1)))
	crop = vol.extract_voi()
	assert Parser.save(crop, str(tmp_path / 'voi.dcm')) is True
	output = list((tmp_path / 'voi').glob('*.dcm'))
	assert len(output) == 1
	ds = pydicom.dcmread(output[0])
	assert (ds.Rows, ds.Columns) == (2, 2)
	assert str(ds.PatientName) == 'Test^Patient'
	assert list(ds.ImageType) == ['DERIVED', 'SECONDARY']
	assert ds.SeriesInstanceUID != vol.get_original_dicom_datasets()[0].SeriesInstanceUID
	assert ds.FrameOfReferenceUID == vol.volume_geometry.frame_of_reference
	np.testing.assert_allclose(ds.ImagePositionPatient, crop.metadata[0].image_position_patient)
	np.testing.assert_allclose(ParserDICOM.convert_to_HU(ds), vol.m_volume[1][1:3, 1:3])


def test_dicom_center_spacing_is_distinct_from_slice_thickness(tmp_path):
	paths = _write_source_series(tmp_path / "different_spacing")
	for path in paths:
		dataset = pydicom.dcmread(str(path), force=True)
		dataset.SliceThickness = 3.0
		dataset.SpacingBetweenSlices = 1.5
		dataset.save_as(str(path), enforce_file_format=True)
	volume = ParserDICOM.load(str(paths[0]))
	assert [metadata.slice_thickness for metadata in volume.metadata] == [3.0, 3.0]
	assert [metadata.slice_distance for metadata in volume.metadata] == [1.5, 1.5]
	assert [metadata.voxel_spacing[2] for metadata in volume.metadata] == [1.5, 1.5]
	assert [tuple(metadata.pixel_spacing) for metadata in volume.metadata] == [(0.8, 0.7), (0.8, 0.7)]


def test_dicom_export_rejects_unknown_geometry_before_creating_output(tmp_path):
	volume = Volumetric()
	volume.m_volume = np.zeros((2, 3, 4), dtype=np.int16)
	volume.shape = volume.m_volume.shape
	volume.metadata = [SliceMetadata(), SliceMetadata()]
	output = tmp_path / "must_not_exist"
	with pytest.raises(ValueError, match="explicitly declared slice geometry"):
		ParserDICOM.export_series(volume, str(output))
	assert not output.exists()


def test_nominal_isotropic_288_dicom_conversion_selects_edt_without_geometry_change(tmp_path, monkeypatch):
	from dpVision.volumeops import _packed
	from dpVision.volumeops.morphology import _apply

	paths = _write_source_series(tmp_path / "nominal_isotropic", slice_count=18)
	for path in paths:
		dataset = pydicom.dcmread(str(path), force=True)
		dataset.Rows = 20
		dataset.Columns = 20
		dataset.PixelSpacing = [0.288, 0.288]
		dataset.SliceThickness = 0.288
		dataset.SpacingBetweenSlices = 0.288
		dataset.RescaleIntercept = 0.0
		index = int(path.stem.rsplit("_", 1)[1])
		dataset.ImagePositionPatient = [0.0, 0.0, 30.0 + 0.288 * index]
		dataset.PixelData = (np.arange(400, dtype=np.uint16).reshape(20, 20) + index).tobytes()
		dataset.save_as(str(path), enforce_file_format=True)

	volume = ParserDICOM.load(str(paths[0]))
	spacing_before = tuple(volume.metadata[0].voxel_spacing)
	mask = binary_from_threshold(volume, 10, 200)
	assert tuple(volume.metadata[0].voxel_spacing) == spacing_before
	assert mask.spacing_xyz == spacing_before
	assert spacing_before[:2] == (0.288, 0.288)
	assert spacing_before[2] == pytest.approx(0.288, abs=1e-15)
	assert spacing_before[2] != 0.288
	assert _packed._edt_eligible(mask.shape_zyx, mask.spacing_xyz, 6.0) is not None
	calls = []
	original = _packed._edt_morph
	def tracked(*args, **kwargs):
		calls.append(args[3])
		return original(*args, **kwargs)
	monkeypatch.setattr(_packed, "_edt_morph", tracked)
	result = _apply(mask, 6.0, "dilation")
	assert calls == ["dilation"]
	assert result.spacing_xyz == spacing_before


def test_masked_dicom_result_exports_as_derived_with_header_provenance(tmp_path):
	paths = _write_source_series(tmp_path / "source")
	volume = ParserDICOM.load(str(paths[0]))
	mask = binary_from_threshold(volume, -20, -10)
	result = mask_volumetric(volume, mask, -1024)
	assert result.has_dicom_pixel_data_modifications()
	assert result.get_dicom_metadata_value("PatientID") == "P001"
	assert Parser.get_source_reference(result)["kind"] == "dicom_series"
	assert all("PixelData" not in dataset for dataset in result.get_original_dicom_datasets())
	assert result.metadata is not volume.metadata
	assert not np.shares_memory(result.m_volume, volume.m_volume)
	assert Parser.save(result, str(tmp_path / "derived" / "series.dcm"))
	saved_path = sorted((tmp_path / "derived" / "series").glob("*.dcm"))[0]
	saved = pydicom.dcmread(str(saved_path), force=True)
	assert list(saved.ImageType) == ["DERIVED", "SECONDARY"]
	assert str(saved.PatientID) == "P001"
	np.testing.assert_array_equal(ParserDICOM.convert_to_HU(saved), result.m_volume[0])


@pytest.mark.parametrize("reverse", [False, True])
def test_dicom_rotated_and_reversed_regular_stacks_load(tmp_path, reverse):
	paths = _write_source_series(tmp_path / ("reversed" if reverse else "rotated"))
	for index, path in enumerate(paths):
		dataset = pydicom.dcmread(str(path), force=True)
		dataset.ImageOrientationPatient = ([0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
			if reverse else [0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
		dataset.ImagePositionPatient = [0.0, 0.0, 30.0 + 1.5 * index]
		dataset.SliceThickness = 0.5
		dataset.save_as(str(path), enforce_file_format=True)
	volume = ParserDICOM.load(str(paths[0]))
	assert volume.m_volume.shape == (2, 3, 4)
	assert np.isclose(volume.metadata[0].voxel_spacing[2], 1.5)
	assert np.isclose(abs(volume.metadata[0].axis_z[2]), 1.0)
	assert np.isclose(abs(np.linalg.det(np.column_stack((volume.metadata[0].axis_x,
		volume.metadata[0].axis_y, volume.metadata[0].axis_z)))), 1.0)


def test_dicom_irregular_and_tilted_stacks_remain_scalar_importable_but_not_interoperable(tmp_path):
	for scenario in ("irregular", "tilted"):
		paths = _write_source_series(tmp_path / scenario, slice_count=3)
		for index, path in enumerate(paths):
			dataset = pydicom.dcmread(str(path), force=True)
			z = 33.5 if scenario == "irregular" and index == 2 else 30.0 + 1.5 * index
			x = 10.0 + (0.1 * index if scenario == "tilted" else 0.0)
			dataset.ImagePositionPatient = [x, 20.0, z]
			dataset.save_as(str(path), enforce_file_format=True)
		volume = ParserDICOM.load(str(paths[0]))
		assert volume.m_volume.shape == (3, 3, 4)
		with pytest.raises(ValueError, match="irregular|tilted|sheared"):
			binary_from_threshold(volume, -1024, 1000)


def test_dicom_import_preserves_large_ipp_iop_and_xy_spacing_without_tilt_correction(tmp_path):
	paths = _write_source_series(tmp_path / "large_coordinates")
	for index, path in enumerate(paths):
		dataset = pydicom.dcmread(str(path), force=True)
		dataset.ImagePositionPatient = [1200.25, -900.5, 800.0 + index * 1.5]
		dataset.GantryDetectorTilt = 12.0
		dataset.save_as(str(path), enforce_file_format=True)
	volume = ParserDICOM.load(str(paths[0]))
	first = pydicom.dcmread(str(paths[0]), stop_before_pixels=True, force=True)
	meta = volume.metadata[0]
	assert list(meta.image_position_patient) == pytest.approx(first.ImagePositionPatient)
	assert list(meta.axis_x) == pytest.approx(first.ImageOrientationPatient[:3])
	assert list(meta.axis_y) == pytest.approx(first.ImageOrientationPatient[3:])
	assert tuple(meta.pixel_spacing) == pytest.approx((0.8, 0.7))
	assert meta.gantry_detector_tilt == pytest.approx(12.0)
	assert volume.volume_geometry.frame_of_reference == first.FrameOfReferenceUID


def test_dicom_import_rejects_mixed_frame_identity(tmp_path):
	paths = _write_source_series(tmp_path / "mixed_frames")
	dataset = pydicom.dcmread(str(paths[1]), force=True)
	dataset.FrameOfReferenceUID = pydicom.uid.generate_uid()
	dataset.save_as(str(paths[1]), enforce_file_format=True)
	with pytest.raises(ValueError, match="mixed study or frame identity"):
		ParserDICOM.load(str(paths[0]))


def test_parser_dicom_save_preserves_original_headers_for_unmodified_volume(tmp_path):
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))

	assert Parser.save(vol, str(tmp_path / "saved_copy.dcm")) is True

	export_dir = tmp_path / "saved_copy"
	saved_paths = sorted(export_dir.glob("saved_copy_*.dcm"))
	assert len(saved_paths) == 2
	assert Parser.get_source_reference(vol)["kind"] == "dicom_series"

	source_ds = pydicom.dcmread(str(source_paths[0]), force=True)
	saved_ds = pydicom.dcmread(str(saved_paths[0]), force=True)
	assert str(saved_ds.PatientName) == str(source_ds.PatientName)
	assert saved_ds.Modality == source_ds.Modality
	assert float(saved_ds.RescaleIntercept) == float(source_ds.RescaleIntercept)
	assert saved_ds.PixelData == source_ds.PixelData
	assert list(saved_ds.PixelSpacing) == pytest.approx([0.7, 0.8])


def test_parser_dicom_save_preserves_original_headers_for_geometry_modified_volume(tmp_path):
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.set_position(100.0, 200.0, 300.0)

	assert Parser.save(vol, str(tmp_path / "derived_copy.dcm")) is True

	export_dir = tmp_path / "derived_copy"
	saved_paths = sorted(export_dir.glob("derived_copy_*.dcm"))
	assert len(saved_paths) == 2

	saved_ds = pydicom.dcmread(str(saved_paths[0]), force=True)
	assert saved_ds.Modality == "CT"
	assert saved_ds.SOPClassUID == pydicom.uid.CTImageStorage
	assert list(saved_ds.ImageType) == ["DERIVED", "SECONDARY"]
	assert str(saved_ds.PatientName) == "Test^Patient"
	assert float(saved_ds.RescaleIntercept) == -1024.0
	assert float(saved_ds.RescaleSlope) == 1.0
	assert [float(v) for v in saved_ds.ImagePositionPatient] == [100.0, 200.0, 300.0]
	assert int(ParserDICOM.convert_to_HU(saved_ds)[0, 0]) == int(np.rint(vol.m_volume[0][0, 0]))


def test_parser_dicom_save_applies_metadata_overrides_without_dropping_other_tags(tmp_path):
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.set_dicom_metadata_overrides({
		"PatientName": "Anonymous",
		"PatientID": "ANON-001",
		"StudyDescription": "Anonymized study",
	})

	assert Parser.save(vol, str(tmp_path / "anonymized_copy.dcm")) is True

	export_dir = tmp_path / "anonymized_copy"
	saved_paths = sorted(export_dir.glob("anonymized_copy_*.dcm"))
	assert len(saved_paths) == 2

	saved_ds = pydicom.dcmread(str(saved_paths[0]), force=True)
	assert str(saved_ds.PatientName) == "Anonymous"
	assert saved_ds.PatientID == "ANON-001"
	assert saved_ds.StudyDescription == "Anonymized study"
	assert saved_ds.Modality == "CT"
	assert getattr(saved_ds, "ImageType", None) is None
	assert getattr(saved_ds, "DerivationDescription", None) is None
	assert float(saved_ds.RescaleIntercept) == -1024.0


def test_volumetric_copy_dicom_state_copies_source_templates(tmp_path):
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.set_dicom_metadata_overrides({"PatientName": "Copied^Patient"})
	copy_vol = Volumetric()

	copy_vol.copy_dicom_state_from(vol)

	assert copy_vol.m_dicom_files == vol.m_dicom_files
	assert len(copy_vol.get_original_dicom_datasets()) == len(vol.get_original_dicom_datasets())
	assert copy_vol.can_export_with_original_dicom_tags() is True
	assert copy_vol.get_dicom_metadata_value("PatientName") == "Copied^Patient"
	assert copy_vol.has_dicom_metadata_modifications() is True
	assert copy_vol.has_dicom_geometry_modifications() is False
	assert copy_vol.has_dicom_pixel_data_modifications() is False


def test_parser_dicom_metadata_only_changes_do_not_require_derived_export(tmp_path):
	"""Metadata-only edits should preserve original acquisition semantics."""
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.set_dicom_metadata_overrides({"PatientName": "Anon"})

	assert vol.has_dicom_metadata_modifications() is True
	assert vol.requires_derived_dicom_export() is False


def test_parser_dicom_geometry_change_requires_derived_export(tmp_path):
	"""Geometry edits should mark the export as derived CT."""
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.set_position(1.0, 2.0, 3.0)

	assert vol.has_dicom_geometry_modifications() is True
	assert vol.requires_derived_dicom_export() is True


@pytest.mark.parametrize("tag,value", [
	("ImagePositionPatient", [9.0, 8.0, 7.0]),
	("ImageOrientationPatient", [0.0] * 6),
	("PixelSpacing", [9.0, 9.0]),
	("FrameOfReferenceUID", pydicom.uid.generate_uid()),
])
def test_descriptive_dicom_override_api_rejects_spatial_and_structural_tags(tag, value):
	volume = _make_generated_volume([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
	with pytest.raises(GeometryError, match="not descriptive or is writer-owned"):
		volume.set_dicom_metadata_overrides({tag: value})


def test_persisted_spatial_override_fails_before_output_directory_creation(tmp_path):
	volume = _make_generated_volume([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
	volume._dicom_metadata_overrides["ImagePositionPatient"] = [9.0, 8.0, 7.0]
	output = tmp_path / "must_not_exist"
	with pytest.raises(GeometryError, match="not descriptive or is writer-owned"):
		ParserDICOM.export_series(volume, str(output))
	assert not output.exists()


def test_source_template_position_matching_and_safe_header_reuse_after_geometry_edit(tmp_path):
	paths = _write_source_series(tmp_path / "source")
	volume = ParserDICOM.load(str(paths[0]))
	templates = volume.get_original_dicom_datasets()
	assert ParserDICOM._source_templates_match_geometry(volume, templates)
	templates[0].ImagePositionPatient = [100.0, 200.0, 300.0]
	assert not ParserDICOM._source_templates_match_geometry(volume, templates)
	volume.set_position(100.0, 200.0, 300.0)
	assert Parser.save(volume, str(tmp_path / "geometry_edit" / "series.dcm"))
	saved = pydicom.dcmread(str(sorted((tmp_path / "geometry_edit" / "series").glob("*.dcm"))[0]))
	assert str(saved.PatientName) == "Test^Patient"
	assert saved.FrameOfReferenceUID == volume.volume_geometry.frame_of_reference
	assert list(saved.ImagePositionPatient) == pytest.approx(volume.metadata[0].image_position_patient)


def test_descending_regular_grid_export_keeps_signed_slice_step_and_authoritative_frame(tmp_path):
	volume = _make_generated_volume([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
	volume.replace_geometry(RegularGridGeometry(volume.shape, [10, 20, 30],
		np.diag([0.7, 0.8, -1.5]), frame_of_reference=pydicom.uid.generate_uid()))
	assert volume.metadata[0].axis_z == pytest.approx([0.0, 0.0, -1.0])
	assert volume.metadata[0].slice_distance == pytest.approx(1.5)
	assert Parser.save(volume, str(tmp_path / "descending" / "series.dcm"))
	saved = [pydicom.dcmread(path) for path in sorted((tmp_path / "descending" / "series").glob("*.dcm"))]
	assert [float(ds.ImagePositionPatient[2]) for ds in saved] == pytest.approx([30.0, 28.5])
	assert [float(ds.SpacingBetweenSlices) for ds in saved] == pytest.approx([1.5, 1.5])
	assert all(str(ds.FrameOfReferenceUID) == volume.volume_geometry.frame_of_reference for ds in saved)


def test_parser_dicom_pixel_change_requires_derived_export(tmp_path):
	"""Voxel edits should mark the export as derived CT."""
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.drawBox(origin=[0, 0, 0], size=[1, 1, 1], color=2000.0)

	assert vol.has_dicom_pixel_data_modifications() is True
	assert vol.requires_derived_dicom_export() is True


def test_parser_dicom_save_rescales_instead_of_clipping_when_values_exceed_original_domain(tmp_path):
	"""Saving edited CT data should preserve decoded values instead of clipping them."""
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.m_volume = np.asarray(vol.m_volume, dtype=np.float32)
	vol.m_volume[0, 0, 0] = 80000.0
	vol.m_volume[1, 2, 3] = -4000.0

	assert Parser.save(vol, str(tmp_path / "wide_range_copy.dcm")) is True
	save_warnings = Parser.consume_save_warnings(vol)

	export_dir = tmp_path / "wide_range_copy"
	saved_paths = sorted(export_dir.glob("wide_range_copy_*.dcm"))
	saved_ds0 = pydicom.dcmread(str(saved_paths[0]), force=True)
	saved_ds1 = pydicom.dcmread(str(saved_paths[1]), force=True)

	assert len(save_warnings) == 1
	assert "przeskalowania" in save_warnings[0]
	assert float(saved_ds0.RescaleSlope) > 1.0
	assert abs(float(ParserDICOM.convert_to_HU(saved_ds0)[0, 0]) - 80000.0) <= float(saved_ds0.RescaleSlope)
	assert abs(float(ParserDICOM.convert_to_HU(saved_ds1)[2, 3]) + 4000.0) <= float(saved_ds1.RescaleSlope)


def test_parser_dicom_save_generated_volume_avoids_int16_clipping(tmp_path):
	"""Generated volumes should adapt rescale tags when values exceed signed int16 range."""
	vol = _make_generated_volume([
		[[50000.0, -50000.0], [123.0, -321.0]],
		[[70000.0, -70000.0], [222.0, -111.0]],
	])

	assert Parser.save(vol, str(tmp_path / "generated_range.dcm")) is True
	save_warnings = Parser.consume_save_warnings(vol)

	export_dir = tmp_path / "generated_range"
	saved_paths = sorted(export_dir.glob("generated_range_*.dcm"))
	assert len(saved_paths) == 2

	saved_ds0 = pydicom.dcmread(str(saved_paths[0]), force=True)
	saved_ds1 = pydicom.dcmread(str(saved_paths[1]), force=True)
	decoded0 = ParserDICOM.convert_to_HU(saved_ds0)
	decoded1 = ParserDICOM.convert_to_HU(saved_ds1)

	assert len(save_warnings) == 1
	assert "precyzji" in save_warnings[0]
	assert saved_ds0.SOPClassUID == pydicom.uid.CTImageStorage
	assert saved_ds0.Modality == "CT"
	assert list(saved_ds0.ImageType) == ["DERIVED", "SECONDARY"]
	assert float(saved_ds0.RescaleSlope) > 1.0
	assert abs(float(decoded0[0, 0]) - 50000.0) <= float(saved_ds0.RescaleSlope)
	assert abs(float(decoded0[0, 1]) + 50000.0) <= float(saved_ds0.RescaleSlope)
	assert abs(float(decoded1[0, 0]) - 70000.0) <= float(saved_ds1.RescaleSlope)
	assert abs(float(decoded1[0, 1]) + 70000.0) <= float(saved_ds1.RescaleSlope)


def test_parser_dicom_save_without_rescale_warning_for_lossless_roundtrip(tmp_path):
	"""Lossless save should not produce a precision-loss warning."""
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))

	assert Parser.save(vol, str(tmp_path / "lossless_copy.dcm")) is True
	assert Parser.consume_save_warnings(vol) == []


def test_loaded_dicom_volume_registers_stable_external_baseline(tmp_path):
	"""DICOM metadata and file handles have deterministic fingerprint semantics."""
	from dpVision import SavedContentState
	from dpVision.fingerprint import FingerprintStatus
	from dpVision.externalPersistence import record_loaded_external_baseline

	paths = _write_source_series(tmp_path / "source")
	volume = Parser.load(str(paths[0]))
	assert volume is not None
	assert volume.content_fingerprint().status is FingerprintStatus.SUPPORTED
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN
	assert volume.m_volume.dtype == np.int16

	full_before = volume.content_fingerprint().digest
	external_before = volume.external_content_fingerprint().digest
	volume.m_minDisplWin += 1.0
	assert volume.content_fingerprint().digest != full_before
	assert volume.external_content_fingerprint().digest == external_before
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN
	volume.m_volume[0, 0, 0] += 1
	assert volume.saved_content_state(kind="external") is SavedContentState.MODIFIED
	assert record_loaded_external_baseline(volume)
	volume._dicom_original_datasets[0].PatientID = "UPDATED-ID"
	assert volume.saved_content_state(kind="external") is SavedContentState.MODIFIED


@pytest.mark.parametrize(
	("pixels", "signed", "slope", "intercept", "bits", "expected_dtype"),
	[
		([[[-30000, -1], [0, 32000]], [[-20, -10], [10, 20]]], True,
		 [1.0, 1.0], [-10.0, -10.0], 16, np.int16),
		([[[0, 255], [32768, 65535]], [[1, 2], [3, 4]]], False,
		 [1.0, 1.0], [0.0, 0.0], 16, np.uint16),
		([[[0, 100], [200, 300]], [[1, 2], [3, 4]]], False,
		 [4.0, 2.0], [-100000.0, 0.0], 16, np.int32),
		([[[-3, -1], [1, 3]], [[2, 4], [6, 8]]], True,
		 [0.5, 0.25], [0.25, 0.5], 16, np.float32),
		([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], False,
		 [0.1, 0.2], [0.0, 0.0], 16, np.float64),
		([[[16777216, 16777217], [16777218, 16777219]],
		  [[16777220, 16777221], [16777222, 16777223]]], False,
		  [1.0, 1.0], [0.0, 0.0], 32, np.int32),
	],
)
def test_dicom_import_selects_only_exact_lossless_storage(
		tmp_path, pixels, signed, slope, intercept, bits, expected_dtype):
	"""Import retains legacy rescale values while selecting proven compact storage."""
	paths = _write_source_series(tmp_path / "source")
	_rewrite_pixel_series(paths, pixels, signed=signed, slope=slope,
		intercept=intercept, bits_allocated=bits)
	reference = [ParserDICOM.convert_to_HU(pydicom.dcmread(str(path), force=True))
		for path in paths]

	volume = ParserDICOM.load(str(paths[0]))

	assert volume.m_volume.dtype == np.dtype(expected_dtype)
	assert volume.m_volume.nbytes == np.prod(volume.m_volume.shape) * np.dtype(expected_dtype).itemsize
	assert volume.m_volume.shape == (2, 2, 2)
	for index, expected in enumerate(reference):
		assert np.array_equal(volume.m_volume[index].astype(np.float64), expected)
	assert volume.shape == volume.m_volume.shape
	assert volume.get_voi_bounds() == ((0, 1), (0, 1), (0, 1))
	assert volume.m_min == float(np.min(np.stack(reference)))
	assert volume.m_max == float(np.max(np.stack(reference)))
	assert np.array_equal(volume.get_slice_array(1), reference[1].astype(np.float32))
	for index in ([0, 0, 0], [1, 1, 1]):
		world = volume.voxel_to_world(index)
		np.testing.assert_allclose(volume.world_to_voxel(world), index, atol=1e-5)
	volume.set_voi_bounds(((1, 1), (0, 1), (0, 1)))
	assert volume.extract_voi().m_volume.shape == (2, 2, 1)


def test_dicom_import_preserves_float64_when_float32_rounding_is_detected(tmp_path):
	"""A single non-representable rescaled value keeps the complete series float64."""
	paths = _write_source_series(tmp_path / "source")
	_rewrite_pixel_series(paths,
		[[[1, 2], [3, 4]], [[5, 6], [7, 8]]], signed=False,
		slope=[0.1, 0.2], intercept=[0.0, 0.0])
	volume = ParserDICOM.load(str(paths[0]))

	assert volume.m_volume.dtype == np.float64
	assert volume.m_volume[0, 0, 0] == 0.1
	assert volume.m_volume[1, 0, 0] == 1.0


@pytest.mark.parametrize("value, expected_dtype", [
	(-32768, np.int16),
	(32767, np.int16),
	(-32769, np.int32),
	(32768, np.uint16),
	(65535, np.uint16),
	(65536, np.int32),
	(-(2 ** 63), np.int64),
	(-(2 ** 63) - 2048, np.float64),
	(2 ** 63, np.uint64),
	(2 ** 64 - 2048, np.uint64),
	(2 ** 64, np.float32),
	(2 ** 53, np.int64),
	(2 ** 53 + 2, np.int64),
])
def test_dicom_dtype_selection_is_safe_at_float64_integer_boundaries(value, expected_dtype):
	"""Selected integer storage must contain each float64 legacy scalar without overflow."""
	dataset = SimpleNamespace(
		pixel_array=np.asarray([[0]], dtype=np.int16),
		BitsAllocated=16,
		RescaleSlope=1.0,
		RescaleIntercept=float(value),
	)
	selected = ParserDICOM._select_lossless_volume_dtype([dataset])
	legacy = ParserDICOM.convert_to_HU(dataset)
	assert selected == np.dtype(expected_dtype)
	assigned = np.empty(legacy.shape, dtype=selected)
	assigned[:] = legacy
	assert np.array_equal(assigned.astype(np.float64), legacy)


@pytest.mark.parametrize("slope, intercept", [
	(-2.0, 3.0),
	(0.0, 0.0),
	(2 ** 40, -(2 ** 41)),
	(2 ** 53 + 1, -(2 ** 53 + 1)),
])
def test_dicom_dtype_selection_handles_integer_rescale_coefficients(slope, intercept):
	dataset = SimpleNamespace(
		pixel_array=np.asarray([[-2, 0, 2]], dtype=np.int16),
		BitsAllocated=16,
		RescaleSlope=float(slope),
		RescaleIntercept=float(intercept),
	)
	selected = ParserDICOM._select_lossless_volume_dtype([dataset])
	legacy = ParserDICOM.convert_to_HU(dataset)
	assigned = np.empty(legacy.shape, dtype=selected)
	assigned[:] = legacy
	assert np.array_equal(assigned.astype(np.float64), legacy)


def test_dicom_dtype_selection_keeps_nonfinite_values_float64_and_signed_zero():
	nonfinite = SimpleNamespace(
		pixel_array=np.asarray([[1]], dtype=np.int16), BitsAllocated=16,
		RescaleSlope=float("inf"), RescaleIntercept=0.0)
	assert ParserDICOM._select_lossless_volume_dtype([nonfinite]) == np.dtype(np.float64)

	signed_zero = SimpleNamespace(
		pixel_array=np.asarray([[1]], dtype=np.int16), BitsAllocated=16,
		RescaleSlope=-0.0, RescaleIntercept=-0.0)
	legacy = ParserDICOM.convert_to_HU(signed_zero)
	selected = ParserDICOM._select_lossless_volume_dtype([signed_zero])
	assert selected == np.dtype(np.float32)
	assigned = np.asarray(legacy, dtype=selected)
	assert np.array_equal(assigned.astype(np.float64), legacy)
	assert np.array_equal(np.signbit(assigned), np.signbit(legacy))


@pytest.mark.parametrize("draw", ["drawBox", "drawSphere", "drawCylinder"])
@pytest.mark.parametrize("color", [42.5, 40000.0])
def test_builtin_draw_operations_promote_only_for_unrepresentable_integer_colors(draw, color):
	"""Built-in drawing preserves fractional and wide values after compact import."""
	volume = Volumetric()
	volume.m_volume = np.zeros((3, 5, 5), dtype=np.int16)
	volume.shape = volume.m_volume.shape
	volume.m_min = volume.m_max = 0
	volume.m_minDisplWin = volume.m_maxDisplWin = 0
	if draw == "drawBox":
		getattr(volume, draw)(origin=[1, 2, 2], size=[1, 1, 1], color=color)
	elif draw == "drawSphere":
		getattr(volume, draw)(origin=[1, 2, 2], radius=0, color=color)
	else:
		getattr(volume, draw)(origin=[1, 2, 2], radius=0, height=0,
			axis="z", color=color)
	assert volume.m_volume.dtype == np.dtype(np.float64)
	assert volume.m_volume[1, 2, 2] == color


def test_builtin_draw_keeps_compact_integer_storage_for_representable_color():
	volume = Volumetric()
	volume.m_volume = np.zeros((1, 1, 1), dtype=np.int16)
	volume.shape = volume.m_volume.shape
	volume.m_min = volume.m_max = 0
	volume.m_minDisplWin = volume.m_maxDisplWin = 0
	volume.drawBox(origin=[0, 0, 0], size=[1, 1, 1], color=2000)
	assert volume.m_volume.dtype == np.dtype(np.int16)
	assert volume.m_volume[0, 0, 0] == 2000


def test_builtin_draw_rejects_promotion_that_would_lose_existing_uint64_voxels():
	volume = Volumetric()
	volume.m_volume = np.asarray([[[2 ** 64 - 1]]], dtype=np.uint64)
	volume.shape = volume.m_volume.shape
	with pytest.raises(OverflowError, match="without losing voxel values"):
		volume._promote_integer_volume_for_draw_color(0.5)
	assert volume.m_volume.dtype == np.dtype(np.uint64)
	assert volume.m_volume[0, 0, 0] == 2 ** 64 - 1


def test_builtin_gaussian_filter_retains_fractional_results_for_integer_storage():
	from scipy.ndimage import gaussian_filter

	volume = Volumetric()
	volume.m_volume = np.zeros((7, 7, 7), dtype=np.int16)
	volume.m_volume[3, 3, 3] = 100
	volume.shape = volume.m_volume.shape
	expected = gaussian_filter(volume.m_volume.astype(np.float64), sigma=3)
	volume.test_gauss()
	assert volume.m_volume.dtype == np.dtype(np.float64)
	assert np.array_equal(volume.m_volume, expected)
	assert np.any((volume.m_volume > 0) & (volume.m_volume < 1))


def test_aply_window_preserves_fractional_results_for_compact_integer_input():
	volume = Volumetric()
	values = np.asarray([[[0, 1, 2]]], dtype=np.int16)
	windowed = volume.aply_window(values, c=1.5, w=4)
	assert windowed.dtype == np.dtype(np.float64)
	assert windowed[0, 0, 0] == pytest.approx(1 / 6)
	assert windowed[0, 0, 1] == pytest.approx(0.5)
	assert windowed[0, 0, 2] == pytest.approx(5 / 6)


def test_volumetric_projection_ignores_regenerated_dicom_fields_only(tmp_path):
	"""Volumetric export omits writer-owned tags while retaining source metadata."""
	paths = _write_source_series(tmp_path / "source")
	volume = Parser.load(str(paths[0]))
	baseline = volume.external_content_fingerprint().digest
	from dpVision.fingerprint import fingerprint_value
	dataset = volume._dicom_original_datasets[0]
	standalone_baseline = fingerprint_value(dataset).digest
	volume._dicom_original_datasets[0].ImagePositionPatient = [99.0, 98.0, 97.0]
	volume._dicom_original_datasets[0].PixelData = b"different bytes"
	assert volume.external_content_fingerprint().digest == baseline
	assert fingerprint_value(dataset).digest != standalone_baseline
	volume._dicom_original_datasets[0].PatientID = "CHANGED"
	assert volume.external_content_fingerprint().digest != baseline


def test_dicom_export_registers_baseline_after_regenerated_identifiers(tmp_path):
	"""Writer-generated UIDs and source pixel bytes do not destabilize saves."""
	from dpVision import SavedContentState

	paths = _write_source_series(tmp_path / "source")
	volume = Parser.load(str(paths[0]))
	succeeded, accepted = Parser.save_with_result(
		volume, str(tmp_path / "saved" / "series.dcm"))
	assert succeeded is True
	assert accepted is True
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN


@pytest.mark.parametrize("edit", ["voxels", "geometry", "metadata"])
def test_dicom_save_with_result_accepts_faithful_edits_and_reloads(tmp_path, edit):
	"""Faithful DICOM writes update source evidence and establish a clean baseline."""
	from dpVision import SavedContentState

	source_paths = _write_source_series(tmp_path / "source")
	volume = Parser.load(str(source_paths[0]))
	if edit == "voxels":
		volume.m_volume[0, 0, 0] += 10.0
	elif edit == "geometry":
		volume.set_position(100.0, 200.0, 300.0)
	else:
		volume.set_dicom_metadata_overrides({"PatientName": "Saved^Override"})

	output = tmp_path / f"saved_{edit}" / "series.dcm"
	succeeded, accepted = Parser.save_with_result(volume, str(output))
	assert succeeded is True
	assert accepted is True
	assert Parser.get_source_reference(volume)["kind"] == "dicom_series"
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN

	saved_paths = sorted(output.with_suffix("").glob("*.dcm"))
	reloaded = ParserDICOM.load(str(saved_paths[0]))
	if edit == "voxels":
		assert float(reloaded.m_volume[0, 0, 0]) == float(volume.m_volume[0, 0, 0])
	elif edit == "geometry":
		saved_dataset = pydicom.dcmread(str(saved_paths[0]), force=True)
		np.testing.assert_allclose(
			[float(value) for value in saved_dataset.ImagePositionPatient],
			volume.metadata[0].image_position_patient)
	else:
		assert str(reloaded._dicom_original_datasets[0].PatientName) == "Saved^Override"


def test_generated_dicom_save_with_result_accepts_lossless_volume(tmp_path):
	"""Generated volumes can establish a baseline without source templates."""
	from dpVision import SavedContentState

	volume = _make_generated_volume([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
	output = tmp_path / "generated" / "series.dcm"
	succeeded, accepted = Parser.save_with_result(volume, str(output))
	assert succeeded is True
	assert accepted is True
	assert Parser.get_source_reference(volume)["kind"] == "dicom_series"
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN
	assert Parser.consume_save_warnings(volume) == []
	reloaded = ParserDICOM.load(str(sorted(output.with_suffix("").glob("*.dcm"))[0]))
	np.testing.assert_allclose(reloaded.m_volume, volume.m_volume)


def test_generated_dicom_async_save_establishes_clean_baseline(tmp_path):
	"""The existing worker save path applies the same verified DICOM baseline."""
	from dpVision import SavedContentState
	from dpVision.gui.taskManager import _ParserSaveWorker

	volume = _make_generated_volume([[[1.0, 2.0], [3.0, 4.0]]])
	output = tmp_path / "async_generated" / "series.dcm"
	results = []
	worker = _ParserSaveWorker(ParserDICOM, volume, str(output))
	worker.finished.connect(results.append)
	worker.run()
	assert results == [(str(output), True)]
	assert volume.saved_content_state(kind="external") is SavedContentState.CLEAN


def test_lossy_dicom_save_does_not_register_exact_clean_baseline(tmp_path):
	"""A precision warning keeps a lossy write from claiming exact CLEAN state."""
	from dpVision import SavedContentState

	source_paths = _write_source_series(tmp_path / "source")
	volume = Parser.load(str(source_paths[0]))
	volume.m_volume = np.asarray(volume.m_volume, dtype=np.float32)
	volume.m_volume[0, 0, 0] = 80000.25
	succeeded, accepted = Parser.save_with_result(
		volume, str(tmp_path / "lossy" / "series.dcm"))
	assert succeeded is True
	assert accepted is False
	warnings = Parser.consume_save_warnings(volume)
	assert len(warnings) == 1 and "precyzji" in warnings[0]
	assert volume.saved_content_state(kind="external") is SavedContentState.MODIFIED
	assert Parser.get_source_reference(volume)["files"] == [str(path) for path in source_paths]
	saved_path = tmp_path / "lossy" / "series" / "series_0000.dcm"
	saved_dataset = pydicom.dcmread(str(saved_path), force=True)
	decoded = float(ParserDICOM.convert_to_HU(saved_dataset)[0, 0])
	assert abs(decoded - 80000.25) <= float(saved_dataset.RescaleSlope)


def test_parser_dicom_save_sets_utf8_charset_for_non_ascii_metadata(tmp_path):
	"""Non-ASCII metadata overrides should trigger UTF-8 DICOM text encoding."""
	source_paths = _write_source_series(tmp_path / "source")
	vol = ParserDICOM.load(str(source_paths[0]))
	vol.set_dicom_metadata_overrides({
		"PatientName": "Żółć^Łukasz",
		"StudyDescription": "Zażółć gęślą jaźń",
	})

	assert Parser.save(vol, str(tmp_path / "utf8_copy.dcm")) is True

	export_dir = tmp_path / "utf8_copy"
	saved_path = sorted(export_dir.glob("utf8_copy_*.dcm"))[0]
	saved_ds = pydicom.dcmread(str(saved_path), force=True)

	assert saved_ds.SpecificCharacterSet == "ISO_IR 192"
	assert str(saved_ds.PatientName) == "Żółć^Łukasz"
	assert saved_ds.StudyDescription == "Zażółć gęślą jaźń"
