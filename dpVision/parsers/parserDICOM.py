
from .. import Parser, AP, Volumetric, SliceMetadata

import numpy as np
from math import *
import os
from datetime import datetime
from contextlib import contextmanager
from PyQt5.QtGui import *
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset


class ParserDICOM(Parser):
	@classmethod
	def get_output_paths(cls, obj, path):
		volume = getattr(obj, "m_volume", None)
		if volume is None or getattr(volume, "ndim", None) != 3:
			return None
		output_dir, file_base = cls._get_output_layout(path)
		return tuple(cls._generate_output_paths(
			output_dir, file_base, ".dcm", volume.shape[0]))

	descr = 'DICOM files'
	load_exts = ['.dcm']#,'.dcm.ptl']
	save_exts = ['.dcm']

	@staticmethod
	@contextmanager
	def _relaxed_pydicom_validation():
		"""Temporarily relax pydicom validation for imperfect clinical exports."""
		prev_mode = pydicom.config.settings.reading_validation_mode
		try:
			pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE
			with pydicom.config.disable_value_validation():
				yield
		finally:
			pydicom.config.settings.reading_validation_mode = prev_mode

	@staticmethod
	def _get_image_orientation_normal(dcm):
		"""Return the normalized slice normal derived from ImageOrientationPatient."""
		image_orientation = getattr(dcm, 'ImageOrientationPatient', None)
		if image_orientation is None or len(image_orientation) < 6:
			return None

		try:
			row_vector = np.array([float(v) for v in image_orientation[:3]], dtype=np.float64)
			column_vector = np.array([float(v) for v in image_orientation[3:6]], dtype=np.float64)
		except Exception:
			return None

		normal_vector = np.cross(row_vector, column_vector)
		norm = np.linalg.norm(normal_vector)
		if norm <= 0.0:
			return None

		return normal_vector / norm

	@staticmethod
	def _get_image_orientation_axes(dcm):
		"""Return normalized volume X/Y axes derived from ImageOrientationPatient."""
		image_orientation = getattr(dcm, 'ImageOrientationPatient', None)
		if image_orientation is None or len(image_orientation) < 6:
			return None, None

		try:
			axis_x = np.array([float(v) for v in image_orientation[:3]], dtype=np.float64)
			axis_y = np.array([float(v) for v in image_orientation[3:6]], dtype=np.float64)
		except Exception:
			return None, None

		norm_x = np.linalg.norm(axis_x)
		norm_y = np.linalg.norm(axis_y)
		if norm_x <= 0.0 or norm_y <= 0.0:
			return None, None

		return axis_x / norm_x, axis_y / norm_y

	@staticmethod
	def _get_slice_position(dcm, fallback_idx=0.0):
		"""Return the physical slice position in millimeters."""
		image_position = getattr(dcm, 'ImagePositionPatient', None)
		if image_position is not None and len(image_position) >= 3:
			try:
				image_position = np.array([float(v) for v in image_position[:3]], dtype=np.float64)
				normal_vector = ParserDICOM._get_image_orientation_normal(dcm)
				if normal_vector is not None:
					return float(np.dot(image_position, normal_vector))
				return float(image_position[2])
			except Exception:
				pass

		slice_location = getattr(dcm, 'SliceLocation', None)
		if slice_location not in (None, ''):
			try:
				return float(slice_location)
			except Exception:
				pass

		instance_number = getattr(dcm, 'InstanceNumber', None)
		if instance_number not in (None, ''):
			try:
				return float(instance_number)
			except Exception:
				pass

		return float(fallback_idx)

	@staticmethod
	def _slice_sort_key(dcm, fallback_idx=0.0):
		"""Return a stable sort key for ordering slices inside one series."""
		return ParserDICOM._get_slice_position(dcm, fallback_idx)

	@staticmethod
	def _get_slice_thickness(dcm, default_value=1.0):
		"""Return physical slice thickness when it is available in the dataset."""
		for attr_name in ('SliceThickness', 'SpacingBetweenSlices'):
			attr_value = getattr(dcm, attr_name, None)
			if attr_value not in (None, ''):
				try:
					return abs(float(attr_value))
				except Exception:
					pass
		return float(default_value)

	@staticmethod
	def _get_slice_distance(current_dcm, previous_dcm):
		"""Return spacing between neighboring slices in millimeters."""
		if previous_dcm is not None:
			current_position = ParserDICOM._get_slice_position(current_dcm)
			previous_position = ParserDICOM._get_slice_position(previous_dcm)
			slice_distance = abs(current_position - previous_position)
			if slice_distance > 0.0:
				return slice_distance

		return ParserDICOM._get_slice_thickness(current_dcm)
	
	@staticmethod	
	def convert_to_HU(dcm, b=None, m=None):
		"""Convert raw pixel data using DICOM rescale slope and intercept."""
		if b is None: b = float(getattr(dcm, 'RescaleIntercept', 0.0))
		if m is None: m = float(getattr(dcm, 'RescaleSlope', 1.0))
		with ParserDICOM._relaxed_pydicom_validation():
			x = m * dcm.pixel_array + b
		return x

	@staticmethod
	def _select_lossless_volume_dtype(dicom_files):
		"""Choose the narrowest dtype that exactly stores the legacy rescaled pixels.

		Only one converted slice is live at a time. Integer output is selected when
		all float64 legacy results are finite integers in range; otherwise float32
		is selected only after every finite value round-trips exactly. Non-finite
		values and any unproven case retain float64.
		"""
		minimum = np.inf
		maximum = -np.inf
		all_integral = True
		all_exact_float32 = True
		all_finite = True
		minimum_integer_bytes = 1
		integer_rescale = True
		for dcm in dicom_files:
			with ParserDICOM._relaxed_pydicom_validation():
				raw = dcm.pixel_array
			bits_allocated = int(getattr(dcm, 'BitsAllocated', 8) or 8)
			minimum_integer_bytes = max(minimum_integer_bytes, (bits_allocated + 7) // 8)
			slope = float(getattr(dcm, 'RescaleSlope', 1.0))
			intercept = float(getattr(dcm, 'RescaleIntercept', 0.0))
			if (raw.dtype.kind not in 'iu' or raw.dtype.itemsize > 4
					or not np.isfinite(slope) or not np.isfinite(intercept)
					or not slope.is_integer() or not intercept.is_integer()):
				integer_rescale = False
				break
			if raw.size:
				raw_min, raw_max = int(np.min(raw)), int(np.max(raw))
				converted_ends = (slope * raw_min + intercept, slope * raw_max + intercept)
				if not all(np.isfinite(converted_ends)):
					integer_rescale = False
					break
				if any(value == 0 and np.signbit(value) for value in converted_ends):
					integer_rescale = False
					break
				minimum = min(minimum, *converted_ends)
				maximum = max(maximum, *converted_ends)
		if integer_rescale and dicom_files:
			# Keep all converted values exactly representable in float64 while
			# casting to an integer storage type; larger ranges remain float64.
			if max(abs(minimum), abs(maximum)) <= 2**53:
				integer_dtypes = (np.int8, np.uint8, np.int16, np.uint16,
					np.int32, np.uint32, np.int64, np.uint64)
				for dtype in integer_dtypes:
					if np.dtype(dtype).itemsize < minimum_integer_bytes:
						continue
					limits = np.iinfo(dtype)
					if minimum >= limits.min and maximum <= limits.max:
						return np.dtype(dtype)

		minimum = np.inf
		maximum = -np.inf
		all_integral = True
		all_exact_float32 = True
		all_finite = True
		minimum_integer_bytes = 1
		for dcm in dicom_files:
			bits_allocated = int(getattr(dcm, 'BitsAllocated', 8) or 8)
			minimum_integer_bytes = max(minimum_integer_bytes, (bits_allocated + 7) // 8)
			values = ParserDICOM.convert_to_HU(dcm)
			finite = np.isfinite(values)
			if not np.all(finite):
				all_finite = False
				all_integral = False
				all_exact_float32 = False
				continue
			if values.size:
				minimum = min(minimum, float(np.min(values)))
				maximum = max(maximum, float(np.max(values)))
			all_integral &= bool(np.all(values == np.trunc(values)))
			all_integral &= not bool(np.any((values == 0) & np.signbit(values)))
			with np.errstate(over='ignore', invalid='ignore'):
				as_float32 = values.astype(np.float32)
			all_exact_float32 &= bool(np.array_equal(values, as_float32.astype(np.float64)))

		if not dicom_files or not all_finite:
			return np.dtype(np.float64)
		if all_integral:
			integer_dtypes = (np.int8, np.uint8, np.int16, np.uint16,
				np.int32, np.uint32, np.int64, np.uint64)
			for dtype in integer_dtypes:
				# Retain at least the source pixel word size so existing voxel edits
				# do not unexpectedly narrow merely because this image uses a small range.
				if np.dtype(dtype).itemsize < minimum_integer_bytes:
					continue
				limits = np.iinfo(dtype)
				# Float64 rounds int64.max and uint64.max up to their exclusive
				# upper bounds. Use powers of two so those rounded comparisons can
				# never approve an overflowing destination assignment.
				if limits.min < 0:
					in_range = (minimum >= -(2 ** (limits.bits - 1))
						and maximum < 2 ** (limits.bits - 1))
				else:
					in_range = minimum >= 0 and maximum < 2 ** limits.bits
				if in_range:
					return np.dtype(dtype)
		if all_exact_float32:
			return np.dtype(np.float32)
		return np.dtype(np.float64)
	
	@staticmethod	
	def read_dir(current_dir, current_ext, series_uid=None):
		"""Read one directory of DICOM files and optionally keep only the selected series."""
		dicom_files = []
		for f in os.listdir(current_dir):
			if not current_ext or f.endswith(current_ext):
				try:
					# Keep only files that belong to the selected series when the folder is mixed.
					full_path = os.path.join(current_dir, f)
					with ParserDICOM._relaxed_pydicom_validation():
						dicom_file = pydicom.dcmread(full_path, force=True)
					if series_uid is not None and getattr(dicom_file, 'SeriesInstanceUID', None) != series_uid:
						continue
					dicom_files.append((dicom_file, full_path))
				except Exception as e:
					# Skip unreadable files instead of aborting the whole import.
					print(f"Plik {f} jest uszkodzony lub nie można go odczytać: {e}")
		return dicom_files

	@staticmethod	
	def load(path):
		"""Load a DICOM series into the internal volumetric structure."""
		volum = Volumetric()

		current_ext = next((ext for ext in ParserDICOM.load_exts if path.endswith(ext)), None)
		current_dir = os.path.dirname(path)
		with ParserDICOM._relaxed_pydicom_validation():
			reference_file = pydicom.dcmread(path, stop_before_pixels=True, force=True)
		
		dicom_items = ParserDICOM.read_dir(
			current_dir,
			current_ext,
			series_uid=getattr(reference_file, 'SeriesInstanceUID', None),
		)

		dicom_items.sort(key=lambda x: ParserDICOM._slice_sort_key(x[0]))
		dicom_files = [item[0] for item in dicom_items]
		dicom_paths = [Parser._normalize_path(item[1]) for item in dicom_items]

		volum.set_original_dicom_series(dicom_files, dicom_paths, preserve_original_tags=True)
		volum._dicom_generated_headers = False
		Parser.set_source_reference(volum, {"kind": "dicom_series", "files": dicom_paths})
		if not dicom_files:
			raise ValueError("No readable DICOM slices found in the selected series")
		volume_dtype = ParserDICOM._select_lossless_volume_dtype(dicom_files)
		first_slice = ParserDICOM.convert_to_HU(dicom_files[0])
		if first_slice.ndim != 2:
			raise ValueError("DICOM slices must decode to two-dimensional pixel arrays")
		volum.m_volume = np.empty(
			(len(dicom_files),) + first_slice.shape, dtype=volume_dtype
		)
		volum.m_volume[0] = first_slice
		del first_slice
		for idx, file in enumerate(dicom_files[1:], start=1):
			converted_slice = ParserDICOM.convert_to_HU(file)
			if converted_slice.shape != volum.m_volume.shape[1:]:
				raise ValueError("DICOM slices in a series must have matching dimensions")
			volum.m_volume[idx] = converted_slice
			del converted_slice
		
		volum.shape = volum.m_volume.shape

		for idx, file in enumerate(dicom_files):
			slice_metadata = SliceMetadata()
			slice_metadata.image_position_patient = [float(x) for x in getattr(file, 'ImagePositionPatient', [0.0, 0.0, idx])]
			raw_pixel_spacing = [float(x) for x in getattr(file, 'PixelSpacing', [1.0, 1.0])]
			slice_metadata.pixel_spacing = raw_pixel_spacing
			
			rows, cols = getattr(file, 'Rows'), getattr(file, 'Columns')
			axis_x, axis_y = ParserDICOM._get_image_orientation_axes(file)
			if axis_x is not None:
				slice_metadata.axis_x = axis_x.tolist()
			if axis_y is not None:
				slice_metadata.axis_y = axis_y.tolist()
			
			slice_metadata.gantry_detector_tilt = float(getattr(file, 'GantryDetectorTilt', 0.0))
			
			# Correct X/Y only when the file likely stores pixel indices instead of millimeters.
			if abs(slice_metadata.image_position_patient[0]) >= cols/2 or abs(slice_metadata.image_position_patient[1]) >= rows/2:
				for i in range(2):
					slice_metadata.image_position_patient[i] = slice_metadata.pixel_spacing[i] * slice_metadata.image_position_patient[i]

			if slice_metadata.gantry_detector_tilt != 0.0:
				slice_tilt_radians = radians(slice_metadata.gantry_detector_tilt)
				dy = slice_metadata.image_position_patient[2] * tan(slice_tilt_radians)
				slice_metadata.image_position_patient[1] = slice_metadata.image_position_patient[1] + dy

			slice_metadata.slice_thickness = ParserDICOM._get_slice_thickness(file)
			slice_metadata.slice_location = ParserDICOM._get_slice_position(file, idx)
			
			if idx > 0:
				slice_metadata.slice_distance = ParserDICOM._get_slice_distance(file, dicom_files[idx-1])
			else:
				slice_metadata.slice_distance = 0.0

			normal_vector = ParserDICOM._get_image_orientation_normal(file)
			if normal_vector is not None:
				slice_metadata.axis_z = normal_vector.tolist()

			column_spacing = raw_pixel_spacing[1] if len(raw_pixel_spacing) > 1 else raw_pixel_spacing[0]
			row_spacing = raw_pixel_spacing[0] if len(raw_pixel_spacing) > 0 else 1.0
			slice_spacing = slice_metadata.slice_distance if slice_metadata.slice_distance > 0.0 else slice_metadata.slice_thickness
			slice_metadata.voxel_spacing = [float(column_spacing), float(row_spacing), float(slice_spacing)]

			# print(f"file {idx}: {slice_metadata}")
			volum.metadata.append(slice_metadata)

		volum.adjustMinMax()

		for filter in volum.m_filters:
			filter[1] = max(filter[1], volum.m_minDisplWin)
			filter[2] = min(filter[2], volum.m_maxDisplWin)

		# self.show_histogram()
		# volum.test_gauss()
		volum.modified = False
		volum._dicom_metadata_modified = False
		volum._dicom_geometry_modified = False
		volum._dicom_pixel_data_modified = False
		return volum

	@staticmethod	
	def _get_output_layout(path):
		"""Resolve one output directory and filename prefix for a saved DICOM series."""
		normalized_path = Parser._normalize_path(path)
		output_dir = os.path.splitext(normalized_path)[0]
		file_base = os.path.splitext(os.path.basename(normalized_path))[0] + "_"
		return output_dir, file_base

	@staticmethod
	def _generate_output_paths(output_dir, file_base, ext, slice_count):
		"""Return normalized output paths for one DICOM slice series."""
		return [
			Parser._normalize_path(os.path.join(output_dir, f"{file_base}{idx:04d}{ext}"))
			for idx in range(int(slice_count))
		]

	@staticmethod
	def _orientation_from_metadata(metadata):
		"""Build ImageOrientationPatient from one slice metadata entry."""
		return [
			float(v) for v in (
				list(metadata.axis_x[:3]) +
				list(metadata.axis_y[:3])
			)
		]

	@staticmethod
	def _int16_pixel_bytes(layer):
		"""Convert one slice to signed 16-bit pixel bytes suitable for DICOM export."""
		image = np.rint(np.asarray(layer, dtype=np.float32))
		image = np.clip(image, np.iinfo(np.int16).min, np.iinfo(np.int16).max)
		return image.astype(np.int16).tobytes()

	@staticmethod
	def _stored_value_limits(pixel_representation, bits_stored):
		"""Return numeric limits for the stored pixel domain."""
		if int(pixel_representation) == 0:
			return 0.0, float((1 << int(bits_stored)) - 1)
		return float(-(1 << (int(bits_stored) - 1))), float((1 << (int(bits_stored) - 1)) - 1)

	@staticmethod
	def _stored_value_dtype(pixel_representation, bits_allocated):
		"""Return the NumPy dtype matching the allocated DICOM pixel storage width."""
		if int(bits_allocated) <= 8:
			return np.uint8 if int(pixel_representation) == 0 else np.int8
		return np.uint16 if int(pixel_representation) == 0 else np.int16

	@staticmethod
	def _resolved_series_rescale(image_min, image_max, ds):
		"""Resolve one rescale pair that fits the current scalar range into the stored domain."""
		image_min = float(image_min)
		image_max = float(image_max)
		if not np.isfinite(image_min) or not np.isfinite(image_max):
			raise ValueError("DICOM export received non-finite voxel values.")

		pixel_representation = int(getattr(ds, "PixelRepresentation", 1))
		bits_stored = int(getattr(ds, "BitsStored", 16))
		stored_min, stored_max = ParserDICOM._stored_value_limits(pixel_representation, bits_stored)
		stored_span = stored_max - stored_min

		rescale_intercept = float(getattr(ds, "RescaleIntercept", 0.0))
		rescale_slope = float(getattr(ds, "RescaleSlope", 1.0))
		if abs(rescale_slope) < 1e-12:
			rescale_slope = 1.0

		stored_min_existing = (image_min - rescale_intercept) / rescale_slope
		stored_max_existing = (image_max - rescale_intercept) / rescale_slope
		if stored_min_existing >= stored_min and stored_max_existing <= stored_max:
			return rescale_intercept, rescale_slope, False

		image_span = image_max - image_min
		if image_span <= stored_span:
			return image_min - stored_min, 1.0, False

		rescale_slope = image_span / stored_span if stored_span > 0.0 else 1.0
		if abs(rescale_slope) < 1e-12:
			rescale_slope = 1.0
		rescale_intercept = image_min - stored_min * rescale_slope
		return float(rescale_intercept), float(rescale_slope), True

	@staticmethod
	def _lossy_rescale_warning(image_min, image_max, bits_stored):
		"""Return one user-facing warning about precision loss during DICOM export."""
		return (
			"Zakres danych wolumenu przekracza zakres zapisowy DICOM i wymagał "
			f"przeskalowania (min={float(image_min):.3f}, max={float(image_max):.3f}, "
			f"BitsStored={int(bits_stored)}). Zachowano pełny zakres wartości, ale część "
			"precyzji mogła zostać utracona."
		)

	@staticmethod
	def _dataset_pixel_bytes_from_values(layer, ds, rescale_intercept=None, rescale_slope=None):
		"""Encode one slice into the stored DICOM pixel domain defined by the dataset."""
		image = np.asarray(layer, dtype=np.float32)
		if rescale_intercept is None:
			rescale_intercept = float(getattr(ds, "RescaleIntercept", 0.0))
		if rescale_slope is None:
			rescale_slope = float(getattr(ds, "RescaleSlope", 1.0))
		if abs(rescale_slope) < 1e-12:
			rescale_slope = 1.0

		pixel_representation = int(getattr(ds, "PixelRepresentation", 1))
		bits_stored = int(getattr(ds, "BitsStored", 16))
		bits_allocated = int(getattr(ds, "BitsAllocated", 16))
		stored_min, stored_max = ParserDICOM._stored_value_limits(pixel_representation, bits_stored)
		stored = np.rint((image - rescale_intercept) / rescale_slope)
		stored = np.clip(stored, stored_min, stored_max)
		return stored.astype(
			ParserDICOM._stored_value_dtype(pixel_representation, bits_allocated)
		).tobytes()

	@staticmethod
	def _apply_geometry_tags(ds, metadata, instance_number):
		"""Write geometry-related tags derived from internal slice metadata."""
		ds.InstanceNumber = int(instance_number)
		ds.ImagePositionPatient = [float(v) for v in metadata.image_position_patient]
		ds.ImageOrientationPatient = ParserDICOM._orientation_from_metadata(metadata)
		ds.PixelSpacing = [float(v) for v in metadata.pixel_spacing[:2]]
		ds.SliceThickness = float(metadata.slice_thickness)
		ds.SpacingBetweenSlices = float(
			metadata.slice_distance if metadata.slice_distance > 0.0 else metadata.slice_thickness
		)
		ds.SliceLocation = float(metadata.slice_location)
		if abs(float(metadata.gantry_detector_tilt)) > 0.0:
			ds.GantryDetectorTilt = float(metadata.gantry_detector_tilt)

	@staticmethod
	def _apply_metadata_overrides(ds, volumetric):
		"""Apply user-edited per-series metadata fields to the dataset."""
		for tag_name, value in volumetric.get_dicom_metadata_overrides().items():
			setattr(ds, tag_name, value)
		if ParserDICOM._dataset_requires_utf8(ds):
			ds.SpecificCharacterSet = "ISO_IR 192"

	@staticmethod
	def _dataset_requires_utf8(ds):
		"""Return True when dataset text values require UTF-8 character encoding."""
		for element in ds.iterall():
			value = getattr(element, "value", None)
			if isinstance(value, str) and any(ord(ch) > 127 for ch in value):
				return True
			if isinstance(value, (list, tuple)):
				for item in value:
					if isinstance(item, str) and any(ord(ch) > 127 for ch in item):
						return True
		return False

	@staticmethod
	def _mark_dataset_as_derived_ct(ds, description="pyDpVision derived CT export"):
		"""Mark one dataset as a derived CT series for interoperability."""
		ds.SOPClassUID = pydicom.uid.CTImageStorage
		ds.Modality = "CT"
		ds.ImageType = ["DERIVED", "SECONDARY"]
		ds.DerivationDescription = description
		series_description = str(getattr(ds, "SeriesDescription", "") or "").strip()
		if series_description:
			if "derived" not in series_description.lower():
				ds.SeriesDescription = f"{series_description} (derived)"
		else:
			ds.SeriesDescription = description

	@staticmethod
	def _copy_original_dataset(template_ds, volumetric, layer_idx, layer, output_path, instance_number, series_uid, series_rescale):
		"""Clone one source dataset and override only changed geometry, pixels and metadata."""
		ds = template_ds.copy()
		file_meta = getattr(ds, "file_meta", None)
		if file_meta is None:
			file_meta = FileMetaDataset()
			ds.file_meta = file_meta

		sop_class_uid = getattr(ds, "SOPClassUID", None) or getattr(
			file_meta, "MediaStorageSOPClassUID", pydicom.uid.CTImageStorage
		)
		sop_instance_uid = pydicom.uid.generate_uid()
		ds.SOPClassUID = sop_class_uid
		ds.SOPInstanceUID = sop_instance_uid
		ds.SeriesInstanceUID = series_uid
		ds.InstanceNumber = int(instance_number)
		ds.filename = output_path
		ds.Rows, ds.Columns = np.asarray(layer).shape
		ds.SamplesPerPixel = int(getattr(ds, "SamplesPerPixel", 1))
		ds.PhotometricInterpretation = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
		ds.BitsAllocated = int(getattr(ds, "BitsAllocated", 16))
		ds.BitsStored = int(getattr(ds, "BitsStored", min(ds.BitsAllocated, 16)))
		ds.HighBit = int(getattr(ds, "HighBit", ds.BitsStored - 1))
		ds.PixelRepresentation = int(getattr(ds, "PixelRepresentation", 1))
		ds.RescaleIntercept = float(series_rescale[0])
		ds.RescaleSlope = float(series_rescale[1])
		ds.PixelData = ParserDICOM._dataset_pixel_bytes_from_values(
			layer,
			ds,
			rescale_intercept=series_rescale[0],
			rescale_slope=series_rescale[1],
		)
		ParserDICOM._apply_geometry_tags(ds, volumetric.metadata[layer_idx], instance_number)
		ParserDICOM._apply_metadata_overrides(ds, volumetric)
		if volumetric.requires_derived_dicom_export() or bool(series_rescale[2]):
			ParserDICOM._mark_dataset_as_derived_ct(ds)

		file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
		file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
		file_meta.TransferSyntaxUID = getattr(
			file_meta, "TransferSyntaxUID", pydicom.uid.ImplicitVRLittleEndian
		)
		file_meta.ImplementationClassUID = getattr(
			file_meta, "ImplementationClassUID", pydicom.uid.PYDICOM_IMPLEMENTATION_UID
		)
		return ds

	@staticmethod
	def _build_minimal_dataset(volumetric, layer_idx, layer, output_path, study_uid, series_uid, timestamp):
		"""Create one minimal derived DICOM slice for generated or edited volumes."""
		file_meta = FileMetaDataset()
		file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
		file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
		file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
		file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID

		ds = FileDataset(output_path, {}, file_meta=file_meta, preamble=b"\0" * 128)
		ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
		ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
		ds.StudyInstanceUID = study_uid
		ds.SeriesInstanceUID = series_uid
		ParserDICOM._mark_dataset_as_derived_ct(ds, description="pyDpVision derived CT export")
		ds.PatientName = "Anonymous"
		ds.PatientID = "pyDpVision"
		ds.SeriesNumber = 1
		ds.InstanceNumber = int(layer_idx + 1)
		ds.ContentDate = timestamp.strftime("%Y%m%d")
		ds.ContentTime = timestamp.strftime("%H%M%S")
		ds.StudyDate = ds.ContentDate
		ds.StudyTime = ds.ContentTime
		ds.Rows, ds.Columns = np.asarray(layer).shape
		ds.SamplesPerPixel = 1
		ds.PhotometricInterpretation = "MONOCHROME2"
		ds.BitsAllocated = 16
		ds.BitsStored = 16
		ds.HighBit = 15
		ds.PixelRepresentation = 1
		rescale_intercept, rescale_slope, _lossy = ParserDICOM._resolved_series_rescale(
			float(np.min(volumetric.m_volume)),
			float(np.max(volumetric.m_volume)),
			ds,
		)
		ds.RescaleIntercept = float(rescale_intercept)
		ds.RescaleSlope = float(rescale_slope)
		ParserDICOM._apply_geometry_tags(ds, volumetric.metadata[layer_idx], layer_idx + 1)
		ParserDICOM._apply_metadata_overrides(ds, volumetric)
		ds.PixelData = ParserDICOM._dataset_pixel_bytes_from_values(
			layer,
			ds,
			rescale_intercept=rescale_intercept,
			rescale_slope=rescale_slope,
		)
		return ds

	@staticmethod
	def export_series(volumetric, output_dir, file_base="image_", ext=".dcm", progress_cb=None, status_cb=None):
		"""Save one volume as a DICOM slice series and return the written file paths."""
		if not isinstance(volumetric, Volumetric):
			raise TypeError("Only Volumetric objects can be exported as DICOM.")

		output_dir = Parser._normalize_path(output_dir)
		os.makedirs(output_dir, exist_ok=True)
		volume = np.asarray(volumetric.m_volume)
		if volume.ndim != 3:
			raise ValueError("Volumetric data must be a 3D array.")
		if len(volumetric.metadata) != int(volume.shape[0]):
			raise ValueError("Volume metadata must describe every slice before DICOM export.")

		output_paths = ParserDICOM._generate_output_paths(output_dir, file_base, ext, volume.shape[0])
		if status_cb is not None:
			status_cb(f"Eksport serii DICOM do {output_dir}")

		template_datasets = []
		can_reuse_original_tags = volumetric.can_export_with_original_dicom_tags()
		written_datasets = []
		image_min = float(np.min(volume))
		image_max = float(np.max(volume))
		if can_reuse_original_tags:
			template_datasets = volumetric.get_original_dicom_datasets()
			can_reuse_original_tags = len(template_datasets) == len(output_paths)

		if can_reuse_original_tags:
			series_uid = pydicom.uid.generate_uid()
			series_rescale = ParserDICOM._resolved_series_rescale(
				image_min,
				image_max,
				template_datasets[0],
			)
			if series_rescale[2]:
				Parser.add_save_warning(
					volumetric,
					ParserDICOM._lossy_rescale_warning(
						image_min,
						image_max,
						getattr(template_datasets[0], "BitsStored", 16),
					),
				)
			for idx, (template_ds, output_path) in enumerate(zip(template_datasets, output_paths)):
				ds = ParserDICOM._copy_original_dataset(
					template_ds,
					volumetric,
					idx,
					volume[idx],
					output_path,
					idx + 1,
					series_uid,
					series_rescale,
				)
				ds.save_as(output_path, enforce_file_format=True)
				written_datasets.append(ds)
				if progress_cb is not None:
					progress_cb(int(((idx + 1) * 100) / len(output_paths)))
		else:
			study_uid = pydicom.uid.generate_uid()
			series_uid = pydicom.uid.generate_uid()
			timestamp = datetime.now()
			minimal_template = Dataset()
			minimal_template.PixelRepresentation = 1
			minimal_template.BitsStored = 16
			minimal_template.BitsAllocated = 16
			minimal_series_rescale = ParserDICOM._resolved_series_rescale(
				image_min,
				image_max,
				minimal_template,
			)
			if minimal_series_rescale[2]:
				Parser.add_save_warning(
					volumetric,
					ParserDICOM._lossy_rescale_warning(
						image_min,
						image_max,
						getattr(minimal_template, "BitsStored", 16),
					),
				)
			for idx, (layer, output_path) in enumerate(zip(volume, output_paths)):
				ds = ParserDICOM._build_minimal_dataset(
					volumetric,
					idx,
					layer,
					output_path,
					study_uid,
					series_uid,
					timestamp,
				)
				ds.save_as(output_path, enforce_file_format=True)
				written_datasets.append(ds)
				if progress_cb is not None:
					progress_cb(int(((idx + 1) * 100) / len(output_paths)))

		volumetric.set_original_dicom_series(written_datasets, output_paths, preserve_original_tags=True)
		Parser.set_source_reference(volumetric, {"kind": "dicom_series", "files": output_paths})
		volumetric.modified = False
		volumetric._dicom_metadata_modified = False
		volumetric._dicom_geometry_modified = False
		volumetric._dicom_pixel_data_modified = False
		return output_paths

	@staticmethod
	def save(obj, path, progress_cb=None, status_cb=None):
		if not isinstance(obj, Volumetric):
			return False
		output_dir, file_base = ParserDICOM._get_output_layout(path)
		ParserDICOM.export_series(
			obj,
			output_dir=output_dir,
			file_base=file_base,
			ext=".dcm",
			progress_cb=progress_cb,
			status_cb=status_cb,
		)
		return True

	@classmethod
	def canSaveObject(cls, obj):
		return isinstance(obj, Volumetric)

	@classmethod
	def supports_save_progress(cls):
		return True

	@classmethod
	def manages_saved_source_reference(cls):
		return True
	
	@staticmethod	
	def inPlugin():
		return False

	@staticmethod	
	def check_by_content(path):
		from PyQt5.QtCore import QFile, QIODevice
		plik = QFile(path)
		if plik.open(QIODevice.ReadOnly):
			plik.seek(0x80)
			dcm = plik.read(4)
			if dcm.decode('ascii', errors='ignore').upper().startswith("DICM"):
				plik.close()
				return True
		return False

ParserDICOM.regParser()
