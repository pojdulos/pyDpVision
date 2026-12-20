
from .. import Parser, AP, Volumetric, SliceMetadata
from ..volumeGeometry import GeometryError, GeometryProvenance, RegularGridGeometry

import numpy as np
import os
import gzip
import struct
from PyQt5.QtGui import *
import SimpleITK as sitk
from math import *

class ParserNRRD(Parser):
	descr = 'NRRD datasets'
	load_exts = ['.nrrd','.nii','.nii.gz'] #,'.dcm']
	#save_exts = ['.dcm']

	@staticmethod
	def _nifti_form_codes(path):
		"""Read NIfTI-1/2 form codes using the standard-library header layout."""
		open_file = gzip.open if str(path).lower().endswith(".nii.gz") else open
		with open_file(path, "rb") as stream:
			header = stream.read(560)
		if len(header) < 348:
			raise ValueError("NIfTI header is truncated")
		for endian in ("<", ">"):
			size = struct.unpack_from(endian + "i", header, 0)[0]
			if size == 348:
				qform_code, sform_code = struct.unpack_from(endian + "hh", header, 252)
				return int(qform_code), int(sform_code)
			if size == 540 and len(header) >= 352:
				qform_code, sform_code = struct.unpack_from(endian + "ii", header, 344)
				return int(qform_code), int(sform_code)
		raise ValueError("Unsupported or invalid NIfTI header version")
 
	@staticmethod	
	def load( path ):
		path_lower = str(path).lower()
		is_nifti = path_lower.endswith((".nii", ".nii.gz"))
		qform_code = sform_code = None
		if is_nifti:
			qform_code, sform_code = ParserNRRD._nifti_form_codes(path)
			if qform_code < 0 or sform_code < 0:
				raise ValueError("NIfTI qform/sform codes must be nonnegative")
		image = sitk.ReadImage(path)
		if image.GetDimension() != 3:
			raise ValueError(f"Expected a 3D NIfTI/NRRD image, got {image.GetDimension()}D")

		voxel_data = sitk.GetArrayFromImage(image)
		size = image.GetSize()
		if voxel_data.ndim != 3 or voxel_data.shape != (size[2], size[1], size[0]):
			raise ValueError("SimpleITK returned voxel data inconsistent with the 3D image size")

		volum = Volumetric()
		volum.m_volume = voxel_data
		volum.shape = voxel_data.shape
		if is_nifti and ((qform_code > 0 and sform_code > 0)
				or (qform_code == 0 and sform_code == 0)):
			if qform_code > 0 and sform_code > 0:
				volum.geometry_unresolved_reason = (
					"NIfTI has both qform and sform active; SimpleITK does not expose the selected raw affine. "
					"Voxel data was imported without assigning physical geometry. This does not establish that the forms conflict."
				)
			else:
				volum.geometry_unresolved_reason = (
					"NIfTI qform and sform are both zero-coded; physical geometry was not assigned."
				)
			volum.adjustMinMax()
			return volum

		origin = np.asarray(image.GetOrigin(), dtype=np.float64)
		spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
		direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
		if (origin.shape != (3,) or spacing.shape != (3,)
				or not np.all(np.isfinite(origin)) or not np.all(np.isfinite(spacing))
				or np.any(spacing <= 0.0)):
			raise ValueError("Image origin and spacing must be finite 3D values with positive spacing")
		if (not np.all(np.isfinite(direction)) or
				abs(float(np.linalg.det(direction))) <= 1e-12 * float(np.linalg.norm(direction, ord=2)) ** 3):
			raise ValueError("Image direction matrix must be finite and nonsingular")
		steps = direction * spacing[None, :]
		step_lengths = np.linalg.norm(steps, axis=0)
		axes = steps / step_lengths[None, :]
		axis_x, axis_y, axis_z = axes.T
		normal = axis_z
		slice_step = steps[:, 2]

		for idx in range(size[2]):
			slice_metadata = SliceMetadata()
			slice_metadata.gantry_detector_tilt = 0.0
			position = origin + slice_step * idx
			slice_metadata.slice_location = float(np.dot(position, normal))
			slice_metadata.image_position_patient = position.tolist()
			slice_metadata.pixel_spacing = spacing[:2].tolist()
			slice_metadata.axis_x = axis_x.tolist()
			slice_metadata.axis_y = axis_y.tolist()
			slice_metadata.axis_z = axis_z.tolist()
			slice_metadata.voxel_spacing = [float(spacing[0]), float(spacing[1]), float(spacing[2])]
			slice_metadata.slice_thickness = None

			slice_metadata.slice_distance = float(spacing[2])
			slice_metadata.geometry_declared = True

			# print(f"file {idx}: {slice_metadata}")
			volum.metadata.append(slice_metadata)

		# SimpleITK exposes its effective affine, not raw NIfTI qform/sform selection.
		geometry = RegularGridGeometry(
			voxel_data.shape, origin, steps,
			acquisition_slice_thickness_mm=None,
			coordinate_convention=("SimpleITK effective affine; NRRD source directions"
				if not is_nifti else
				f"SimpleITK effective affine; qform_code={qform_code}; sform_code={sform_code}; one active form; raw affine not retained"),
			provenance=GeometryProvenance.INFERRED,
		)
		volum.replace_geometry(geometry)
		volum.adjustMinMax()

		for filter in volum.m_filters:
			filter[1] = max(filter[1], volum.m_minDisplWin)
			filter[2] = min(filter[2], volum.m_maxDisplWin)

		return volum

	@staticmethod	
	def save( obj, path ):
		return False
	
	@staticmethod	
	def inPlugin():
		return False

ParserNRRD.regParser()
