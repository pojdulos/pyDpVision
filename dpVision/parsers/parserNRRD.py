
from .. import Parser, AP, Volumetric, SliceMetadata

import numpy as np
import os
from PyQt5.QtGui import *
import SimpleITK as sitk
from math import *

class ParserNRRD(Parser):
	descr = 'NRRD datasets'
	load_exts = ['.nrrd','.nii','.nii.gz'] #,'.dcm']
	#save_exts = ['.dcm']
 
	@staticmethod	
	def load( path ):
		image = sitk.ReadImage(path)
		if image.GetDimension() != 3:
			raise ValueError(f"Expected a 3D NIfTI/NRRD image, got {image.GetDimension()}D")

		origin = np.asarray(image.GetOrigin(), dtype=np.float64)
		spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
		direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
		if (origin.shape != (3,) or spacing.shape != (3,)
				or not np.all(np.isfinite(origin)) or not np.all(np.isfinite(spacing))
				or np.any(spacing <= 0.0)):
			raise ValueError("Image origin and spacing must be finite 3D values with positive spacing")
		if not np.all(np.isfinite(direction)) or not np.allclose(
			direction.T @ direction, np.eye(3), rtol=0.0, atol=1e-5
		):
			raise ValueError("Image direction axes must be finite and orthonormal")

		voxel_data = sitk.GetArrayFromImage(image)
		size = image.GetSize()
		if voxel_data.ndim != 3 or voxel_data.shape != (size[2], size[1], size[0]):
			raise ValueError("SimpleITK returned voxel data inconsistent with the 3D image size")

		volum = Volumetric()
		volum.m_volume = voxel_data
		volum.shape = voxel_data.shape
		axis_x = direction[:, 0]
		axis_y = direction[:, 1]
		axis_z = direction[:, 2]
		normal = axis_z
		slice_step = axis_z * spacing[2]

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
			slice_metadata.slice_thickness = spacing[2]

			slice_metadata.slice_distance = float(spacing[2])

			# print(f"file {idx}: {slice_metadata}")
			volum.metadata.append(slice_metadata)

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
