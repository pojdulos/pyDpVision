"""Bounded conversion and masking operations between scalar and binary volumes."""
from __future__ import annotations

import copy
import math
import numbers
from fractions import Fraction

import numpy as np

from .binaryVolume import BinaryVolume
from .volumetric import Volumetric
from .volumeGeometry import GeometryError, GeometryKind, RegularGridGeometry


GEOMETRY_POSITION_ATOL = 1e-4
GEOMETRY_ORIENTATION_ATOL = 1e-6


class _SliceView:
	"""Array-like view over slice-backed Volumetric storage without stacking."""
	def __init__(self, storage, shape, dtype):
		self.storage = storage
		self.shape = tuple(shape)
		self.dtype = np.dtype(dtype)

	def __getitem__(self, index):
		return np.asarray(self.storage[index])


def _scene_matrix(obj):
	return np.asarray(obj.getGlobalTransformation(), dtype=np.float64)


def _geometry(volume):
	"""Return only explicitly authoritative orthogonal G1 interoperability geometry."""
	if not isinstance(volume, Volumetric):
		raise TypeError("volume must be a Volumetric object")
	shape = volume._validate_volume_storage()
	shape = tuple(volume.shape)
	storage = volume.m_volume
	if isinstance(storage, np.ndarray):
		array = storage
	else:
		try:
			if len(shape) != 3 or len(storage) != shape[0]:
				raise ValueError
			planes = (np.asarray(storage[z]) for z in range(len(storage)))
			first_plane = np.asarray(storage[0]) if len(storage) else np.empty(shape[1:], dtype=np.float64)
			if first_plane.ndim != 2:
				raise ValueError
			dtype = first_plane.dtype
			for index, plane in enumerate(planes):
				if plane.shape != shape[1:] or plane.dtype != dtype:
					raise ValueError(f"Volumetric slice {index} shape or dtype is inconsistent")
			array = _SliceView(storage, shape, dtype)
		except (TypeError, ValueError, IndexError) as error:
			raise ValueError("slice-backed Volumetric data must contain uniform 2D numeric planes") from error
	if len(array.shape) != 3 or tuple(array.shape) != shape:
		raise ValueError("Volumetric data must be a three-dimensional ZYX array matching shape")
	if array.dtype.kind not in "iuf":
		raise TypeError("Volumetric data must use a real numeric dtype")
	geometry = volume.volume_geometry
	if (not isinstance(geometry, RegularGridGeometry)
			or volume.geometry_status is not GeometryKind.G1):
		classification = volume.geometry_classification
		reason = "" if classification is None else f": {classification.reason}"
		if volume.geometry_status.value == "G2":
			reason = ": tilted/sheared affine geometry is outside BinaryVolume's orthogonal grid contract"
		raise GeometryError(f"BinaryVolume interoperability requires authoritative regular G1 geometry; got {volume.geometry_status.value}{reason}")
	origin = geometry.origin_xyz.copy()
	spacing = geometry.step_lengths.copy()
	basis = geometry.matrix_xyz / spacing[None, :]
	if not np.allclose(basis.T @ basis, np.eye(3), rtol=0.0, atol=GEOMETRY_ORIENTATION_ATOL):
		raise ValueError("authoritative G1 orientation fails interoperability validation")
	return array, origin, basis, spacing


def _compatible_geometry(volume, mask, *, scene=True):
	array, origin, basis, spacing = _geometry(volume)
	if not isinstance(mask, BinaryVolume):
		raise TypeError("mask must be a BinaryVolume object")
	if tuple(array.shape) != mask.shape_zyx:
		raise ValueError("Volumetric and BinaryVolume grid dimensions differ")
	checks = ((origin, mask.origin_xyz, "voxel-center origin", GEOMETRY_POSITION_ATOL),
		(spacing, mask.spacing_xyz, "XYZ spacing", GEOMETRY_POSITION_ATOL),
		(basis, mask.basis_xyz, "axis orientation or handedness", GEOMETRY_ORIENTATION_ATOL))
	for left, right, name, tolerance in checks:
		if not np.allclose(left, right, rtol=0.0, atol=tolerance):
			raise ValueError(f"Volumetric and BinaryVolume {name} differ")
	if scene and not np.allclose(_scene_matrix(volume), _scene_matrix(mask), rtol=0.0, atol=GEOMETRY_POSITION_ATOL):
		raise ValueError("Volumetric and BinaryVolume have different effective scene transformations")
	return array, origin, basis, spacing


def _as_fraction(value):
	"""Interpret a Python real threshold as its exact integer or binary-float value."""
	if isinstance(value, numbers.Integral):
		return Fraction(int(value), 1)
	if isinstance(value, np.floating):
		numerator, denominator = value.as_integer_ratio()
		return Fraction(numerator, denominator)
	return Fraction.from_float(float(value))


def _integer_threshold_bounds(dtype, lower, upper):
	"""Return exact inclusive integer bounds without NumPy scalar promotion."""
	info = np.iinfo(dtype)
	lower_integer = math.ceil(_as_fraction(lower))
	upper_integer = math.floor(_as_fraction(upper))
	if lower_integer > info.max or upper_integer < info.min or lower_integer > upper_integer:
		return None, None
	return max(lower_integer, int(info.min)), min(upper_integer, int(info.max))


def _float_boundary(dtype, threshold, *, lower):
	"""Round an exact threshold outward to the first included representable value."""
	threshold_fraction = _as_fraction(threshold)
	finfo = np.finfo(dtype)
	max_fraction = _as_fraction(finfo.max)
	if lower and threshold_fraction > max_fraction:
		return "none", None
	if lower and threshold_fraction <= -max_fraction:
		return "all", None
	if not lower and threshold_fraction < -max_fraction:
		return "none", None
	if not lower and threshold_fraction >= max_fraction:
		return "all", None
	boundary = np.asarray(threshold, dtype=dtype)[()]
	boundary_fraction = _as_fraction(boundary)
	if lower and boundary_fraction < threshold_fraction:
		boundary = np.nextafter(boundary, np.asarray(np.inf, dtype=dtype), dtype=dtype)
	elif not lower and boundary_fraction > threshold_fraction:
		boundary = np.nextafter(boundary, np.asarray(-np.inf, dtype=dtype), dtype=dtype)
	return "bound", boundary


def _threshold_plane(plane, lower, upper):
	"""Apply exact scalar threshold semantics to one source plane."""
	if plane.dtype.kind in "iu":
		low, high = _integer_threshold_bounds(plane.dtype, lower, upper)
		if low is None:
			return np.zeros(plane.shape, dtype=np.bool_)
		return (plane >= plane.dtype.type(low)) & (plane <= plane.dtype.type(high))
	low_state, low = _float_boundary(plane.dtype, lower, lower=True)
	high_state, high = _float_boundary(plane.dtype, upper, lower=False)
	if low_state == "none" or high_state == "none":
		return np.zeros(plane.shape, dtype=np.bool_)
	if low_state == "all" and high_state == "all":
		return np.isfinite(plane)
	selected = np.isfinite(plane)
	if low_state != "all":
		selected &= plane >= low
	if high_state != "all":
		selected &= plane <= high
	return selected


def binary_from_threshold(volume, lower, upper):
	"""Create a packed mask using inclusive exact-value threshold comparisons.

	Integer voxel values are compared to mathematical integer or exact binary
	floating thresholds using integer bounds. Floating voxels are compared as
	their exact representable dtype values against the exact threshold value;
	threshold boundaries are adjusted to the neighboring representable value
	when a dtype cast would round across the boundary. Nonfinite source samples
	are always excluded. Processing works one source slice at a time.
	"""
	array, origin, basis, spacing = _geometry(volume)
	def finite_real(value):
		if isinstance(value, numbers.Integral):
			return True
		try:
			return bool(np.isfinite(value))
		except (TypeError, ValueError, OverflowError):
			return False
	if (isinstance(lower, (bool, np.bool_)) or isinstance(upper, (bool, np.bool_))
			or not isinstance(lower, numbers.Real) or not isinstance(upper, numbers.Real)
			or not finite_real(lower) or not finite_real(upper) or lower > upper):
		raise ValueError("threshold bounds must be finite real numbers with lower <= upper")
	result = BinaryVolume(array.shape, origin_xyz=origin, spacing_xyz=spacing,
		basis_xyz=basis, parent=volume.parent)
	for z in range(array.shape[0]):
		plane = np.asarray(array[z])
		selected = _threshold_plane(plane, lower, upper)
		result._packed[z] = np.packbits(selected, axis=1, bitorder="little")
	result._clear_padding()
	result.label = f"{volume.label} threshold [{lower!r}, {upper!r}]"
	return result


def mask_volumetric(volume, mask, replacement, *, inside=True):
	"""Return an independent Volumetric with replacement outside/inside mask.

	The source dtype is preserved. Replacement must be exactly representable in
	that dtype; no overflow, truncation, or fractional-to-integer conversion is
	allowed. Processing uses one 2D mask and output slice at a time.
	"""
	array, _origin, _basis, _spacing = _compatible_geometry(volume, mask)
	if not isinstance(inside, (bool, np.bool_)):
		raise ValueError("inside must be boolean")
	value = np.asarray(replacement)
	if value.ndim != 0 or value.dtype.kind not in "iuf" or not np.isfinite(value):
		raise ValueError("replacement must be a finite real scalar")
	try:
		cast = np.asarray(replacement, dtype=array.dtype).item()
	except (OverflowError, TypeError, ValueError) as error:
		raise ValueError("replacement is not representable in the source dtype") from error
	if not np.isfinite(cast) or cast != value.item():
		raise ValueError("replacement is not exactly representable in the source dtype")
	output = np.empty(array.shape, dtype=array.dtype)
	minimum = None
	maximum = None
	for z in range(array.shape[0]):
		packed = mask._packed[z]
		unpacked = np.unpackbits(packed, axis=1, count=array.shape[2], bitorder="little").astype(bool, copy=False)
		output[z] = np.where(unpacked if inside else ~unpacked, array[z], cast)
		if output[z].size:
			if array.dtype.kind in "iu":
				plane_min, plane_max = output[z].min(), output[z].max()
				minimum = plane_min if minimum is None else min(minimum, plane_min)
				maximum = plane_max if maximum is None else max(maximum, plane_max)
			else:
				finite = np.isfinite(output[z])
				if np.any(finite):
					minimum_initial = np.finfo(array.dtype).max
					maximum_initial = -minimum_initial
					plane_min = np.min(output[z], where=finite, initial=minimum_initial)
					plane_max = np.max(output[z], where=finite, initial=maximum_initial)
					minimum = plane_min if minimum is None else min(minimum, plane_min)
					maximum = plane_max if maximum is None else max(maximum, plane_max)
	result = Volumetric(parent=volume.parent)
	result.m_volume = output
	result.shape = output.shape
	result.replace_geometry(volume.volume_geometry)
	result.m_min = minimum if minimum is not None else cast
	result.m_max = maximum if maximum is not None else cast
	# Preserve a finite source display window when usable; otherwise derive one
	# from finite result extrema. Retained NaN/Inf voxels remain untouched.
	win_min = getattr(volume, "m_minDisplWin", result.m_min)
	win_max = getattr(volume, "m_maxDisplWin", result.m_max)
	if (not np.isscalar(win_min) or not np.isscalar(win_max)
			or not np.isfinite(win_min) or not np.isfinite(win_max) or win_min > win_max):
		win_min, win_max = result.m_min, result.m_max
	result.adjustMinMax(calc_color=False, winMin=win_min, winMax=win_max)
	result.copy_dicom_state_from(volume, preserve_original_tags=True, include_pixel_data=False)
	result.mark_dicom_pixel_data_modified()
	from .parser import Parser
	source_reference = Parser.get_source_reference(volume)
	if source_reference is not None:
		Parser.set_source_reference(result, source_reference)
	return result
