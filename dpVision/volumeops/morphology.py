"""Physical-space binary morphology for :class:`BinaryVolume` masks."""
from __future__ import annotations

import math
import numbers

import numpy as np

from ..binaryVolume import BinaryVolume
from . import _packed


def _validate(mask, radius_mm):
	if not isinstance(mask, BinaryVolume):
		raise TypeError("mask must be a BinaryVolume")
	if isinstance(radius_mm, (bool, np.bool_)) or not isinstance(radius_mm, numbers.Real):
		raise TypeError("radius_mm must be a real scalar")
	try:
		radius = float(radius_mm)
	except (OverflowError, ValueError) as error:
		raise ValueError("radius_mm must be finite and representable as binary64") from error
	if not math.isfinite(radius) or radius < 0:
		raise ValueError("radius_mm must be finite and non-negative")
	return radius


def _result(mask, payload, operation):
	"""Adopt packed output and copy only detached, non-data object metadata."""
	result = BinaryVolume._from_packed_payload(mask.shape_zyx, payload,
		origin_xyz=mask.origin_xyz, spacing_xyz=mask.spacing_xyz, basis_xyz=mask.basis_xyz)
	result.label = f"{mask.label} {operation}"
	result.description = mask.description
	result.checked = mask.checked
	result.locked = mask.locked
	result.m_showSelf = mask.m_showSelf
	result.m_showKids = mask.m_showKids
	result.m_showBB = mask.m_showBB
	result.surface_display_enabled = mask.surface_display_enabled
	result.surface_lighting_enabled = mask.surface_lighting_enabled
	result.surface_color = tuple(mask.surface_color)
	result.surface_scale = mask.surface_scale
	result.surface_budget_mib = mask.surface_budget_mib
	result._mark_data_modified()
	return result


def _apply(mask, radius_mm, operation):
	radius = _validate(mask, radius_mm)
	shape = mask.shape_zyx
	spacing = mask.spacing_xyz
	if radius == 0.0 or not any(shape) or not np.any(mask._packed):
		payload = mask._packed.copy() if radius == 0.0 else np.zeros_like(mask._packed)
		return _result(mask, payload, operation)
	threshold = _packed._edt_eligible(shape, spacing, radius)
	if threshold is not None:
		if operation in ("dilation", "erosion"):
			payload = _packed._edt_morph(mask._packed, shape, threshold, operation)
		else:
			payload = _packed._edt_composition(mask._packed, shape, threshold, operation)
		return _result(mask, payload, operation)
	offsets = _packed._integer_ball_offsets(spacing, radius)
	if operation in ("dilation", "erosion"):
		if not any(shape):
			payload = np.zeros_like(mask._packed)
		elif operation == "erosion" and not np.any(mask._packed):
			payload = np.zeros_like(mask._packed)
		elif operation == "dilation" and np.all(mask._packed == 0xFF):
			payload = mask._packed.copy()
		else:
			payload = _packed._morph(mask._packed, shape, offsets, operation, roi=True)
	else:
		payload = _packed._composition(mask._packed, shape, spacing, offsets, operation)
	# This factory adopts a newly allocated payload, preserves intrinsic geometry,
	# and initializes detached renderer and scene state without copying source bits.
	return _result(mask, payload, operation)


def dilate(mask, radius_mm):
	"""Return the physical Euclidean dilation of a BinaryVolume mask.

	Voxel centers are compared using exact integer arithmetic over the exact
	rational values represented by the binary64 spacings and radius. Samples
	outside the grid are background. The source is not modified; the result is
	independently owned and detached, with the same intrinsic grid geometry.
	"""
	return _apply(mask, radius_mm, "dilation")


def erode(mask, radius_mm):
	"""Return zero-extended physical Euclidean erosion of a BinaryVolume mask."""
	return _apply(mask, radius_mm, "erosion")


def opening(mask, radius_mm):
	"""Return erosion followed by dilation, composed on a zero-extended grid."""
	return _apply(mask, radius_mm, "opening")


def closing(mask, radius_mm):
	"""Return dilation followed by erosion, cropping after zero-extended composition."""
	return _apply(mask, radius_mm, "closing")


def _apply_backend(mask, radius_mm, operation, backend, *, block_shape=(32, 96, 96), reverse_order=False):
	"""Private diagnostic hook returning result and the backend actually used."""
	if backend not in ("packed", "edt"):
		raise ValueError("backend must be 'packed' or 'edt'")
	radius = _validate(mask, radius_mm)
	shape, spacing = mask.shape_zyx, mask.spacing_xyz
	threshold = _packed._edt_eligible(shape, spacing, radius, force=(backend == "edt"), block_shape=block_shape)
	if backend == "edt" and threshold is not None and radius > 0 and math.prod(shape):
		if operation in ("dilation", "erosion"):
			payload = _packed._edt_morph(mask._packed, shape, threshold, operation, block_shape=block_shape, reverse_order=reverse_order)
		else:
			payload = _packed._edt_composition(mask._packed, shape, threshold, operation, block_shape=block_shape, reverse_order=reverse_order)
		return _result(mask, payload, operation), "block_edt"
	if radius == 0 or not math.prod(shape) or not np.any(mask._packed):
		return _apply(mask, radius, operation), "packed"
	offsets = _packed._integer_ball_offsets(spacing, radius)
	if operation in ("dilation", "erosion"):
		payload = _packed._morph(mask._packed, shape, offsets, operation, roi=True)
	else:
		payload = _packed._composition(mask._packed, shape, spacing, offsets, operation)
	return _result(mask, payload, operation), "packed" if backend == "packed" else "packed_fallback"
