"""Bounded renderer-independent extraction of opaque volume boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Qualification:
	"""Float32 display-window and seven-filter state used by volumetric shaders."""

	window: tuple[float, float]
	filters: tuple[tuple[float, float, float], ...] = ()


def classify(values, qualification):
	"""Apply the inclusive float32 window and production filter-union rules."""
	values = np.asarray(values, dtype=np.float32)
	low, high = (np.float32(v) for v in qualification.window)
	mask = (values >= low) & (values <= high)
	filters = qualification.filters
	if not filters or len(filters) < 7 or float(filters[6][0]) == 0.0:
		return mask
	accepted = np.zeros(values.shape, dtype=bool)
	for enabled, lower, upper in filters:
		if float(enabled) != 0.0:
			accepted |= (values >= np.float32(lower)) & (values <= np.float32(upper))
	return mask & accepted


def boundary_indices_by_slice(values, qualification, chunk_voxels=100_000):
	"""Yield ``(slice, linear_indices)`` for six-face boundaries in bounded chunks.

	The input is a 3D ndarray view or a sequence of 2D slice views. Only three
	qualification masks and one slice-sized neighborhood mask are retained; no
	full-volume boundary output is allocated.
	"""
	chunk_voxels = int(chunk_voxels)
	if chunk_voxels < 1:
		raise ValueError("chunk_voxels must be positive")
	if isinstance(values, (list, tuple)):
		z_size = len(values)
		if not z_size:
			return
		first = np.asarray(values[0])
		if first.ndim != 2 or any(np.asarray(v).shape != first.shape for v in values):
			raise ValueError("slice sequence must contain equally shaped 2D arrays")
		rows, cols = first.shape
		get_slice = lambda z: np.asarray(values[z])
	else:
		values = np.asarray(values)
		if values.ndim != 3:
			raise ValueError("values must be 3D")
		z_size, rows, cols = values.shape
		get_slice = lambda z: values[z]
	if not z_size or not rows or not cols:
		return
	previous = np.zeros((rows, cols), dtype=bool)
	current = classify(get_slice(0), qualification)
	plane = rows * cols
	for z in range(z_size):
		following = (classify(get_slice(z + 1), qualification)
			if z + 1 < z_size else np.zeros_like(current))
		interior = current.copy()
		interior[1:] &= current[:-1]
		interior[:-1] &= current[1:]
		interior[:, 1:] &= current[:, :-1]
		interior[:, :-1] &= current[:, 1:]
		interior[0] = False
		interior[-1] = False
		interior[:, 0] = False
		interior[:, -1] = False
		boundary = current & ~(interior & previous & following)
		for row in range(rows):
			row_indices = np.flatnonzero(boundary[row])
			for offset in range(0, len(row_indices), chunk_voxels):
				part = row_indices[offset:offset + chunk_voxels] + row * cols
				yield z, part.astype(np.uint32, copy=False)
		previous, current = current, following
