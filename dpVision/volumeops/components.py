"""Optional numerical operations for scalar and binary volumes.

This module is independent of scene-object storage and geometry classes.
"""
from __future__ import annotations

import operator
from functools import lru_cache

import numpy as np
from scipy import ndimage


_STRUCTURE_6 = ndimage.generate_binary_structure(3, 1)

__all__ = ["seeded_component"]


def _validate_input(data, threshold):
	array = np.asarray(data)
	if array.ndim != 3:
		raise ValueError("data must be a three-dimensional ZYX array")
	if threshold is None:
		if array.dtype != np.bool_:
			raise TypeError("data must have bool dtype when threshold is omitted")
	else:
		if array.dtype.kind not in "iuf":
			raise TypeError("thresholded data must have a real integer or floating dtype")
		if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.integer, np.floating)):
			raise TypeError("threshold must be a real scalar")
	return array


def _normalize_voi(voi, shape):
	if voi is None:
		return tuple(slice(0, length) for length in shape), (0, 0, 0)
	if not isinstance(voi, tuple) or len(voi) != 3:
		raise ValueError("voi must be a tuple of three ZYX slices")
	normalized = []
	starts = []
	for item, length in zip(voi, shape):
		if not isinstance(item, slice) or item.step not in (None, 1):
			raise ValueError("voi entries must be unit-step slices")
		start, stop, _ = item.indices(length)
		normalized.append(slice(start, stop))
		starts.append(start)
	return tuple(normalized), tuple(starts)


def _seed_xyz(seed_xyz, shape, voi_slices, starts):
	try:
		if len(seed_xyz) != 3:
			raise ValueError
		values = tuple(seed_xyz)
		if any(isinstance(value, (bool, np.bool_)) for value in values):
			raise ValueError
		x, y, z = (operator.index(value) for value in values)
	except (TypeError, ValueError) as error:
		raise ValueError("seed_xyz must contain three integer voxel indices") from error
	shape_z, shape_y, shape_x = shape
	if not (0 <= x < shape_x and 0 <= y < shape_y and 0 <= z < shape_z):
		raise ValueError("seed_xyz lies outside data")
	if any(not (sl.start <= coord < sl.stop) for coord, sl in zip((z, y, x), voi_slices)):
		raise ValueError("seed_xyz lies outside voi")
	return (z - starts[0], y - starts[1], x - starts[2])


@lru_cache(maxsize=1)
def _numba_kernel():
	"""Load and compile the optional flood-fill kernel only on demand."""
	try:
		from numba import njit
	except ImportError as error:
		raise ImportError("backend='numba' requires the optional Numba package") from error

	@njit
	def flood(foreground, output, seed_z, seed_y, seed_x):
		depth, height, width = foreground.shape
		voxel_count = depth * height * width
		capacity = min(voxel_count, 4096)
		queue = np.empty(capacity, dtype=np.int32)
		peak_queue_bytes = capacity * 4
		seed = (seed_z * height + seed_y) * width + seed_x
		queue[0] = seed
		# The output also marks visited voxels, preventing duplicate queue entries.
		output[seed_z, seed_y, seed_x] = True
		head = 0
		tail = 1
		while head < tail:
			current = queue[head]
			head += 1
			x = current % width
			y = (current // width) % height
			z = current // (width * height)
			for dz, dy, dx in ((-1, 0, 0), (1, 0, 0), (0, -1, 0),
					(0, 1, 0), (0, 0, -1), (0, 0, 1)):
				nz, ny, nx = z + dz, y + dy, x + dx
				if nz < 0 or nz >= depth or ny < 0 or ny >= height or nx < 0 or nx >= width:
					continue
				if output[nz, ny, nx]:
					continue
				if not foreground[nz, ny, nx]:
					continue
				output[nz, ny, nx] = True
				if tail == capacity:
					# Grow to the reached component, not to the full input up front.
					new_capacity = min(voxel_count, capacity * 2)
					peak_queue_bytes = max(peak_queue_bytes, (capacity + new_capacity) * 4)
					grown = np.empty(new_capacity, dtype=np.int32)
					grown[:tail] = queue[:tail]
					queue = grown
					capacity = new_capacity
				queue[tail] = (nz * height + ny) * width + nx
				tail += 1
		return tail, capacity, peak_queue_bytes

	return flood


def seeded_component(data, seed_xyz, *, threshold=None, voi=None, backend="scipy"):
	"""Return the 6-connected component containing an XYZ voxel seed.

	``data`` is a three-dimensional ZYX NumPy-compatible array. With no
	``threshold``, it must be bool and True voxels are foreground. With a
	threshold, real integer/floating values satisfying NumPy's elementwise
	``data <= threshold`` operation are foreground; NaN comparisons are false
	and infinities follow NumPy comparison semantics. The predicate is computed
	once as a bool array and shared by seed validation and either backend, so
	Python and NumPy scalar promotion rules are preserved without coercing the
	input values.

	``seed_xyz`` is a zero-based integer voxel index in the array's own XYZ
	index frame. ``voi`` optionally limits connectivity to three unit-step ZYX
	slices in that same frame; voxels outside the VOI are excluded and the
	returned dense bool mask retains the full input shape with False outside
	the VOI. If ``data`` is itself a cropped view, translate any parent-volume
	seed by subtracting that crop's XYZ origin before calling this function.

	Connectivity is 6-neighbor in array index space; physical spacing does not
	change adjacency. Invalid, out-of-bounds, or background seeds raise
	ValueError. The input is not modified. The returned array is newly owned,
	writeable bool storage. No component counts or section diagnostics are
	computed.

	``backend='scipy'`` uses full VOI labeling as the default reference path;
	``'numba'`` explicitly requests the optional JIT flood fill over the same
	foreground predicate. There is no automatic backend selection. If Numba is
	unavailable, an explicit Numba request raises ImportError; SciPy remains the
	default backend and project dependency. Numba compilation latency
	applies to the first call for each input signature. Its compact int32 queue
	supports arrays up to 2**31 - 1 voxels. Numba is not a required dependency.
	"""
	array = _validate_input(data, threshold)
	if backend not in ("scipy", "numba"):
		raise ValueError("backend must be 'scipy' or 'numba'")
	voi_slices, starts = _normalize_voi(voi, array.shape)
	local_seed = _seed_xyz(seed_xyz, array.shape, voi_slices, starts)
	region = array[voi_slices]
	foreground = region if threshold is None else region <= threshold
	if not foreground[local_seed]:
		raise ValueError("seed_xyz does not lie in foreground")
	result = np.zeros(array.shape, dtype=np.bool_)
	if backend == "numba" and array.size > np.iinfo(np.int32).max:
		raise ValueError("Numba backend supports at most 2**31 - 1 voxels")
	if backend == "scipy":
		labels, _ = ndimage.label(foreground, structure=_STRUCTURE_6)
		label = labels[local_seed]
		np.equal(labels, label, out=result[voi_slices])
	else:
		out_region = result[voi_slices]
		# Preserve the historical module-level optional-backend hook after the
		# implementation moved into this package submodule.
		import sys
		flood = sys.modules["dpVision.volumeops"]._numba_kernel()
		flood(foreground, out_region, *local_seed)
	return result
