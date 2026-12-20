"""Private packed BinaryVolume morphology access and exact backend."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def _integer_ball_offsets(spacing_xyz, radius_mm, *, max_offsets=250_000):
	"""Enumerate exact represented-binary64 Euclidean-ball offsets.

	Every finite input float is interpreted as its exact rational value. All
	comparisons are integer comparisons, independent of axis iteration order.
	"""
	spacing = tuple(float(v) for v in spacing_xyz)
	radius = float(radius_mm)
	if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
		raise ValueError("spacing_xyz must contain three finite positive values")
	if not math.isfinite(radius) or radius < 0:
		raise ValueError("radius_mm must be finite and non-negative")
	rats = tuple(Fraction.from_float(v) for v in spacing + (radius,))
	den = max(v.denominator for v in rats)
	sx, sy, sz, rr = (v.numerator * (den // v.denominator) for v in rats)
	limits_xyz = tuple(rr // s for s in (sx, sy, sz))
	count_bound = math.prod(2 * v + 1 for v in limits_xyz)
	if count_bound > max_offsets:
		raise MemoryError(f"exact morphology offset candidate bound {count_bound} exceeds {max_offsets}")
	r2 = rr * rr
	offsets = []
	for dz in range(-limits_xyz[2], limits_xyz[2] + 1):
		z2 = (dz * sz) ** 2
		for dy in range(-limits_xyz[1], limits_xyz[1] + 1):
			yz2 = z2 + (dy * sy) ** 2
			if yz2 > r2:
				continue
			for dx in range(-limits_xyz[0], limits_xyz[0] + 1):
				if yz2 + (dx * sx) ** 2 <= r2:
					offsets.append((dz, dy, dx))
	return tuple(offsets)


def _shift_into(src, dest, dx):
	nbytes = src.shape[2]
	if abs(dx) >= nbytes * 8:
		return
	whole, rem = divmod(abs(dx), 8)
	if dx >= 0:
		if whole < nbytes:
			dest[..., whole:] |= src[..., :nbytes - whole] << rem
			if rem and whole + 1 < nbytes:
				dest[..., whole + 1:] |= src[..., :nbytes - whole - 1] >> (8 - rem)
	else:
		if whole < nbytes:
			dest[..., :nbytes - whole] |= src[..., whole:] >> rem
			if rem and whole + 1 < nbytes:
				dest[..., :nbytes - whole - 1] |= src[..., whole + 1:] << (8 - rem)


def _tiled(packed, shape, operation, offsets, *, tile_depth=8):
	"""Apply offsets with one bounded Z-tile scratch payload."""
	zlen, ylen, xlen = shape
	output = np.zeros_like(packed)
	if not output.size:
		return output
	for z0 in range(0, zlen, tile_depth):
		z1 = min(zlen, z0 + tile_depth)
		core = output[z0:z1]
		if operation == "erosion":
			core.fill(0xFF)
		scratch = np.empty_like(core)
		for dz, dy, dx in offsets:
			scratch.fill(0)
			tz0, tz1 = max(z0, dz), min(z1, zlen + dz)
			ty0, ty1 = max(0, dy), min(ylen, ylen + dy)
			if tz0 < tz1 and ty0 < ty1 and abs(dx) < xlen:
				source = packed[tz0-dz:tz1-dz, ty0-dy:ty1-dy]
				target = scratch[tz0-z0:tz1-z0, ty0:ty1]
				_shift_into(source, target, dx)
			if operation == "dilation":
				np.bitwise_or(core, scratch, out=core)
			else:
				np.bitwise_and(core, scratch, out=core)
		if xlen % 8:
			core[..., -1] &= np.uint8((1 << (xlen % 8)) - 1)
	return output


def _insert(destination, origin, region_shape, packed_region):
	z0, y0, x0 = origin
	dz, dy, dx = region_shape
	b0, shift = divmod(x0, 8)
	n = packed_region.shape[2]
	target = destination[z0:z0+dz, y0:y0+dy]
	if not shift:
		target[..., b0:b0+n] |= packed_region
	else:
		target[..., b0:b0+n] |= packed_region << shift
		next_bytes = min(n, max(0, destination.shape[2] - b0 - 1))
		if next_bytes:
			target[..., b0+1:b0+1+next_bytes] |= packed_region[..., :next_bytes] >> (8-shift)


def _crop(packed, origin, region_shape):
	z0, y0, x0 = origin
	dz, dy, dx = region_shape
	b0, shift = divmod(x0, 8)
	n = (dx + 7) // 8
	source = packed[z0:z0+dz, y0:y0+dy]
	out = np.zeros((dz, dy, n), dtype=np.uint8)
	if not shift:
		out[...] = source[..., b0:b0+n]
	else:
		out[...] = source[..., b0:b0+n] >> shift
		next_bytes = min(n, max(0, source.shape[2] - b0 - 1))
		if next_bytes:
			out[..., :next_bytes] |= source[..., b0+1:b0+1+next_bytes] << (8-shift)
	if dx % 8 and n:
		out[..., -1] &= np.uint8((1 << (dx % 8)) - 1)
	return out


def _bounds(packed, shape):
	if not packed.size or not np.any(packed):
		return None
	zs = np.flatnonzero(np.any(packed, axis=(1, 2)))
	ys = np.flatnonzero(np.any(packed, axis=(0, 2)))
	bs = np.flatnonzero(np.any(packed, axis=(0, 1)))
	first, last = int(bs[0]), int(bs[-1])
	first_value = int(np.bitwise_or.reduce(packed[:, :, first].reshape(-1)))
	last_value = int(np.bitwise_or.reduce(packed[:, :, last].reshape(-1)))
	x0 = first * 8 + (first_value & -first_value).bit_length() - 1
	x1 = min(shape[2], last * 8 + last_value.bit_length())
	return ((int(zs[0]), int(zs[-1])+1), (int(ys[0]), int(ys[-1])+1), (x0, x1))


def _morph(packed, shape, offsets, operation, *, tile_depth=8, roi=True):
	if not packed.size or not np.any(packed):
		return np.zeros_like(packed)
	if operation == "dilation" and len(offsets) == 1 and offsets[0] == (0, 0, 0):
		return packed.copy()
	if operation == "erosion" and len(offsets) == 1 and offsets[0] == (0, 0, 0):
		return packed.copy()
	if not roi:
		return _tiled(packed, shape, operation, offsets, tile_depth=tile_depth)
	bounds = _bounds(packed, shape)
	if bounds is None:
		return np.zeros_like(packed)
	extent = tuple(max(abs(o[i]) for o in offsets) for i in range(3))
	if operation == "dilation":
		lo = tuple(max(0, bounds[i][0]-extent[i]) for i in range(3))
		hi = tuple(min(shape[i], bounds[i][1]+extent[i]) for i in range(3))
	else:
		lo = tuple(b[0] for b in bounds); hi = tuple(b[1] for b in bounds)
	region = tuple(hi[i]-lo[i] for i in range(3))
	if math.prod(region) >= math.prod(shape) * 0.8:
		return _tiled(packed, shape, operation, offsets, tile_depth=tile_depth)
	local = _crop(packed, lo, region)
	result = _tiled(local, region, operation, offsets, tile_depth=tile_depth)
	out = np.zeros_like(packed)
	_insert(out, lo, region, result)
	return out


def _composition(packed, shape, spacing, offsets, operation, *, tile_depth=8):
	if operation == "opening" and not np.any(packed):
		return np.zeros_like(packed)
	if operation == "closing" and _is_full(packed, shape):
		return packed.copy()
	extent = tuple(max(abs(o[i]) for o in offsets) for i in range(3))
	# One radius contains every dilation value that can influence the cropped
	# erosion. Opening cannot create values outside the original foreground.
	pad = tuple(extent)
	expanded_shape = tuple(shape[i] + 2 * pad[i] for i in range(3))
	if operation == "opening":
		first = _morph(packed, shape, offsets, "erosion", tile_depth=tile_depth, roi=True)
		return _morph(first, shape, offsets, "dilation", tile_depth=tile_depth, roi=True)
	expanded = np.zeros((expanded_shape[0], expanded_shape[1], (expanded_shape[2]+7)//8), dtype=np.uint8)
	_insert(expanded, pad, shape, packed)
	first, second = (("erosion", "dilation") if operation == "opening" else ("dilation", "erosion"))
	intermediate = _morph(expanded, expanded_shape, offsets, first, tile_depth=tile_depth, roi=True)
	del expanded
	result = _morph(intermediate, expanded_shape, offsets, second, tile_depth=tile_depth, roi=True)
	del intermediate
	return _crop(result, pad, shape)


def _is_full(packed, shape):
	"""Return whether every logical voxel is set, ignoring byte padding."""
	if not math.prod(shape):
		return True
	width = shape[2]
	if not packed.size:
		return False
	last_mask = 0xFF if width % 8 == 0 else (1 << (width % 8)) - 1
	return bool(np.all(packed[..., :-1] == 0xFF) and np.all(packed[..., -1] == last_mask))


def _isotropic_squared_radius(spacing_xyz, radius_mm):
	"""Return K when exact represented spacings share a lattice ball threshold.

	For positive spacings, the physical ball is bounded by the lattice balls
	using the largest and smallest spacing. Equal integer thresholds certify
	that both bounds, and therefore the exact physical offset set, are equal.
	"""
	spacing = tuple(float(v) for v in spacing_xyz)
	if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
		return None
	radius = float(radius_mm)
	if not math.isfinite(radius) or radius < 0:
		return None
	r = Fraction.from_float(radius)
	limits = []
	for value in (max(spacing), min(spacing)):
		q = r / Fraction.from_float(value)
		limits.append((q.numerator * q.numerator) // (q.denominator * q.denominator))
	return limits[0] if limits[0] == limits[1] else None


def _edt_eligible(shape, spacing_xyz, radius_mm, *, force=False, block_shape=(32, 96, 96)):
	"""Conservative exact-lattice-equivalent EDT selection before enumeration."""
	threshold = _isotropic_squared_radius(spacing_xyz, radius_mm)
	if threshold is None or threshold <= 0 or not math.prod(shape):
		return None
	halo = math.isqrt(threshold)
	if (not force and (2 * halo + 1) ** 3 <= 2000) or math.prod(shape) < 4096:
		return None
	if len(block_shape) != 3 or any(int(v) <= 0 for v in block_shape):
		return None
	# Do not clamp to the source dimensions: closing processes a halo-expanded grid.
	local = tuple(int(block_shape[i]) + 2 * halo + 2 for i in range(3))
	if max(local) > 4096 or math.prod(local) * 32 > 64 * 1024 * 1024:
		return None
	return threshold


def _edt_morph(packed, shape, threshold, operation, *, block_shape=(32, 96, 96), reverse_order=False):
	"""Apply a primitive morphology with bounded unpacked blocks and exact d2."""
	from scipy import ndimage
	if operation not in ("dilation", "erosion"):
		raise ValueError("EDT supports primitive morphology only")
	out = np.zeros_like(packed)
	if not packed.size:
		return out
	halo = math.isqrt(threshold)
	if reverse_order:
		axes = [range(shape[i] - 1 - ((shape[i] - 1) % block_shape[i]), -1, -block_shape[i]) for i in range(3)]
	else:
		axes = [range(0, shape[i], block_shape[i]) for i in range(3)]
	for z0 in axes[0]:
		for y0 in axes[1]:
			for x0 in axes[2]:
				starts = (z0, y0, x0)
				ends = tuple(min(shape[i], starts[i] + block_shape[i]) for i in range(3))
				core_shape = tuple(ends[i] - starts[i] for i in range(3))
				lo = tuple(max(0, starts[i] - halo) for i in range(3))
				hi = tuple(min(shape[i], ends[i] + halo) for i in range(3))
				local_shape = tuple(hi[i] - lo[i] for i in range(3))
				local_packed = _crop(packed, lo, local_shape)
				dense = np.unpackbits(local_packed, axis=2, count=local_shape[2], bitorder="little").astype(bool, copy=False)
				del local_packed
				if operation == "erosion":
					work = np.ones(tuple(v + 2 for v in local_shape), dtype=bool)
					work[1:-1, 1:-1, 1:-1] = dense
					for axis in range(3):
						if lo[axis] == 0:
							slc = [slice(None)] * 3; slc[axis] = 0; work[tuple(slc)] = False
						if hi[axis] == shape[axis]:
							slc = [slice(None)] * 3; slc[axis] = -1; work[tuple(slc)] = False
				else:
					work = dense
				if operation == "dilation":
					if not np.any(work):
						core_result = np.zeros(core_shape, dtype=bool)
					else:
						work = np.logical_not(work)
						indices = ndimage.distance_transform_edt(work, return_distances=False, return_indices=True)
						core_slice = tuple(slice(starts[i]-lo[i], ends[i]-lo[i]) for i in range(3))
						core_result = _edt_core(indices, core_slice, starts, ends, lo, threshold, 0)
						del indices
				else:
					core_slice = tuple(slice(starts[i]-lo[i]+1, ends[i]-lo[i]+1) for i in range(3))
					if np.all(work):
						core_result = dense[tuple(slice(starts[i]-lo[i], ends[i]-lo[i]) for i in range(3))].copy()
					else:
						indices = ndimage.distance_transform_edt(work, return_distances=False, return_indices=True)
						core_result = dense[tuple(slice(starts[i]-lo[i], ends[i]-lo[i]) for i in range(3))] & _edt_core(indices, core_slice, starts, ends, lo, threshold, 1)
						del indices
				core_bytes = np.packbits(core_result, axis=2, bitorder="little")
				if core_shape[2] % 8:
					core_bytes[..., -1] &= np.uint8((1 << (core_shape[2] % 8)) - 1)
				_insert(out, starts, core_shape, core_bytes)
				del dense, work, core_result, core_bytes
	if shape[2] % 8:
		out[..., -1] &= np.uint8((1 << (shape[2] % 8)) - 1)
	return out


def _edt_core(indices, slices, starts, ends, lo, threshold, padded):
	"""Classify one core from feature indices using exact integer squared distances."""
	core_shape = tuple(ends[i] - starts[i] for i in range(3))
	dist2 = np.zeros(core_shape, dtype=np.int64)
	for axis in range(3):
		coords = np.arange(starts[axis], ends[axis], dtype=np.int64) - lo[axis] + padded
		view = [1, 1, 1]; view[axis] = core_shape[axis]
		delta = indices[(axis,) + slices].astype(np.int64, copy=True)
		delta -= coords.reshape(view)
		delta *= delta
		dist2 += delta
	return dist2 > threshold if padded else dist2 <= threshold


def _edt_composition(packed, shape, threshold, operation, *, block_shape=(32, 96, 96), reverse_order=False):
	"""Compose EDT primitives with only the halo required by the crop."""
	if operation == "opening":
		first = _edt_morph(packed, shape, threshold, "erosion", block_shape=block_shape, reverse_order=reverse_order)
		return _edt_morph(first, shape, threshold, "dilation", block_shape=block_shape, reverse_order=reverse_order)
	halo = math.isqrt(threshold)
	pad = (halo, halo, halo)
	expanded_shape = tuple(shape[i] + 2 * pad[i] for i in range(3))
	expanded = np.zeros((expanded_shape[0], expanded_shape[1], (expanded_shape[2] + 7) // 8), dtype=np.uint8)
	_insert(expanded, pad, shape, packed)
	intermediate = _edt_morph(expanded, expanded_shape, threshold, "dilation", block_shape=block_shape, reverse_order=reverse_order)
	del expanded
	result = _edt_morph(intermediate, expanded_shape, threshold, "erosion", block_shape=block_shape, reverse_order=reverse_order)
	del intermediate
	return _crop(result, pad, shape)
