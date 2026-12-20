"""Bounded vectorized packed-mask boundary extraction and render sampling."""

import numpy as np

_DEFAULT_SCRATCH_BYTES = 4 * 1024 * 1024
_MIN_TILE_BYTES = 1
_DENSE_INDEX_BYTES_PER_PACKED_BYTE = 256
_MAX_AUTO_SPATIAL_REDUCTION = 8


def _validate_limits(chunk_voxels, scratch_bytes):
	chunk_voxels = int(chunk_voxels)
	scratch_bytes = int(scratch_bytes)
	if chunk_voxels <= 0:
		raise ValueError("chunk_voxels must be positive")
	if scratch_bytes < 1024:
		raise ValueError("scratch_bytes must be at least 1024")
	# Bound a worst-case flatnonzero result as well as unpackbits and packed
	# neighbor arrays. A byte tile contains at most eight output voxels.
	tile_bytes = max(_MIN_TILE_BYTES, min(
		chunk_voxels // 8,
		scratch_bytes // _DENSE_INDEX_BYTES_PER_PACKED_BYTE))
	return chunk_voxels, tile_bytes


def _boundary_tile(volume, z, y0, y1, b0, b1):
	"""Return one packed tile's six-connected boundary mask."""
	packed = volume._packed
	_, y_size, _ = volume.shape_zyx
	center = packed[z, y0:y1, b0:b1]
	left = np.left_shift(center, 1)
	if b0:
		left[:, 0] |= packed[z, y0:y1, b0 - 1] >> 7
	left[:, 1:] |= center[:, :-1] >> 7
	right = center >> 1
	if b1 < packed.shape[2]:
		right[:, -1] |= np.left_shift(packed[z, y0:y1, b1], 7)
	right[:, :-1] |= np.left_shift(center[:, 1:], 7)
	neighbors = np.bitwise_and(left, right)
	del left, right
	if y0:
		np.bitwise_and(neighbors, packed[z, y0 - 1:y1 - 1, b0:b1], out=neighbors)
	else:
		neighbors[0, :] = 0
		if center.shape[0] > 1:
			np.bitwise_and(neighbors[1:], packed[z, y0:y1 - 1, b0:b1], out=neighbors[1:])
	if y1 < y_size:
		np.bitwise_and(neighbors, packed[z, y0 + 1:y1 + 1, b0:b1], out=neighbors)
	else:
		neighbors[-1, :] = 0
		if center.shape[0] > 1:
			np.bitwise_and(neighbors[:-1], packed[z, y0 + 1:y1, b0:b1], out=neighbors[:-1])
	if z:
		np.bitwise_and(neighbors, packed[z - 1, y0:y1, b0:b1], out=neighbors)
	else:
		neighbors.fill(0)
	if z + 1 < volume.shape_zyx[0]:
		np.bitwise_and(neighbors, packed[z + 1, y0:y1, b0:b1], out=neighbors)
	else:
		neighbors.fill(0)
	# Padding bits are guaranteed zero by BinaryVolume's packed-data invariant.
	np.bitwise_not(neighbors, out=neighbors)
	np.bitwise_and(neighbors, center, out=neighbors)
	return neighbors


def _iter_boundary_tiles(volume, tile_bytes):
	"""Yield packed boundary tiles in deterministic Z, Y, X order."""
	z_size, y_size, _ = volume.shape_zyx
	row_bytes = volume._packed.shape[2]
	if not row_bytes or not y_size or not z_size:
		return
	for z in range(z_size):
		if row_bytes <= tile_bytes:
			rows_per_tile = max(1, tile_bytes // row_bytes)
			for y0 in range(0, y_size, rows_per_tile):
				y1 = min(y_size, y0 + rows_per_tile)
				yield z, y0, 0, row_bytes, _boundary_tile(volume, z, y0, y1, 0, row_bytes)
		else:
			# Extremely wide rows are tiled along X, with one row per tile to
			# preserve globally sorted ZYX output without retaining merge buffers.
			for y in range(y_size):
				for b0 in range(0, row_bytes, tile_bytes):
					b1 = min(row_bytes, b0 + tile_bytes)
					yield z, y, b0, b1, _boundary_tile(volume, z, y, y + 1, b0, b1)


def iter_boundary_indices(volume, chunk_voxels=65536, *, scratch_bytes=_DEFAULT_SCRATCH_BYTES):
	"""Yield sorted flat ZYX boundary indices in bounded vectorized chunks.

	Packed neighbor operations run on rectangular slabs. The unpacked temporary
	and its worst-case index vector are constrained by ``scratch_bytes``; yielded
	arrays contain at most ``chunk_voxels`` uint64 indices.
	"""
	chunk_voxels, tile_bytes = _validate_limits(chunk_voxels, scratch_bytes)
	_, y_size, x_size = volume.shape_zyx
	for z, y0, b0, b1, boundary in _iter_boundary_tiles(volume, tile_bytes):
		_, width_bytes = boundary.shape
		unpacked = np.unpackbits(boundary, axis=1, bitorder="little")
		positions = np.flatnonzero(unpacked)
		if not positions.size:
			continue
		row_ids = positions // (width_bytes * 8)
		np.remainder(positions, width_bytes * 8, out=positions)
		row_ids *= x_size
		row_ids += positions
		row_ids += (z * y_size + y0) * x_size + b0 * 8
		indices = row_ids.view(np.uint64)
		for start in range(0, indices.size, chunk_voxels):
			yield indices[start:start + chunk_voxels]


def count_boundary_voxels(volume, chunk_voxels=65536, *, scratch_bytes=_DEFAULT_SCRATCH_BYTES):
	"""Count boundary voxels with packed-byte popcount and bounded scratch."""
	_, tile_bytes = _validate_limits(chunk_voxels, scratch_bytes)
	total = np.uint64(0)
	for _, _, _, _, boundary in _iter_boundary_tiles(volume, tile_bytes):
		total += np.bitwise_count(boundary).sum(dtype=np.uint64)
	return int(total)


def _render_indices_from_count(volume, total, max_gpu_bytes, chunk_voxels=65536, *,
		scratch_bytes=_DEFAULT_SCRATCH_BYTES):
	"""Generate bounded indices after a caller has measured the packed count."""
	chunk_voxels, _ = _validate_limits(chunk_voxels, scratch_bytes)
	max_count = max(0, int(max_gpu_bytes) // np.dtype(np.uint32).itemsize)
	if volume.voxel_count > np.iinfo(np.uint32).max:
		raise OverflowError("BinaryVolume uint32 render indexing supports at most 2^32-1 grid voxels")
	if total <= max_count:
		indices = np.empty(total, dtype=np.uint32)
		write = 0
		for part in iter_boundary_indices(volume, chunk_voxels, scratch_bytes=scratch_bytes):
			stop = write + part.size
			indices[write:stop] = part
			write = stop
		return indices, total, 1
	if max_count == 0 or total == 0:
		return np.empty(0, dtype=np.uint32), total, 0
	stride = (total + max_count - 1) // max_count
	selected = np.empty((total + stride - 1) // stride, dtype=np.uint32)
	write = 0
	seen = 0
	for part in iter_boundary_indices(volume, chunk_voxels, scratch_bytes=scratch_bytes):
		ordinals = np.arange(part.size, dtype=np.uint64) + seen
		keep = (ordinals % stride) == 0
		count = int(np.count_nonzero(keep))
		selected[write:write + count] = part[keep]
		write += count
		seen += part.size
	return selected[:write], total, stride


def _spatial_grid_shape(shape_zyx, max_samples):
	"""Choose a regular grid with no more cells than the render sample cap."""
	voxel_count = int(np.prod(shape_zyx, dtype=np.int64))
	if max_samples <= 0 or voxel_count == 0:
		return (0, 0, 0)
	scale = min(1.0, (max_samples / voxel_count) ** (1.0 / 3.0))
	grid = [min(int(axis), max(1, int(axis * scale))) for axis in shape_zyx]
	while int(np.prod(grid, dtype=np.int64)) > max_samples:
		axis = max((i for i in range(3) if grid[i] > 1), key=lambda i: grid[i])
		grid[axis] -= 1
	return tuple(grid)


def _spatial_indices_from_count(volume, total, max_count, chunk_voxels=8192,
		scratch_bytes=_DEFAULT_SCRATCH_BYTES):
	"""Keep the first boundary voxel in each regular spatial cell.

	The output array is capped at one uint32 per GPU sample. A one-bit-per-cell
	occupancy map avoids a second full-sized index array; its size is bounded by
	one eighth of the sample cap. Chunk-local coordinates are capped separately.
	"""
	grid_z, grid_y, grid_x = _spatial_grid_shape(volume.shape_zyx, max_count)
	cell_count = grid_z * grid_y * grid_x
	indices = np.empty(max_count, dtype=np.uint32)
	occupied = np.zeros((cell_count + 7) // 8, dtype=np.uint8)
	z_size, y_size, x_size = volume.shape_zyx
	write = 0
	# Smaller chunks cap the vectorized coordinate and unique-cell work arrays.
	chunk_voxels = min(int(chunk_voxels), 32768)
	for part in iter_boundary_indices(volume, chunk_voxels, scratch_bytes=scratch_bytes):
		z = part // (y_size * x_size)
		y = (part // x_size) % y_size
		x = part % x_size
		cells = (((z * grid_z // z_size) * grid_y
			+ (y * grid_y // y_size)) * grid_x + (x * grid_x // x_size))
		unique_cells, first_positions = np.unique(cells, return_index=True)
		order = np.argsort(first_positions, kind="stable")
		unique_cells = unique_cells[order]
		first_positions = first_positions[order]
		byte_ids = unique_cells >> 3
		bit_masks = np.left_shift(np.uint8(1), (unique_cells & 7).astype(np.uint8))
		is_new = (occupied[byte_ids] & bit_masks) == 0
		new_cells = unique_cells[is_new]
		new_positions = first_positions[is_new]
		count = int(new_cells.size)
		indices[write:write + count] = part[new_positions]
		np.bitwise_or.at(occupied, new_cells >> 3,
			np.left_shift(np.uint8(1), (new_cells & 7).astype(np.uint8)))
		write += count
	# Shrink the output in place so only selected CPU indices remain cached.
	indices.resize(write, refcheck=False)
	return indices


def bounded_render_indices(volume, max_gpu_bytes, chunk_voxels=65536, *,
		scratch_bytes=_DEFAULT_SCRATCH_BYTES, strategy="ordinal"):
	"""Return deterministic uint32 samples under the requested payload budget.

	A packed popcount pass determines the exact boundary count without emitting
	indices. A second vectorized pass either writes every index or selects evenly
	spaced boundary ordinals. The authoritative packed mask is never modified.
	"""
	_validate_limits(chunk_voxels, scratch_bytes)
	if strategy not in ("ordinal", "spatial", "auto"):
		raise ValueError("strategy must be 'ordinal', 'spatial', or 'auto'")
	if volume.voxel_count > np.iinfo(np.uint32).max:
		raise OverflowError("BinaryVolume uint32 render indexing supports at most 2^32-1 grid voxels")
	total = count_boundary_voxels(volume, chunk_voxels, scratch_bytes=scratch_bytes)
	max_count = max(0, int(max_gpu_bytes) // np.dtype(np.uint32).itemsize)
	ordinal_stride = ((total + max_count - 1) // max_count) if max_count else 0
	use_spatial = (strategy == "spatial" or (strategy == "auto"
		and 1 < ordinal_stride <= _MAX_AUTO_SPATIAL_REDUCTION))
	if use_spatial and total > max_count and max_count:
		indices = _spatial_indices_from_count(volume, total, max_count,
			chunk_voxels, scratch_bytes)
		effective_stride = (total + max(1, indices.size) - 1) // max(1, indices.size)
		return indices, total, effective_stride
	return _render_indices_from_count(volume, total, max_gpu_bytes, chunk_voxels,
		scratch_bytes=scratch_bytes)


def _sample_occupancy(volume, x, y, z):
	"""Read packed occupancy at equal-length XYZ coordinate vectors."""
	shape_z, shape_y, shape_x = volume.shape_zyx
	valid = ((x >= 0) & (x < shape_x) & (y >= 0) & (y < shape_y)
		& (z >= 0) & (z < shape_z))
	out = np.zeros(x.shape, dtype=np.float32)
	if np.any(valid):
		packed = volume._packed[z[valid], y[valid], x[valid] >> 3]
		out[valid] = ((packed >> (x[valid] & 7)) & 1)
	return out


def _oct_encode_snorm16(normals):
	"""Encode normalized vectors as two signed 16-bit octahedral values."""
	length = np.sum(np.abs(normals), axis=1)
	valid = length > 1e-12
	unit = np.zeros_like(normals, dtype=np.float32)
	unit[valid] = normals[valid] / length[valid, None]
	x, y, z = unit.T
	fold = z < 0.0
	sign_x = np.where(x < 0.0, -1.0, 1.0)
	sign_y = np.where(y < 0.0, -1.0, 1.0)
	ox = np.where(fold, (1.0 - np.abs(y)) * sign_x, x)
	oy = np.where(fold, (1.0 - np.abs(x)) * sign_y, y)
	encoded = np.rint(np.clip(np.column_stack((ox, oy)), -1.0, 1.0) * 32767.0)
	return encoded.astype(np.int16)


def sampled_surface_normals(volume, indices, *, method="weighted", chunk_size=32768):
	"""Estimate outward normals for selected boundary indices from packed occupancy.

	The weighted stencil applies a separable [1, 2, 1] smoothing kernel to
	central occupancy differences. Six-neighbor gradients are used where the
	weighted gradient is ambiguous, including one-voxel structures.
	Returns packed octahedral SNORM16 pairs (four bytes per sample).
	"""
	if method not in ("six", "weighted"):
		raise ValueError("method must be 'six' or 'weighted'")
	chunk_size = int(chunk_size)
	if chunk_size <= 0:
		raise ValueError("chunk_size must be positive")
	indices = np.asarray(indices, dtype=np.uint32)
	result = np.empty((indices.size, 2), dtype=np.int16)
	_, sy, sx = volume.shape_zyx
	for begin in range(0, indices.size, chunk_size):
		end = min(indices.size, begin + int(chunk_size))
		flat = indices[begin:end].astype(np.int64, copy=False)
		x = flat % sx
		y = (flat // sx) % sy
		z = flat // (sx * sy)
		gradient = np.zeros((flat.size, 3), dtype=np.float32)
		if method == "six":
			for axis in range(3):
				minus = [x, y, z]; plus = [x, y, z]
				minus[axis] = minus[axis] - 1
				plus[axis] = plus[axis] + 1
				gradient[:, axis] = (_sample_occupancy(volume, *minus)
					- _sample_occupancy(volume, *plus))
		else:
			# Axis-wise central differences weighted by the two perpendicular axes.
			for axis in range(3):
				other = [item for item in range(3) if item != axis]
				for a, wa in ((-1, 1), (0, 2), (1, 1)):
					for b, wb in ((-1, 1), (0, 2), (1, 1)):
						minus = [x.copy(), y.copy(), z.copy()]
						plus = [x.copy(), y.copy(), z.copy()]
						minus[axis] -= 1; plus[axis] += 1
						minus[other[0]] += a; plus[other[0]] += a
						minus[other[1]] += b; plus[other[1]] += b
						gradient[:, axis] += (wa * wb) * (
							_sample_occupancy(volume, *minus) - _sample_occupancy(volume, *plus))
			# Normalize stencil scale; direction is unchanged.
			gradient /= 16.0
		length = np.linalg.norm(gradient, axis=1)
		ambiguous = length <= 1e-7
		if method == "weighted" and np.any(ambiguous):
			fallback = sampled_surface_normals(volume, indices[begin:end][ambiguous],
				method="six", chunk_size=chunk_size)
			# Decode fallback only for ambiguous entries in this bounded chunk.
			packed = fallback.astype(np.float32) / 32767.0
			fx, fy = packed.T
			fz = 1.0 - np.abs(fx) - np.abs(fy)
			fold = fz < 0
			sign_x = np.where(fx[fold] < 0.0, -1.0, 1.0)
			sign_y = np.where(fy[fold] < 0.0, -1.0, 1.0)
			fx[fold], fy[fold] = ((1 - np.abs(fy[fold])) * sign_x,
				(1 - np.abs(fx[fold])) * sign_y)
			gradient[ambiguous] = np.column_stack((fx, fy, fz))
		length = np.linalg.norm(gradient, axis=1)
		valid = length > 1e-7
		gradient[valid] /= length[valid, None]
		gradient[~valid] = (0.0, 0.0, 1.0)
		result[begin:end] = _oct_encode_snorm16(gradient)
	return result
