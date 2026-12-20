"""Dense row-aligned bit-packed binary scene object.

Storage is C-contiguous ``uint8`` in logical ZYX order. Bits within each byte
are little-endian along X, and unused high bits in every row are always zero.
The packed storage is owned by this object and is never exposed writable.
"""
from __future__ import annotations

import operator

import numpy as np

from .object import Object


_GRID_ATOL = 1e-6
_COUNT_CHUNK_BYTES = 1 << 20


def _vector3(value, name, *, positive=False):
	array = np.asarray(value, dtype=np.float64)
	if array.shape != (3,) or not np.all(np.isfinite(array)):
		raise ValueError(f"{name} must be a finite three-element vector.")
	if positive and np.any(array <= 0.0):
		raise ValueError(f"{name} values must be strictly positive.")
	return array.copy()


def _validated_basis(value):
	basis = np.asarray(value, dtype=np.float64)
	if basis.shape != (3, 3) or not np.all(np.isfinite(basis)):
		raise ValueError("basis_xyz must be a finite 3x3 matrix with axes in columns.")
	if not np.allclose(basis.T @ basis, np.eye(3), rtol=0.0, atol=_GRID_ATOL):
		raise ValueError("basis_xyz must be orthonormal; supplied axes are not normalized or altered.")
	determinant = float(np.linalg.det(basis))
	if not np.isclose(abs(determinant), 1.0, rtol=0.0, atol=_GRID_ATOL):
		raise ValueError("basis_xyz must be nonsingular and orthonormal.")
	return basis.copy()


def _shape3(shape):
	try:
		values = tuple(operator.index(value) for value in shape)
	except (TypeError, ValueError) as error:
		raise ValueError("shape_zyx must contain three non-negative integers.") from error
	if len(values) != 3 or any(value < 0 for value in values):
		raise ValueError("shape_zyx must contain three non-negative integers.")
	return values


class BinaryVolume(Object):
	"""A regular-grid binary mask stored as row-aligned little-endian bits.

	The grid shape is ZYX; voxel indices and geometry vectors are XYZ. The
	origin is the coordinate of voxel center (0, 0, 0). Spacing is positive and
	may be anisotropic. The orthonormal basis stores X/Y/Z axes in columns and
	may be either right- or left-handed. Grid geometry is object-local; the
	inherited scene transform remains a separate scene concern.

	Zero-sized dimensions are allowed and produce a valid empty grid with zero
	voxels. A nonzero grid with no set voxels is an empty mask, a distinct state.
	"""
	_FINGERPRINT_EXCLUSIONS = frozenset({
		"m_data", "_dirty", "_cached_bb", "_cached_midpoint",
		"_data_revision", "_geometry_revision", "_surface_render_cache",
		"_surface_context_watchers", "_surface_shared_indices",
		"_surface_shared_normals", "_surface_preparation_state",
	})
	_COPY_RUNTIME_ATTRIBUTES = frozenset({
		"_surface_render_cache", "_surface_context_watchers",
		"_surface_shared_indices", "_surface_preparation_state",
		"_surface_shared_normals",
	})
	def __init__(self, shape_zyx=(0, 0, 0), *, origin_xyz=(0.0, 0.0, 0.0),
			 spacing_xyz=(1.0, 1.0, 1.0), basis_xyz=None, fill=False, parent=None):
		shape = _shape3(shape_zyx)
		origin = _vector3(origin_xyz, "origin_xyz")
		spacing = _vector3(spacing_xyz, "spacing_xyz", positive=True)
		basis = _validated_basis(np.eye(3) if basis_xyz is None else basis_xyz)
		if not isinstance(fill, (bool, np.bool_)):
			raise ValueError("fill must be a boolean.")
		super().__init__(parent)
		self._shape_zyx = shape
		self._origin_xyz = origin
		self._spacing_xyz = spacing
		self._basis_xyz = basis
		self._row_bytes = (shape[2] + 7) // 8
		self._packed = np.empty((shape[0], shape[1], self._row_bytes), dtype=np.uint8)
		self._packed.fill(0xFF if fill else 0)
		self._clear_padding()
		self._data_revision = 0
		self._geometry_revision = 0
		self.surface_display_enabled = False
		self.surface_lighting_enabled = False
		self.surface_color = (0.25, 0.75, 1.0)
		self.surface_scale = 1.0
		self.surface_budget_mib = 256
		self._surface_render_cache = None
		self._surface_context_watchers = set()
		self._surface_shared_indices = None
		self._surface_shared_normals = None
		self._surface_preparation_state = None

	@classmethod
	def from_array(cls, mask, *, origin_xyz=(0.0, 0.0, 0.0),
			spacing_xyz=(1.0, 1.0, 1.0), basis_xyz=None, parent=None):
		"""Pack a bool ZYX array; the returned object owns independent bytes."""
		array = np.asarray(mask)
		if array.ndim != 3 or array.dtype != np.bool_:
			raise ValueError("mask must be a three-dimensional NumPy bool array in ZYX order.")
		obj = cls(array.shape, origin_xyz=origin_xyz, spacing_xyz=spacing_xyz,
			basis_xyz=basis_xyz, parent=parent)
		obj._packed[...] = np.packbits(array, axis=2, bitorder="little")
		obj._clear_padding()
		return obj

	@classmethod
	def from_slices(cls, slices, shape_zyx, *, origin_xyz=(0.0, 0.0, 0.0),
			spacing_xyz=(1.0, 1.0, 1.0), basis_xyz=None, parent=None):
		"""Construct from an iterable of 2D bool slices without a dense volume."""
		obj = cls(shape_zyx, origin_xyz=origin_xyz, spacing_xyz=spacing_xyz,
			basis_xyz=basis_xyz, parent=parent)
		iterator = iter(slices)
		for z in range(obj._shape_zyx[0]):
			try:
				plane = np.asarray(next(iterator))
			except StopIteration as error:
				raise ValueError("not enough slices for shape_zyx.") from error
			if plane.shape != obj._shape_zyx[1:] or plane.dtype != np.bool_:
				raise ValueError("each input slice must be a bool array matching shape (Y, X).")
			obj._packed[z] = np.packbits(plane, axis=1, bitorder="little")
		try:
			next(iterator)
		except StopIteration:
			pass
		else:
			raise ValueError("too many slices for shape_zyx.")
		obj._clear_padding()
		return obj

	@classmethod
	def _from_packed_payload(cls, shape_zyx, payload, *, origin_xyz,
			spacing_xyz, basis_xyz):
		"""Adopt a validated owned uint8 payload for native archive loading."""
		shape = _shape3(shape_zyx)
		origin = _vector3(origin_xyz, "origin_xyz")
		spacing = _vector3(spacing_xyz, "spacing_xyz", positive=True)
		basis = _validated_basis(basis_xyz)
		row_bytes = (shape[2] + 7) // 8
		if (type(payload) is not np.ndarray or payload.dtype != np.uint8
				or payload.shape != (shape[0], shape[1], row_bytes)
				or not payload.flags.c_contiguous or not payload.flags.owndata):
			raise ValueError("packed payload has an invalid type, shape, or ownership")
		if row_bytes and shape[2] % 8 and np.any(
				payload[..., -1] & np.uint8(0xFF ^ ((1 << (shape[2] % 8)) - 1))):
			raise ValueError("packed payload has nonzero row padding bits")
		obj = cls.__new__(cls)
		Object.__init__(obj)
		obj._shape_zyx = shape
		obj._origin_xyz = origin
		obj._spacing_xyz = spacing
		obj._basis_xyz = basis
		obj._row_bytes = row_bytes
		obj._packed = payload
		obj._data_revision = 0
		obj._geometry_revision = 0
		obj.surface_display_enabled = False
		obj.surface_lighting_enabled = False
		obj.surface_color = (0.25, 0.75, 1.0)
		obj.surface_scale = 1.0
		obj.surface_budget_mib = 256
		obj._surface_render_cache = None
		obj._surface_context_watchers = set()
		obj._surface_shared_indices = None
		obj._surface_shared_normals = None
		obj._surface_preparation_state = None
		return obj

	def set_surface_display(self, *, enabled=None, lighting=None, color=None, scale=None, budget_mib=None):
		"""Validate and update opaque preview settings without changing the mask."""
		new_enabled = self.surface_display_enabled
		new_lighting = self.surface_lighting_enabled
		new_color = self.surface_color
		new_scale = self.surface_scale
		new_budget = self.surface_budget_mib
		if enabled is not None:
			if not isinstance(enabled, (bool, np.bool_)):
				raise ValueError("surface display enabled must be boolean")
			new_enabled = bool(enabled)
		if lighting is not None:
			if not isinstance(lighting, (bool, np.bool_)):
				raise ValueError("surface lighting enabled must be boolean")
			new_lighting = bool(lighting)
		if color is not None:
			values = tuple(float(value) for value in color)
			if len(values) != 3 or not all(np.isfinite(values)) or any(v < 0 or v > 1 for v in values):
				raise ValueError("surface color must contain three values in [0, 1]")
			new_color = values
		if scale is not None:
			value = float(scale)
			if not np.isfinite(value) or value <= 0:
				raise ValueError("surface scale must be finite and positive")
			new_scale = value
		if budget_mib is not None:
			value = operator.index(budget_mib)
			if value < 4 or value > 1024:
				raise ValueError("surface GPU budget must be between 4 and 1024 MiB")
			new_budget = value
		budget_changed = new_budget != self.surface_budget_mib
		self.surface_display_enabled = new_enabled
		self.surface_lighting_enabled = new_lighting
		self.surface_color = new_color
		self.surface_scale = new_scale
		self.surface_budget_mib = new_budget
		self.modified = True
		if budget_changed:
			from .binaryVolumeRenderer import trim_surface_gpu_budget
			trim_surface_gpu_budget(self)

	def renderSelf(self):
		"""Draw an optional opaque, camera-independent surface splat preview."""
		from .globals import AP
		if AP.wboit_pass is not None and AP.wboit_pass >= 0:
			return
		if not self.surface_display_enabled:
			return
		from .binaryVolumeRenderer import render_binary_volume
		render_binary_volume(self)

	def release_gl_resources(self):
		"""Release this object's current-context surface resources when removed."""
		from .binaryVolumeRenderer import release_binary_volume_resources
		return release_binary_volume_resources(self)

	@property
	def shape_zyx(self):
		"""Logical array shape in (Z, Y, X) order."""
		return self._shape_zyx

	@property
	def voxel_count(self):
		"""Number of grid locations, including unoccupied voxels."""
		return int(np.prod(self._shape_zyx, dtype=np.int64))

	@property
	def packed_payload_size(self):
		"""Number of owned packed payload bytes."""
		return int(self._packed.nbytes)

	@property
	def origin_xyz(self):
		"""Object-local center coordinate of voxel (0, 0, 0)."""
		return tuple(float(v) for v in self._origin_xyz)

	@property
	def spacing_xyz(self):
		"""Positive object-local voxel spacing in XYZ order."""
		return tuple(float(v) for v in self._spacing_xyz)

	@property
	def basis_xyz(self):
		"""Orthonormal orientation axes in columns, returned as immutable rows."""
		return tuple(tuple(float(v) for v in row) for row in self._basis_xyz)

	@property
	def data_revision(self):
		"""Monotonic revision advanced after successful public voxel mutations."""
		return self._data_revision

	@property
	def geometry_revision(self):
		"""Monotonic revision advanced after successful geometry changes."""
		return self._geometry_revision

	def set_geometry(self, *, origin_xyz=None, spacing_xyz=None, basis_xyz=None):
		"""Replace validated grid geometry atomically and advance its revision."""
		origin = self._origin_xyz if origin_xyz is None else _vector3(origin_xyz, "origin_xyz")
		spacing = self._spacing_xyz if spacing_xyz is None else _vector3(spacing_xyz, "spacing_xyz", positive=True)
		basis = self._basis_xyz if basis_xyz is None else _validated_basis(basis_xyz)
		self._origin_xyz, self._spacing_xyz, self._basis_xyz = origin.copy(), spacing.copy(), basis.copy()
		self._geometry_revision += 1
		self.modified = True
		self.invalidate_bb()

	def voxel_to_coordinate(self, voxel_xyz):
		"""Map XYZ voxel-center indices to object-local coordinates."""
		points = np.asarray(voxel_xyz, dtype=np.float64)
		if points.ndim == 0 or points.shape[-1] != 3 or not np.all(np.isfinite(points)):
			raise ValueError("voxel_xyz must contain finite coordinates with a final dimension of 3.")
		return self._origin_xyz + (points * self._spacing_xyz) @ self._basis_xyz.T

	def coordinate_to_voxel(self, coordinate_xyz):
		"""Map object-local coordinates to fractional XYZ voxel indices."""
		points = np.asarray(coordinate_xyz, dtype=np.float64)
		if points.ndim == 0 or points.shape[-1] != 3 or not np.all(np.isfinite(points)):
			raise ValueError("coordinate_xyz must contain finite coordinates with a final dimension of 3.")
		inverse_basis = np.linalg.inv(self._basis_xyz)
		return ((points - self._origin_xyz) @ inverse_basis.T) / self._spacing_xyz

	def geometric_bounds(self):
		"""Return object-local axis-aligned bounds including half-voxel extents."""
		x, y, z = self._shape_zyx[2], self._shape_zyx[1], self._shape_zyx[0]
		low = -0.5 * self._spacing_xyz
		high = (np.asarray((x, y, z), dtype=np.float64) - 0.5) * self._spacing_xyz
		corners = np.asarray([[i, j, k] for i in (low[0], high[0])
			for j in (low[1], high[1]) for k in (low[2], high[2])])
		world = self._origin_xyz + corners @ self._basis_xyz.T
		return tuple(world.min(axis=0).tolist()), tuple(world.max(axis=0).tolist())

	@property
	def voxel_volume(self):
		"""Voxel volume in object-local mm^3 under dpVision's scene convention."""
		return float(np.prod(self._spacing_xyz))

	def is_grid_compatible(self, other):
		"""Test intrinsic grid equality using absolute tolerance 1e-6.

		Scene-global transforms are intentionally excluded. Equal local grids can
		be placed differently in a scene; callers decide whether that matters.
		"""
		return (isinstance(other, BinaryVolume) and self._shape_zyx == other._shape_zyx
			and np.allclose(self._origin_xyz, other._origin_xyz, rtol=0.0, atol=_GRID_ATOL)
			and np.allclose(self._spacing_xyz, other._spacing_xyz, rtol=0.0, atol=_GRID_ATOL)
			and np.allclose(self._basis_xyz, other._basis_xyz, rtol=0.0, atol=_GRID_ATOL))

	def _require_compatible(self, other):
		if not isinstance(other, BinaryVolume):
			raise TypeError("Boolean operands must both be BinaryVolume objects.")
		if not self.is_grid_compatible(other):
			raise ValueError("BinaryVolume operands have incompatible intrinsic grids.")

	def _clear_padding(self):
		width = self._shape_zyx[2]
		if self._row_bytes and width % 8:
			self._packed[..., -1] &= np.uint8((1 << (width % 8)) - 1)

	def _mark_data_modified(self):
		self._data_revision += 1
		self.modified = True

	def get_voxel(self, x, y, z):
		"""Read one voxel at integer XYZ coordinates with strict bounds checks."""
		x, y, z = self._check_scalar_indices(x, y, z)
		return bool((self._packed[z, y, x >> 3] >> (x & 7)) & 1)

	def _check_scalar_indices(self, x, y, z):
		values = []
		for value, size in zip((x, y, z),
				(self._shape_zyx[2], self._shape_zyx[1], self._shape_zyx[0])):
			if isinstance(value, (bool, np.bool_)):
				raise ValueError("voxel indices must be integers.")
			try:
				index = operator.index(value)
			except TypeError as error:
				raise ValueError("voxel indices must be integers.") from error
			if index < 0 or index >= size:
				raise IndexError("voxel index is outside the grid.")
			values.append(index)
		return values

	@staticmethod
	def _validated_indices(indices):
		array = np.asarray(indices)
		if array.ndim != 2 or array.shape[1] != 3 or array.dtype.kind not in "iu":
			raise ValueError("indices_xyz must be an integer array with shape (N, 3).")
		return array.astype(np.int64, copy=False)

	def _check_indices(self, indices):
		indices = self._validated_indices(indices)
		if len(indices):
			x, y, z = indices.T
			if (np.any(x < 0) or np.any(x >= self._shape_zyx[2]) or np.any(y < 0)
					or np.any(y >= self._shape_zyx[1]) or np.any(z < 0) or np.any(z >= self._shape_zyx[0])):
				raise IndexError("voxel index is outside the grid.")
		return indices

	def get_voxels(self, indices_xyz):
		"""Read a batch of integer XYZ voxel coordinates."""
		indices = self._check_indices(indices_xyz)
		if not len(indices):
			return np.empty(0, dtype=np.bool_)
		x, y, z = indices.T
		return ((self._packed[z, y, x >> 3] >> (x & 7)) & 1).astype(np.bool_)

	def set_voxel(self, x, y, z, value):
		"""Write one voxel, rejecting non-boolean values and invalid coordinates."""
		x, y, z = self._check_scalar_indices(x, y, z)
		if not isinstance(value, (bool, np.bool_)):
			raise ValueError("value must be boolean.")
		mask = np.uint8(1 << (x & 7))
		byte = self._packed[z, y, x >> 3]
		self._packed[z, y, x >> 3] = (byte | mask) if value else (byte & np.uint8(0xFF ^ int(mask)))
		self._mark_data_modified()

	def set_voxels(self, indices_xyz, values):
		"""Write a batch; for repeated voxel indices, the last input value wins.

		Distinct bits sharing one storage byte are combined before assignment, so
		updates cannot overwrite one another.
		"""
		indices = self._check_indices(indices_xyz)
		values = np.asarray(values)
		if values.dtype != np.bool_ or values.shape != (len(indices),):
			raise ValueError("values must be a bool vector matching indices_xyz.")
		if not len(indices):
			return
		x, y, z = indices.T
		flat = (z * self._shape_zyx[1] + y) * self._shape_zyx[2] + x
		_, reverse_positions = np.unique(flat[::-1], return_index=True)
		last = len(flat) - 1 - reverse_positions
		x, y, z = indices[last].T
		values = values[last]
		byte_indices = (z * self._shape_zyx[1] + y) * self._row_bytes + (x >> 3)
		unique_bytes, inverse = np.unique(byte_indices, return_inverse=True)
		clear_masks = np.zeros(len(unique_bytes), dtype=np.uint8)
		set_masks = np.zeros(len(unique_bytes), dtype=np.uint8)
		bits = np.left_shift(np.uint8(1), (x & 7).astype(np.uint8))
		np.bitwise_or.at(clear_masks, inverse, bits)
		np.bitwise_or.at(set_masks, inverse, bits * values.astype(np.uint8))
		zbyte, rem = np.divmod(unique_bytes, self._row_bytes)
		zrow, byte_x = np.divmod(zbyte, self._shape_zyx[1])
		old = self._packed[zrow, byte_x, rem]
		self._packed[zrow, byte_x, rem] = (old & ~clear_masks) | set_masks
		self._mark_data_modified()

	def to_numpy(self):
		"""Return a newly allocated dense bool ZYX array.

		Unpacking creates a fresh uint8 buffer and views it as bool to avoid a
		second full-volume cast allocation. The returned array never aliases packed
		storage.
		"""
		bits = np.unpackbits(self._packed, axis=2, count=self._shape_zyx[2], bitorder="little")
		return bits.view(np.bool_)

	def get_xy_slice(self, z):
		"""Return one newly allocated XY bool slice at integer Z index."""
		z = self._check_axis_index(z, self._shape_zyx[0], "z")
		return np.unpackbits(self._packed[z], axis=1, count=self._shape_zyx[2], bitorder="little").view(np.bool_)

	def get_xz_slice(self, y):
		"""Return one newly allocated XZ bool slice with shape (Z, X)."""
		y = self._check_axis_index(y, self._shape_zyx[1], "y")
		return np.unpackbits(self._packed[:, y, :], axis=1, count=self._shape_zyx[2], bitorder="little").view(np.bool_)

	def get_yz_slice(self, x):
		"""Return one newly allocated YZ bool slice with shape (Z, Y)."""
		x = self._check_axis_index(x, self._shape_zyx[2], "x")
		return ((self._packed[:, :, x >> 3] >> np.uint8(x & 7)) & 1).astype(np.bool_)

	@staticmethod
	def _check_axis_index(index, size, axis):
		try:
			index = operator.index(index)
		except TypeError as error:
			raise TypeError(f"{axis} index must be an integer.") from error
		if index < 0 or index >= size:
			raise IndexError(f"{axis} index is outside the grid.")
		return index

	@staticmethod
	def _slice_bounds(value, size, name):
		if not isinstance(value, slice) or value.step not in (None, 1):
			raise ValueError(f"{name} must be a unit-step slice.")
		start = 0 if value.start is None else operator.index(value.start)
		stop = size if value.stop is None else operator.index(value.stop)
		if start < 0 or stop < start or stop > size:
			raise IndexError(f"{name} is outside the grid or has reversed bounds.")
		return start, stop

	def get_region(self, x_slice, y_slice, z_slice):
		"""Extract a bounded rectangular bool region using XYZ slices."""
		x0, x1 = self._slice_bounds(x_slice, self._shape_zyx[2], "x_slice")
		y0, y1 = self._slice_bounds(y_slice, self._shape_zyx[1], "y_slice")
		z0, z1 = self._slice_bounds(z_slice, self._shape_zyx[0], "z_slice")
		if x0 == x1 or y0 == y1 or z0 == z1:
			return np.empty((z1-z0, y1-y0, x1-x0), dtype=np.bool_)
		b0, b1 = x0 >> 3, (x1 + 7) >> 3
		bits = np.unpackbits(self._packed[z0:z1, y0:y1, b0:b1], axis=2, bitorder="little")
		return bits[:, :, (x0 & 7):(x0 & 7) + (x1-x0)].view(np.bool_)

	def set_region(self, x_slice, y_slice, z_slice, region):
		"""Replace a bounded rectangular region from a bool ZYX array."""
		x0, x1 = self._slice_bounds(x_slice, self._shape_zyx[2], "x_slice")
		y0, y1 = self._slice_bounds(y_slice, self._shape_zyx[1], "y_slice")
		z0, z1 = self._slice_bounds(z_slice, self._shape_zyx[0], "z_slice")
		array = np.asarray(region)
		if array.dtype != np.bool_ or array.shape != (z1-z0, y1-y0, x1-x0):
			raise ValueError("region must be a bool array matching the requested ZYX bounds.")
		if not array.size:
			return
		first_byte, bit_offset = x0 >> 3, x0 & 7
		packed = np.packbits(array, axis=2, bitorder="little")
		needed = (bit_offset + (x1-x0) + 7) >> 3
		aligned = np.zeros((z1-z0, y1-y0, needed), dtype=np.uint8)
		if bit_offset:
			aligned[..., :packed.shape[2]] |= packed << np.uint8(bit_offset)
			if needed > 1:
				aligned[..., 1:] |= packed[..., :needed-1] >> np.uint8(8-bit_offset)
		else:
			aligned[...] = packed
		last_bits = (bit_offset + x1 - x0) & 7
		for i in range(needed):
			mask = 0xFF
			if i == 0 and bit_offset:
				mask &= 0xFF ^ ((1 << bit_offset) - 1)
			if i == needed - 1 and last_bits:
				mask &= (1 << last_bits) - 1
			target = self._packed[z0:z1, y0:y1, first_byte+i]
			m = np.uint8(mask)
			target[...] = (target & ~m) | (aligned[..., i] & m)
		self._clear_padding()
		self._mark_data_modified()

	def fill(self, value):
		"""Set all voxels to a bool value and preserve row padding."""
		if not isinstance(value, (bool, np.bool_)):
			raise ValueError("value must be boolean.")
		self._packed.fill(0xFF if value else 0)
		self._clear_padding()
		self._mark_data_modified()

	def copy(self):
		"""Return an independent BinaryVolume with equal geometry and data."""
		return self.deep_copy()

	def _is_runtime_attribute(self, name):
		"""Skip renderer-owned arrays and handles before generic deep copying."""
		return super()._is_runtime_attribute(name) or name in self._COPY_RUNTIME_ATTRIBUTES

	@classmethod
	def _runtime_reset_value(cls, name):
		"""Initialize transient renderer state to detached-copy defaults."""
		if name == "_surface_context_watchers":
			return set()
		return super()._runtime_reset_value(name)

	def occupied_count(self):
		"""Count set bits in bounded chunks using NumPy's native bit counter."""
		flat = self._packed.reshape(-1)
		count = 0
		for start in range(0, flat.size, _COUNT_CHUNK_BYTES):
			counts = np.bitwise_count(flat[start:start + _COUNT_CHUNK_BYTES])
			count += int(counts.sum(dtype=np.uint64))
		return count

	def _after_deep_copy(self, clone):
		"""Clear copied hierarchy bounds because a detached copy has no children."""
		clone._dirty = True
		clone._cached_bb = None
		clone._cached_midpoint = None
		clone._surface_render_cache = None
		clone._surface_context_watchers = set()
		clone._surface_shared_indices = None
		clone._surface_shared_normals = None
		clone._surface_preparation_state = None

	def _boolean_inplace(self, other, operation):
		self._require_compatible(other)
		if operation == "union":
			np.bitwise_or(self._packed, other._packed, out=self._packed)
		elif operation == "intersection":
			np.bitwise_and(self._packed, other._packed, out=self._packed)
		elif operation == "difference":
			left = self._packed.reshape(-1)
			right = other._packed.reshape(-1)
			scratch = np.empty(min(_COUNT_CHUNK_BYTES, left.size), dtype=np.uint8)
			for start in range(0, left.size, _COUNT_CHUNK_BYTES):
				stop = min(start + _COUNT_CHUNK_BYTES, left.size)
				np.bitwise_not(right[start:stop], out=scratch[:stop-start])
				np.bitwise_and(left[start:stop], scratch[:stop-start], out=left[start:stop])
		elif operation == "xor":
			np.bitwise_xor(self._packed, other._packed, out=self._packed)
		else:
			raise ValueError(operation)
		self._clear_padding()
		self._mark_data_modified()
		return self

	def _boolean(self, other, operation):
		self._require_compatible(other)
		result = self.copy()
		return result._boolean_inplace(other, operation)

	def union(self, other):
		"""Return the packed union of compatible grids."""
		return self._boolean(other, "union")

	def union_inplace(self, other):
		"""Replace this mask with its packed union with ``other``."""
		return self._boolean_inplace(other, "union")

	def intersection(self, other):
		"""Return the packed intersection of compatible grids."""
		return self._boolean(other, "intersection")

	def intersection_inplace(self, other):
		"""Replace this mask with its packed intersection with ``other``."""
		return self._boolean_inplace(other, "intersection")

	def difference(self, other):
		"""Return this mask minus ``other`` on compatible grids."""
		return self._boolean(other, "difference")

	def difference_inplace(self, other):
		"""Replace this mask with this mask minus ``other``."""
		return self._boolean_inplace(other, "difference")

	def xor(self, other):
		"""Return the packed exclusive-or of compatible grids."""
		return self._boolean(other, "xor")

	def xor_inplace(self, other):
		"""Replace this mask with its packed exclusive-or with ``other``."""
		return self._boolean_inplace(other, "xor")

	def complement(self):
		"""Return a new mask containing the complement of this grid."""
		result = self.copy()
		return result.complement_inplace()

	def complement_inplace(self):
		"""Complement packed bytes in place and clear each row's padding bits."""
		np.bitwise_not(self._packed, out=self._packed)
		self._clear_padding()
		self._mark_data_modified()
		return self

	def _padding_is_zero(self):
		"""Internal invariant probe used by focused tests."""
		width = self._shape_zyx[2]
		return not self._row_bytes or not width % 8 or bool(
			not np.any(self._packed[..., -1] & np.uint8(0xFF ^ ((1 << (width % 8)) - 1))))

	def getLocalBB(self):
		"""Return full grid bounds in object space for scene hierarchy queries."""
		if self.voxel_count == 0:
			return False, None, None
		low, high = self.geometric_bounds()
		return True, list(low), list(high)
