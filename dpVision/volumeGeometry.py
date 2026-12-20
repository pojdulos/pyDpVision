"""Immutable, storage-independent geometry values for sampled volumes.

Array axes are ZYX; geometric coordinates and affine indices are XYZ. All
physical coordinates are object-local millimeters and refer to sample centers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import operator
from typing import Optional, Union

import numpy as np

ORTHOGONALITY_TOLERANCE = 1e-10
RELATIVE_SINGULAR_VALUE_TOLERANCE = 1e-12
PARALLEL_NORMAL_TOLERANCE = 1e-10


class GeometryError(ValueError):
	"""Invalid or inconsistent geometry input."""


class UnsupportedGeometryError(GeometryError):
	"""A requested physical operation is undefined for this representation."""


class GeometryKind(str, Enum):
	G1 = "G1"  # orthogonal regular affine
	G2 = "G2"  # general regular nonsingular affine
	G3 = "G3"  # parallel, consistent in-plane geometry, irregular positions
	G4 = "G4"  # general per-slice geometry
	UNKNOWN = "unknown"
	INVALID = "invalid"
	INCOMPLETE = "incomplete"
	AMBIGUOUS = "ambiguous"


class GeometryProvenance(str, Enum):
	DECLARED = "declared"
	INFERRED = "inferred"
	ASSUMED = "assumed"


def _immutable_array(value, shape=None):
	"""Copy values into immutable bytes-backed float64 storage."""
	arr = np.array(value, dtype=np.float64, copy=True, order="C")
	if shape is not None and arr.shape != shape:
		raise GeometryError(f"expected shape {shape}, got {arr.shape}")
	if not np.all(np.isfinite(arr)):
		raise GeometryError("geometry values must be finite")
	return np.frombuffer(arr.tobytes(), dtype=np.float64).reshape(arr.shape)


def _array_storage(value, shape=None):
	"""Store only immutable bytes, never a publicly reachable ndarray object."""
	arr = np.array(value, dtype=np.float64, copy=True, order="C")
	if shape is not None and arr.shape != shape:
		raise GeometryError(f"expected shape {shape}, got {arr.shape}")
	if not np.all(np.isfinite(arr)):
		raise GeometryError("geometry values must be finite")
	return arr.tobytes()


class _ImmutableGeometryArrays:
	"""Rebuild each public ndarray from private immutable bytes on access."""
	_ARRAY_FIELDS = frozenset()

	def _stored_shape(self, name, storage):
		raise NotImplementedError

	def __getattribute__(self, name):
		value = object.__getattribute__(self, name)
		array_fields = type(self)._ARRAY_FIELDS
		if name in array_fields and isinstance(value, bytes):
			shape = object.__getattribute__(self, "_stored_shape")(name, value)
			return np.frombuffer(value, dtype=np.float64).reshape(shape)
		return value

	def __copy__(self):
		return self

	def __deepcopy__(self, memo):
		memo[id(self)] = self
		return self

	def __reduce_ex__(self, protocol):
		raise TypeError("geometry values do not support pickle serialization")


def _integer(value, name):
	if isinstance(value, (bool, np.bool_)):
		raise GeometryError(f"{name} must be an integer")
	try:
		return operator.index(value)
	except TypeError as exc:
		raise GeometryError(f"{name} must be an integer") from exc


def _finite_input(value, name):
	a = np.asarray(value, dtype=np.float64)
	if not np.all(np.isfinite(a)):
		raise GeometryError(f"{name} must contain only finite values")
	return a


def _nonnegative_tolerance(value, name):
	try:
		value = float(value)
	except (TypeError, ValueError) as exc:
		raise GeometryError(f"{name} must be finite and nonnegative") from exc
	if not math.isfinite(value) or value < 0:
		raise GeometryError(f"{name} must be finite and nonnegative")
	return value


def _validate_metadata(frame_of_reference, coordinate_convention):
	if frame_of_reference is not None and (not isinstance(frame_of_reference, str) or not frame_of_reference):
		raise GeometryError("frame_of_reference must be a nonempty string or None")
	if not isinstance(coordinate_convention, str) or not coordinate_convention:
		raise GeometryError("coordinate_convention must be a nonempty string")


def _provenance(value):
	try:
		return GeometryProvenance(value)
	except (TypeError, ValueError) as exc:
		raise GeometryError("provenance must be declared, inferred or assumed") from exc


def _shape3(shape):
	if isinstance(shape, (str, bytes)):
		raise GeometryError("shape_zyx must contain three nonnegative integers")
	try:
		out = tuple(_integer(v, "shape_zyx dimension") for v in shape)
	except Exception as exc:
		raise GeometryError("shape_zyx must contain three nonnegative integers") from exc
	if len(out) != 3 or any(v < 0 for v in out):
		raise GeometryError("shape_zyx must contain three nonnegative integers")
	return out


def _validate_matrix(matrix):
	_validate_full_column_rank(matrix, "matrix")


def _validate_full_column_rank(matrix, name):
	"""Require every mapped coordinate axis to pass the shared relative SVD limit."""
	singular = np.linalg.svd(matrix, compute_uv=False)
	if singular.shape[-1] == 0 or np.any(
			singular[..., -1] <= RELATIVE_SINGULAR_VALUE_TOLERANCE * singular[..., 0]):
		raise GeometryError(f"{name} is singular or numerically ill-conditioned (relative threshold 1e-12)")


def _thickness(value, n):
	if value is None:
		return None
	a = np.asarray(value, dtype=np.float64)
	if a.ndim == 0:
		a = np.full(n, float(a))
	if a.shape != (n,) or not np.all(np.isfinite(a)) or np.any(a < 0):
		raise GeometryError("slice thickness must be a nonnegative scalar or one value per slice")
	return _immutable_array(a)


def _corners(lows, highs):
	return np.array([np.array([i, j, k], dtype=np.float64)
	                 for i in lows[0:1] + highs[0:1]
	                 for j in lows[1:2] + highs[1:2]
	                 for k in lows[2:3] + highs[2:3]], dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class SliceGeometry(_ImmutableGeometryArrays):
	"""Immutable geometry of one 2D sample lattice."""
	origin_xyz: np.ndarray
	step_x_xyz: np.ndarray
	step_y_xyz: np.ndarray
	shape_yx: tuple[int, int]
	acquisition_thickness_mm: Optional[float] = None
	frame_of_reference: Optional[str] = None
	coordinate_convention: str = "object-local-mm"
	_ARRAY_FIELDS = frozenset(("origin_xyz", "step_x_xyz", "step_y_xyz"))

	def _stored_shape(self, name, storage):
		return (3,)

	def __post_init__(self):
		object.__setattr__(self, "origin_xyz", _array_storage(self.origin_xyz, (3,)))
		object.__setattr__(self, "step_x_xyz", _array_storage(self.step_x_xyz, (3,)))
		object.__setattr__(self, "step_y_xyz", _array_storage(self.step_y_xyz, (3,)))
		if isinstance(self.shape_yx, (str, bytes)):
			raise GeometryError("shape_yx must contain two nonnegative integers")
		try:
			shape = tuple(_integer(v, "shape_yx dimension") for v in self.shape_yx)
		except Exception as exc:
			raise GeometryError("shape_yx must contain two nonnegative integers") from exc
		if len(shape) != 2 or any(v < 0 for v in shape):
			raise GeometryError("shape_yx must contain two nonnegative dimensions")
		object.__setattr__(self, "shape_yx", shape)
		_validate_metadata(self.frame_of_reference, self.coordinate_convention)
		_validate_full_column_rank(np.stack((self.step_x_xyz, self.step_y_xyz), axis=1), "slice in-plane matrix")
		t = self.acquisition_thickness_mm
		if t is not None and (not math.isfinite(float(t)) or t < 0):
			raise GeometryError("acquisition thickness must be finite and nonnegative")
		if t is not None: object.__setattr__(self, "acquisition_thickness_mm", float(t))

	@property
	def normal(self):
		v = np.cross(self.step_x_xyz, self.step_y_xyz)
		n = np.linalg.norm(v)
		if n == 0:
			raise GeometryError("slice in-plane steps are degenerate")
		return _immutable_array(v / n)

	def slice_index_to_local(self, ij):
		a = _finite_input(ij, "slice indices")
		if a.shape[-1:] != (2,):
			raise GeometryError("slice indices must have final dimension 2 (XY)")
		return a @ np.stack((self.step_x_xyz, self.step_y_xyz)) + self.origin_xyz

	def local_to_slice_index(self, points, *, tolerance_mm=1e-8):
		tolerance_mm = _nonnegative_tolerance(tolerance_mm, "tolerance_mm")
		p = _finite_input(points, "points")
		if p.shape[-1:] != (3,):
			raise GeometryError("points must have final dimension 3")
		b = np.stack((self.step_x_xyz, self.step_y_xyz), axis=1)
		uv, _, _, _ = np.linalg.lstsq(b, (p - self.origin_xyz).reshape(-1, 3).T, rcond=None)
		reconstructed = (b @ uv).T.reshape(p.shape) + self.origin_xyz
		if np.any(np.linalg.norm(p - reconstructed, axis=-1) > tolerance_mm):
			raise GeometryError("point is off the slice plane")
		return uv.T.reshape(p.shape[:-1] + (2,))


@dataclass(frozen=True, slots=True, eq=False)
class RegularGridGeometry(_ImmutableGeometryArrays):
	"""Regular G1/G2 affine grid; matrix columns are physical XYZ step vectors."""
	shape_zyx: tuple[int, int, int]
	origin_xyz: np.ndarray
	matrix_xyz: np.ndarray
	acquisition_slice_thickness_mm: object = None
	frame_of_reference: Optional[str] = None
	coordinate_convention: str = "object-local-mm"
	provenance: GeometryProvenance = GeometryProvenance.DECLARED
	_ARRAY_FIELDS = frozenset(("origin_xyz", "matrix_xyz", "acquisition_slice_thickness_mm"))

	def _stored_shape(self, name, storage):
		if name == "origin_xyz": return (3,)
		if name == "matrix_xyz": return (3, 3)
		return (self.shape_zyx[0],)

	def __post_init__(self):
		object.__setattr__(self, "shape_zyx", _shape3(self.shape_zyx))
		_validate_metadata(self.frame_of_reference, self.coordinate_convention)
		o = _array_storage(self.origin_xyz, (3,))
		a_array = _immutable_array(self.matrix_xyz, (3, 3))
		_validate_matrix(a_array)
		a = a_array.tobytes()
		object.__setattr__(self, "origin_xyz", o)
		object.__setattr__(self, "matrix_xyz", a)
		thickness = _thickness(self.acquisition_slice_thickness_mm, self.shape_zyx[0])
		object.__setattr__(self, "acquisition_slice_thickness_mm", None if thickness is None else thickness.tobytes())
		object.__setattr__(self, "provenance", _provenance(self.provenance))

	@property
	def inverse_matrix_xyz(self): return _immutable_array(np.linalg.inv(self.matrix_xyz))
	@property
	def metric(self): return _immutable_array(self.matrix_xyz.T @ self.matrix_xyz)
	@property
	def cell_volume(self): return abs(float(np.linalg.det(self.matrix_xyz)))
	@property
	def slice_normal(self):
		v = np.cross(self.matrix_xyz[:, 0], self.matrix_xyz[:, 1]); return _immutable_array(v / np.linalg.norm(v))
	@property
	def perpendicular_slice_separation(self): return abs(float(self.matrix_xyz[:, 2] @ self.slice_normal))
	@property
	def step_lengths(self): return _immutable_array(np.linalg.norm(self.matrix_xyz, axis=0))
	@property
	def affine_4x4(self):
		m = np.eye(4); m[:3, :3] = self.matrix_xyz; m[:3, 3] = self.origin_xyz; return _immutable_array(m)
	@property
	def kind(self):
		a = self.matrix_xyz; gram = a.T @ a; d = np.sqrt(np.diag(gram)); normalized = gram / np.outer(d, d)
		return GeometryKind.G1 if np.max(np.abs(normalized - np.eye(3))) <= ORTHOGONALITY_TOLERANCE else GeometryKind.G2

	def index_to_local(self, indices_xyz):
		i = _finite_input(indices_xyz, "indices_xyz")
		if i.shape[-1:] != (3,): raise GeometryError("indices must have final dimension 3 (XYZ)")
		return i @ self.matrix_xyz.T + self.origin_xyz

	def local_to_index(self, points_xyz):
		p = _finite_input(points_xyz, "points_xyz")
		if p.shape[-1:] != (3,): raise GeometryError("points must have final dimension 3")
		return (p - self.origin_xyz) @ self.inverse_matrix_xyz.T

	def transform_gradient(self, gradient_xyz):
		g = _finite_input(gradient_xyz, "gradient_xyz")
		if g.shape[-1:] != (3,): raise GeometryError("gradient components must be in XYZ index order")
		return g @ self.inverse_matrix_xyz

	@property
	def sample_corners(self):
		if any(n == 0 for n in self.shape_zyx): return _immutable_array(np.empty((0, 3)))
		return _immutable_array(self.index_to_local(_corners(
			[0, 0, 0], [self.shape_zyx[2]-1, self.shape_zyx[1]-1, self.shape_zyx[0]-1])))

	@property
	def cell_corners(self):
		if any(n == 0 for n in self.shape_zyx): return _immutable_array(np.empty((0, 3)))
		return _immutable_array(self.index_to_local(_corners(
			[-.5, -.5, -.5], [self.shape_zyx[2]-.5, self.shape_zyx[1]-.5, self.shape_zyx[0]-.5])))

	@property
	def sample_bounds(self): return _bounds(self.sample_corners)
	@property
	def cell_bounds(self): return _bounds(self.cell_corners)

	@property
	def acquisition_bounds(self):
		if self.acquisition_slice_thickness_mm is None or any(n == 0 for n in self.shape_zyx): return None
		corners = []
		for k, thickness in enumerate(self.acquisition_slice_thickness_mm):
			base = self.origin_xyz + self.matrix_xyz[:, 2] * k
			s = SliceGeometry(base, self.matrix_xyz[:, 0], self.matrix_xyz[:, 1], self.shape_zyx[1:], float(thickness))
			for i in (-.5, self.shape_zyx[2]-.5):
				for j in (-.5, self.shape_zyx[1]-.5):
					for z in (-.5, .5): corners.append(base + i*self.matrix_xyz[:,0] + j*self.matrix_xyz[:,1] + z*float(thickness)*s.normal)
		return _bounds(_immutable_array(corners))

	def slice_geometry(self, k):
		k = _integer(k, "slice index")
		if not 0 <= k < self.shape_zyx[0]: raise IndexError(k)
		t = None if self.acquisition_slice_thickness_mm is None else float(self.acquisition_slice_thickness_mm[k])
		return SliceGeometry(self.origin_xyz + self.matrix_xyz[:, 2]*k, self.matrix_xyz[:,0], self.matrix_xyz[:,1],
			(self.shape_zyx[1], self.shape_zyx[2]), t, self.frame_of_reference, self.coordinate_convention)


def _bounds(corners):
	if corners is None or len(corners) == 0: return None
	return _immutable_array(np.stack((np.min(corners, axis=0), np.max(corners, axis=0))))


@dataclass(frozen=True, slots=True, eq=False)
class SliceStackGeometry(_ImmutableGeometryArrays):
	"""Per-slice planar lattices; deliberately defines no 3D inverse mapping."""
	shape_zyx: tuple[int, int, int]
	origins_xyz: np.ndarray
	step_x_xyz: np.ndarray
	step_y_xyz: np.ndarray
	acquisition_slice_thickness_mm: object = None
	frame_of_reference: Optional[str] = None
	coordinate_convention: str = "object-local-mm"
	provenance: GeometryProvenance = GeometryProvenance.DECLARED
	_ARRAY_FIELDS = frozenset(("origins_xyz", "step_x_xyz", "step_y_xyz", "acquisition_slice_thickness_mm"))

	def _stored_shape(self, name, storage):
		n = self.shape_zyx[0]
		if name == "origins_xyz": return (n, 3)
		if name == "acquisition_slice_thickness_mm": return (n,)
		if len(storage) == 0: return (0, 3)
		return (3,) if len(storage) == 3 * 8 else (n, 3)

	def __post_init__(self):
		shape = _shape3(self.shape_zyx); n = shape[0]
		object.__setattr__(self, "shape_zyx", shape)
		_validate_metadata(self.frame_of_reference, self.coordinate_convention)
		for name, expected in (("origins_xyz", (n, 3)), ("step_x_xyz", (3,)), ("step_y_xyz", (3,))):
			v = np.asarray(getattr(self, name), dtype=np.float64)
			valid = v.shape == expected if name == "origins_xyz" else v.shape in ((3,), (n, 3))
			if not valid: raise GeometryError(f"{name} has invalid shape")
			object.__setattr__(self, name, _array_storage(v))
		sx = self._steps("step_x_xyz"); sy = self._steps("step_y_xyz")
		_validate_full_column_rank(np.stack((sx, sy), axis=2), "slice in-plane matrix")
		thickness = _thickness(self.acquisition_slice_thickness_mm, n)
		object.__setattr__(self, "acquisition_slice_thickness_mm", None if thickness is None else thickness.tobytes())
		object.__setattr__(self, "provenance", _provenance(self.provenance))

	def _steps(self, name):
		v = getattr(self, name); return v if v.ndim == 2 else np.broadcast_to(v, (self.shape_zyx[0], 3))

	def slice_geometry(self, k):
		k = _integer(k, "slice index")
		if not 0 <= k < self.shape_zyx[0]: raise IndexError(k)
		t = None if self.acquisition_slice_thickness_mm is None else float(self.acquisition_slice_thickness_mm[k])
		return SliceGeometry(self.origins_xyz[k], self._steps("step_x_xyz")[k], self._steps("step_y_xyz")[k],
			(self.shape_zyx[1], self.shape_zyx[2]), t, self.frame_of_reference, self.coordinate_convention)

	@property
	def sample_corners(self):
		if any(n == 0 for n in self.shape_zyx): return _immutable_array(np.empty((0, 3)))
		out = []
		for k in range(self.shape_zyx[0]):
			s = self.slice_geometry(k)
			for i in (0, self.shape_zyx[2]-1):
				for j in (0, self.shape_zyx[1]-1): out.append(s.origin_xyz+i*s.step_x_xyz+j*s.step_y_xyz)
		return _immutable_array(out)
	@property
	def sample_bounds(self): return _bounds(self.sample_corners)
	@property
	def cell_corners(self): raise UnsupportedGeometryError("a slice stack has no global 3D cell model")
	@property
	def cell_bounds(self): raise UnsupportedGeometryError("a slice stack has no global 3D cell model")
	@property
	def acquisition_bounds(self):
		if self.acquisition_slice_thickness_mm is None or any(n == 0 for n in self.shape_zyx): return None
		out = []
		for k in range(self.shape_zyx[0]):
			s = self.slice_geometry(k); t = float(self.acquisition_slice_thickness_mm[k]); n = s.normal
			for i in (-.5, self.shape_zyx[2]-.5):
				for j in (-.5, self.shape_zyx[1]-.5):
					for z in (-.5, .5): out.append(s.origin_xyz+i*s.step_x_xyz+j*s.step_y_xyz+z*t*n)
		return _bounds(_immutable_array(out))


VolumeGeometry = Union[RegularGridGeometry, SliceStackGeometry]


@dataclass(frozen=True, slots=True)
class SliceStackClassification:
	kind: GeometryKind
	max_position_residual_mm: Optional[float]
	rms_position_residual_mm: Optional[float]
	max_inplane_corner_displacement_mm: Optional[float]
	position_tolerance_mm: float
	inplane_tolerance_mm: float
	reason: str
	candidate: Optional[RegularGridGeometry] = None
	parallel_normal_tolerance: float = PARALLEL_NORMAL_TOLERANCE
	orthogonality_tolerance: float = ORTHOGONALITY_TOLERANCE
	relative_singular_value_tolerance: float = RELATIVE_SINGULAR_VALUE_TOLERANCE
	max_fitted_sample_corner_displacement_mm: Optional[float] = None
	max_fitted_position_residual_mm: Optional[float] = None


def classify_slice_stack(stack: Optional[SliceStackGeometry], *, position_tolerance_mm=1e-8,
		inplane_tolerance_mm=1e-8) -> SliceStackClassification:
	"""Classify every source layer without sorting or replacing it with a fit.

	Positions use centered least squares over all slices; the first difference
	sequence must be strictly monotone along the fitted plane normal.
	"""
	position_tolerance_mm = _nonnegative_tolerance(position_tolerance_mm, "position_tolerance_mm")
	inplane_tolerance_mm = _nonnegative_tolerance(inplane_tolerance_mm, "inplane_tolerance_mm")
	if stack is None:
		return SliceStackClassification(GeometryKind.UNKNOWN, None, None, None, position_tolerance_mm, inplane_tolerance_mm, "no slice geometry was supplied")
	if not isinstance(stack, SliceStackGeometry): raise TypeError("stack must be SliceStackGeometry or None")
	n = stack.shape_zyx[0]
	if n == 0: return SliceStackClassification(GeometryKind.INCOMPLETE, None, None, None, position_tolerance_mm, inplane_tolerance_mm, "empty stack")
	if n == 1: return SliceStackClassification(GeometryKind.INCOMPLETE, None, None, None, position_tolerance_mm, inplane_tolerance_mm, "one slice does not determine a 3D step")
	x = np.arange(n, dtype=np.float64); xc = x - x.mean(); p = stack.origins_xyz
	# Anchor coordinates before centering so a large global translation does
	# not dominate the least-squares sums or residual subtraction.
	anchor = p[0]; offsets = p - anchor; center_offset = offsets.mean(axis=0)
	step = xc @ offsets / (xc @ xc); origin = anchor + center_offset - step*x.mean()
	res = offsets - (center_offset + xc[:,None]*step); norms = np.linalg.norm(res, axis=1)
	# Rounding the absolute origin and step can increase the actual residual from
	# the centered least-squares residual, so retain and check both quantities.
	position_displacements = np.array([(p[k] - origin) - k*step for k in range(n)])
	max_candidate_position = float(np.max(np.linalg.norm(position_displacements, axis=1)))
	sx, sy = stack._steps("step_x_xyz"), stack._steps("step_y_xyz")
	normals = np.cross(sx, sy)
	normals /= np.linalg.norm(normals, axis=1)[:, None]
	ref_normal = normals[0]
	maxres = float(norms.max()); rms = float(np.sqrt(np.mean(norms**2)))
	# Do not average slice normals: opposing orientations can cancel even though
	# every independently specified plane is valid. Without a common oriented
	# normal the stack is G4 and no global ordering test applies.
	common_orientation = max(np.linalg.norm(normals[k] - ref_normal) for k in range(n)) <= PARALLEL_NORMAL_TOLERANCE
	refx, refy = sx[0], sy[0]; corner_disp = []
	# Compare centered full-cell footprint corners as well as step vectors. This
	# detects changed sampling when X or Y contains one sample.
	for k in range(n):
		for i in (-.5, stack.shape_zyx[2]-.5):
			for j in (-.5, stack.shape_zyx[1]-.5):
				corner_disp.append(np.linalg.norm(i*(sx[k]-refx)+j*(sy[k]-refy)))
	max_corner = float(max(corner_disp, default=0.))
	inplane_same = max_corner <= inplane_tolerance_mm
	# Evaluate actual source sample centers against the fitted affine using
	# differences of coefficients, avoiding subtraction of two large world
	# points after each has been independently transformed.
	fit_matrix = np.column_stack((refx, refy, step))
	fit_corner_displacements = []
	if stack.shape_zyx[1] > 0 and stack.shape_zyx[2] > 0:
		for k in range(n):
			delta_origin = (p[k] - origin) - k * fit_matrix[:, 2]
			for i in (0., float(stack.shape_zyx[2]-1)):
				for j in (0., float(stack.shape_zyx[1]-1)):
					delta = delta_origin + i*(sx[k]-fit_matrix[:,0]) + j*(sy[k]-fit_matrix[:,1])
					fit_corner_displacements.append(float(np.linalg.norm(delta)))
	max_fitted_corner = max(fit_corner_displacements, default=None)
	if not common_orientation or not inplane_same:
		reason = "slice planes do not share one consistently oriented normal" if not common_orientation else "in-plane step geometry varies across slices"
		return SliceStackClassification(GeometryKind.G4, maxres, rms, max_corner, position_tolerance_mm,
			inplane_tolerance_mm, reason,
			max_fitted_sample_corner_displacement_mm=max_fitted_corner,
			max_fitted_position_residual_mm=max_candidate_position)
	projection = np.diff(p, axis=0) @ ref_normal
	if np.any(projection == 0) or not (np.all(projection > 0) or np.all(projection < 0)):
		return SliceStackClassification(GeometryKind.AMBIGUOUS, maxres, rms, max_corner, position_tolerance_mm,
			inplane_tolerance_mm, "duplicate or nonmonotonic slice positions",
			max_fitted_sample_corner_displacement_mm=max_fitted_corner,
			max_fitted_position_residual_mm=max_candidate_position)
	if inplane_same and maxres <= position_tolerance_mm and max_candidate_position <= position_tolerance_mm:
		try:
			candidate = RegularGridGeometry(stack.shape_zyx, origin, fit_matrix, stack.acquisition_slice_thickness_mm,
				stack.frame_of_reference, stack.coordinate_convention, GeometryProvenance.INFERRED)
		except GeometryError:
			return SliceStackClassification(GeometryKind.INVALID, maxres, rms, max_corner, position_tolerance_mm,
				inplane_tolerance_mm, "fitted regular matrix is singular", max_fitted_sample_corner_displacement_mm=max_fitted_corner,
				max_fitted_position_residual_mm=max_candidate_position)
		# Recompute the combined displacement from the actual returned affine.
		actual_corner_displacements = []
		actual_position_displacements = []
		for k in range(n):
			delta_origin = (p[k] - candidate.origin_xyz) - k*candidate.matrix_xyz[:,2]
			actual_position_displacements.append(float(np.linalg.norm(delta_origin)))
			if stack.shape_zyx[1] > 0 and stack.shape_zyx[2] > 0:
				for i in (0., float(stack.shape_zyx[2]-1)):
					for j in (0., float(stack.shape_zyx[1]-1)):
						delta = delta_origin + i*(sx[k]-candidate.matrix_xyz[:,0]) + j*(sy[k]-candidate.matrix_xyz[:,1])
						actual_corner_displacements.append(float(np.linalg.norm(delta)))
		max_fitted_corner = max(actual_corner_displacements, default=None)
		max_candidate_position = max(actual_position_displacements, default=max_candidate_position)
		return SliceStackClassification(candidate.kind, maxres, rms, max_corner, position_tolerance_mm,
			inplane_tolerance_mm, "all layers fit one regular affine within explicit tolerances", candidate,
			max_fitted_sample_corner_displacement_mm=max_fitted_corner,
			max_fitted_position_residual_mm=max_candidate_position)
	return SliceStackClassification(GeometryKind.G3, maxres, rms, max_corner, position_tolerance_mm,
		inplane_tolerance_mm, "consistent parallel in-plane geometry with irregular layer positions",
		max_fitted_sample_corner_displacement_mm=max_fitted_corner,
		max_fitted_position_residual_mm=max_candidate_position)


def grids_congruent(first: RegularGridGeometry, second: RegularGridGeometry, *, tolerance_mm=1e-6) -> bool:
	"""Compare equal-shaped regular grids by all corresponding sample centers.

	Unknown frame identity does not prove cross-dataset registration; this helper
	compares coordinates only and deliberately does not infer frame identity.
	"""
	if not isinstance(first, RegularGridGeometry) or not isinstance(second, RegularGridGeometry):
		raise TypeError("grids_congruent requires two RegularGridGeometry values")
	tolerance_mm = _nonnegative_tolerance(tolerance_mm, "tolerance_mm")
	if first.shape_zyx != second.shape_zyx: return False
	if any(n == 0 for n in first.shape_zyx): return True
	# Affine coordinate differences are affine over the index box, so testing
	# all eight extreme sample centers bounds the discrepancy everywhere.
	i = _corners([0.,0.,0.], [first.shape_zyx[2]-1., first.shape_zyx[1]-1., first.shape_zyx[0]-1.])
	# Subtract affine coefficients before evaluation to avoid cancellation from
	# separately adding large, nearly equal translations at each corner.
	delta_origin = first.origin_xyz - second.origin_xyz
	delta_matrix = first.matrix_xyz - second.matrix_xyz
	delta = i @ delta_matrix.T + delta_origin
	return bool(np.max(np.linalg.norm(delta, axis=1)) <= tolerance_mm)


def compose_intrinsic_affine(geometry: RegularGridGeometry, scene_transform) -> np.ndarray:
	"""Compose local geometry with an explicit scene affine (scene @ intrinsic).

	Directions transformed through this matrix are not normalized; this preserves
	a ray parameter that represents physical distance in the scene frame.
	"""
	if not isinstance(geometry, RegularGridGeometry): raise TypeError("geometry must be a regular grid")
	h = np.asarray(scene_transform, dtype=np.float64)
	if h.shape != (4, 4) or not np.all(np.isfinite(h)) or not np.array_equal(h[3], [0.,0.,0.,1.]):
		raise GeometryError("scene_transform must be a finite affine 4x4 matrix")
	singular = np.linalg.svd(h[:3,:3], compute_uv=False)
	if singular[-1] <= RELATIVE_SINGULAR_VALUE_TOLERANCE * singular[0]:
		raise GeometryError("scene_transform must have a nonsingular linear part")
	return _immutable_array(h @ geometry.affine_4x4)
