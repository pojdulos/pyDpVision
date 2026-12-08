"""CPU-side view transformation mathematics for the ordinary scene view.

All matrices use float64 NumPy arrays, column vectors, and OpenGL clip-space
depth in [-1, 1]. A matrix named ``object_to_world`` maps object-local
coordinates to scene/world millimeters. The viewer's model-view composition is
``view @ viewer_transform @ millimeters_to_display @ object_to_world``.
"""

from dataclasses import dataclass

import numpy as np


_DISPLAY_MICROMETERS_PER_UNIT = {
	"nm": 0.001,
	"\u00b5m": 1.0,
	"mm": 1_000.0,
	"cm": 10_000.0,
	"m": 1_000_000.0,
}


def _finite_vector(value, shape, name):
	array = np.asarray(value, dtype=np.float64)
	if array.shape != shape or not np.isfinite(array).all():
		raise ValueError(f"{name} must be a finite array with shape {shape}")
	return array


def _matrix4(value, name, *, affine=False):
	array = np.asarray(value, dtype=np.float64)
	if array.shape != (4, 4) or not np.isfinite(array).all():
		raise ValueError(f"{name} must be a finite 4x4 matrix")
	if affine and not np.allclose(array[3], (0.0, 0.0, 0.0, 1.0), rtol=0.0, atol=1e-12):
		raise ValueError(f"{name} must be affine")
	return array


def look_at_matrix(eye, target, up):
	"""Map camera-input coordinates to eye coordinates with a right-handed basis.

	``eye``, ``target``, and ``up`` use the camera-input coordinate frame in
	viewer display units. Scene/world millimeters are a distinct source frame;
	scene points enter the camera-input frame through display scaling and the
	viewer transform. Camera arguments are already expressed in the camera-input
	frame and are not themselves transformed. Eye space looks down negative Z.
	Degenerate sight lines or parallel up vectors raise ``ValueError``; inputs
	are never repaired with fallback axes or modified.
	"""
	eye = _finite_vector(eye, (3,), "eye")
	target = _finite_vector(target, (3,), "target")
	up = _finite_vector(up, (3,), "up").copy()
	forward = target - eye
	forward_length = float(np.linalg.norm(forward))
	up_length = float(np.linalg.norm(up))
	if forward_length == 0.0 or not np.isfinite(forward_length):
		raise ValueError("eye and target must be different")
	if up_length == 0.0 or not np.isfinite(up_length):
		raise ValueError("up must be nonzero")
	forward /= forward_length
	up /= up_length
	side = np.cross(forward, up)
	side_length = float(np.linalg.norm(side))
	if not np.isfinite(side_length) or side_length <= 32.0 * np.finfo(np.float64).eps:
		raise ValueError("up must not be parallel to the viewing direction")
	side /= side_length
	corrected_up = np.cross(side, forward)
	view = np.eye(4, dtype=np.float64)
	view[:3, :3] = np.vstack((side, corrected_up, -forward))
	view[:3, 3] = -view[:3, :3] @ eye
	return view


def camera_basis(eye, target, up):
	"""Return camera right, corrected up, forward and backward in input space.

	The basis uses the same validation and orientation as ``look_at_matrix``.
	Each returned vector is detached from the input and from the view matrix.
	"""
	basis = look_at_matrix(eye, target, up)[:3, :3]
	return basis[0].copy(), basis[1].copy(), -basis[2].copy(), basis[2].copy()


def perspective_frustum_matrix(left, right, bottom, top, near, far):
	"""Return the OpenGL perspective matrix for an asymmetric frustum."""
	left, right, bottom, top, near, far = map(float, (left, right, bottom, top, near, far))
	if not np.isfinite((left, right, bottom, top, near, far)).all():
		raise ValueError("frustum parameters must be finite")
	if right <= left or top <= bottom or near <= 0.0 or far <= near:
		raise ValueError("frustum bounds and clipping planes are invalid")
	return np.array([
		[2.0 * near / (right - left), 0.0, (right + left) / (right - left), 0.0],
		[0.0, 2.0 * near / (top - bottom), (top + bottom) / (top - bottom), 0.0],
		[0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
		[0.0, 0.0, -1.0, 0.0],
	], dtype=np.float64)


def orthographic_projection_matrix(left, right, bottom, top, near, far):
	"""Return the OpenGL orthographic projection matrix."""
	left, right, bottom, top, near, far = map(float, (left, right, bottom, top, near, far))
	if not np.isfinite((left, right, bottom, top, near, far)).all():
		raise ValueError("orthographic bounds must be finite")
	if right <= left or top <= bottom or far <= near:
		raise ValueError("orthographic bounds and clipping planes are invalid")
	return np.array([
		[2.0 / (right - left), 0.0, 0.0, -(right + left) / (right - left)],
		[0.0, 2.0 / (top - bottom), 0.0, -(top + bottom) / (top - bottom)],
		[0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)],
		[0.0, 0.0, 0.0, 1.0],
	], dtype=np.float64)


def millimeters_to_display_scale(display_unit):
	"""Return the scalar mapping scene millimeters to the named viewer unit."""
	try:
		micrometers_per_unit = _DISPLAY_MICROMETERS_PER_UNIT[display_unit]
	except (KeyError, TypeError):
		raise ValueError(f"unsupported display unit: {display_unit!r}") from None
	return 1000.0 / micrometers_per_unit


def world_to_eye_matrix(view, viewer_transform, display_scale, object_to_world=None):
	"""Compose scene millimeters (or object-local coordinates) into eye space."""
	view = _matrix4(view, "view")
	viewer_transform = _matrix4(viewer_transform, "viewer_transform", affine=True)
	display_scale = float(display_scale)
	if not np.isfinite(display_scale) or display_scale <= 0.0:
		raise ValueError("display_scale must be finite and positive")
	scale = np.diag((display_scale, display_scale, display_scale, 1.0))
	result = view @ viewer_transform @ scale
	if object_to_world is not None:
		result = result @ _matrix4(object_to_world, "object_to_world", affine=True)
	return result


def world_to_clip_matrix(projection, view, viewer_transform, display_scale, object_to_world=None):
	"""Map scene/world millimeters or object-local coordinates to clip space."""
	return _matrix4(projection, "projection") @ world_to_eye_matrix(
		view, viewer_transform, display_scale, object_to_world)


def _affine(value, name="transform"):
	return _matrix4(value, name, affine=True)


def transform_points(transform, points):
	"""Apply an affine frame transform to one point or an ``(N, 3)`` batch."""
	transform = _affine(transform)
	points = np.asarray(points, dtype=np.float64)
	if points.shape == (3,):
		if not np.isfinite(points).all():
			raise ValueError("points must be finite")
		return transform[:3, :3] @ points + transform[:3, 3]
	if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
		raise ValueError("points must be a finite (3,) or (N, 3) array")
	return points @ transform[:3, :3].T + transform[:3, 3]


def transform_vectors(transform, vectors):
	"""Apply only the linear part of an affine frame transform to vectors."""
	transform = _affine(transform)
	vectors = np.asarray(vectors, dtype=np.float64)
	if vectors.shape == (3,):
		if not np.isfinite(vectors).all():
			raise ValueError("vectors must be finite")
		return transform[:3, :3] @ vectors
	if vectors.ndim != 2 or vectors.shape[1] != 3 or not np.isfinite(vectors).all():
		raise ValueError("vectors must be a finite (3,) or (N, 3) array")
	return vectors @ transform[:3, :3].T


def inverse_affine(transform):
	"""Invert a finite affine transform, explicitly rejecting singular frames."""
	transform = _affine(transform)
	try:
		inverse = np.linalg.inv(transform)
	except np.linalg.LinAlgError as error:
		raise ValueError("transform is singular") from error
	if not np.isfinite(inverse).all():
		raise ValueError("transform inverse is not finite")
	return inverse


@dataclass(frozen=True)
class ProjectionResult:
	"""Projection outputs; clip inclusion does not imply visibility or no occlusion."""
	screen: np.ndarray
	ndc: np.ndarray
	depth: np.ndarray
	valid: np.ndarray
	inside_clip: np.ndarray
	behind: np.ndarray
	zero_divisor: np.ndarray


@dataclass(frozen=True, eq=False)
class Segment3D:
	"""Finite oriented segment from ``start`` to ``end``.

	Zero-length segments are permitted as degenerate point segments; their
	``direction`` is the zero vector and they cannot be converted to a Ray3D.
	Coordinates are detached, finite float64 vectors exposed read-only.
	"""
	start: np.ndarray
	end: np.ndarray

	def __post_init__(self):
		start = _readonly_vector(self.start, "start")
		end = _readonly_vector(self.end, "end")
		with np.errstate(over="ignore", invalid="ignore"):
			direction = end - start
		if not np.isfinite(direction).all():
			raise ValueError("segment direction must be finite")
		object.__setattr__(self, "start", start)
		object.__setattr__(self, "end", end)

	@property
	def direction(self):
		return self.end - self.start


@dataclass(frozen=True, eq=False)
class Ray3D:
	"""Ray ``origin + t * direction``; direction stays unnormalized.

	Consequently ``t`` is not generally a physical distance. Affine transforms
	preserve the parameter when origins and directions are transformed without
	normalizing the direction. Coordinates are detached, finite float64 vectors
	exposed read-only. A zero direction is invalid. ``t_min`` must be finite and
	nonnegative; ``t_max`` must be finite or positive infinity, and the closed
	interval must be ordered. Directions are never normalized implicitly.
	"""
	origin: np.ndarray
	direction: np.ndarray
	t_min: float = 0.0
	t_max: float = np.inf

	def __post_init__(self):
		origin = _readonly_vector(self.origin, "origin")
		direction = _readonly_vector(self.direction, "direction")
		if not np.any(direction != 0.0):
			raise ValueError("direction must be nonzero")
		try:
			t_min = float(self.t_min)
			t_max = float(self.t_max)
		except (TypeError, ValueError, OverflowError) as error:
			raise ValueError("ray parameter bounds must be numeric") from error
		if not np.isfinite(t_min):
			raise ValueError("t_min must be finite")
		if t_min < 0.0:
			raise ValueError("t_min must be nonnegative for a ray")
		if not (np.isfinite(t_max) or np.isposinf(t_max)):
			raise ValueError("t_max must be finite or positive infinity")
		if t_min > t_max:
			raise ValueError("ray parameter interval must satisfy t_min <= t_max")
		object.__setattr__(self, "origin", origin)
		object.__setattr__(self, "direction", direction)
		object.__setattr__(self, "t_min", t_min)
		object.__setattr__(self, "t_max", t_max)


def _readonly_vector(value, name):
	"""Copy a finite numeric 3-vector onto immutable float64 backing storage."""
	try:
		array = np.asarray(value, dtype=np.float64)
	except (TypeError, ValueError, OverflowError) as error:
		raise ValueError(f"{name} must be a finite numeric coordinate vector") from error
	if array.shape != (3,) or not np.isfinite(array).all():
		raise ValueError(f"{name} must be a finite numeric vector with shape (3,)")
	# Immutable bytes backing prevents callers from re-enabling WRITEABLE.
	return np.frombuffer(np.array(array, dtype=np.float64, copy=True).tobytes(), dtype=np.float64)


def _readonly_matrix(value, name, *, affine=False):
	"""Copy a finite 4x4 matrix onto immutable float64 backing storage."""
	array = _matrix4(value, name, affine=affine)
	return np.frombuffer(np.array(array, dtype=np.float64, order="C", copy=True).tobytes(),
	                     dtype=np.float64).reshape((4, 4))


def _screen_geometry(snapshot):
	width, height = snapshot.logical_size
	fb_width, fb_height = snapshot.framebuffer_size
	x, y, vp_width, vp_height = snapshot.viewport
	if width <= 0 or height <= 0 or fb_width <= 0 or fb_height <= 0:
		raise ValueError("logical and framebuffer viewport sizes must be positive")
	if vp_width <= 0 or vp_height <= 0:
		raise ValueError("OpenGL viewport dimensions must be positive")
	return fb_width / width, fb_height / height, (x, y, vp_width, vp_height)


def project_points(snapshot, points, *, object_to_world=None):
	"""Project world-mm or object-local points to continuous Qt logical coordinates.

	Qt coordinates have top-left origin and framebuffer viewport coordinates have
	OpenGL's bottom-left origin. Coordinates describe pixel edges; integer pixel
	centers lie at ``n + 0.5``. ``inside_clip`` tests only the geometric clip volume,
	not visibility or occlusion.
	"""
	sx, sy, viewport = _screen_geometry(snapshot)
	points = np.asarray(points, dtype=np.float64)
	scalar = points.shape == (3,)
	if scalar:
		points = points.reshape(1, 3)
	if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
		raise ValueError("points must be a finite (3,) or (N, 3) array")
	with np.errstate(over="ignore", invalid="ignore"):
		clip_matrix = snapshot.world_to_clip(object_to_world)
	homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
	with np.errstate(over="ignore", invalid="ignore"):
		clip = homogeneous @ clip_matrix.T
	w = clip[:, 3]
	zero = w == 0.0
	valid = np.isfinite(clip).all(axis=1) & ~zero
	ndc = np.full((len(points), 3), np.nan, dtype=np.float64)
	with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
		ndc[valid] = clip[valid, :3] / w[valid, None]
	valid &= np.isfinite(ndc).all(axis=1)
	x, y, width, height = viewport
	with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
		fb_x = x + (ndc[:, 0] + 1.0) * width / 2.0
		fb_y = y + (ndc[:, 1] + 1.0) * height / 2.0
		screen = np.column_stack((fb_x / sx, (snapshot.framebuffer_size[1] - fb_y) / sy))
	valid &= np.isfinite(screen).all(axis=1)
	clip_tolerance = 64.0 * np.finfo(np.float64).eps
	inside_xy = np.all(np.abs(ndc[:, :2]) <= 1.0 + clip_tolerance, axis=1)
	inside_z = np.abs(ndc[:, 2]) <= 1.0 + clip_tolerance
	behind = (w <= 0.0) if snapshot.projection_mode == "perspective" else np.zeros(len(points), dtype=bool)
	inside = valid & inside_xy & inside_z & ~behind
	result = ProjectionResult(screen, ndc, ndc[:, 2].copy(), valid, inside, behind, zero)
	if not scalar:
		return result
	return ProjectionResult(*(getattr(result, name)[0] for name in (
		"screen", "ndc", "depth", "valid", "inside_clip", "behind", "zero_divisor")))


def unproject_points(snapshot, screen_points, depth, *, depth_mode="ndc", object_to_world=None):
	"""Unproject Qt logical coordinates at explicit NDC or window depth.

	Finite depth values outside NDC ``[-1, 1]`` or window-depth ``[0, 1]`` are
	permitted and extrapolate mathematically beyond the clip volume. Depth is not
	clamped, and extrapolation does not imply visibility or clip inclusion. Returns
	world-mm coordinates, or object-local coordinates when ``object_to_world`` is
	provided. A single inverse is computed for the complete batch.
	"""
	sx, sy, (x, y, width, height) = _screen_geometry(snapshot)
	screen_points = np.asarray(screen_points, dtype=np.float64)
	scalar = screen_points.shape == (2,)
	if scalar:
		screen_points = screen_points.reshape(1, 2)
	if screen_points.ndim != 2 or screen_points.shape[1] != 2 or not np.isfinite(screen_points).all():
		raise ValueError("screen_points must be a finite (2,) or (N, 2) array")
	depths = np.asarray(depth, dtype=np.float64)
	if depths.ndim == 0:
		depths = np.full(len(screen_points), float(depths))
	if depths.shape != (len(screen_points),) or not np.isfinite(depths).all():
		raise ValueError("depth must be finite scalar or one value per screen point")
	if depth_mode == "window":
		with np.errstate(over="ignore", invalid="ignore"):
			depths = 2.0 * depths - 1.0
	elif depth_mode != "ndc":
		raise ValueError("depth_mode must be 'ndc' or 'window'")
	with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
		fb_x = screen_points[:, 0] * sx
		fb_y = snapshot.framebuffer_size[1] - screen_points[:, 1] * sy
		ndc = np.column_stack((2.0 * (fb_x - x) / width - 1.0,
		                       2.0 * (fb_y - y) / height - 1.0, depths,
		                       np.ones(len(screen_points), dtype=np.float64)))
	if not np.isfinite(ndc).all():
		raise ValueError("screen coordinates or depth overflowed NDC conversion")
	try:
		with np.errstate(over="ignore", invalid="ignore"):
			world_to_clip = snapshot.world_to_clip()
		if not np.isfinite(world_to_clip).all():
			raise ValueError("view transformation is not finite")
		inverse = np.linalg.inv(world_to_clip)
	except np.linalg.LinAlgError as error:
		raise ValueError("view transformation is singular") from error
	if not np.isfinite(inverse).all():
		raise ValueError("view transformation inverse is not finite")
	with np.errstate(over="ignore", invalid="ignore"):
		world_h = ndc @ inverse.T
	w = world_h[:, 3]
	if not np.isfinite(world_h).all() or np.any(w == 0.0):
		raise ValueError("unprojected homogeneous coordinate is invalid")
	with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
		world = world_h[:, :3] / w[:, None]
	if not np.isfinite(world).all():
		raise ValueError("unprojected Cartesian coordinates are not finite")
	if object_to_world is not None:
		with np.errstate(over="ignore", invalid="ignore"):
			world = transform_points(inverse_affine(object_to_world), world)
		if not np.isfinite(world).all():
			raise ValueError("unprojected object-local coordinates are not finite")
	return world[0] if scalar else world


def unproject_segment(snapshot, screen_point):
	"""Return the finite near-to-far segment through one Qt logical screen point."""
	screen_point = np.asarray(screen_point, dtype=np.float64)
	if screen_point.shape != (2,):
		raise ValueError("screen_point must have shape (2,)")
	endpoints = unproject_points(snapshot, np.repeat(screen_point[None, :], 2, axis=0),
	                            np.array([-1.0, 1.0]))
	return Segment3D(endpoints[0], endpoints[1])


def segment_to_ray(segment, *, origin="near", finite=True):
	"""Convert near/far endpoints to a ray, defaulting to near-plane origin."""
	if not isinstance(segment, Segment3D):
		raise TypeError("segment must be Segment3D")
	if origin == "near":
		start, end = segment.start, segment.end
	elif origin == "far":
		start, end = segment.end, segment.start
	else:
		raise ValueError("origin must be 'near' or 'far'")
	return Ray3D(np.array(start, dtype=np.float64, copy=True), np.array(end - start, dtype=np.float64, copy=True),
	             0.0, 1.0 if finite else np.inf)


def transform_segment(transform, segment):
	"""Transform both endpoints of a segment between affine coordinate frames."""
	return Segment3D(transform_points(transform, segment.start), transform_points(transform, segment.end))


def transform_ray(transform, ray):
	"""Transform a ray without normalizing, preserving its parameter interval."""
	return Ray3D(transform_points(transform, ray.origin), transform_vectors(transform, ray.direction),
	             ray.t_min, ray.t_max)


@dataclass(frozen=True, eq=False)
class ViewTransformSnapshot:
	"""Detached matrices and viewport dimensions for one ordinary mono view.

	Matrices and sizes are copied on construction. Matrices are read-only. The
	logical widget size uses Qt screen coordinates; framebuffer size and viewport
	are in OpenGL pixels. ``view`` maps camera-input coordinates (the viewer
	display-unit frame) to eye space. Scene/world millimeters reach that frame
	through ``viewer_transform @ display_scale`` before ``view`` is applied.
	"""
	projection: np.ndarray
	view: np.ndarray
	viewer_transform: np.ndarray
	display_scale: float
	display_unit: str
	projection_mode: str
	logical_size: tuple
	framebuffer_size: tuple
	viewport: tuple
	framebuffer_size_source: str = "dpr_estimate"

	def __post_init__(self):
		for name in ("projection", "view", "viewer_transform"):
			value = _readonly_matrix(
				getattr(self, name), name, affine=name == "viewer_transform")
			object.__setattr__(self, name, value)
		if not np.isfinite(self.display_scale) or self.display_scale <= 0.0:
			raise ValueError("display_scale must be finite and positive")
		for name in ("logical_size", "framebuffer_size", "viewport"):
			object.__setattr__(self, name, tuple(int(value) for value in getattr(self, name)))
		if self.framebuffer_size_source not in ("dpr_estimate", "resizeGL"):
			raise ValueError("framebuffer_size_source must be 'dpr_estimate' or 'resizeGL'")

	def world_to_eye(self, object_to_world=None):
		"""Map scene/world millimeters or object-local coordinates into eye space."""
		return world_to_eye_matrix(self.view, self.viewer_transform, self.display_scale, object_to_world)

	def world_to_clip(self, object_to_world=None):
		"""Map scene/world millimeters or object-local coordinates into clip space."""
		return world_to_clip_matrix(
			self.projection, self.view, self.viewer_transform,
			self.display_scale, object_to_world)
