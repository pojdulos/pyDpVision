"""Shared, renderer-independent query and result contracts for object picking."""

from dataclasses import dataclass

import numpy as np

from .view_transform import (
	Ray3D,
	Segment3D,
	ViewTransformSnapshot,
	inverse_affine,
	segment_to_ray,
	transform_ray,
	unproject_segment,
)


def _readonly_vector(value, shape, name):
	try:
		array = np.asarray(value, dtype=np.float64)
	except (TypeError, ValueError, OverflowError) as error:
		raise ValueError(f"{name} must be a finite numeric coordinate") from error
	if array.shape != shape or not np.isfinite(array).all():
		raise ValueError(f"{name} must be finite with shape {shape}")
	return np.frombuffer(np.array(array, dtype=np.float64, copy=True).tobytes(), dtype=np.float64)


def _detached_snapshot(snapshot):
	if not isinstance(snapshot, ViewTransformSnapshot):
		raise TypeError("snapshot must be a ViewTransformSnapshot")
	return ViewTransformSnapshot(
		snapshot.projection, snapshot.view, snapshot.viewer_transform,
		snapshot.display_scale, snapshot.display_unit, snapshot.projection_mode,
		snapshot.logical_size, snapshot.framebuffer_size, snapshot.viewport,
		snapshot.framebuffer_size_source)


@dataclass(frozen=True, eq=False, init=False)
class PickingContext:
	"""A screen query and its consistent finite world-space geometry.

	Construct with a detached view snapshot, Qt logical ``(x, y)`` position,
	and nonnegative logical-pixel tolerance. World coordinates and segment
	positions are scene millimeters. The ray uses the near segment endpoint as
	origin, retains ``t`` in ``[0, 1]`` across the near-to-far clip interval,
	and is not normalized. Thus ``t`` is dimensionless here, not distance.
	"""
	snapshot: ViewTransformSnapshot
	screen_position: np.ndarray
	segment: Segment3D
	ray: Ray3D
	tolerance_pixels: float

	def __init__(self, snapshot, screen_position, tolerance_pixels=5.0):
		snapshot = _detached_snapshot(snapshot)
		screen_position = _readonly_vector(screen_position, (2,), "screen_position")
		try:
			tolerance_pixels = float(tolerance_pixels)
		except (TypeError, ValueError, OverflowError) as error:
			raise ValueError("tolerance_pixels must be finite and nonnegative") from error
		if not np.isfinite(tolerance_pixels) or tolerance_pixels < 0.0:
			raise ValueError("tolerance_pixels must be finite and nonnegative")
		segment = unproject_segment(snapshot, screen_position)
		ray = segment_to_ray(segment)
		object.__setattr__(self, "snapshot", snapshot)
		object.__setattr__(self, "screen_position", screen_position)
		object.__setattr__(self, "segment", segment)
		object.__setattr__(self, "ray", ray)
		object.__setattr__(self, "tolerance_pixels", tolerance_pixels)

	def local_ray(self, object_to_world):
		"""Return this query in object-local coordinates without changing ``t``."""
		return transform_ray(inverse_affine(object_to_world), self.ray)


@dataclass(frozen=True, eq=False)
class PickHit:
	"""One object-reported hit in world millimeters and logical screen pixels.

	``element_type`` is an extensible, nonempty string identifier; ``element_id``
	and ``metadata`` are optional and intentionally open-ended. ``ray_parameter``
	may be omitted. When present it denotes an exact intersection parameter on
	the context ray (the producer must ensure it lies in that ray's interval).
	For screen-proximity hits that are off-ray, omit it; the hit position remains
	the chosen world-space representative and is not asserted to lie on the ray.
	"""
	object: object
	position: np.ndarray
	element_type: str
	element_id: object = None
	screen_distance: float = 0.0
	ray_parameter: float = None
	metadata: object = None

	def __post_init__(self):
		position = _readonly_vector(self.position, (3,), "position")
		if not isinstance(self.element_type, str) or not self.element_type.strip():
			raise ValueError("element_type must be a nonempty string")
		try:
			screen_distance = float(self.screen_distance)
		except (TypeError, ValueError, OverflowError) as error:
			raise ValueError("screen_distance must be finite and nonnegative") from error
		if not np.isfinite(screen_distance) or screen_distance < 0.0:
			raise ValueError("screen_distance must be finite and nonnegative")
		ray_parameter = self.ray_parameter
		if ray_parameter is not None:
			try:
				ray_parameter = float(ray_parameter)
			except (TypeError, ValueError, OverflowError) as error:
				raise ValueError("ray_parameter must be finite and nonnegative") from error
			if not np.isfinite(ray_parameter) or ray_parameter < 0.0:
				raise ValueError("ray_parameter must be finite and nonnegative")
		object.__setattr__(self, "position", position)
		object.__setattr__(self, "screen_distance", screen_distance)
		object.__setattr__(self, "ray_parameter", ray_parameter)
