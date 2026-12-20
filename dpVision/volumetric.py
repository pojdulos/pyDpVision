import itertools
import copy
import weakref
import logging
import os
import time
from PyQt5.QtCore import pyqtSignal
from math import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from OpenGL.GL import *
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import map_coordinates, spline_filter
from tqdm import tqdm

from .globals import AP
from .object import Object
from .shaders import load_and_compile_shader, compile_shader
from .pointCloud import PointCloud
from .mesh import Mesh
from .performance import metrics_enabled, record_metric, record_upload
from .volumeGeometry import (
	GeometryError, GeometryKind, RegularGridGeometry, SliceStackGeometry,
	classify_slice_stack,
)

_PERFORMANCE_LOGGER = logging.getLogger("dpVision.performance")
_SURFACE_SPLAT_MAX_BYTES = 256 * 1024 * 1024
_SURFACE_SPLAT_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_SURFACE_SPLAT_MAX_TEMP_BYTES = 128 * 1024 * 1024
_SURFACE_SPLAT_CHUNK_VOXELS = 100_000
_SURFACE_SPLAT_CACHES = weakref.WeakSet()
_SURFACE_SPLAT_RECORD_DTYPE = np.dtype([("index", "<u4"), ("value", "<f4")])
_SURFACE_RESOURCE_EPOCH = 0


def _surface_resources_changed():
	global _SURFACE_RESOURCE_EPOCH
	_SURFACE_RESOURCE_EPOCH += 1


def _surface_point_sprite_compatibility_context():
	"""Return whether the current context exposes compatibility point-sprite state."""
	context = QOpenGLContext.currentContext()
	return bool(context is not None and
		context.format().profile() == QSurfaceFormat.CompatibilityProfile)


def _surface_point_sprite_state():
	"""Capture point-sprite state only where the compatibility enum is valid."""
	supported = _surface_point_sprite_compatibility_context()
	return supported, bool(glIsEnabled(GL_POINT_SPRITE)) if supported else False


def _restore_surface_point_sprite_state(supported, enabled):
	"""Restore compatibility point-sprite state without touching core contexts."""
	if supported:
		(glEnable if enabled else glDisable)(GL_POINT_SPRITE)


def _hq_splat_selection_mask(slice_2d, min_value, max_value, filters):
	"""Select only values the HQ vertex shader can mark as valid.

	The shader's grayscale fallback accepts every value in the display window
	when filter 6 is disabled. Otherwise only the union of enabled filter ranges
	can be rendered, so those shader-rejected points may be omitted safely.
	"""
	mask = (slice_2d >= min_value) & (slice_2d <= max_value)
	if not filters or float(filters[6][0]) == 0.0:
		return mask

	accepted = np.zeros(slice_2d.shape, dtype=bool)
	for enabled, lower, upper in filters:
		if float(enabled) != 0.0:
			accepted |= (slice_2d >= np.float32(lower)) & (slice_2d <= np.float32(upper))
	return mask & accepted


def _hq_context_id():
	"""Return the current native GL context id for diagnostic correlation."""
	try:
		context = QOpenGLContext.currentContext()
		return None if context is None else Volumetric._native_context_id(context)
	except Exception:
		return None

class SliceMetadata():
	def __init__(self):
		"""Initialize per-slice geometry and display metadata."""
		self.image_position_patient = [0.0,0.0,0.0]
		self.axis_x = [1.0, 0.0, 0.0]
		self.axis_y = [0.0, 1.0, 0.0]
		self.axis_z = [0.0, 0.0, 1.0]
		self.slice_normal = None
		self.voxel_spacing = [1.0, 1.0, 1.0]
		self.slice_location = 0.0
		self.pixel_spacing = [1.0, 1.0]
		self.slice_thickness = None
		self.slice_distance = 1.0
		self.gantry_detector_tilt = 0.0
		self.frame_of_reference = None
		self.geometry_error = None
		# Defaults are display/legacy placeholders, not measured physical geometry.
		self.geometry_declared = False
	
	def __str__(self):
		"""Return a short debug string with the current geometry."""
		txt  = f"SliceMetadata"
		txt += f"( gantry_detector_tilt = {self.gantry_detector_tilt}"
		txt += f", slice_thickness = {self.slice_thickness}"
		txt += f", slice_location = {self.slice_location}"
		txt += f", pixel_spacing = {self.pixel_spacing}"
		txt += f", voxel_spacing = {self.voxel_spacing}"
		txt += f", image_position_patient = {self.image_position_patient} )"
		return txt
	
	def __repr__(self):
		return self.__str__()


class _FinalizedSliceMetadata(SliceMetadata):
	"""Read-only compatibility snapshot derived from authoritative geometry."""
	_ARRAY_FIELDS = frozenset(("image_position_patient", "axis_x", "axis_y", "axis_z",
		"slice_normal", "voxel_spacing", "pixel_spacing"))

	def __init__(self, source):
		object.__setattr__(self, "_frozen", False)
		for name, value in vars(source).items():
			object.__setattr__(self, name, tuple(value) if name in self._ARRAY_FIELDS else value)
		object.__setattr__(self, "_frozen", True)

	def __setattr__(self, name, value):
		if getattr(self, "_frozen", False):
			raise TypeError("finalized slice metadata is read-only; use a geometry edit API")
		object.__setattr__(self, name, value)

	def __deepcopy__(self, memo):
		memo[id(self)] = self
		return self


def _splat_eye_space_z(points_xyz, modelview):
	"""Return the Z coordinates produced by the splat shader's uploaded matrix.

	PyOpenGL returns GL matrices as a row-indexed NumPy array, while the
	production ``glUniformMatrix4fv(..., GL_FALSE, matrix)`` upload is
	interpreted column-major by GLSL. Multiplying row vectors by the returned
	array reproduces the shader's eye-space transform.
	"""
	points_xyz = np.asarray(points_xyz, dtype=np.float32)
	points_h = np.ones((len(points_xyz), 4), dtype=np.float32)
	points_h[:, :3] = points_xyz
	return (points_h @ np.asarray(modelview, dtype=np.float32))[:, 2]


def _surface_transform_feedback_sample(modelview_values, projection_values, world_position):
	"""Capture one GPU matrix transform for the opt-in renderer diagnostic."""
	import ctypes
	program = vertex = tf_buffer = tf_object = None
	previous_program = int(glGetIntegerv(GL_CURRENT_PROGRAM))
	previous_tf = int(glGetIntegerv(GL_TRANSFORM_FEEDBACK_BINDING))
	previous_tf_buffer = int(glGetIntegerv(GL_TRANSFORM_FEEDBACK_BUFFER_BINDING))
	previous_array_buffer = int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))
	was_discard = bool(glIsEnabled(GL_RASTERIZER_DISCARD))
	try:
		vertex = glCreateShader(GL_VERTEX_SHADER)
		glShaderSource(vertex, """#version 330 core
uniform mat4 modelviewMatrix;
uniform mat4 projectionMatrix;
uniform vec4 sampleWorld;
out vec4 tfWorld;
out vec4 tfEye;
out vec4 tfClip;
void main() {
    tfWorld = sampleWorld;
    tfEye = modelviewMatrix * sampleWorld;
    tfClip = projectionMatrix * tfEye;
    gl_Position = tfClip;
}
""")
		glCompileShader(vertex)
		if not glGetShaderiv(vertex, GL_COMPILE_STATUS):
			raise RuntimeError(glGetShaderInfoLog(vertex).decode("utf-8", "replace"))
		program = glCreateProgram()
		glAttachShader(program, vertex)
		varyings = (ctypes.c_char_p * 3)(b"tfWorld", b"tfEye", b"tfClip")
		varying_names = ctypes.cast(varyings, ctypes.POINTER(ctypes.POINTER(ctypes.c_char)))
		glTransformFeedbackVaryings(program, 3, varying_names, GL_INTERLEAVED_ATTRIBS)
		glLinkProgram(program)
		if not glGetProgramiv(program, GL_LINK_STATUS):
			raise RuntimeError(glGetProgramInfoLog(program).decode("utf-8", "replace"))
		glUseProgram(program)
		glUniformMatrix4fv(glGetUniformLocation(program, "modelviewMatrix"), 1,
			GL_FALSE, np.ascontiguousarray(modelview_values, dtype=np.float32).reshape(-1))
		glUniformMatrix4fv(glGetUniformLocation(program, "projectionMatrix"), 1,
			GL_FALSE, np.ascontiguousarray(projection_values, dtype=np.float32).reshape(-1))
		glUniform4fv(glGetUniformLocation(program, "sampleWorld"), 1,
			np.append(np.asarray(world_position, dtype=np.float32), np.float32(1.0)))
		tf_buffer = int(glGenBuffers(1))
		glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, tf_buffer)
		glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 3 * 4 * 4, None, GL_STREAM_READ)
		tf_object = int(glGenTransformFeedbacks(1))
		glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, tf_object)
		glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tf_buffer)
		glEnable(GL_RASTERIZER_DISCARD)
		glBeginTransformFeedback(GL_POINTS)
		glDrawArrays(GL_POINTS, 0, 1)
		glEndTransformFeedback()
		glDisable(GL_RASTERIZER_DISCARD)
		captured = np.frombuffer(glGetBufferSubData(
			GL_TRANSFORM_FEEDBACK_BUFFER, 0, 3 * 4 * 4), dtype=np.float32).reshape(3, 4).copy()
		return captured
	finally:
		if was_discard:
			glEnable(GL_RASTERIZER_DISCARD)
		else:
			glDisable(GL_RASTERIZER_DISCARD)
		glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, previous_tf)
		if tf_object:
			glDeleteTransformFeedbacks(1, [tf_object])
		if tf_buffer:
			glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, previous_tf_buffer)
			glDeleteBuffers(1, [tf_buffer])
		else:
			glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, previous_tf_buffer)
		glBindBuffer(GL_ARRAY_BUFFER, previous_array_buffer)
		glUseProgram(previous_program)
		if program:
			glDeleteProgram(program)
		if vertex:
			glDeleteShader(vertex)


def _splat_slice_sort_indices(slice_origins, voxel_size_xy, plane_shape_yx,
							 factor, modelview):
	"""Return slice indices sorted back-to-front using rendered sample centers."""
	origins = np.asarray(slice_origins, dtype=np.float32)
	if len(origins) == 0:
		return []
	voxel_size_xy = np.asarray(voxel_size_xy, dtype=np.float32)
	center_offset = voxel_size_xy * float(factor) * np.asarray(
		[0.5 * max(int(plane_shape_yx[1]) - 1, 0),
		 0.5 * max(int(plane_shape_yx[0]) - 1, 0)], dtype=np.float32)
	if center_offset.ndim == 1:
		center_offset = np.broadcast_to(center_offset, (len(origins), 2))
	centers = origins.copy()
	centers[:, :2] += center_offset
	eye_z = _splat_eye_space_z(centers, modelview)
	return sorted(range(len(origins)), key=lambda index: (float(eye_z[index]), index))
	
class Volumetric(Object):
	# DICOM header values below are regenerated from voxel data, slice geometry,
	# or other Volumetric fields by the DICOM writer. Derived-series description
	# tags are also writer-owned. This projection applies only to retained source
	# datasets; standalone Dataset fingerprints remain complete.
	_EXTERNAL_DICOM_TAG_EXCLUSIONS = frozenset({
		0x00020000, 0x00020003, 0x00080018, 0x00180050,
		0x00080008, 0x0008103E, 0x00082111,
		0x00180088, 0x00181120, 0x0020000E, 0x00200013,
		0x00200032, 0x00200037, 0x00201041, 0x00280010,
		0x00280011, 0x00280030, 0x00281052, 0x00281053,
		0x7FE00010,
	})

	# These values affect display or derived bounds, but are not written to the
	# DICOM/NRRD voxel representation. Full scene fingerprints still include them.
	_EXTERNAL_FINGERPRINT_EXCLUSIONS = frozenset({
		"m_min", "m_max", "m_minDisplWin", "m_maxDisplWin", "m_minSlice",
		"m_maxSlice", "m_minRow", "m_maxRow", "m_minColumn", "m_maxColumn",
		"i", "m_filters", "m_fcolors", "m_fastDraw", "m_renderBoxes",
		"m_renderSplats", "m_splat_transparent", "m_splat_scale", "m_splat_tint",
		"m_splat_additive", "m_splat_depth_prepass", "m_splat_depth_cutoff",
		"m_splat_hq_sort", "m_wboit_alpha_scale", "m_wboit_alpha_gamma",
		"m_wboit_alpha_cutoff", "m_wboit_front_weight", "m_renderSurfaceSplats",
		"surface_splat_size", "surface_splat_lighting",
	})

	_FINGERPRINT_EXCLUSIONS = frozenset({
		# Object.m_data stores children; voxel content is m_volume.
		"m_data", "v_vbo", "shader_program", "splat_hq_shader", "splat_shader",
		"wboit_splat_shader", "splat_vbo", "splat_hq_vbo", "surface_splat_vbo",
		"surface_splat_shader", "surface_splat_records", "surface_splat_signature",
		"surface_splat_slice_ranges", "_surface_generation", "_surface_uploaded_generation",
		"_surface_vaos", "_surface_gpu_bytes", "surface_splat_failure",
		"surface_splat_failures", "_surface_diag_completed_contexts",
		"_shader_program_invalidation_pending",
		"_gl_share_group", "_gl_context_ids",
		"m_dicom_files",
		"_dicom_metadata_modified", "_dicom_geometry_modified",
		"_dicom_pixel_data_modified",
		"_metadata", "geometry_revision",
		"_geometry_classification", "_syncing_metadata",
		"_geometry_source_classification",
	})

	voiChanged = pyqtSignal()
	geometryChanged = pyqtSignal()

	def get_voi_bounds(self):
		"""Return inclusive (minimum, maximum) voxel bounds in X, Y, Z order."""
		return tuple((int(getattr(self, 'm_min' + axis)), int(getattr(self, 'm_max' + axis)))
			for axis in ('Column', 'Row', 'Slice'))

	def as_numpy(self):
		"""Return a zero-copy, read-only view of ndarray or memmap voxel storage.

		The returned view keeps its backing array alive for its own lifetime and
		preserves the source dtype, layout and mapping. No copy or dtype conversion
		is performed. Legacy list-backed volumes raise ``TypeError`` rather than
		being silently materialized. Existing ``m_volume`` access is unchanged.
		"""
		if not isinstance(self.m_volume, np.ndarray):
			raise TypeError("Volumetric.as_numpy() requires ndarray voxel storage")
		view = self.m_volume.view()
		view.setflags(write=False)
		return view

	def set_voi_bounds(self, bounds):
		"""Set inclusive X/Y/Z bounds atomically; reject empty or out-of-grid VOIs."""
		values = np.asarray(bounds)
		if values.shape != (3, 2) or not np.all(np.isfinite(values)) or not np.all(values == np.floor(values)):
			raise ValueError('VOI requires three pairs of integer voxel indices.')
		values = values.astype(int)
		for (low, high), size in zip(values, self.shape[::-1]):
			if not 0 <= low <= high < size:
				raise ValueError('VOI bounds must be ordered and inside the volume.')
		if tuple(map(tuple, values)) == self.get_voi_bounds():
			return
		for axis, (low, high) in zip(('Column', 'Row', 'Slice'), values):
			setattr(self, 'm_min' + axis, int(low))
			setattr(self, 'm_max' + axis, int(high))
		self.voiChanged.emit()

	def reset_voi(self):
		"""Select the entire voxel grid."""
		self.set_voi_bounds([(0, size - 1) for size in self.shape[::-1]])

	def extract_voi(self):
		"""Copy the selected box without resampling, preserving per-slice geometry.

		The returned object is detached. Add it beside this volume to retain the
		same scene hierarchy transformation. Display filters do not alter voxels.
		"""
		bounds = self.get_voi_bounds()
		for (low, high), size in zip(bounds, self.shape[::-1]):
			if not 0 <= low <= high < size:
				raise ValueError('VOI bounds must be ordered and inside the volume.')
		(x0, x1), (y0, y1), (z0, z1) = bounds
		result = Volumetric()
		result.label = self.label + '_VOI'
		result.description = self.description
		# Slice first to avoid materializing the entire source for list-backed data.
		result.m_volume = np.stack([np.asarray(layer)[y0:y1+1, x0:x1+1]
			for layer in self.m_volume[z0:z1+1]])
		result.shape = result.m_volume.shape
		geometry = self._volume_geometry
		if isinstance(geometry, RegularGridGeometry):
			origin = geometry.index_to_local([x0, y0, z0])
			result.replace_geometry(RegularGridGeometry(
				result.shape, origin, geometry.matrix_xyz,
				None if geometry.acquisition_slice_thickness_mm is None else geometry.acquisition_slice_thickness_mm[z0:z1+1],
				geometry.frame_of_reference, geometry.coordinate_convention, geometry.provenance,
			))
		elif isinstance(geometry, SliceStackGeometry):
			origins = geometry.origins_xyz[z0:z1+1].copy()
			origins += geometry._steps("step_x_xyz")[z0:z1+1] * x0
			origins += geometry._steps("step_y_xyz")[z0:z1+1] * y0
			result.replace_geometry(SliceStackGeometry(
				result.shape, origins, geometry._steps("step_x_xyz")[z0:z1+1],
				geometry._steps("step_y_xyz")[z0:z1+1],
				None if geometry.acquisition_slice_thickness_mm is None else geometry.acquisition_slice_thickness_mm[z0:z1+1],
				geometry.frame_of_reference, geometry.coordinate_convention, geometry.provenance,
			))
		else:
			result.metadata = []
		result.copy_dicom_state_from(self, preserve_original_tags=False)
		# Keep only the selected source headers; export regenerates pixels and
		# geometry because this is explicitly marked as a derived volume.
		result._dicom_original_datasets = copy.deepcopy(self._dicom_original_datasets[z0:z1+1])
		result._dicom_generated_headers = self._dicom_generated_headers
		result.m_dicom_files = []
		result.adjustMinMax()
		for name in ('m_minDisplWin', 'm_maxDisplWin', 'm_filters', 'm_fcolors',
			'm_fastDraw', 'm_renderBoxes', 'm_renderSplats', 'm_splat_transparent',
			'm_splat_scale', 'm_splat_tint', 'm_splat_additive', 'm_splat_hq_sort',
			'm_renderSurfaceSplats', 'surface_splat_size', 'surface_splat_lighting'):
			setattr(result, name, copy.deepcopy(getattr(self, name)))
		return result

	def __init__(self, parent=None):
		super( Volumetric, self ).__init__( parent )
		self.m_dicom_files = []
		self._dicom_original_datasets = []
		# Generated headers are an export cache; voxel data and metadata overrides
		# carry their content until an input DICOM series is loaded.
		self._dicom_generated_headers = True
		self._dicom_metadata_overrides = {}
		self._dicom_metadata_modified = False
		self._dicom_geometry_modified = False
		self._dicom_pixel_data_modified = False
		self._volume_geometry = None
		self._geometry_source_stack = None
		self._geometry_source_classification = None
		self._geometry_status = GeometryKind.UNKNOWN
		self.geometry_revision = 0
		self._geometry_classification = None
		self.geometry_unresolved_reason = None
		self._metadata = []
		self._syncing_metadata = False
		self._m_shape = (0, 0, 0)
		self._m_volume = np.empty((0, 0, 0), dtype=np.float32)
		self.i = 0
		self.v_vbo = None
		self.shader_program = None
		self._shader_program_invalidation_pending = False
		self.m_minDisplWin = 0.0
		self.m_maxDisplWin = 1.0
		self.m_fastDraw = True
		self.m_renderBoxes = False
		self.m_renderSplats  = False
		self.m_renderSurfaceSplats = False
		self.m_splat_transparent = True
		self.m_splat_scale   = 1.0
		self.m_splat_tint    = [1.0, 1.0, 1.0]
		self.m_splat_additive = False
		self.m_splat_depth_prepass = True
		self.m_splat_depth_cutoff = 0.25
		self.m_splat_hq_sort = False
		self.m_wboit_alpha_scale = 0.7
		self.m_wboit_alpha_gamma = 1.35
		self.m_wboit_alpha_cutoff = 0.02
		self.m_wboit_front_weight = 6.0
		self.splat_shader    = None
		self.splat_hq_shader = None
		self.splat_vbo       = None
		self.splat_hq_vbo    = None
		self.surface_splat_vbo = None
		self.surface_splat_shader = None
		self.surface_splat_records = None
		self.surface_splat_signature = None
		self.surface_splat_slice_ranges = None
		self._surface_generation = 0
		self._surface_uploaded_generation = -1
		self._surface_vaos = {}
		self.surface_splat_failure = None
		self.surface_splat_failures = {}
		self._surface_diag_completed_contexts = set()
		self.surface_splat_size = 3.0
		self.surface_splat_lighting = False
		self._surface_gpu_bytes = 0
		self.wboit_splat_shader = None
		self._gl_share_group = None
		self._gl_context_ids = set()
		self.m_minSlice = 0
		self.m_maxSlice = 0
		self.m_minRow = 0
		self.m_maxRow = 0
		self.m_minColumn = 0
		self.m_maxColumn = 0
		self.m_filters = [
			[0,  -100,   799],
			[0, -9999, 99999],
			[0, -9999, 99999],
			[0, -9999,  4000],
			[0, -9999, 99999],
			[0, -9999, 99999],
			[0,   800,  4095]]
		
		self.m_fcolors = [
			[1.0, 0.0, 0.0],
			[0.0, 1.0, 0.0],
			[0.0, 0.0, 1.0],
			[1.0, 1.0, 0.0],
			[0.0, 1.0, 1.0],
			[1.0, 0.0, 1.0],
			[1.0, 1.0, 1.0]]

		self.m_shape = (0,0,0)

	def set_original_dicom_series(self, dicom_datasets, dicom_files=None, preserve_original_tags=True):
		"""Store source DICOM datasets so export can preserve untouched tags."""
		self._dicom_original_datasets = [copy.deepcopy(ds) for ds in (dicom_datasets or [])]
		if dicom_files is not None:
			self.m_dicom_files = list(dicom_files)
		if not preserve_original_tags:
			self._dicom_original_datasets = []
		self._dicom_metadata_modified = False
		self._dicom_geometry_modified = False
		self._dicom_pixel_data_modified = False

	def copy_dicom_state_from(self, other, preserve_original_tags=None, *, include_pixel_data=True):
		"""Copy DICOM source state, optionally retaining header-only templates.

		Set ``include_pixel_data=False`` to preserve independent source headers
		without duplicating PixelData, FloatPixelData, or DoubleFloatPixelData.
		"""
		if other is None:
			self.m_dicom_files = []
			self._dicom_original_datasets = []
			self._dicom_generated_headers = True
			self._dicom_metadata_overrides = {}
			self._dicom_metadata_modified = False
			self._dicom_geometry_modified = False
			self._dicom_pixel_data_modified = False
			return

		self.m_dicom_files = list(getattr(other, "m_dicom_files", []))
		self._dicom_generated_headers = bool(getattr(other, "_dicom_generated_headers", False))
		source_datasets = getattr(other, "_dicom_original_datasets", [])
		if preserve_original_tags is False:
			source_datasets = []
		if include_pixel_data:
			self._dicom_original_datasets = [copy.deepcopy(ds) for ds in source_datasets]
		else:
			self._dicom_original_datasets = [self._copy_dicom_header(ds) for ds in source_datasets]
		self._dicom_metadata_overrides = dict(getattr(other, "_dicom_metadata_overrides", {}))
		self._dicom_metadata_modified = bool(getattr(other, "_dicom_metadata_modified", False))
		self._dicom_geometry_modified = bool(getattr(other, "_dicom_geometry_modified", False))
		self._dicom_pixel_data_modified = bool(getattr(other, "_dicom_pixel_data_modified", False))
		if preserve_original_tags is None:
			preserve_original_tags = True
		if not preserve_original_tags:
			self._dicom_original_datasets = []
			self._dicom_geometry_modified = True
			self._dicom_pixel_data_modified = True

	@staticmethod
	def _copy_dicom_header(dataset):
		"""Deep-copy DICOM metadata while excluding potentially large pixel payloads."""
		from pydicom.dataset import Dataset
		pixel_tags = {0x7FE00008, 0x7FE00009, 0x7FE00010}
		header = Dataset()
		for element in dataset:
			if int(element.tag) not in pixel_tags:
				header.add(copy.deepcopy(element))
		file_meta = getattr(dataset, "file_meta", None)
		if file_meta is not None:
			header.file_meta = copy.deepcopy(file_meta)
		for attribute in ("preamble", "filename"):
			if hasattr(dataset, attribute):
				setattr(header, attribute, copy.deepcopy(getattr(dataset, attribute)))
		return header

	def mark_dicom_metadata_modified(self):
		"""Mark the volume as metadata-edited without implying data or geometry changes."""
		self._dicom_metadata_modified = True
		self.modified = True

	def mark_dicom_geometry_modified(self):
		"""Mark the volume geometry as changed relative to the source DICOM series."""
		self._dicom_geometry_modified = True
		self.modified = True

	def mark_dicom_pixel_data_modified(self):
		"""Mark voxel values as changed relative to the source DICOM series."""
		self._dicom_pixel_data_modified = True
		self.modified = True
		self.invalidate_surface_splats()

	def invalidate_surface_splats(self):
		"""Clear the experimental prepared surface after supported source edits."""
		self._surface_generation += 1
		self.surface_splat_records = None
		self.surface_splat_signature = None
		self.surface_splat_slice_ranges = None
		self.surface_splat_failure = None
		self.surface_splat_failures.clear()
		self._surface_diag_completed_contexts.clear()
		if not self._surface_gpu_bytes:
			_SURFACE_SPLAT_CACHES.discard(self)

	def refresh_surface_splats(self):
		"""Explicitly invalidate prepared records after direct source-array edits."""
		self.invalidate_surface_splats()

	def _cache_surface_failure(self, key, reason):
		"""Cache a bounded refusal for the current preparation or GL context."""
		self.surface_splat_failures[key] = (_SURFACE_RESOURCE_EPOCH, str(reason))
		while len(self.surface_splat_failures) > 16:
			self.surface_splat_failures.pop(next(iter(self.surface_splat_failures)))

	def _prepare_surface_splats(self):
		"""Prepare per-slice linear indices and intensities under retained-byte limits."""
		started = time.perf_counter()
		from .volumetric_surface import Qualification, boundary_indices_by_slice
		key = (id(self.m_volume), self.get_voi_bounds(),
			float(np.float32(self.m_minDisplWin)), float(np.float32(self.m_maxDisplWin)),
			tuple(tuple(float(v) for v in row) for row in self.m_filters))
		if self.surface_splat_records is not None and key == self.surface_splat_signature:
			return self.surface_splat_records
		self.invalidate_surface_splats()
		# Keep slicing as views: np.asarray(list-backed volumes) would copy the source.
		layers = [np.asarray(self.m_volume[z])[self.m_minRow:self.m_maxRow+1,
			self.m_minColumn:self.m_maxColumn+1] for z in range(self.m_minSlice, self.m_maxSlice + 1)]
		qualification = Qualification(
			(float(np.float32(self.m_minDisplWin)), float(np.float32(self.m_maxDisplWin))),
			tuple(tuple(float(v) for v in row) for row in self.m_filters))
		temporary_estimate = 32 * layers[0].size + 256 * _SURFACE_SPLAT_CHUNK_VOXELS
		if temporary_estimate > _SURFACE_SPLAT_MAX_TEMP_BYTES:
			raise MemoryError(f"SPLAT-SURFACE temporary estimate {temporary_estimate} bytes exceeds "
				f"{_SURFACE_SPLAT_MAX_TEMP_BYTES} bytes")
		extraction_started = time.perf_counter()
		slice_counts = np.zeros(len(layers), dtype=np.int64)
		for local_z, indices in boundary_indices_by_slice(
				layers, qualification, _SURFACE_SPLAT_CHUNK_VOXELS):
			slice_counts[local_z] += len(indices)
		count = int(slice_counts.sum())
		count_pass_seconds = time.perf_counter() - extraction_started
		output_bytes = count * _SURFACE_SPLAT_RECORD_DTYPE.itemsize
		retained = sum(obj.surface_splat_records.nbytes for obj in list(_SURFACE_SPLAT_CACHES)
			if obj is not self and obj.surface_splat_records is not None)
		gpu_retained = sum(obj._surface_gpu_bytes for obj in list(_SURFACE_SPLAT_CACHES)
			if obj is not self)
		if (output_bytes > _SURFACE_SPLAT_MAX_BYTES
				or retained + output_bytes > _SURFACE_SPLAT_MAX_TOTAL_BYTES
				or gpu_retained + output_bytes > _SURFACE_SPLAT_MAX_TOTAL_BYTES):
			raise MemoryError(f"SPLAT-SURFACE requires {output_bytes} bytes; limits are "
				f"{_SURFACE_SPLAT_MAX_BYTES} per volume and {_SURFACE_SPLAT_MAX_TOTAL_BYTES} retained")
		if int(self.shape[1]) * int(self.shape[2]) > np.iinfo(np.int32).max:
			raise MemoryError("SPLAT-SURFACE per-slice linear indices exceed shader int capacity")
		allocation_started = time.perf_counter()
		records = np.empty(count, dtype=_SURFACE_SPLAT_RECORD_DTYPE)
		plane = layers[0].shape[0] * layers[0].shape[1]
		slice_starts = np.zeros(len(layers), dtype=np.int64)
		if len(layers) > 1:
			slice_starts[1:] = np.cumsum(slice_counts[:-1])
		slice_cursors = slice_starts.copy()
		allocation_seconds = time.perf_counter() - allocation_started
		encoding_started = time.perf_counter()
		boundary_iter = iter(boundary_indices_by_slice(
			layers, qualification, _SURFACE_SPLAT_CHUNK_VOXELS))
		second_pass_extraction_seconds = 0.0
		while True:
			next_started = time.perf_counter()
			try:
				local_z, local_indices = next(boundary_iter)
			except StopIteration:
				break
			second_pass_extraction_seconds += time.perf_counter() - next_started
			n = len(local_indices)
			start = int(slice_cursors[local_z])
			end = start + n
			row = local_indices // layers[0].shape[1] + self.m_minRow
			column = local_indices % layers[0].shape[1] + self.m_minColumn
			records["index"][start:end] = row * int(self.shape[2]) + column
			records["value"][start:end] = layers[local_z][
				row - self.m_minRow, column - self.m_minColumn].astype(np.float32, copy=False)
			slice_cursors[local_z] = end
		self.surface_splat_records = records
		self.surface_splat_slice_ranges = tuple(
			(self.m_minSlice + local_z, int(start), int(slice_counts[local_z]))
			for local_z, start in enumerate(slice_starts) if slice_counts[local_z])
		self.surface_splat_signature = key
		_SURFACE_SPLAT_CACHES.add(self)
		if _PERFORMANCE_LOGGER.isEnabledFor(logging.INFO):
			encoding_pass_seconds = time.perf_counter() - encoding_started
			extraction_seconds = count_pass_seconds + second_pass_extraction_seconds
			_PERFORMANCE_LOGGER.info("VOLUMETRIC_SURFACE %s", {
				"event": "PREPARED", "object_id": id(self), "boundary_count": count,
				"output_bytes": int(records.nbytes), "extraction_seconds": extraction_seconds,
				"count_pass_seconds": count_pass_seconds,
				"second_pass_boundary_seconds": second_pass_extraction_seconds,
				"allocation_seconds": allocation_seconds,
				"encoding_seconds": max(0.0, encoding_pass_seconds - second_pass_extraction_seconds),
				"total_seconds": time.perf_counter() - started,
				"temporary_cpu_estimate_bytes": int(temporary_estimate),
				"retained_cpu_bytes": int(sum(obj.surface_splat_records.nbytes
					for obj in list(_SURFACE_SPLAT_CACHES) if obj.surface_splat_records is not None)),
				"retained_gpu_bytes": int(sum(obj._surface_gpu_bytes for obj in list(_SURFACE_SPLAT_CACHES)))})
		return records

	def has_dicom_metadata_modifications(self):
		"""Return True when only metadata fields were edited."""
		return bool(self._dicom_metadata_modified)

	def has_dicom_geometry_modifications(self):
		"""Return True when spatial metadata no longer matches the source series."""
		return bool(self._dicom_geometry_modified)

	def has_dicom_pixel_data_modifications(self):
		"""Return True when voxel values no longer match the source series."""
		return bool(self._dicom_pixel_data_modified)

	def requires_derived_dicom_export(self):
		"""Return True when export should be marked as a derived CT series."""
		return self.has_dicom_geometry_modifications() or self.has_dicom_pixel_data_modifications()

	def can_export_with_original_dicom_tags(self):
		"""Return True when source DICOM headers may still seed the export."""
		return bool(self._dicom_original_datasets)

	def get_original_dicom_datasets(self):
		"""Return deep-copied source DICOM datasets kept for export."""
		return [copy.deepcopy(ds) for ds in self._dicom_original_datasets]

	def get_dicom_metadata_value(self, tag_name, default=""):
		"""Return one DICOM metadata value, preferring user overrides over source tags."""
		if tag_name in self._dicom_metadata_overrides:
			return self._dicom_metadata_overrides[tag_name]
		if self._dicom_original_datasets:
			return getattr(self._dicom_original_datasets[0], tag_name, default)
		return default

	def set_dicom_metadata_overrides(self, overrides):
		"""Store descriptive DICOM overrides, rejecting geometry and structure tags."""
		allowed = {
			"PatientName", "PatientID", "PatientBirthDate", "PatientSex",
			"StudyDate", "StudyDescription", "SeriesDescription",
			"AccessionNumber", "StudyID",
		}
		normalized = {}
		for key, value in (overrides or {}).items():
			key = str(key)
			if key not in allowed:
				raise GeometryError(f"DICOM metadata override is not descriptive or is writer-owned: {key}")
			if value is None:
				continue
			normalized[key] = value
		self._dicom_metadata_overrides.update(normalized)
		self.mark_dicom_metadata_modified()

	@staticmethod
	def validate_dicom_metadata_overrides(overrides):
		"""Reject persisted or direct-call overrides outside the descriptive API."""
		allowed = {
			"PatientName", "PatientID", "PatientBirthDate", "PatientSex",
			"StudyDate", "StudyDescription", "SeriesDescription",
			"AccessionNumber", "StudyID",
		}
		for key in (overrides or {}):
			if str(key) not in allowed:
				raise GeometryError(f"DICOM metadata override is not descriptive or is writer-owned: {key}")
		return True

	def get_dicom_metadata_overrides(self):
		"""Return the current per-series DICOM metadata overrides."""
		return dict(self._dicom_metadata_overrides)
	
	@property
	def shape(self):
		return self.m_shape
	
	@shape.setter
	def shape(self, _shape):
		self.m_shape = _shape

	@property
	def m_shape(self):
		return self._m_shape

	@m_shape.setter
	def m_shape(self, shape):
		shape = tuple(self._validated_integer(value, "volume shape dimension") for value in shape)
		if len(shape) != 3 or any(value < 0 for value in shape):
			raise GeometryError("volume shape must contain three nonnegative integer dimensions")
		if hasattr(self, "_m_volume") and self._storage_shape(self._m_volume) != shape:
			raise GeometryError("declared shape must match the actual voxel storage shape")
		geometry = getattr(self, "_volume_geometry", None)
		if geometry is not None and shape != tuple(geometry.shape_zyx):
			raise GeometryError("voxel shape cannot change without a matching geometry replacement")
		self._m_shape = shape

	@staticmethod
	def _validated_integer(value, name):
		if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
			raise GeometryError(f"{name} must be an integer")
		return int(value)

	@classmethod
	def _storage_shape(cls, storage):
		"""Inspect ndarray or nested slice-list dimensions without copying voxel data."""
		if isinstance(storage, np.ndarray):
			if storage.ndim != 3:
				raise GeometryError("voxel storage must be a three-dimensional array")
			return tuple(int(value) for value in storage.shape)
		if not isinstance(storage, (list, tuple)):
			raise GeometryError("voxel storage must be a 3D ndarray or rectangular slice sequence")
		if not storage:
			return (0, 0, 0)
		layer_shapes = []
		for layer in storage:
			if isinstance(layer, np.ndarray):
				if layer.ndim != 2:
					raise GeometryError("each voxel slice must be two-dimensional")
				layer_shapes.append(tuple(int(value) for value in layer.shape))
			elif isinstance(layer, (list, tuple)):
				rows = len(layer)
				columns = len(layer[0]) if rows and isinstance(layer[0], (list, tuple)) else 0
				if any(not isinstance(row, (list, tuple)) or len(row) != columns for row in layer):
					raise GeometryError("voxel slice lists must be rectangular")
				layer_shapes.append((rows, columns))
			else:
				raise GeometryError("each voxel slice must be a 2D array or list")
		if any(shape != layer_shapes[0] for shape in layer_shapes[1:]):
			raise GeometryError("voxel slice dimensions must agree")
		return (len(layer_shapes), *layer_shapes[0])

	@property
	def m_volume(self):
		return self._m_volume

	@m_volume.setter
	def m_volume(self, storage):
		shape = self._storage_shape(storage)
		geometry = getattr(self, "_volume_geometry", None)
		if geometry is not None and shape != tuple(geometry.shape_zyx):
			raise GeometryError("replacement voxel storage must match authoritative geometry shape")
		old_storage = getattr(self, "_m_volume", None)
		self._m_volume = storage
		self._m_shape = shape
		if old_storage is not None and old_storage is not storage and hasattr(self, "_volume_geometry"):
			self.invalidate_surface_splats()
			if hasattr(self, "_dicom_pixel_data_modified"):
				self.mark_dicom_pixel_data_modified()

	@property
	def volume_geometry(self):
		"""Return the immutable authoritative intrinsic geometry, if finalized."""
		return self._volume_geometry

	@property
	def metadata(self):
		return self._metadata

	@metadata.setter
	def metadata(self, values):
		"""Ingest legacy metadata through the common geometry commit path."""
		incoming = list(values or [])
		if getattr(self, "_syncing_metadata", False):
			self._metadata = incoming
			return
		if not incoming:
			self._commit_geometry(None, GeometryKind.UNKNOWN, classify_slice_stack(None), incoming, None,
				freeze_metadata=False)
			return
		if len(incoming) != self.shape[0]:
			if any(bool(getattr(item, "geometry_declared", False)) for item in incoming):
				raise GeometryError("assigned metadata count must match the voxel slice count")
			self._commit_geometry(None, GeometryKind.INCOMPLETE, classify_slice_stack(None), incoming, None,
				freeze_metadata=False)
			return
		if not all(bool(getattr(item, "geometry_declared", False)) for item in incoming):
			self._commit_geometry(None, GeometryKind.UNKNOWN, classify_slice_stack(None), incoming, None,
				freeze_metadata=False)
			return
		geometry, status, classification, source = self._geometry_from_metadata(incoming, self.shape)
		self._commit_geometry(geometry, status, classification, self._metadata_for_geometry(geometry, incoming), source)

	def _commit_geometry(self, geometry, status, classification, metadata, source_stack,
			*, notify=True, mark_modified=True, freeze_metadata=True):
		"""Publish a fully prepared geometry, compatibility view and dependent state once."""
		metadata = tuple(metadata) if freeze_metadata and isinstance(metadata, (list, tuple)) else metadata
		metadata_same_empty = not metadata and not self._metadata
		changed = (geometry is not self._volume_geometry or status is not self._geometry_status
			or (metadata is not self._metadata and not metadata_same_empty)
			or source_stack is not self._geometry_source_stack)
		if not changed:
			return False
		self._volume_geometry = geometry
		self._geometry_source_stack = source_stack
		self._geometry_status = status
		self._geometry_classification = classification
		if (source_stack is not None and classification is not None
				and self._geometry_source_classification is None):
			self._geometry_source_classification = classification
		self._metadata = metadata
		self.geometry_revision += 1
		self.invalidate_surface_splats()
		if mark_modified:
			self.mark_dicom_geometry_modified()
		if notify:
			self.geometryChanged.emit()
		return True

	@staticmethod
	def _metadata_for_geometry(geometry, source_metadata=None):
		"""Build compatibility records from authority, retaining non-geometric source fields."""
		if geometry is None:
			return tuple(source_metadata or ())
		source_metadata = list(source_metadata or ())
		metadata = []
		for z in range(geometry.shape_zyx[0]):
			source = source_metadata[z] if z < len(source_metadata) else None
			m = SliceMetadata()
			if source is not None:
				for name, value in vars(source).items():
					setattr(m, name, list(value) if isinstance(value, (list, tuple)) else value)
			slice_geometry = geometry.slice_geometry(z)
			sx = slice_geometry.step_x_xyz
			sy = slice_geometry.step_y_xyz
			m.geometry_declared = True
			m.image_position_patient = slice_geometry.origin_xyz.tolist()
			m.axis_x = (sx / np.linalg.norm(sx)).tolist()
			m.axis_y = (sy / np.linalg.norm(sy)).tolist()
			if isinstance(geometry, RegularGridGeometry):
				step_z = geometry.matrix_xyz[:, 2]
				m.axis_z = (step_z / np.linalg.norm(step_z)).tolist()
				m.voxel_spacing = geometry.step_lengths.tolist()
				m.slice_distance = geometry.perpendicular_slice_separation
			else:
				if geometry.shape_zyx[0] > 1:
					neighbor = z + 1 if z + 1 < geometry.shape_zyx[0] else z - 1
					step_z = geometry.origins_xyz[neighbor] - geometry.origins_xyz[z]
					step_length = float(np.linalg.norm(step_z))
					m.axis_z = (step_z / step_length).tolist()
					m.voxel_spacing = [float(np.linalg.norm(sx)), float(np.linalg.norm(sy)), step_length]
					m.slice_distance = abs(float(np.dot(step_z, slice_geometry.normal)))
				else:
					m.axis_z = slice_geometry.normal.tolist()
					m.voxel_spacing = [float(np.linalg.norm(sx)), float(np.linalg.norm(sy)), 0.0]
					m.slice_distance = 0.0
			m.slice_normal = slice_geometry.normal.tolist()
			m.pixel_spacing = [float(np.linalg.norm(sx)), float(np.linalg.norm(sy))]
			m.frame_of_reference = geometry.frame_of_reference
			m.slice_location = float(np.dot(slice_geometry.origin_xyz, slice_geometry.normal))
			m.slice_thickness = slice_geometry.acquisition_thickness_mm
			metadata.append(_FinalizedSliceMetadata(m))
		return tuple(metadata)

	@staticmethod
	def _geometry_from_metadata(metadata, shape, *, position_tolerance_mm=1e-8,
								inplane_tolerance_mm=1e-8):
		"""Interpret declared legacy slice fields without adopting a fitted affine."""
		frames = {getattr(m, "frame_of_reference", None) for m in metadata}
		if len(frames) > 1:
			raise GeometryError("slice metadata contains inconsistent FrameOfReference identities")
		positions = np.asarray([m.image_position_patient for m in metadata], dtype=np.float64)
		sx = np.asarray([np.asarray(m.axis_x, dtype=np.float64) * float(m.pixel_spacing[0]) for m in metadata])
		sy = np.asarray([np.asarray(m.axis_y, dtype=np.float64) * float(m.pixel_spacing[1]) for m in metadata])
		thickness_values = [m.slice_thickness for m in metadata]
		thickness = (np.asarray(thickness_values, dtype=np.float64)
			if thickness_values and all(value is not None and float(value) > 0.0 for value in thickness_values)
			else None)
		frame = getattr(metadata[0], "frame_of_reference", None)
		stack = SliceStackGeometry(shape, positions, sx, sy, thickness, frame)
		if len(metadata) == 1:
			m = metadata[0]
			spacing = np.asarray(m.voxel_spacing, dtype=np.float64)
			if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0.0):
				raise GeometryError("single-slice declared affine requires positive XYZ center steps")
			matrix = np.column_stack((sx[0], sy[0], np.asarray(m.axis_z, dtype=np.float64) * spacing[2]))
			geometry = RegularGridGeometry(shape, positions[0], matrix, thickness, frame)
			return geometry, geometry.kind, None, stack
		# A complete legacy assignment declares the center step per slice. Use that
		# exact declared column; never replace it with a least-squares fitted step.
		first = metadata[0]
		z_spacing = float(first.voxel_spacing[2])
		z_axis = np.asarray(first.axis_z, dtype=np.float64)
		if (np.isfinite(z_spacing) and z_spacing > 0.0 and z_axis.shape == (3,)
				and np.isfinite(z_axis).all()):
			z_step = z_axis * z_spacing
			matrix = np.column_stack((sx[0], sy[0], z_step))
			integer_positions = np.arange(len(metadata), dtype=np.float64)[:, None] * z_step
			if (np.allclose(sx, sx[0], rtol=0.0, atol=1e-10)
					and np.allclose(sy, sy[0], rtol=0.0, atol=1e-10)
					and np.allclose(positions, positions[0] + integer_positions, rtol=0.0, atol=1e-8)
					and all(np.isclose(float(m.voxel_spacing[2]), z_spacing, rtol=0.0, atol=1e-10)
						for m in metadata)):
				geometry = RegularGridGeometry(shape, positions[0], matrix,
					thickness, frame, provenance="declared")
				return geometry, geometry.kind, None, stack
		classification = classify_slice_stack(stack,
			position_tolerance_mm=position_tolerance_mm,
			inplane_tolerance_mm=inplane_tolerance_mm)
		return stack, classification.kind, classification, stack

	@property
	def geometry_status(self):
		"""Return the current source classification; inspect volume_geometry for authority type."""
		return self._geometry_status

	@property
	def geometry_classification(self):
		"""Return cached diagnostics for the currently authoritative slice stack."""
		return self._geometry_classification

	@property
	def source_geometry_stack(self):
		"""Return the original per-slice source geometry retained as provenance."""
		return self._geometry_source_stack

	@property
	def source_geometry_classification(self):
		"""Return first captured source-stack classification diagnostics, independent of edits."""
		return self._geometry_source_classification

	def finalize_geometry(self, *, frame_of_reference=None, adopt_regular_fit=False,
						  regular_fit_tolerance_mm=1e-8, regular_fit_corner_tolerance_mm=1e-8):
		"""Validate and freeze currently assembled per-slice geometry atomically.

		A tolerance-qualified affine fit is diagnostic only unless the caller
		explicitly opts into adopting it. Declared regular center steps are built
		directly from metadata rather than refitted. Repeated calls on a finalized
		view are idempotent.
		"""
		if isinstance(self._metadata, tuple) and self._volume_geometry is not None:
			return self._geometry_status
		self._validate_volume_storage()
		if not self.metadata or len(self.metadata) != self.shape[0]:
			self._commit_geometry(None, GeometryKind.INCOMPLETE, classify_slice_stack(None),
				self.metadata, None, freeze_metadata=False)
			return self._geometry_status
		if not all(bool(getattr(m, "geometry_declared", False)) for m in self.metadata):
			incomplete = any(getattr(m, "geometry_error", None) for m in self.metadata)
			status = GeometryKind.INCOMPLETE if incomplete else GeometryKind.UNKNOWN
			self._commit_geometry(None, status, classify_slice_stack(None),
				self.metadata, None, freeze_metadata=False)
			return self._geometry_status
		geometry, status, classification, source = self._geometry_from_metadata(
			self.metadata, self.shape, position_tolerance_mm=regular_fit_tolerance_mm,
			inplane_tolerance_mm=regular_fit_corner_tolerance_mm)
		if frame_of_reference is not None:
			if isinstance(geometry, RegularGridGeometry):
				geometry = RegularGridGeometry(geometry.shape_zyx, geometry.origin_xyz,
					geometry.matrix_xyz, geometry.acquisition_slice_thickness_mm,
					frame_of_reference, geometry.coordinate_convention, geometry.provenance)
			else:
				geometry = SliceStackGeometry(geometry.shape_zyx, geometry.origins_xyz,
					geometry.step_x_xyz, geometry.step_y_xyz,
					geometry.acquisition_slice_thickness_mm, frame_of_reference,
					geometry.coordinate_convention, geometry.provenance)
		if adopt_regular_fit and classification is not None and classification.candidate is not None:
			if (classification.max_fitted_position_residual_mm is None
					or classification.max_fitted_sample_corner_displacement_mm is None
					or classification.max_fitted_position_residual_mm > classification.position_tolerance_mm
					or classification.max_fitted_sample_corner_displacement_mm > classification.inplane_tolerance_mm):
				raise GeometryError("regular-fit adoption exceeds explicit source-preservation tolerances")
			candidate = classification.candidate
			geometry = RegularGridGeometry(candidate.shape_zyx, candidate.origin_xyz,
				candidate.matrix_xyz, candidate.acquisition_slice_thickness_mm,
				frame_of_reference or candidate.frame_of_reference,
				candidate.coordinate_convention, "inferred")
			status = geometry.kind
		self._commit_geometry(geometry, status, classification,
			self._metadata_for_geometry(geometry, self.metadata), source)
		return self._geometry_status

	def _validate_volume_storage(self):
		"""Reject storage/shape/geometry disagreement before physical operations."""
		actual = self._storage_shape(self.m_volume)
		if actual != tuple(self.shape):
			raise GeometryError("voxel storage dimensions differ from the declared volume shape")
		if self._volume_geometry is not None and actual != tuple(self._volume_geometry.shape_zyx):
			raise GeometryError("voxel storage dimensions differ from authoritative geometry")
		return actual

	def replace_geometry(self, geometry):
		"""Atomically replace intrinsic geometry without touching voxel storage."""
		self._validate_volume_storage()
		if not isinstance(geometry, (RegularGridGeometry, SliceStackGeometry)):
			raise TypeError("geometry must be RegularGridGeometry or SliceStackGeometry")
		if tuple(geometry.shape_zyx) != tuple(self._storage_shape(self.m_volume)):
			raise GeometryError("geometry shape must match the voxel array")
		classification = None
		if isinstance(geometry, RegularGridGeometry):
			status = geometry.kind
		else:
			classification = classify_slice_stack(geometry)
			status = classification.kind
		metadata = self._metadata_for_geometry(geometry, self.metadata)
		source_stack = self._geometry_source_stack
		if source_stack is None and isinstance(geometry, SliceStackGeometry):
			source_stack = geometry
		self._commit_geometry(geometry, status, classification, metadata, source_stack)

	def _sync_legacy_metadata_from_geometry(self):
		"""Refresh legacy per-slice metadata as a derived compatibility view."""
		geometry = self._volume_geometry
		if geometry is None:
			self._metadata = ()
		else:
			self._metadata = self._metadata_for_geometry(geometry, self.metadata)
		

	@property
	def is_transparent(self):
		return (not self.m_renderSurfaceSplats and self.m_renderSplats
			and self.m_splat_transparent)

	def test_gauss(self):
		from scipy.ndimage import gaussian_filter
		#volume = np.array(trójwymiarowa_lista)  # zamień 'trójwymiarowa_lista' na swoją listę
		
		sigma = 3  # Parametr sigma kontroluje stopień rozmycia
		if isinstance(self.m_volume, np.ndarray) and self.m_volume.dtype.kind in 'iu':
			self.m_volume = gaussian_filter(self.m_volume, sigma=sigma, output=np.float64)
		else:
			self.m_volume = gaussian_filter(self.m_volume, sigma=sigma)
		self.mark_dicom_pixel_data_modified()

	def aply_window(self, x, c, w, ymin=0.0, ymax=1.0):
		'''	windowing C.11.2.1.2.1 Default LINEAR Function
			c - window center, w - window width
			ymin, ymax - destination data intensity range
		'''
		input_array = np.asarray(x)
		output_dtype = np.float64 if input_array.dtype.kind in 'iu' else None
		y = np.zeros_like(x, dtype=output_dtype)
		y[x <= (c - 0.5 - (w - 1) / 2)] = ymin
		y[x > (c - 0.5 + (w - 1) / 2)] = ymax
		y[(x > (c - 0.5 - (w - 1) / 2)) & (x <= (c - 0.5 + (w - 1) / 2))] = \
			((x[(x > (c - 0.5 - (w - 1) / 2)) & (x <= (c - 0.5 + (w - 1) / 2))] - (c - 0.5)) / (w - 1) + 0.5) * (
					ymax - ymin) + ymin
		return y

	def show_histogram(self):
		data = np.array(self.m_volume).flatten()

		#data = data.clip(lower=data.quantile(0.1), upper=data.quantile(0.9))
		#data = data.clip(lower=0, upper=4096)
		
		biny = np.round(np.arange(0, 1.01, 0.01),2)

		# wygeneruj histogram i zapisz wyniki
		counts, bins = np.histogram(data, bins=biny)

		# wypisz krawędzie binów i częstości
		for i in range(len(bins)-1):
			print(f"Bin: ({bins[i]}, {bins[i+1]}), Częstość: {counts[i]}")

		plt.hist(bins[:-1], bins, weights=counts)

		plt.title('Histogram')
		plt.xlabel('Wartości')
		plt.ylabel('Częstotliwość')
		plt.grid(axis='y', alpha=0.5)
		plt.show()


	def _volume_array(self):
		"""Return the current voxel buffer as a NumPy array."""
		return np.asarray(self.m_volume)

	def get_plane_count(self, plane="XY"):
		"""Return the number of slices available for the requested anatomical plane."""
		shape = self.shape
		if plane == "YZ":
			return int(shape[2])
		if plane == "ZX":
			return int(shape[1])
		return int(shape[0])

	def get_slice_array(self, index, plane="XY"):
		"""Return one 2D slice as a float32 array for the selected plane."""
		volume = self._volume_array()
		if volume.ndim != 3:
			raise ValueError("Volumetric data must be a 3D array.")

		if plane == "YZ":
			index = int(np.clip(index, 0, volume.shape[2] - 1))
			return volume[:, :, index].T.astype(np.float32, copy=False)

		if plane == "ZX":
			index = int(np.clip(index, 0, volume.shape[1] - 1))
			return volume[:, index, :].astype(np.float32, copy=False)

		index = int(np.clip(index, 0, volume.shape[0] - 1))
		return volume[index, :, :].astype(np.float32, copy=False)

	def _reduce_projection_stack(self, sampled_stack, mode="mean", step_mm=1.0, xray_gain=0.03):
		"""Reduce a stack of samples into one 2D projection image."""
		mode = str(mode).lower()
		step_mm = max(1e-6, float(step_mm))
		xray_gain = max(1e-6, float(xray_gain))

		if mode == "sum":
			return np.sum(sampled_stack, axis=0)
		if mode == "max":
			return np.max(sampled_stack, axis=0)
		if mode == "min":
			return np.min(sampled_stack, axis=0)
		if mode == "xray":
			line_integral = np.sum(sampled_stack, axis=0) * step_mm
			# Preview-friendly pseudo-radiograph with smoother low-end response.
			# Log compression keeps weak structures visible without requiring very large gains.
			return np.log1p(xray_gain * line_integral)
		return np.mean(sampled_stack, axis=0)

	def _xray_display_range(self, image):
		"""Return a robust display range for pseudo-Xray preview images."""
		image = np.asarray(image, dtype=np.float32)
		finite_values = image[np.isfinite(image)]
		if finite_values.size == 0:
			return (0.0, 1.0)

		vmin = float(np.min(finite_values))
		vmax = float(np.percentile(finite_values, 99.5))
		if vmax <= vmin:
			vmax = float(np.max(finite_values))
		if vmax <= vmin:
			vmax = vmin + 1.0
		return (vmin, vmax)

	def _map_to_xray_attenuation(self, volume, use_display_window=False):
		"""Map scalar voxel intensities into a positive attenuation proxy for pseudo-Xray."""
		volume = np.asarray(volume, dtype=np.float32)

		if use_display_window:
			low = float(self.m_minDisplWin)
			high = float(self.m_maxDisplWin)
			if high <= low:
				high = low + 1.0
			clipped = np.clip(volume, low, high)
			return (clipped - low) / (high - low)

		# Fallback tuned for CT-like HU ranges: air -> low attenuation, dense tissue/bone -> high.
		low = -1000.0
		high = 2000.0
		clipped = np.clip(volume, low, high)
		return (clipped - low) / (high - low)

	def get_projection_array(self, plane="XY", use_display_window=False, projection_mode="mean", xray_gain=0.03):
		"""Return a projection image for the selected plane."""
		source = self._volume_array()
		reduction_mode = str(projection_mode).lower()
		# Max/min commute with the monotonic float32 conversion. Keep the
		# conversion-before-reduction path for sum/mean, whose rounding depends
		# on the source values and reduction axis.
		if reduction_mode in ("max", "min") and not use_display_window:
			volume = source
		else:
			volume = source.astype(np.float32, copy=False)
		if volume.ndim != 3:
			raise ValueError("Volumetric data must be a 3D array.")

		if projection_mode == "xray":
			volume = self._map_to_xray_attenuation(
				volume,
				use_display_window=use_display_window,
			)
		elif use_display_window:
			volume = np.clip(volume, self.m_minDisplWin, self.m_maxDisplWin)

		_origin, _basis, spacing = self.get_volume_geometry()
		if plane == "YZ":
			stack = np.transpose(volume, (2, 1, 0))
			return self._reduce_projection_stack(stack, mode=projection_mode, step_mm=spacing[0], xray_gain=xray_gain).astype(np.float32, copy=False)
		if plane == "ZX":
			stack = np.transpose(volume, (1, 0, 2))
			return self._reduce_projection_stack(stack, mode=projection_mode, step_mm=spacing[1], xray_gain=xray_gain).astype(np.float32, copy=False)
		return self._reduce_projection_stack(volume, mode=projection_mode, step_mm=spacing[2], xray_gain=xray_gain).astype(np.float32, copy=False)

	def normalize_slice_to_uint8(self, image, use_display_window=False, invert=False, fixed_range=None, gamma=1.0):
		"""Normalize a 2D float image into an 8-bit grayscale preview buffer."""
		image = np.asarray(image, dtype=np.float32)

		if fixed_range is not None:
			vmin = float(fixed_range[0])
			vmax = float(fixed_range[1])
		elif use_display_window:
			vmin = float(self.m_minDisplWin)
			vmax = float(self.m_maxDisplWin)
		else:
			vmin = float(np.nanmin(image))
			vmax = float(np.nanmax(image))

		if not np.isfinite(vmin):
			vmin = 0.0
		if not np.isfinite(vmax):
			vmax = vmin + 1.0
		if vmax <= vmin:
			vmax = vmin + 1.0

		normalized = np.clip((image - vmin) / (vmax - vmin), 0.0, 1.0)
		gamma = max(1e-6, float(gamma))
		if abs(gamma - 1.0) > 1e-6:
			normalized = np.power(normalized, 1.0 / gamma)
		if invert:
			normalized = 1.0 - normalized

		return np.ascontiguousarray(np.round(normalized * 255.0).astype(np.uint8))

	def get_preview_qimage(self, index, plane="XY", use_display_window=False, invert=False, rtg=False,
	                      projection_mode="mean", xray_gain=0.03, xray_gamma=1.0):
		"""Build a QImage preview for one slice or projection."""
		if rtg:
			image = self.get_projection_array(
				plane=plane,
				use_display_window=use_display_window,
				projection_mode=projection_mode,
				xray_gain=xray_gain,
			)
		else:
			image = self.get_slice_array(index=index, plane=plane)

		buffer = self.normalize_slice_to_uint8(
			image=image,
			use_display_window=(use_display_window and (not rtg or projection_mode != "xray")),
			invert=invert,
			fixed_range=self._xray_display_range(image) if (rtg and projection_mode == "xray") else None,
			gamma=xray_gamma if (rtg and projection_mode == "xray") else 1.0,
		)
		height, width = buffer.shape
		qimage = QImage(buffer.data, width, height, buffer.strides[0], QImage.Format_Grayscale8)
		return qimage.copy()

	def _reduce_slab_samples(self, sampled_stack, slab_mode="mean", step_mm=1.0, xray_gain=0.03):
		"""Reduce stacked slab samples into one 2D preview image."""
		slab_mode = str(slab_mode).lower()
		if slab_mode == "max":
			return np.max(sampled_stack, axis=0)
		if slab_mode == "min":
			return np.min(sampled_stack, axis=0)
		if slab_mode == "center":
			return sampled_stack[len(sampled_stack) // 2]
		return self._reduce_projection_stack(sampled_stack, mode=slab_mode, step_mm=step_mm, xray_gain=xray_gain)

	def _slab_offsets(self, slab_thickness_mm=0.0, slab_samples=1):
		"""Return world-space offsets along the slab normal."""
		slab_samples = max(1, int(slab_samples))
		slab_thickness_mm = max(0.0, float(slab_thickness_mm))
		if slab_samples == 1 or slab_thickness_mm <= 0.0:
			return np.array([0.0], dtype=np.float32)
		return np.linspace(
			-slab_thickness_mm / 2.0,
			slab_thickness_mm / 2.0,
			slab_samples,
			dtype=np.float32,
		)

	def get_slice_array_slab(self, index, plane="XY", slab_thickness_mm=0.0, slab_samples=1,
	                        slab_mode="mean", use_display_window=False, xray_gain=0.03):
		"""Return one orthogonal slice or slab reduced along the selected plane normal."""
		slab_samples = max(1, int(slab_samples))
		slab_thickness_mm = max(0.0, float(slab_thickness_mm))
		if slab_samples == 1 or slab_thickness_mm <= 0.0:
			return self.get_slice_array(index=index, plane=plane)

		volume = self._volume_array()
		slab_mode = str(slab_mode).lower()
		if slab_mode == "xray":
			volume = self._map_to_xray_attenuation(volume, use_display_window=use_display_window)
		elif not (volume.dtype == np.float32 or
		          (volume.dtype.kind in "iu" and volume.dtype.itemsize <= 2)):
			volume = volume.astype(np.float32, copy=False)
		origin, basis, spacing = self.get_volume_geometry()
		offsets = self._slab_offsets(slab_thickness_mm=slab_thickness_mm, slab_samples=slab_samples)
		step_mm = float(abs(offsets[1] - offsets[0])) if len(offsets) > 1 else float(spacing[0] if plane == "YZ" else spacing[1] if plane == "ZX" else spacing[2])

		if plane == "YZ":
			axis_index = 0
			base_voxel = np.array([float(index), 0.0, 0.0], dtype=np.float32)
			height = volume.shape[1]
			width = volume.shape[0]
			x_coords = np.arange(width, dtype=np.float32)
			y_coords = np.arange(height, dtype=np.float32)
			grid_x, grid_y = np.meshgrid(x_coords, y_coords)
			base_points_voxel = np.stack([
				np.full_like(grid_x, base_voxel[0]),
				grid_y,
				grid_x,
			], axis=-1)
		elif plane == "ZX":
			axis_index = 1
			base_voxel = np.array([0.0, float(index), 0.0], dtype=np.float32)
			height = volume.shape[0]
			width = volume.shape[2]
			x_coords = np.arange(width, dtype=np.float32)
			y_coords = np.arange(height, dtype=np.float32)
			grid_x, grid_y = np.meshgrid(x_coords, y_coords)
			base_points_voxel = np.stack([
				grid_x,
				np.full_like(grid_x, base_voxel[1]),
				grid_y,
			], axis=-1)
		else:
			axis_index = 2
			base_voxel = np.array([0.0, 0.0, float(index)], dtype=np.float32)
			height = volume.shape[1]
			width = volume.shape[2]
			x_coords = np.arange(width, dtype=np.float32)
			y_coords = np.arange(height, dtype=np.float32)
			grid_x, grid_y = np.meshgrid(x_coords, y_coords)
			base_points_voxel = np.stack([
				grid_x,
				grid_y,
				np.full_like(grid_x, base_voxel[2]),
			], axis=-1)

		base_world = self.voxel_to_world(base_points_voxel.reshape(-1, 3).T).T.reshape(height, width, 3)
		normal_world = basis[:, axis_index]
		normal_world = normal_world / max(np.linalg.norm(normal_world), 1e-8)

		sampled_images = []
		for offset in offsets:
			points_world = base_world + offset * normal_world[None, None, :]
			points_voxel = self.world_to_voxel(points_world.reshape(-1, 3).T).T.reshape(height, width, 3)
			sampled = map_coordinates(
				volume,
				[
					points_voxel[:, :, 2].ravel(),
					points_voxel[:, :, 1].ravel(),
					points_voxel[:, :, 0].ravel(),
				],
				order=1,
				mode='constant',
				cval=0.0 if slab_mode == "xray" else float(self.m_min),
				output=np.float32,
			).reshape(height, width)
			sampled_images.append(sampled.astype(np.float32, copy=False))

		return self._reduce_slab_samples(
			np.stack(sampled_images, axis=0),
			slab_mode=slab_mode,
			step_mm=step_mm,
			xray_gain=xray_gain,
		).astype(np.float32, copy=False)

	def _axis_vector_from_name(self, axis_name):
		"""Return a unit world axis vector for a short axis name."""
		axis_name = str(axis_name).upper()
		if axis_name == "Y":
			return np.array([0.0, 1.0, 0.0], dtype=np.float32)
		if axis_name == "Z":
			return np.array([0.0, 0.0, 1.0], dtype=np.float32)
		return np.array([1.0, 0.0, 0.0], dtype=np.float32)

	def _rotation_matrix_world(self, axis_vector, angle_degrees):
		"""Build a world-space rotation matrix from axis-angle parameters."""
		axis_vector = np.asarray(axis_vector, dtype=np.float32)
		norm = np.linalg.norm(axis_vector)
		if norm <= 0.0:
			return np.eye(3, dtype=np.float32)

		axis_vector = axis_vector / norm
		angle_radians = np.deg2rad(float(angle_degrees))
		cos_angle = np.cos(angle_radians)
		sin_angle = np.sin(angle_radians)
		one_minus_cos = 1.0 - cos_angle
		x_val, y_val, z_val = axis_vector

		return np.array([
			[
				cos_angle + x_val * x_val * one_minus_cos,
				x_val * y_val * one_minus_cos - z_val * sin_angle,
				x_val * z_val * one_minus_cos + y_val * sin_angle,
			],
			[
				y_val * x_val * one_minus_cos + z_val * sin_angle,
				cos_angle + y_val * y_val * one_minus_cos,
				y_val * z_val * one_minus_cos - x_val * sin_angle,
			],
			[
				z_val * x_val * one_minus_cos - y_val * sin_angle,
				z_val * y_val * one_minus_cos + x_val * sin_angle,
				cos_angle + z_val * z_val * one_minus_cos,
			],
		], dtype=np.float32)

	def _oblique_basis_world(self, base_right, base_up, base_normal,
	                         yaw_degrees=0.0, pitch_degrees=0.0,
	                         yaw_axis="Y", pitch_axis="X"):
		"""Rotate the default slice basis around selected world axes."""
		rotation_yaw = self._rotation_matrix_world(
			self._axis_vector_from_name(yaw_axis),
			yaw_degrees,
		)
		rotation_pitch = self._rotation_matrix_world(
			self._axis_vector_from_name(pitch_axis),
			pitch_degrees,
		)
		rotation_total = rotation_pitch @ rotation_yaw

		right_world = rotation_total @ np.asarray(base_right, dtype=np.float32)
		up_world = rotation_total @ np.asarray(base_up, dtype=np.float32)
		normal_world = rotation_total @ np.asarray(base_normal, dtype=np.float32)

		normal_world /= max(np.linalg.norm(normal_world), 1e-8)
		right_world = np.cross(up_world, normal_world)
		if np.linalg.norm(right_world) < 1e-6:
			fallback_axis = self._axis_vector_from_name("X")
			right_world = np.cross(fallback_axis, normal_world)
		right_world /= max(np.linalg.norm(right_world), 1e-8)
		up_world = np.cross(normal_world, right_world)
		up_world /= max(np.linalg.norm(up_world), 1e-8)
		return right_world, up_world, normal_world

	def get_volume_geometry(self):
		"""Return the legacy G1 origin, unit axes and XYZ spacing tuple.

		G2 requires :meth:`get_volume_affine`; absent or incomplete geometry is
		rejected rather than replaced with an identity grid.
		"""
		self._validate_volume_storage()
		geometry = self._volume_geometry
		if not isinstance(geometry, RegularGridGeometry):
			raise GeometryError(f"regular grid geometry is unavailable ({self._geometry_status.value})")
		if geometry.kind is not GeometryKind.G1:
			raise GeometryError("get_volume_geometry supports orthogonal G1 grids only; use get_volume_affine for G2")
		spacing = geometry.step_lengths.copy()
		basis = (geometry.matrix_xyz / geometry.step_lengths[None, :]).copy()
		return geometry.origin_xyz.copy(), basis, spacing

	def get_volume_affine(self):
		"""Return the authoritative regular-grid 4x4 affine for G1 or G2."""
		self._validate_volume_storage()
		if not isinstance(self._volume_geometry, RegularGridGeometry):
			raise GeometryError(f"regular affine geometry is unavailable ({self._geometry_status.value})")
		return self._volume_geometry.affine_4x4

	def voxel_to_world(self, point_xyz):
		"""Convert G1 voxel indices using the legacy coordinate convention."""
		self._validate_volume_storage()
		if isinstance(self._volume_geometry, RegularGridGeometry):
			if self._volume_geometry.kind is not GeometryKind.G1:
				raise GeometryError("voxel_to_world supports G1 only; use voxel_to_local_affine for G2")
			points = np.asarray(point_xyz)
			return (self._volume_geometry.index_to_local(points.T).T
				if points.ndim > 1 and points.shape[0] == 3
				else self._volume_geometry.index_to_local(points))
		origin, basis, spacing = self.get_volume_geometry()
		point_xyz = np.asarray(point_xyz, dtype=np.float32)
		if point_xyz.ndim == 1:
			scaled = point_xyz * spacing
			return origin + basis @ scaled

		scaled = point_xyz * spacing[:, None]
		return origin[:, None] + basis @ scaled

	def voxel_to_local_affine(self, point_xyz):
		"""Map XYZ indices through an explicit G1/G2 regular-grid affine."""
		self._validate_volume_storage()
		if not isinstance(self._volume_geometry, RegularGridGeometry):
			raise GeometryError(f"regular affine geometry is unavailable ({self._geometry_status.value})")
		points = np.asarray(point_xyz)
		return (self._volume_geometry.index_to_local(points.T).T
			if points.ndim > 1 and points.shape[0] == 3
			else self._volume_geometry.index_to_local(points))

	def world_to_voxel(self, point_world):
		"""Convert G1 points using the legacy coordinate convention."""
		self._validate_volume_storage()
		if isinstance(self._volume_geometry, RegularGridGeometry):
			if self._volume_geometry.kind is not GeometryKind.G1:
				raise GeometryError("world_to_voxel supports G1 only; use local_to_voxel_affine for G2")
			points = np.asarray(point_world)
			return (self._volume_geometry.local_to_index(points.T).T
				if points.ndim > 1 and points.shape[0] == 3
				else self._volume_geometry.local_to_index(points))
		origin, basis, spacing = self.get_volume_geometry()
		point_world = np.asarray(point_world, dtype=np.float32)
		transform = basis @ np.diag(spacing)
		inverse = np.linalg.inv(transform)
		if point_world.ndim == 1:
			return inverse @ (point_world - origin)

		return inverse @ (point_world - origin[:, None])

	def local_to_voxel_affine(self, point_world):
		"""Map local XYZ points through an explicit G1/G2 regular-grid affine."""
		self._validate_volume_storage()
		if not isinstance(self._volume_geometry, RegularGridGeometry):
			raise GeometryError(f"regular affine geometry is unavailable ({self._geometry_status.value})")
		points = np.asarray(point_world)
		return (self._volume_geometry.local_to_index(points.T).T
			if points.ndim > 1 and points.shape[0] == 3
			else self._volume_geometry.local_to_index(points))

	def _normalize_basis_world(self, basis_world):
		"""Return float64 unit directions with axes stored in columns."""
		basis_world = np.asarray(basis_world, dtype=np.float64)
		if basis_world.shape != (3, 3):
			raise ValueError("target_basis_world must be a 3x3 matrix with axes in columns.")

		normalized_basis = basis_world.copy()
		for axis_idx in range(3):
			axis_vector = normalized_basis[:, axis_idx]
			norm = float(np.linalg.norm(axis_vector))
			if norm <= 1e-8:
				raise ValueError("Every target basis axis must have non-zero length.")
			normalized_basis[:, axis_idx] = axis_vector / norm
		return normalized_basis

	def _build_geometry_for_grid(self, target_origin_world, target_basis_world,
							  target_spacing_xyz, target_shape_zyx):
		"""Construct the declared target affine directly in float64."""
		origin = np.asarray(target_origin_world, dtype=np.float64)
		basis = self._normalize_basis_world(target_basis_world)
		spacing = np.asarray(target_spacing_xyz, dtype=np.float64)
		shape = tuple(self._validated_integer(v, "target shape dimension") for v in target_shape_zyx)
		if origin.shape != (3,) or not np.isfinite(origin).all():
			raise GeometryError("target origin must contain three finite coordinates")
		if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0.0):
			raise GeometryError("target spacing must contain three positive finite values")
		if len(shape) != 3 or any(v < 0 for v in shape):
			raise GeometryError("target shape must contain three nonnegative integers")
		frame = getattr(self._volume_geometry, "frame_of_reference", None)
		matrix = basis * spacing[None, :]
		return RegularGridGeometry(shape, origin, matrix, None, frame,
			"object-local-mm", "declared")

	def _build_metadata_for_grid(self, target_origin_world, target_basis_world, target_spacing_xyz, target_shape_zyx):
		"""Return compatibility metadata for a directly constructed float64 grid."""
		geometry = self._build_geometry_for_grid(target_origin_world, target_basis_world,
			target_spacing_xyz, target_shape_zyx)
		metadata = []
		for source in self._metadata_for_geometry(geometry):
			item = SliceMetadata()
			for name, value in vars(source).items():
				setattr(item, name, list(value) if isinstance(value, (list, tuple)) else value)
			metadata.append(item)
		return metadata

	def _valid_voxel_mask(self, points_voxel, volume_shape):
		"""Return a mask of sampling points that fall inside the source voxel domain."""
		points_voxel = np.asarray(points_voxel, dtype=np.float32)
		columns = int(volume_shape[2])
		rows = int(volume_shape[1])
		layers = int(volume_shape[0])
		return (
			(points_voxel[:, :, 0] >= 0.0) & (points_voxel[:, :, 0] <= float(columns - 1)) &
			(points_voxel[:, :, 1] >= 0.0) & (points_voxel[:, :, 1] <= float(rows - 1)) &
			(points_voxel[:, :, 2] >= 0.0) & (points_voxel[:, :, 2] <= float(layers - 1))
		)

	def _transform_world_points(self, point_world, transform_matrix):
		"""Apply a 4x4 homogeneous transform to one world point or a 3xN point matrix."""
		point_world = np.asarray(point_world, dtype=np.float32)
		transform_matrix = np.asarray(transform_matrix, dtype=np.float32)
		if transform_matrix.shape != (4, 4):
			raise ValueError("transform_matrix must be a 4x4 homogeneous matrix.")

		if point_world.ndim == 1:
			point_h = np.ones(4, dtype=np.float32)
			point_h[:3] = point_world
			return (transform_matrix @ point_h)[:3]

		points_h = np.vstack((
			point_world,
			np.ones((1, point_world.shape[1]), dtype=np.float32),
		))
		return (transform_matrix @ points_h)[:3, :]

	def resample_to_grid(self, target_origin_world, target_basis_world, target_spacing_xyz, target_shape_zyx,
	                     interpolation="linear", fill_value=None, label_suffix="resampled",
	                     source_world_from_target_world=None, return_valid_mask=False):
		"""Resample the volume into a new world-space voxel grid and return a new Volumetric object."""
		source = self._volume_array()
		if source.ndim != 3:
			raise ValueError("Volumetric data must be a 3D array.")

		target_origin_world = np.asarray(target_origin_world, dtype=np.float64)
		if target_origin_world.shape != (3,):
			raise ValueError("target_origin_world must be a 3-element world coordinate.")

		target_basis_world = self._normalize_basis_world(target_basis_world)
		target_spacing_xyz = np.asarray(target_spacing_xyz, dtype=np.float64)
		if target_spacing_xyz.shape != (3,):
			raise ValueError("target_spacing_xyz must be a 3-element spacing vector.")
		if np.any(target_spacing_xyz <= 0.0):
			raise ValueError("target_spacing_xyz must contain only positive values.")

		layers, rows, columns = tuple(self._validated_integer(v, "target shape dimension") for v in target_shape_zyx)
		if layers <= 0 or rows <= 0 or columns <= 0:
			raise ValueError("target_shape_zyx must contain positive dimensions.")

		interpolation = str(interpolation).lower()
		order_by_interpolation = {
			"nearest": 0,
			"linear": 1,
			"cubic": 3,
		}
		if interpolation not in order_by_interpolation:
			raise ValueError("interpolation must be one of: nearest, linear, cubic.")
		if (interpolation != "cubic" and
		        (source.dtype == np.float32 or
		         (source.dtype.kind in "iu" and source.dtype.itemsize <= 2))):
			volume = source
		else:
			volume = source.astype(np.float32, copy=False)

		if fill_value is None:
			fill_value = float(self.m_min)
		else:
			fill_value = float(fill_value)

		if source_world_from_target_world is None:
			source_world_from_target_world = np.eye(4, dtype=np.float32)
		else:
			source_world_from_target_world = np.asarray(source_world_from_target_world, dtype=np.float32)
			if source_world_from_target_world.shape != (4, 4):
				raise ValueError("source_world_from_target_world must be a 4x4 homogeneous matrix.")

		x_coords = np.arange(columns, dtype=np.float32)
		y_coords = np.arange(rows, dtype=np.float32)
		grid_x, grid_y = np.meshgrid(x_coords, y_coords)
		output_volume = np.empty((layers, rows, columns), dtype=np.float32)
		valid_volume = np.zeros((layers, rows, columns), dtype=bool) if return_valid_mask else None
		coefficients = (spline_filter(volume, order=3, output=np.float64, mode="constant")
		                if interpolation == "cubic" else None)

		for layer_idx in range(layers):
			slice_origin_world = target_origin_world + target_basis_world[:, 2] * (float(layer_idx) * target_spacing_xyz[2])
			points_world = (
				slice_origin_world[None, None, :]
				+ (grid_x[:, :, None] * target_spacing_xyz[0]) * target_basis_world[:, 0][None, None, :]
				+ (grid_y[:, :, None] * target_spacing_xyz[1]) * target_basis_world[:, 1][None, None, :]
			)
			source_points_world = self._transform_world_points(
				points_world.reshape(-1, 3).T,
				source_world_from_target_world,
			)
			points_voxel = self.world_to_voxel(source_points_world).T.reshape(rows, columns, 3)
			if return_valid_mask:
				valid_volume[layer_idx] = self._valid_voxel_mask(points_voxel, volume.shape)
			sampled_slice = map_coordinates(
				coefficients if coefficients is not None else volume,
				[
					points_voxel[:, :, 2].ravel(),
					points_voxel[:, :, 1].ravel(),
					points_voxel[:, :, 0].ravel(),
				],
				order=order_by_interpolation[interpolation],
				mode='constant',
				cval=fill_value,
				output=np.float32,
				prefilter=False,
			).reshape(rows, columns)
			output_volume[layer_idx] = sampled_slice.astype(np.float32, copy=False)

		resampled = Volumetric()
		resampled.label = f"{self.label}_{label_suffix}" if label_suffix else self.label
		resampled.description = self.description
		resampled.m_volume = output_volume
		resampled.shape = output_volume.shape
		resampled.replace_geometry(self._build_geometry_for_grid(
			target_origin_world=target_origin_world,
			target_basis_world=target_basis_world,
			target_spacing_xyz=target_spacing_xyz,
			target_shape_zyx=output_volume.shape,
		))
		resampled.copy_dicom_state_from(self, preserve_original_tags=False)
		resampled.adjustMinMax()
		if return_valid_mask:
			return resampled, valid_volume
		return resampled

	def resample_like(self, other_volumetric, interpolation="linear", fill_value=None, label_suffix="resampled_like"):
		"""Resample this volume into the world-space voxel grid used by another volumetric object."""
		if not isinstance(other_volumetric, Volumetric):
			raise TypeError("other_volumetric must be an instance of Volumetric.")

		target_origin_world, target_basis_world, target_spacing_xyz = other_volumetric.get_volume_geometry()
		return self.resample_to_grid(
			target_origin_world=target_origin_world,
			target_basis_world=target_basis_world,
			target_spacing_xyz=target_spacing_xyz,
			target_shape_zyx=other_volumetric.shape,
			interpolation=interpolation,
			fill_value=fill_value,
			label_suffix=label_suffix,
		)

	def resample_like_global(self, other_volumetric, source_global_transform, target_global_transform,
	                         interpolation="linear", fill_value=None, label_suffix="matched_global"):
		"""Resample this volume into another volume grid while respecting both hierarchy transforms."""
		if not isinstance(other_volumetric, Volumetric):
			raise TypeError("other_volumetric must be an instance of Volumetric.")

		source_global_transform = np.asarray(source_global_transform, dtype=np.float32)
		target_global_transform = np.asarray(target_global_transform, dtype=np.float32)
		if source_global_transform.shape != (4, 4):
			raise ValueError("source_global_transform must be a 4x4 homogeneous matrix.")
		if target_global_transform.shape != (4, 4):
			raise ValueError("target_global_transform must be a 4x4 homogeneous matrix.")

		source_world_from_target_world = np.linalg.inv(source_global_transform) @ target_global_transform
		target_origin_world, target_basis_world, target_spacing_xyz = other_volumetric.get_volume_geometry()
		return self.resample_to_grid(
			target_origin_world=target_origin_world,
			target_basis_world=target_basis_world,
			target_spacing_xyz=target_spacing_xyz,
			target_shape_zyx=other_volumetric.shape,
			interpolation=interpolation,
			fill_value=fill_value,
			label_suffix=label_suffix,
			source_world_from_target_world=source_world_from_target_world,
		)

	@staticmethod
	def _volume_corners_world(volumetric, global_transform=None):
		"""Return the eight world-space corners of a volumetric bounding box."""
		if not isinstance(volumetric, Volumetric):
			raise TypeError("volumetric must be an instance of Volumetric.")

		origin_world, basis_world, spacing_xyz = volumetric.get_volume_geometry()
		global_transform = np.eye(4, dtype=np.float32) if global_transform is None else np.asarray(global_transform, dtype=np.float32)
		if global_transform.shape != (4, 4):
			raise ValueError("global_transform must be a 4x4 homogeneous matrix.")

		shape_xyz = np.array([volumetric.shape[2], volumetric.shape[1], volumetric.shape[0]], dtype=np.float32)
		max_indices_xyz = np.maximum(shape_xyz - 1.0, 0.0)
		local_corners = []
		for x_idx in (0.0, max_indices_xyz[0]):
			for y_idx in (0.0, max_indices_xyz[1]):
				for z_idx in (0.0, max_indices_xyz[2]):
					local_corner = origin_world + basis_world @ np.array([
						x_idx * spacing_xyz[0],
						y_idx * spacing_xyz[1],
						z_idx * spacing_xyz[2],
					], dtype=np.float32)
					local_corners.append(local_corner)

		local_corners = np.asarray(local_corners, dtype=np.float32)
		corners_h = np.column_stack((local_corners, np.ones(local_corners.shape[0], dtype=np.float32)))
		return (global_transform @ corners_h.T).T[:, :3]

	@classmethod
	def compute_common_grid_global(cls, source_volumes, source_global_transforms, spacing_policy="reference",
	                               reference_volume=None, reference_global_transform=None, manual_spacing_xyz=None,
	                               basis_policy="reference", align_origin=True):
		"""Compute one world-space voxel grid that can hold multiple transformed volumes."""
		if not source_volumes:
			raise ValueError("source_volumes must contain at least one volumetric object.")
		if len(source_volumes) != len(source_global_transforms):
			raise ValueError("source_volumes and source_global_transforms must have the same length.")

		normalized_policy = str(spacing_policy).lower()
		if normalized_policy not in ("reference", "finest", "coarsest", "manual"):
			raise ValueError("spacing_policy must be one of: reference, finest, coarsest, manual.")

		normalized_basis_policy = str(basis_policy).lower()
		if normalized_basis_policy not in ("reference", "global_xyz"):
			raise ValueError("basis_policy must be one of: reference, global_xyz.")

		if normalized_policy == "reference" or normalized_basis_policy == "reference":
			if reference_volume is None:
				raise ValueError("reference_volume is required for reference-based grid policies.")
			if not isinstance(reference_volume, Volumetric):
				raise TypeError("reference_volume must be an instance of Volumetric.")
			if reference_global_transform is None:
				raise ValueError("reference_global_transform is required for reference-based grid policies.")
			reference_global_transform = np.asarray(reference_global_transform, dtype=np.float32)
			if reference_global_transform.shape != (4, 4):
				raise ValueError("reference_global_transform must be a 4x4 homogeneous matrix.")

		if normalized_basis_policy == "reference":
			reference_origin_world, reference_basis_world, reference_spacing_xyz = reference_volume.get_volume_geometry()
			target_basis_world = reference_global_transform[:3, :3] @ reference_basis_world
			target_basis_world = source_volumes[0]._normalize_basis_world(target_basis_world)
		else:
			target_basis_world = np.eye(3, dtype=np.float32)
			reference_origin_world = None
			reference_spacing_xyz = None

		if normalized_policy == "manual":
			if manual_spacing_xyz is None:
				raise ValueError("manual_spacing_xyz is required when spacing_policy='manual'.")
			target_spacing_xyz = np.asarray(manual_spacing_xyz, dtype=np.float32)
		elif normalized_policy == "reference":
			target_spacing_xyz = np.asarray(reference_spacing_xyz, dtype=np.float32)
		else:
			spacing_candidates = []
			for source_vol, source_global_transform in zip(source_volumes, source_global_transforms):
				if not isinstance(source_vol, Volumetric):
					raise TypeError("Every source volume must be an instance of Volumetric.")
				_source_origin, source_basis_world, source_spacing_xyz = source_vol.get_volume_geometry()
				source_global_transform = np.asarray(source_global_transform, dtype=np.float32)
				world_steps = np.column_stack([
					source_global_transform[:3, :3] @ (source_basis_world[:, axis_idx] * source_spacing_xyz[axis_idx])
					for axis_idx in range(3)
				])
				spacing_candidates.extend(np.linalg.norm(world_steps, axis=0).astype(np.float32).tolist())

			picker = np.min if normalized_policy == "finest" else np.max
			iso_spacing = float(picker(np.asarray(spacing_candidates, dtype=np.float32)))
			target_spacing_xyz = np.array([iso_spacing, iso_spacing, iso_spacing], dtype=np.float32)

		if target_spacing_xyz.shape != (3,) or np.any(target_spacing_xyz <= 0.0):
			raise ValueError("Resolved target spacing must be a positive 3-element vector.")

		projection_mins = []
		projection_maxs = []
		for source_vol, source_global_transform in zip(source_volumes, source_global_transforms):
			corners_world = cls._volume_corners_world(source_vol, global_transform=source_global_transform)
			projected = corners_world @ target_basis_world
			projection_mins.append(projected.min(axis=0))
			projection_maxs.append(projected.max(axis=0))

		global_min_proj = np.min(np.stack(projection_mins, axis=0), axis=0)
		global_max_proj = np.max(np.stack(projection_maxs, axis=0), axis=0)

		if normalized_basis_policy == "reference" and align_origin:
			reference_origin_global = (reference_global_transform @ np.array([*reference_origin_world, 1.0], dtype=np.float32))[:3]
			reference_origin_proj = reference_origin_global @ target_basis_world
			start_indices = np.floor((global_min_proj - reference_origin_proj) / target_spacing_xyz)
			target_origin_proj = reference_origin_proj + start_indices * target_spacing_xyz
		elif align_origin:
			target_origin_proj = np.floor(global_min_proj / target_spacing_xyz) * target_spacing_xyz
		else:
			target_origin_proj = global_min_proj

		target_extent_proj = np.maximum(global_max_proj - target_origin_proj, 0.0)
		target_shape_xyz = np.maximum(1, np.ceil(target_extent_proj / target_spacing_xyz).astype(np.int32) + 1)
		target_origin_world = target_basis_world @ target_origin_proj.astype(np.float32)
		target_shape_zyx = (int(target_shape_xyz[2]), int(target_shape_xyz[1]), int(target_shape_xyz[0]))
		return target_origin_world.astype(np.float32), target_basis_world.astype(np.float32), target_spacing_xyz.astype(np.float32), target_shape_zyx

	@classmethod
	def merge_to_common_grid_global(cls, source_volumes, source_global_transforms, spacing_policy="reference",
	                                reference_volume=None, reference_global_transform=None, manual_spacing_xyz=None,
	                                basis_policy="reference", align_origin=True, interpolation="linear",
	                                merge_mode="max", fill_value=None, label="merged_common"):
		"""Compute a common world-space grid for multiple volumes and merge them into one result."""
		target_origin_world, target_basis_world, target_spacing_xyz, target_shape_zyx = cls.compute_common_grid_global(
			source_volumes=source_volumes,
			source_global_transforms=source_global_transforms,
			spacing_policy=spacing_policy,
			reference_volume=reference_volume,
			reference_global_transform=reference_global_transform,
			manual_spacing_xyz=manual_spacing_xyz,
			basis_policy=basis_policy,
			align_origin=align_origin,
		)
		return cls.merge_to_grid_global(
			source_volumes=source_volumes,
			source_global_transforms=source_global_transforms,
			target_origin_world=target_origin_world,
			target_basis_world=target_basis_world,
			target_spacing_xyz=target_spacing_xyz,
			target_shape_zyx=target_shape_zyx,
			interpolation=interpolation,
			merge_mode=merge_mode,
			fill_value=fill_value,
			label=label,
		)

	@staticmethod
	def _merge_resampled_arrays(sampled_arrays, valid_masks, merge_mode="max", fill_value=0.0):
		"""Merge arrays that already live on the same voxel grid using the selected conflict policy."""
		merge_mode = str(merge_mode).lower()
		if not sampled_arrays:
			raise ValueError("sampled_arrays must contain at least one resampled volume.")
		if len(sampled_arrays) != len(valid_masks):
			raise ValueError("sampled_arrays and valid_masks must have the same length.")

		stack = np.stack([np.asarray(arr, dtype=np.float32) for arr in sampled_arrays], axis=0)
		mask_stack = np.stack([np.asarray(mask, dtype=bool) for mask in valid_masks], axis=0)
		fill_value = float(fill_value)

		if merge_mode == "overwrite":
			result = np.full(stack.shape[1:], fill_value, dtype=np.float32)
			for idx in range(stack.shape[0]):
				current_mask = mask_stack[idx]
				result[current_mask] = stack[idx][current_mask]
			return result

		if merge_mode == "first_non_empty":
			result = np.full(stack.shape[1:], fill_value, dtype=np.float32)
			filled_mask = np.zeros(stack.shape[1:], dtype=bool)
			for idx in range(stack.shape[0]):
				current_mask = mask_stack[idx] & (~filled_mask)
				result[current_mask] = stack[idx][current_mask]
				filled_mask |= current_mask
			return result

		masked_stack = np.where(mask_stack, stack, np.nan).astype(np.float32, copy=False)
		with np.errstate(invalid='ignore'):
			if merge_mode == "max":
				result = np.nanmax(masked_stack, axis=0)
			elif merge_mode == "min":
				result = np.nanmin(masked_stack, axis=0)
			elif merge_mode == "sum":
				result = np.nansum(masked_stack, axis=0)
				result[np.sum(mask_stack, axis=0) == 0] = np.nan
			elif merge_mode == "mean":
				result = np.nanmean(masked_stack, axis=0)
			else:
				raise ValueError("merge_mode must be one of: max, min, mean, sum, overwrite, first_non_empty.")

		return np.nan_to_num(result, nan=fill_value).astype(np.float32, copy=False)

	@classmethod
	def merge_to_grid_global(cls, source_volumes, source_global_transforms, target_origin_world, target_basis_world,
	                         target_spacing_xyz, target_shape_zyx, interpolation="linear", merge_mode="max",
	                         fill_value=None, label="merged"):
		"""Resample multiple volumes into one world-space grid and merge them into a new Volumetric."""
		if not source_volumes:
			raise ValueError("source_volumes must contain at least one volumetric object.")
		if len(source_volumes) != len(source_global_transforms):
			raise ValueError("source_volumes and source_global_transforms must have the same length.")

		resampled_volumes = []
		valid_masks = []
		resolved_fill_value = float(source_volumes[0].m_min if fill_value is None else fill_value)

		for source_vol, source_global_transform in zip(source_volumes, source_global_transforms):
			if not isinstance(source_vol, Volumetric):
				raise TypeError("Every source volume must be an instance of Volumetric.")
			resampled, valid_mask = source_vol.resample_to_grid(
				target_origin_world=target_origin_world,
				target_basis_world=target_basis_world,
				target_spacing_xyz=target_spacing_xyz,
				target_shape_zyx=target_shape_zyx,
				interpolation=interpolation,
				fill_value=resolved_fill_value,
				label_suffix="merge_tmp",
				source_world_from_target_world=np.linalg.inv(np.asarray(source_global_transform, dtype=np.float32)),
				return_valid_mask=True,
			)
			resampled_volumes.append(np.asarray(resampled.m_volume, dtype=np.float32))
			valid_masks.append(valid_mask)

		merged_volume = cls._merge_resampled_arrays(
			sampled_arrays=resampled_volumes,
			valid_masks=valid_masks,
			merge_mode=merge_mode,
			fill_value=resolved_fill_value,
		)

		merged = Volumetric()
		merged.label = label
		merged.description = "Merged volumetric"
		merged.m_volume = merged_volume
		merged.shape = merged_volume.shape
		merged.replace_geometry(source_volumes[0]._build_geometry_for_grid(
			target_origin_world=target_origin_world,
			target_basis_world=target_basis_world,
			target_spacing_xyz=target_spacing_xyz,
			target_shape_zyx=merged_volume.shape,
		))
		merged.copy_dicom_state_from(source_volumes[0], preserve_original_tags=False)
		merged.adjustMinMax()
		return merged

	@classmethod
	def merge_like_global(cls, source_volumes, source_global_transforms, reference_volume, reference_global_transform,
	                      interpolation="linear", merge_mode="max", fill_value=None, label=None):
		"""Merge multiple volumes directly into the voxel grid of a reference volume."""
		if not isinstance(reference_volume, Volumetric):
			raise TypeError("reference_volume must be an instance of Volumetric.")

		target_origin_world, target_basis_world, target_spacing_xyz = reference_volume.get_volume_geometry()
		if label is None:
			label = f"merged_like_{reference_volume.label}"
		if len(source_volumes) != len(source_global_transforms):
			raise ValueError("source_volumes and source_global_transforms must have the same length.")

		resampled_volumes = []
		valid_masks = []
		reference_global_transform = np.asarray(reference_global_transform, dtype=np.float32)
		resolved_fill_value = float(source_volumes[0].m_min if fill_value is None else fill_value)

		for source_vol, source_global_transform in zip(source_volumes, source_global_transforms):
			if not isinstance(source_vol, Volumetric):
				raise TypeError("Every source volume must be an instance of Volumetric.")
			source_global_transform = np.asarray(source_global_transform, dtype=np.float32)
			resampled, valid_mask = source_vol.resample_to_grid(
				target_origin_world=target_origin_world,
				target_basis_world=target_basis_world,
				target_spacing_xyz=target_spacing_xyz,
				target_shape_zyx=reference_volume.shape,
				interpolation=interpolation,
				fill_value=resolved_fill_value,
				label_suffix="merge_tmp",
				source_world_from_target_world=np.linalg.inv(source_global_transform) @ reference_global_transform,
				return_valid_mask=True,
			)
			resampled_volumes.append(np.asarray(resampled.m_volume, dtype=np.float32))
			valid_masks.append(valid_mask)

		merged_volume = cls._merge_resampled_arrays(
			sampled_arrays=resampled_volumes,
			valid_masks=valid_masks,
			merge_mode=merge_mode,
			fill_value=resolved_fill_value,
		)

		merged = Volumetric()
		merged.label = label
		merged.description = "Merged volumetric"
		merged.m_volume = merged_volume
		merged.shape = merged_volume.shape
		merged.replace_geometry(reference_volume._build_geometry_for_grid(
			target_origin_world=target_origin_world,
			target_basis_world=target_basis_world,
			target_spacing_xyz=target_spacing_xyz,
			target_shape_zyx=merged_volume.shape,
		))
		merged.copy_dicom_state_from(reference_volume, preserve_original_tags=False)
		merged.adjustMinMax()
		return merged

	def get_oblique_slice_array(self, center_xyz, yaw_degrees=0.0, pitch_degrees=0.0,
	                            yaw_axis="Y", pitch_axis="X", output_size=None,
	                            slab_thickness_mm=0.0, slab_samples=1, slab_mode="mean",
	                            use_display_window=False, xray_gain=0.03):
		"""Sample an oblique slice around the given voxel-space center in world coordinates."""

		volume = self._volume_array()
		slab_mode = str(slab_mode).lower()
		if slab_mode == "xray":
			volume = self._map_to_xray_attenuation(volume, use_display_window=use_display_window)
		elif not (volume.dtype == np.float32 or
		          (volume.dtype.kind in "iu" and volume.dtype.itemsize <= 2)):
			volume = volume.astype(np.float32, copy=False)
		if volume.ndim != 3:
			raise ValueError("Volumetric data must be a 3D array.")

		layers, rows, columns = volume.shape
		origin, basis, spacing = self.get_volume_geometry()
		volume_extent = basis @ np.array([
			spacing[0] * max(columns - 1, 1),
			spacing[1] * max(rows - 1, 1),
			spacing[2] * max(layers - 1, 1),
		], dtype=np.float32)
		world_diagonal = float(np.linalg.norm(volume_extent))
		in_plane_step = max(1e-6, float(np.min(spacing)))

		if output_size is None:
			side = int(np.ceil(world_diagonal / in_plane_step))
			width = max(32, side)
			height = max(32, side)
		else:
			width, height = output_size
			width = max(8, int(width))
			height = max(8, int(height))

		base_right = basis[:, 0]
		base_up = basis[:, 1]
		base_normal = basis[:, 2]
		right_world, up_world, _normal_world = self._oblique_basis_world(
			base_right=base_right,
			base_up=base_up,
			base_normal=base_normal,
			yaw_degrees=yaw_degrees,
			pitch_degrees=pitch_degrees,
			yaw_axis=yaw_axis,
			pitch_axis=pitch_axis,
		)

		center_world = self.voxel_to_world(center_xyz)
		x_coords = np.linspace(-(width - 1) / 2.0, (width - 1) / 2.0, width, dtype=np.float32)
		y_coords = np.linspace(-(height - 1) / 2.0, (height - 1) / 2.0, height, dtype=np.float32)
		grid_x, grid_y = np.meshgrid(x_coords, y_coords)

		base_points_world = (
			center_world[None, None, :]
			+ (grid_x[:, :, None] * in_plane_step) * right_world[None, None, :]
			+ (grid_y[:, :, None] * in_plane_step) * up_world[None, None, :]
		)
		offsets = self._slab_offsets(slab_thickness_mm=slab_thickness_mm, slab_samples=slab_samples)
		step_mm = float(abs(offsets[1] - offsets[0])) if len(offsets) > 1 else in_plane_step
		sampled_images = []

		for offset in offsets:
			points_world = base_points_world + offset * _normal_world[None, None, :]
			points_voxel = self.world_to_voxel(points_world.reshape(-1, 3).T).T.reshape(height, width, 3)
			sampled = map_coordinates(
				volume,
				[
					points_voxel[:, :, 2].ravel(),
					points_voxel[:, :, 1].ravel(),
					points_voxel[:, :, 0].ravel(),
				],
				order=1,
				mode='constant',
				cval=0.0 if slab_mode == "xray" else float(self.m_min),
				output=np.float32,
			).reshape(height, width)
			sampled_images.append(sampled.astype(np.float32, copy=False))

		return self._reduce_slab_samples(
			np.stack(sampled_images, axis=0),
			slab_mode=slab_mode,
			step_mm=step_mm,
			xray_gain=xray_gain,
		).astype(np.float32, copy=False)

	def get_oblique_preview_qimage(self, center_xyz, yaw_degrees=0.0, pitch_degrees=0.0,
	                               yaw_axis="Y", pitch_axis="X",
	                               use_display_window=False, invert=False, output_size=None,
	                               slab_thickness_mm=0.0, slab_samples=1, slab_mode="mean",
	                               xray_gain=0.03, xray_gamma=1.0):
		"""Build a QImage preview for an oblique slice around the selected center."""
		image = self.get_oblique_slice_array(
			center_xyz=center_xyz,
			yaw_degrees=yaw_degrees,
			pitch_degrees=pitch_degrees,
			yaw_axis=yaw_axis,
			pitch_axis=pitch_axis,
			output_size=output_size,
			slab_thickness_mm=slab_thickness_mm,
			slab_samples=slab_samples,
			slab_mode=slab_mode,
			use_display_window=use_display_window,
			xray_gain=xray_gain,
		)
		buffer = self.normalize_slice_to_uint8(
			image=image,
			use_display_window=(use_display_window and slab_mode != "xray"),
			invert=invert,
			fixed_range=self._xray_display_range(image) if slab_mode == "xray" else None,
			gamma=xray_gamma if slab_mode == "xray" else 1.0,
		)
		height, width = buffer.shape
		qimage = QImage(buffer.data, width, height, buffer.strides[0], QImage.Format_Grayscale8)
		return qimage.copy()

	def on_mouse_move(self, dx, dy):
		self.m_minDisplWin = self.m_minDisplWin + dx
		self.m_minDisplWin = self.m_minDisplWin + dy
		if self.m_minDisplWin < self.m_min:
			self.m_minDisplWin = self.m_min

		self.m_maxDisplWin = self.m_maxDisplWin - dx
		self.m_maxDisplWin = self.m_maxDisplWin + dy
		if self.m_maxDisplWin > self.m_max:
			self.m_maxDisplWin = self.m_max

		AP.updateProperties()
		AP.updateAllViews()
		#print(f"dx={dx}, dy={dy}")

	def _copy_attribute(self, name, value, memo):
		"""Drop Qt share-group wrappers while copying logical volume data."""
		if name == "_gl_share_group":
			return None
		if name == "_gl_context_ids":
			return set()
		return super()._copy_attribute(name, value, memo)

	def _after_deep_copy(self, clone):
		"""Ensure copied volumes never inherit a live Qt GL share group."""
		super()._after_deep_copy(clone)
		clone._gl_share_group = None
		clone._gl_context_ids = set()
		clone.surface_splat_records = None
		clone.surface_splat_signature = None
		clone.surface_splat_slice_ranges = None
		clone.surface_splat_vbo = None
		clone.surface_splat_shader = None
		clone._surface_generation = 0
		clone._surface_uploaded_generation = -1
		clone._surface_vaos = {}
		clone.surface_splat_failure = None
		clone.surface_splat_failures = {}
		clone._surface_diag_completed_contexts = set()
		clone._shader_program_invalidation_pending = False
		clone._surface_gpu_bytes = 0

	def remove_shader_program(self):
		"""Delete the legacy program only when its owning share group is current."""
		program = self.shader_program
		if not program:
			self.shader_program = None
			self._shader_program_invalidation_pending = False
			return False
		if not self._delete_programs_in_share_group([program]):
			self._shader_program_invalidation_pending = True
			return False
		self.shader_program = None
		self._shader_program_invalidation_pending = False
		return True

	def _delete_programs_in_share_group(self, programs):
		"""Delete nonzero programs in one verified live share group."""
		from .globals import AP
		programs = list(dict.fromkeys(int(program) for program in programs if program))
		if not programs:
			return True
		viewers = getattr(AP.mainWin, "allGLViewers", lambda: [])() if AP.mainWin else []
		current = QOpenGLContext.currentContext()
		candidates = [None] if current is not None else []
		candidates.extend(viewers)
		seen = set()
		for viewer in candidates:
			made_current = False
			try:
				if viewer is not None:
					viewer.makeCurrent()
					made_current = True
				context = QOpenGLContext.currentContext()
				if context is None or not context.isValid():
					continue
				context_id = self._native_context_id(context)
				if context_id in seen:
					continue
				seen.add(context_id)
				if self._gl_share_group is not None and context.shareGroup() != self._gl_share_group:
					continue
				for program in programs:
					glDeleteProgram(program)
				return True
			except (RuntimeError, AttributeError):
				continue
			finally:
				if made_current:
					viewer.doneCurrent()
		return False

	@staticmethod
	def _native_context_id(context):
		"""Return a stable native Qt context ID despite wrapper recreation."""
		from PyQt5 import sip
		try:
			return int(sip.unwrapinstance(context))
		except TypeError:
			# Lightweight lifecycle tests use stand-in contexts without a SIP wrapper.
			return id(context)

	def _track_current_gl_context(self):
		"""Track cleanup once for every live context sharing this volume's GL names."""
		from PyQt5.QtGui import QOpenGLContext
		context = QOpenGLContext.currentContext()
		if context is None or not context.isValid():
			return False
		share_group = context.shareGroup()
		if share_group is None:
			return False
		if self._gl_share_group is not None and share_group != self._gl_share_group:
			raise RuntimeError(
				"Volumetric GPU resources cannot be used from a non-sharing OpenGL context")
		self._gl_share_group = share_group
		contexts = [context]
		try:
			contexts.extend(share_group.shares())
		except (RuntimeError, AttributeError):
			pass
		from PyQt5 import sip
		for shared_context in contexts:
			try:
				if sip.isdeleted(shared_context) or not shared_context.isValid():
					continue
				context_id = self._native_context_id(shared_context)
				if context_id in self._gl_context_ids:
					continue
				volume_ref = weakref.ref(self)

				def forget_context_resources(native_id=context_id, volume_ref=volume_ref):
					volume = volume_ref()
					if volume is not None:
						volume._forget_context_resources(native_id)

				shared_context.aboutToBeDestroyed.connect(forget_context_resources)
				self._gl_context_ids.add(context_id)
			except (RuntimeError, AttributeError):
				continue
		return True

	def _forget_context_resources(self, context_id):
		"""Forget context tracking and clear names after its group is destroyed."""
		context_id = int(context_id)
		if context_id not in self._gl_context_ids:
			return
		self._surface_vaos.pop(context_id, None)
		self.surface_splat_failures = {
			key: value for key, value in self.surface_splat_failures.items()
			if key[1] is None or key[1] != context_id}
		if self._gl_share_group is None:
			self._gl_context_ids.discard(context_id)
			return
		try:
			from PyQt5 import sip
			remaining = []
			for context in self._gl_share_group.shares():
				try:
					if sip.isdeleted(context) or not context.isValid():
						continue
					if self._native_context_id(context) != context_id:
						remaining.append(context)
				except (RuntimeError, AttributeError):
					continue
		except (RuntimeError, AttributeError):
			remaining = []
		self._gl_context_ids.discard(context_id)
		if remaining:
			return
		# OpenGL frees the group's objects when its last context is destroyed.
		self._clear_gl_resource_handles(clear_context_tracking=True)

	def _clear_gl_resource_handles(self, clear_context_tracking=False):
		"""Clear cached GL names, optionally forgetting signal connections too."""
		self.v_vbo = None
		self.splat_vbo = None
		self.splat_hq_vbo = None
		self.surface_splat_vbo = None
		self._surface_uploaded_generation = -1
		self._surface_gpu_bytes = 0
		self.shader_program = None
		self._shader_program_invalidation_pending = False
		self.splat_shader = None
		self.splat_hq_shader = None
		self.wboit_splat_shader = None
		self.surface_splat_shader = None
		if clear_context_tracking:
			self._surface_vaos.clear()
			self._gl_share_group = None
			self._gl_context_ids.clear()

	def release_gl_resources(self):
		"""Delete volume buffers and programs from their owning share group.

		The caller must make a live context from that group current. This follows
		the scene removal lifecycle and is safe when several viewers share objects.
		"""
		from PyQt5.QtGui import QOpenGLContext
		context = QOpenGLContext.currentContext()
		if context is None or not context.isValid():
			return False
		context_id = self._native_context_id(context)
		vao = self._surface_vaos.pop(context_id, None)
		if vao:
			glDeleteVertexArrays(1, [vao])
		current_group = context.shareGroup()
		if (self._gl_share_group is None or current_group is None
				or current_group != self._gl_share_group):
			if vao:
				_surface_resources_changed()
			return bool(vao)
		surface_resources = bool(self.surface_splat_vbo or self.surface_splat_shader or vao)
		buffers = [handle for handle in
			(self.v_vbo, self.splat_vbo, self.splat_hq_vbo, self.surface_splat_vbo) if handle]
		if buffers:
			glDeleteBuffers(len(buffers), buffers)
		programs = []
		for handle in (self.shader_program, self.splat_shader,
					   self.splat_hq_shader, self.wboit_splat_shader, self.surface_splat_shader):
			if handle and handle not in programs:
				programs.append(handle)
		for program in programs:
			glDeleteProgram(program)
		# Keep per-context signal registrations across resource recreation. Qt
		# connections belong to the context and otherwise would accumulate.
		self._clear_gl_resource_handles()
		if surface_resources:
			_surface_resources_changed()
		return True

	def _surface_vao_for_current_context(self):
		"""Return a context-local VAO for the shared surface VBO and shader inputs."""
		context = QOpenGLContext.currentContext()
		if context is None or not context.isValid():
			raise RuntimeError("SPLAT-SURFACE requires a current OpenGL context")
		context_id = self._native_context_id(context)
		vao = self._surface_vaos.get(context_id)
		if vao is None:
			vao = int(glGenVertexArrays(1))
			if not vao:
				raise RuntimeError("SPLAT-SURFACE VAO allocation failed")
			self._surface_vaos[context_id] = vao
		glBindVertexArray(vao)
		return vao

	def _surface_splat_key(self):
		return (id(self.m_volume), self.get_voi_bounds(),
			float(np.float32(self.m_minDisplWin)), float(np.float32(self.m_maxDisplWin)),
			tuple(tuple(float(v) for v in row) for row in self.m_filters))

	def release_surface_splat_gpu_resources(self):
		"""Release surface VAOs in viewers and its shared buffer/program resources."""
		from .globals import AP
		viewers = getattr(AP.mainWin, "allGLViewers", lambda: [])() if AP.mainWin else []
		if not viewers:
			context = QOpenGLContext.currentContext()
			if context is None or not context.isValid():
				return False
			context_id = self._native_context_id(context)
			vao = self._surface_vaos.pop(context_id, None)
			if vao:
				glDeleteVertexArrays(1, [vao])
			if not self._surface_vaos and self._gl_share_group == context.shareGroup():
				if self.surface_splat_vbo:
					glDeleteBuffers(1, [self.surface_splat_vbo])
				if self.surface_splat_shader:
					glDeleteProgram(self.surface_splat_shader)
				self.surface_splat_vbo = None
				self.surface_splat_shader = None
				self._surface_uploaded_generation = -1
				self._surface_gpu_bytes = 0
				_surface_resources_changed()
				_SURFACE_SPLAT_CACHES.discard(self)
			return bool(vao or self._gl_share_group == context.shareGroup())
		released_shared = False
		for viewer in viewers:
			try:
				viewer.makeCurrent()
			except RuntimeError:
				continue
			try:
				context = QOpenGLContext.currentContext()
				if context is None:
					continue
				context_id = self._native_context_id(context)
				vao = self._surface_vaos.get(context_id)
				if vao:
					glDeleteVertexArrays(1, [vao])
					self._surface_vaos.pop(context_id, None)
			finally:
				viewer.doneCurrent()
		if not self._surface_vaos:
			for viewer in viewers:
				try:
					viewer.makeCurrent()
					context = QOpenGLContext.currentContext()
					if context is None or self._gl_share_group != context.shareGroup():
						continue
					if self.surface_splat_vbo:
						glDeleteBuffers(1, [self.surface_splat_vbo])
					if self.surface_splat_shader:
						glDeleteProgram(self.surface_splat_shader)
					self.surface_splat_vbo = None
					self.surface_splat_shader = None
					self._surface_uploaded_generation = -1
					self._surface_gpu_bytes = 0
					released_shared = True
					_surface_resources_changed()
					break
				finally:
					viewer.doneCurrent()
		if not self._surface_gpu_bytes:
			_SURFACE_SPLAT_CACHES.discard(self)
		return released_shared or not self._surface_vaos

	def remove_splat_shader(self):
		"""Release splat programs only in the volume's owning share group."""
		programs = [self.splat_shader, self.splat_hq_shader]
		if not self._delete_programs_in_share_group(programs):
			return False
		self.splat_shader = None
		self.splat_hq_shader = None
		return True

	def _apply_pending_shader_invalidation(self):
		"""Finish deferred deletion from renderSelf's owning current context."""
		if not self._shader_program_invalidation_pending:
			return False
		if self.shader_program:
			glDeleteProgram(int(self.shader_program))
		self.shader_program = None
		self._shader_program_invalidation_pending = False
		return True

	def _compile_splat_shader(self):
		from .shaders import create_program
		try:
			self.splat_shader = create_program(
				vertex_shader_name='volumetricSplat.vert',
				fragment_shader_name='volumetricSplat.frag'
			)
			print('[Volumetric] splat_shader OK', flush=True)
		except Exception as e:
			print(f'[Volumetric] BLAD kompilacji splat_shader: {e}', flush=True)
			self.splat_shader = None

	def _compile_splat_hq_shader(self):
		from .shaders import create_program
		try:
			self.splat_hq_shader = create_program(
				vertex_shader_name='volumetricSplatHQ.vert',
				fragment_shader_name='volumetricSplat.frag'
			)
			print('[Volumetric] splat_hq_shader OK', flush=True)
		except Exception as e:
			print(f'[Volumetric] BLAD kompilacji splat_hq_shader: {e}', flush=True)
			self.splat_hq_shader = None

	def _render_surface_splats(self):
		"""Draw prepared opaque surface points; camera state never affects preparation."""
		if not self._has_supported_surface_render_geometry():
			return
		import ctypes
		context = QOpenGLContext.currentContext()
		context_id = self._native_context_id(context) if context is not None else None
		surface_key = self._surface_splat_key()
		key = (surface_key, context_id)
		failure = self.surface_splat_failures.get(key)
		shared_failure = self.surface_splat_failures.get((surface_key, None))
		if ((failure is not None and failure[0] == _SURFACE_RESOURCE_EPOCH)
				or (shared_failure is not None and shared_failure[0] == _SURFACE_RESOURCE_EPOCH)):
			return False
		try:
			points = self._prepare_surface_splats()
		except Exception as exc:
			self._cache_surface_failure((surface_key, None), exc)
			self.surface_splat_failure = ((surface_key, None), _SURFACE_RESOURCE_EPOCH, str(exc))
			self._report_surface_splat_failure(str(exc))
			return False
		if not len(points):
			if self.surface_splat_vbo is not None and self._surface_gpu_bytes:
				glBindBuffer(GL_ARRAY_BUFFER, self.surface_splat_vbo)
				glBufferData(GL_ARRAY_BUFFER, 0, None, GL_STATIC_DRAW)
				glBindBuffer(GL_ARRAY_BUFFER, 0)
				self._surface_gpu_bytes = 0
				self._surface_uploaded_generation = self._surface_generation
				_surface_resources_changed()
				if not self.surface_splat_records.nbytes:
					_SURFACE_SPLAT_CACHES.discard(self)
			return True
		state = None
		try:
			if self.surface_splat_shader is None:
				from .shaders import create_program
				self.surface_splat_shader = create_program(
					vertex_shader_name='volumetricSurfaceSplat.vert',
					fragment_shader_name='volumetricSurfaceSplat.frag')
			if not self.surface_splat_shader:
				raise RuntimeError("SPLAT-SURFACE shader creation returned no program")
			if self.surface_splat_vbo is None:
				self.surface_splat_vbo = int(glGenBuffers(1))
			if not self.surface_splat_vbo:
				raise RuntimeError("SPLAT-SURFACE VBO allocation failed")
			point_sprite_compatibility, point_sprite_enabled = _surface_point_sprite_state()
			state = {
				"depth_test": bool(glIsEnabled(GL_DEPTH_TEST)),
				"blend": bool(glIsEnabled(GL_BLEND)),
				"scissor": bool(glIsEnabled(GL_SCISSOR_TEST)),
				"stencil": bool(glIsEnabled(GL_STENCIL_TEST)),
			"rasterizer_discard": bool(glIsEnabled(GL_RASTERIZER_DISCARD)),
			"alpha_test": bool(glIsEnabled(GL_ALPHA_TEST)),
			"clip_distances": [bool(glIsEnabled(GL_CLIP_DISTANCE0 + index)) for index in range(8)],
			"sample_coverage": bool(glIsEnabled(GL_SAMPLE_COVERAGE)),
			"sample_alpha_to_coverage": bool(glIsEnabled(GL_SAMPLE_ALPHA_TO_COVERAGE)),
			"sample_alpha_to_one": bool(glIsEnabled(GL_SAMPLE_ALPHA_TO_ONE)),
			"sample_mask": bool(glIsEnabled(GL_SAMPLE_MASK)),
			"multisample": bool(glIsEnabled(GL_MULTISAMPLE)),
			"point_sprite_compatibility": point_sprite_compatibility,
			"point_sprite": point_sprite_enabled,
			"framebuffer_srgb": bool(glIsEnabled(GL_FRAMEBUFFER_SRGB)),
			"dither": bool(glIsEnabled(GL_DITHER)),
				"scissor_box": [int(v) for v in glGetIntegerv(GL_SCISSOR_BOX)],
				"draw_fbo": int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
				"read_fbo": int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING)),
				"draw_buffer": int(glGetIntegerv(GL_DRAW_BUFFER)),
				"read_buffer": int(glGetIntegerv(GL_READ_BUFFER)),
				"samples": int(glGetIntegerv(GL_SAMPLES)),
				"sample_buffers": int(glGetIntegerv(GL_SAMPLE_BUFFERS)),
				"color_mask": [bool(v) for v in glGetBooleanv(GL_COLOR_WRITEMASK)],
				"blend_func": [int(glGetIntegerv(name)) for name in (
					GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_ALPHA)],
				"blend_equation": [int(glGetIntegerv(name)) for name in (
					GL_BLEND_EQUATION_RGB, GL_BLEND_EQUATION_ALPHA)],
				"program_point_size": bool(glIsEnabled(GL_PROGRAM_POINT_SIZE)),
				"depth_mask": bool(glGetBooleanv(GL_DEPTH_WRITEMASK)),
				"depth_func": int(glGetIntegerv(GL_DEPTH_FUNC)),
				"vao": int(glGetIntegerv(GL_VERTEX_ARRAY_BINDING)),
				"array_buffer": int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING)),
				"program": int(glGetIntegerv(GL_CURRENT_PROGRAM)),
			}
			diagnostic_enabled = os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1"
			if diagnostic_enabled:
				_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
					"stage": "surface_state_before_setup", **state})
			self._surface_vao_for_current_context()
			glUseProgram(self.surface_splat_shader)
			modelview = np.asarray(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float32)
			projection = np.asarray(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32)
			glUniformMatrix4fv(glGetUniformLocation(self.surface_splat_shader, 'modelviewMatrix'), 1, GL_FALSE, modelview)
			glUniformMatrix4fv(glGetUniformLocation(self.surface_splat_shader, 'projectionMatrix'), 1, GL_FALSE, projection)
			glUniform1f(glGetUniformLocation(self.surface_splat_shader, 'minColor'), float(np.float32(self.m_minDisplWin)))
			glUniform1f(glGetUniformLocation(self.surface_splat_shader, 'maxColor'), float(np.float32(self.m_maxDisplWin)))
			glUniform1f(glGetUniformLocation(self.surface_splat_shader, 'pointSize'), float(self.surface_splat_size))
			glUniform1i(glGetUniformLocation(self.surface_splat_shader, 'lightingEnabled'),
				1 if self.surface_splat_lighting else 0)
			glUniform1i(glGetUniformLocation(self.surface_splat_shader, 'sizeX'), int(self.shape[2]))
			glUniform3fv(glGetUniformLocation(self.surface_splat_shader, 'f'), 7, np.asarray(self.m_filters, dtype=np.float32))
			glUniform3fv(glGetUniformLocation(self.surface_splat_shader, 'fcolors'), 7, np.asarray(self.m_fcolors, dtype=np.float32))
			glBindBuffer(GL_ARRAY_BUFFER, self.surface_splat_vbo)
			if self._surface_uploaded_generation != self._surface_generation:
				upload_started = time.perf_counter()
				glBufferData(GL_ARRAY_BUFFER, points.nbytes, points, GL_STATIC_DRAW)
				error = glGetError()
				if error != GL_NO_ERROR:
					raise RuntimeError(f"OpenGL buffer upload error 0x{int(error):04x}")
				self._surface_uploaded_generation = self._surface_generation
				self._surface_gpu_bytes = int(points.nbytes)
				_SURFACE_SPLAT_CACHES.add(self)
				if _PERFORMANCE_LOGGER.isEnabledFor(logging.INFO):
					_PERFORMANCE_LOGGER.info("VOLUMETRIC_SURFACE %s", {
						"event": "UPLOADED", "object_id": id(self), "point_count": len(points),
						"upload_bytes": int(points.nbytes), "upload_seconds": time.perf_counter() - upload_started,
						"retained_gpu_bytes": int(sum(obj._surface_gpu_bytes for obj in list(_SURFACE_SPLAT_CACHES)))})
		except Exception as exc:
			reason = f"surface upload or setup failed: {exc}"
			self._cache_surface_failure(key, reason)
			self.surface_splat_failure = (key, _SURFACE_RESOURCE_EPOCH, reason)
			self._report_surface_splat_failure(reason)
			if state is not None:
				glBindBuffer(GL_ARRAY_BUFFER, state["array_buffer"])
				glUseProgram(state["program"])
				glBindVertexArray(state["vao"])
			return False
		try:
			glEnable(GL_DEPTH_TEST)
			glDepthMask(GL_TRUE)
			glDepthFunc(GL_LEQUAL)
			glDisable(GL_BLEND)
			glEnable(GL_PROGRAM_POINT_SIZE)
			if state["point_sprite_compatibility"]:
				glEnable(GL_POINT_SPRITE)
			glEnableVertexAttribArray(0)
			glVertexAttribIPointer(0, 1, GL_UNSIGNED_INT, 8, ctypes.c_void_p(0))
			glEnableVertexAttribArray(1)
			glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 8, ctypes.c_void_p(4))
			setup_error = int(glGetError()) if diagnostic_enabled else GL_NO_ERROR
			if diagnostic_enabled and setup_error != GL_NO_ERROR:
				_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
					"stage": "surface_setup_error", "error": setup_error,
					"program": int(self.surface_splat_shader),
					"vao": int(glGetIntegerv(GL_VERTEX_ARRAY_BINDING)),
					"vbo": int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))})
			if (diagnostic_enabled
					and context_id not in self._surface_diag_completed_contexts):
				try:
					self._run_surface_paint_diagnostic(points, modelview, projection, context_id)
				except Exception as diagnostic_error:
					_PERFORMANCE_LOGGER.exception("SURFACE_DIAGNOSTIC failed: %s", diagnostic_error)
					self._surface_diag_completed_contexts.add(context_id)
			draw_started = time.perf_counter() if _PERFORMANCE_LOGGER.isEnabledFor(logging.INFO) else None
			draw_calls = 0
			glUniform1i(glGetUniformLocation(self.surface_splat_shader, 'diagnosticStage'), 0)
			for source_z, start, count in self.surface_splat_slice_ranges:
				metadata = self.metadata[source_z]
				glUniform3fv(glGetUniformLocation(self.surface_splat_shader, 'imagePosition'), 1,
					np.asarray(metadata.image_position_patient, dtype=np.float32))
				glUniform3fv(glGetUniformLocation(self.surface_splat_shader, 'axisX'), 1,
					np.asarray(metadata.axis_x, dtype=np.float32))
				glUniform3fv(glGetUniformLocation(self.surface_splat_shader, 'axisY'), 1,
					np.asarray(metadata.axis_y, dtype=np.float32))
				glUniform2fv(glGetUniformLocation(self.surface_splat_shader, 'pixelSpacing'), 1,
					np.asarray(metadata.pixel_spacing, dtype=np.float32))
				glDrawArrays(GL_POINTS, start, count)
				draw_calls += 1
			if diagnostic_enabled:
				for viewer in getattr(AP.mainWin, "allGLViewers", lambda: [])() if AP.mainWin else []:
					try:
						if self._native_context_id(viewer.context()) != context_id:
							continue
						viewer._surface_diag_object_id = id(self)
						viewer._surface_diag_draw_paint_serial = getattr(
							viewer, "_surface_diag_paint_serial", -1)
						pixel = getattr(viewer, "_surface_diag_probe_pixel", None)
						viewport = tuple(int(value) for value in glGetIntegerv(GL_VIEWPORT))
						color = None
						if pixel and viewport[0] <= pixel[0] < viewport[0] + viewport[2] and viewport[1] <= pixel[1] < viewport[1] + viewport[3]:
							color = np.frombuffer(glReadPixels(pixel[0], pixel[1], 1, 1,
								GL_RGBA, GL_UNSIGNED_BYTE), dtype=np.uint8).tolist()
						_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
							"stage": "D_surface_draw_normal_filter_and_depth",
							"object_id": id(self), "pixel": pixel, "rgba": color,
							"framebuffer": int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
							"draw_calls": draw_calls, "gl_error": int(glGetError())})
						break
					except (RuntimeError, AttributeError, TypeError):
						continue
			if draw_started is not None:
				_PERFORMANCE_LOGGER.info("VOLUMETRIC_SURFACE %s", {
					"event": "DRAWN", "object_id": id(self), "point_count": len(points),
					"draw_calls": draw_calls,
					"point_size": float(self.surface_splat_size),
					"draw_call_seconds": time.perf_counter() - draw_started})
			return True
		except Exception as exc:
			reason = f"surface draw failed: {exc}"
			self._cache_surface_failure(key, reason)
			self.surface_splat_failure = (key, _SURFACE_RESOURCE_EPOCH, reason)
			self._report_surface_splat_failure(reason)
			return False
		finally:
			glDisableVertexAttribArray(0)
			glDisableVertexAttribArray(1)
			glBindBuffer(GL_ARRAY_BUFFER, state["array_buffer"])
			glUseProgram(state["program"])
			if state["program_point_size"]:
				glEnable(GL_PROGRAM_POINT_SIZE)
			else:
				glDisable(GL_PROGRAM_POINT_SIZE)
			_restore_surface_point_sprite_state(
				state["point_sprite_compatibility"], state["point_sprite"])
			if state["depth_test"]:
				glEnable(GL_DEPTH_TEST)
			else:
				glDisable(GL_DEPTH_TEST)
			if state["blend"]:
				glEnable(GL_BLEND)
			else:
				glDisable(GL_BLEND)
			glDepthMask(GL_TRUE if state["depth_mask"] else GL_FALSE)
			glDepthFunc(state["depth_func"])
			glBindVertexArray(state["vao"])

	def _run_surface_paint_diagnostic(self, points, modelview, projection, context_id):
		"""Run one bounded diagnostic sequence in the live production paint path."""
		if not len(points):
			return
		program = self.surface_splat_shader
		loc = lambda name: glGetUniformLocation(program, name)
		modelview_loc = loc('modelviewMatrix')
		projection_loc = loc('projectionMatrix')
		gpu_modelview = np.zeros(16, dtype=np.float32)
		gpu_projection = np.zeros(16, dtype=np.float32)
		glGetUniformfv(program, modelview_loc, gpu_modelview)
		glGetUniformfv(program, projection_loc, gpu_projection)
		viewport = tuple(int(value) for value in glGetIntegerv(GL_VIEWPORT))
		color_mask = glGetBooleanv(GL_COLOR_WRITEMASK)
		scissor_enabled = bool(glIsEnabled(GL_SCISSOR_TEST))
		depth_mask = bool(glGetBooleanv(GL_DEPTH_WRITEMASK))
		context = QOpenGLContext.currentContext()
		format_ = context.format()
		first_source_z, first_start, first_count = next(
			(item for item in self.surface_splat_slice_ranges if item[2]), (0, 0, 0))
		first = points[first_start]
		y, x = divmod(int(first['index']), int(self.shape[2]))
		metadata = self.metadata[first_source_z]
		world = (np.asarray(metadata.image_position_patient, dtype=np.float32)
			+ np.asarray(metadata.axis_x, dtype=np.float32) * np.float32(metadata.pixel_spacing[0] * x)
			+ np.asarray(metadata.axis_y, dtype=np.float32) * np.float32(metadata.pixel_spacing[1] * y))
		gpu_modelview_matrix = gpu_modelview.reshape(4, 4, order='F')
		gpu_projection_matrix = gpu_projection.reshape(4, 4, order='F')
		gpu_transform = _surface_transform_feedback_sample(
			gpu_modelview, gpu_projection, world)
		world_h = np.append(np.asarray(world, dtype=np.float32), np.float32(1.0))
		cpu_eye = gpu_modelview_matrix @ world_h
		cpu_clip = gpu_projection_matrix @ cpu_eye
		_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
			'stage': 'surface_matrix_gpu_transform_feedback',
			'program': int(glGetIntegerv(GL_CURRENT_PROGRAM)),
			'modelview_location': modelview_loc, 'projection_location': projection_loc,
			'diagnostic_stage_location': loc('diagnosticStage'),
			'modelview_gpu_uniform_flat': gpu_modelview.tolist(),
			'projection_gpu_uniform_flat': gpu_projection.tolist(),
			'modelview_upload': {'dtype': str(np.asarray(modelview).dtype),
				'shape': np.asarray(modelview).shape, 'strides': np.asarray(modelview).strides,
				'c_contiguous': bool(np.asarray(modelview).flags.c_contiguous),
				'f_contiguous': bool(np.asarray(modelview).flags.f_contiguous), 'transpose': False},
			'projection_upload': {'dtype': str(np.asarray(projection).dtype),
				'shape': np.asarray(projection).shape, 'strides': np.asarray(projection).strides,
				'c_contiguous': bool(np.asarray(projection).flags.c_contiguous),
				'f_contiguous': bool(np.asarray(projection).flags.f_contiguous), 'transpose': False},
			'world_cpu': world_h.tolist(), 'eye_cpu_from_gpu_uniforms': cpu_eye.tolist(),
			'clip_cpu_from_gpu_uniforms': cpu_clip.tolist(),
			'world_gpu': gpu_transform[0].tolist(), 'eye_gpu': gpu_transform[1].tolist(),
			'clip_gpu': gpu_transform[2].tolist(),
			'eye_max_abs_error': float(np.max(np.abs(gpu_transform[1] - cpu_eye))),
			'clip_max_abs_error': float(np.max(np.abs(gpu_transform[2] - cpu_clip)))})
		legacy_world = np.asarray(metadata.image_position_patient, dtype=np.float32).copy()
		legacy_world[:2] += np.asarray(metadata.pixel_spacing[:2], dtype=np.float32) * np.asarray([x, y], dtype=np.float32)
		legacy_factor = (1 if not self.m_fastDraw and not AP.mouse_key_pressed
			else (4 if len(self.m_volume) < 1536 else 8))
		legacy_same_voxel_selected = (
			(first_source_z - self.m_minSlice) % legacy_factor == 0
			and (y - self.m_minRow) % legacy_factor == 0
			and (x - self.m_minColumn) % legacy_factor == 0)
		sample_count = min(first_count, 8)
		gpu_sample_bytes = glGetBufferSubData(GL_ARRAY_BUFFER, first_start * points.dtype.itemsize,
			sample_count * points.dtype.itemsize)
		gpu_sample = np.frombuffer(gpu_sample_bytes, dtype=points.dtype).copy()
		value = np.float32(first['value'])
		qualified = (value >= np.float32(self.m_minDisplWin)
			and value <= np.float32(self.m_maxDisplWin))
		shader_color = None
		active_filter = None
		for filter_index, (enabled, lower, upper) in enumerate(np.asarray(self.m_filters, dtype=np.float32)):
			if enabled != 0 and value >= lower and value <= upper:
				active_filter = filter_index
				color = np.asarray(self.m_fcolors[filter_index], dtype=np.float32)
				shader_color = (color * np.float32((value - lower) / (upper - lower))
					if upper > lower else color).tolist()
				break
		if shader_color is None and np.float32(self.m_filters[6][0]) == 0:
			span = max(float(np.float32(self.m_maxDisplWin) - np.float32(self.m_minDisplWin)), 1.0e-20)
			gray = (min(max((float(value) - float(np.float32(self.m_minDisplWin))) / span, 0.0), 1.0)
				if self.m_maxDisplWin > self.m_minDisplWin else 1.0)
			shader_color = [gray, gray, gray]
		def clip_position(position):
			h = np.append(np.asarray(position, dtype=np.float32), np.float32(1.0))
			return (h @ modelview @ projection).astype(float).tolist()
		def set_slice():
			glUniform3fv(loc('imagePosition'), 1, np.asarray(metadata.image_position_patient, dtype=np.float32))
			glUniform3fv(loc('axisX'), 1, np.asarray(metadata.axis_x, dtype=np.float32))
			glUniform3fv(loc('axisY'), 1, np.asarray(metadata.axis_y, dtype=np.float32))
			glUniform2fv(loc('pixelSpacing'), 1, np.asarray(metadata.pixel_spacing, dtype=np.float32))
		def probe(label, position=None):
			clip = [0.0, 0.0, 0.0, 1.0] if position is None else clip_position(position)
			if position is None:
				px, py = viewport[0] + viewport[2] // 2, viewport[1] + viewport[3] // 2
			else:
				px = viewport[0] + int((clip[0] / clip[3] + 1.0) * viewport[2] / 2.0) if clip[3] else -1
				py = viewport[1] + int((clip[1] / clip[3] + 1.0) * viewport[3] / 2.0) if clip[3] else -1
			color = None
			neighborhood = None
			if viewport[0] <= px < viewport[0] + viewport[2] and viewport[1] <= py < viewport[1] + viewport[3]:
				read_fb = int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING))
				draw_fb = int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING))
				read_buffer = int(glGetIntegerv(GL_READ_BUFFER))
				draw_buffer = int(glGetIntegerv(GL_DRAW_BUFFER))
				try:
					if read_fb != draw_fb:
						glBindFramebuffer(GL_READ_FRAMEBUFFER, draw_fb)
					glReadBuffer(draw_buffer)
					color = np.frombuffer(glReadPixels(px, py, 1, 1,
						GL_RGBA, GL_UNSIGNED_BYTE), dtype=np.uint8).tolist()
					x0, y0 = max(viewport[0], px - 4), max(viewport[1], py - 4)
					x1, y1 = min(viewport[0] + viewport[2], px + 5), min(viewport[1] + viewport[3], py + 5)
					neighborhood_pixels = np.frombuffer(glReadPixels(x0, y0, x1 - x0, y1 - y0,
						GL_RGBA, GL_UNSIGNED_BYTE), dtype=np.uint8).reshape(y1 - y0, x1 - x0, 4)
					neighborhood = {"origin": [x0, y0], "size": [x1 - x0, y1 - y0],
						"unique_rgba": np.unique(neighborhood_pixels.reshape(-1, 4), axis=0).tolist()[:16]}
				finally:
					if int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING)) != read_fb:
						glBindFramebuffer(GL_READ_FRAMEBUFFER, read_fb)
					glReadBuffer(read_buffer)
			_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
				"stage": label, "pixel": [px, py], "rgba": color,
				"neighborhood": neighborhood,
				"framebuffer": int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
				"viewport": viewport, "depth_test": bool(glIsEnabled(GL_DEPTH_TEST)),
				"depth_write": bool(glGetBooleanv(GL_DEPTH_WRITEMASK)),
			"gl_error": int(glGetError())})
			return color, neighborhood_pixels if neighborhood is not None else None
		probe_state = {}
		point_sprite_compatibility, point_sprite_enabled = _surface_point_sprite_state()
		try:
			# Isolate A from inherited rasterization and write-mask state while
			# retaining a before/after sample on the same live draw framebuffer.
			probe_state = {
				"blend": bool(glIsEnabled(GL_BLEND)), "scissor": bool(glIsEnabled(GL_SCISSOR_TEST)),
				"stencil": bool(glIsEnabled(GL_STENCIL_TEST)),
				"rasterizer_discard": bool(glIsEnabled(GL_RASTERIZER_DISCARD)),
				"alpha_test": bool(glIsEnabled(GL_ALPHA_TEST)),
				"clip_distances": [bool(glIsEnabled(GL_CLIP_DISTANCE0 + index)) for index in range(8)],
				"sample_coverage": bool(glIsEnabled(GL_SAMPLE_COVERAGE)),
				"sample_alpha_to_coverage": bool(glIsEnabled(GL_SAMPLE_ALPHA_TO_COVERAGE)),
				"sample_alpha_to_one": bool(glIsEnabled(GL_SAMPLE_ALPHA_TO_ONE)),
				"sample_mask": bool(glIsEnabled(GL_SAMPLE_MASK)),
				"multisample": bool(glIsEnabled(GL_MULTISAMPLE)),
				"point_sprite_compatibility": point_sprite_compatibility,
				"point_sprite": point_sprite_enabled if point_sprite_compatibility else None,
				"framebuffer_srgb": bool(glIsEnabled(GL_FRAMEBUFFER_SRGB)),
				"dither": bool(glIsEnabled(GL_DITHER)),
				"color_logic_op": bool(glIsEnabled(GL_COLOR_LOGIC_OP)),
				"scissor_box": [int(v) for v in glGetIntegerv(GL_SCISSOR_BOX)],
				"draw_fbo": int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
				"read_fbo": int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING)),
				"draw_buffer": int(glGetIntegerv(GL_DRAW_BUFFER)),
				"read_buffer": int(glGetIntegerv(GL_READ_BUFFER)),
				"samples": int(glGetIntegerv(GL_SAMPLES)),
				"sample_buffers": int(glGetIntegerv(GL_SAMPLE_BUFFERS)),
				"color_mask": [bool(v) for v in glGetBooleanv(GL_COLOR_WRITEMASK)],
				"stencil_write_mask_front": int(glGetIntegerv(GL_STENCIL_WRITEMASK)),
				"stencil_write_mask_back": int(glGetIntegerv(GL_STENCIL_BACK_WRITEMASK)),
				"blend_func": [int(glGetIntegerv(name)) for name in (
					GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_ALPHA)],
				"blend_equation": [int(glGetIntegerv(name)) for name in (
					GL_BLEND_EQUATION_RGB, GL_BLEND_EQUATION_ALPHA)],
				"sample_coverage_value": float(glGetFloatv(GL_SAMPLE_COVERAGE_VALUE)),
				"sample_coverage_invert": bool(glGetBooleanv(GL_SAMPLE_COVERAGE_INVERT)),
				"stencil_func_front": [int(glGetIntegerv(name)) for name in (
					GL_STENCIL_FUNC, GL_STENCIL_REF, GL_STENCIL_VALUE_MASK)],
				"stencil_func_back": [int(glGetIntegerv(name)) for name in (
					GL_STENCIL_BACK_FUNC, GL_STENCIL_BACK_REF, GL_STENCIL_BACK_VALUE_MASK)],
			}
			glUniform3f(loc('diagnosticColor'), 1.0, 0.1, 0.8)
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)
			glDisable(GL_SCISSOR_TEST)
			glDisable(GL_BLEND)
			glDisable(GL_STENCIL_TEST)
			glDisable(GL_RASTERIZER_DISCARD)
			glDisable(GL_ALPHA_TEST)
			for index in range(8):
				glDisable(GL_CLIP_DISTANCE0 + index)
			glDisable(GL_SAMPLE_COVERAGE)
			glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE)
			glDisable(GL_SAMPLE_ALPHA_TO_ONE)
			glDisable(GL_SAMPLE_MASK)
			glDisable(GL_COLOR_LOGIC_OP)
			glDisable(GL_MULTISAMPLE)
			glDisable(GL_FRAMEBUFFER_SRGB)
			glDisable(GL_DITHER)
			if point_sprite_compatibility:
				glEnable(GL_POINT_SPRITE)
			glStencilMask(0xFFFFFFFF)
			glDepthMask(GL_FALSE)
			glDisable(GL_DEPTH_TEST)
			glUniform1i(loc('diagnosticStage'), 1)
			before_a = probe('A_clip_space_bright_point_before_draw')
			glDrawArrays(GL_POINTS, 0, 1)
			a_draw_error = int(glGetError())
			after_a = probe('A_clip_space_bright_point_after_draw')
			changed_pixels = None
			if before_a[1] is not None and after_a[1] is not None:
				changed_pixels = int(np.count_nonzero(np.any(before_a[1] != after_a[1], axis=2)))
			diagnostic_stage_value = np.zeros(1, dtype=np.int32)
			glGetUniformiv(program, loc('diagnosticStage'), diagnostic_stage_value)
			_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
				"stage": "A_clip_space_draw_delta", "expected_rgba": [255, 26, 204, 255],
				"changed_neighborhood_pixels": changed_pixels,
				"draw_gl_error": a_draw_error,
				"program": int(glGetIntegerv(GL_CURRENT_PROGRAM)),
				"diagnostic_stage_location": loc('diagnosticStage'),
				"diagnostic_stage_value": int(diagnostic_stage_value[0]),
				"program_point_size": bool(glIsEnabled(GL_PROGRAM_POINT_SIZE)),
				"point_sprite": (bool(glIsEnabled(GL_POINT_SPRITE))
					if point_sprite_compatibility else None),
				"vao": int(glGetIntegerv(GL_VERTEX_ARRAY_BINDING)),
				"array_buffer": int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))})
			glUniform3f(loc('diagnosticColor'), 0.1, 0.9, 1.0)
			glUniform3fv(loc('diagnosticWorld'), 1, world)
			glUniform1i(loc('diagnosticStage'), 2)
			glDrawArrays(GL_POINTS, 0, 1)
			probe('B_world_space_bright_point', world)
			glUniform3f(loc('diagnosticColor'), 1.0, 0.9, 0.1)
			set_slice()
			glUniform1i(loc('diagnosticStage'), 3)
			glDrawArrays(GL_POINTS, first_start, min(first_count, 32))
			probe('C_surface_records_constant_color_depth_off', world)
			glEnable(GL_DEPTH_TEST)
			glDepthMask(GL_FALSE)
			glDrawArrays(GL_POINTS, first_start, min(first_count, 32))
			probe('C_surface_records_constant_color_depth_on', world)
		finally:
			glUniform1i(loc('diagnosticStage'), 0)
			glUniform3fv(loc('f'), 7, np.asarray(self.m_filters, dtype=np.float32))
			glUniform3fv(loc('fcolors'), 7, np.asarray(self.m_fcolors, dtype=np.float32))
			glColorMask(*[GL_TRUE if value else GL_FALSE for value in color_mask])
			if scissor_enabled:
				glEnable(GL_SCISSOR_TEST)
			else:
				glDisable(GL_SCISSOR_TEST)
			glDepthMask(GL_TRUE if depth_mask else GL_FALSE)
			for capability, key in ((GL_BLEND, 'blend'), (GL_SCISSOR_TEST, 'scissor'),
					(GL_STENCIL_TEST, 'stencil'), (GL_RASTERIZER_DISCARD, 'rasterizer_discard'),
					(GL_SAMPLE_COVERAGE, 'sample_coverage'), (GL_SAMPLE_MASK, 'sample_mask'),
					(GL_MULTISAMPLE, 'multisample'), (GL_COLOR_LOGIC_OP, 'color_logic_op'),
					(GL_ALPHA_TEST, 'alpha_test'),
					(GL_SAMPLE_ALPHA_TO_COVERAGE, 'sample_alpha_to_coverage'),
					(GL_SAMPLE_ALPHA_TO_ONE, 'sample_alpha_to_one'),
					(GL_FRAMEBUFFER_SRGB, 'framebuffer_srgb'), (GL_DITHER, 'dither')):
				(glEnable if probe_state[key] else glDisable)(capability)
			for index, enabled in enumerate(probe_state['clip_distances']):
				(glEnable if enabled else glDisable)(GL_CLIP_DISTANCE0 + index)
			_restore_surface_point_sprite_state(
				point_sprite_compatibility, probe_state.get('point_sprite', False))
			if probe_state:
				glStencilMaskSeparate(GL_FRONT, probe_state['stencil_write_mask_front'])
				glStencilMaskSeparate(GL_BACK, probe_state['stencil_write_mask_back'])
				_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
					'stage': 'inherited_surface_paint_state', **probe_state})
		attributes = {}
		for index in (0, 1):
			attribute_value = lambda name: int(np.asarray(glGetVertexAttribiv(index, name)).reshape(-1)[0])
			attributes[index] = {
				'enabled': attribute_value(GL_VERTEX_ATTRIB_ARRAY_ENABLED),
				'integer': attribute_value(GL_VERTEX_ATTRIB_ARRAY_INTEGER),
				'buffer': attribute_value(GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING),
				'stride': attribute_value(GL_VERTEX_ATTRIB_ARRAY_STRIDE)}
		camera = None
		for viewer in getattr(AP.mainWin, 'allGLViewers', lambda: [])() if AP.mainWin else []:
			try:
				if self._native_context_id(viewer.context()) == context_id:
					camera = {'position': list(viewer._camera.pos), 'target': list(viewer._camera.dir),
						'up': list(viewer._camera.up), 'viewer_transform': viewer.transform.matrix.tolist()}
					clip = clip_position(world)
					if clip[3]:
						viewer._surface_diag_probe_pixel = (
							viewport[0] + int((clip[0] / clip[3] + 1.0) * viewport[2] / 2.0),
							viewport[1] + int((clip[1] / clip[3] + 1.0) * viewport[3] / 2.0))
					viewer._surface_diag_object_id = id(self)
					break
			except (RuntimeError, AttributeError, TypeError):
				continue
		parents = []
		parent = self.parent
		while parent is not None and len(parents) < 16:
			matrix = getattr(parent, 'matrix', None)
			parents.append({'type': type(parent).__name__,
				'matrix': np.asarray(matrix).tolist() if matrix is not None else None})
			parent = getattr(parent, 'parent', None)
		_PERFORMANCE_LOGGER.warning('SURFACE_DIAGNOSTIC %s', {
			'stage': 'paint_snapshot', 'context': context_id,
			'version': glGetString(GL_VERSION).decode(errors='replace'),
			'vendor': glGetString(GL_VENDOR).decode(errors='replace'),
			'renderer': glGetString(GL_RENDERER).decode(errors='replace'),
			'profile': int(format_.profile()), 'framebuffer': int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
			'viewport': viewport, 'color_mask': [bool(v) for v in glGetBooleanv(GL_COLOR_WRITEMASK)],
			'depth_test': bool(glIsEnabled(GL_DEPTH_TEST)), 'scissor': bool(glIsEnabled(GL_SCISSOR_TEST)),
			'modelview': np.asarray(modelview).tolist(), 'projection': np.asarray(projection).tolist(),
			'camera': camera, 'parent_transforms': parents,
			'program': int(glGetIntegerv(GL_CURRENT_PROGRAM)), 'vao': int(glGetIntegerv(GL_VERTEX_ARRAY_BINDING)),
			'vbo': int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING)), 'attributes': attributes,
			'records_sample': [(int(row['index']), float(row['value'])) for row in points[first_start:first_start + min(first_count, 8)]],
			'uploaded_records_sample': [(int(row['index']), float(row['value'])) for row in gpu_sample],
			'source_position': world.tolist(), 'legacy_splat_position': legacy_world.tolist(),
			'legacy_splat_factor': legacy_factor,
			'legacy_selected_same_source_voxel': bool(legacy_same_voxel_selected),
			'surface_eye_clip': {'eye': (np.append(world, 1.0) @ modelview).tolist(), 'clip': clip_position(world)},
			'legacy_eye_clip': {'eye': (np.append(legacy_world, 1.0) @ modelview).tolist(), 'clip': clip_position(legacy_world)},
			'filter_ranges': np.asarray(self.m_filters, dtype=np.float32).tolist(),
			'filter_colors': np.asarray(self.m_fcolors, dtype=np.float32).tolist(),
			'sample_qualification': {'value_float32': float(value), 'qualified': bool(qualified),
				'active_filter': active_filter, 'shader_rgb': shader_color},
			'window': [float(self.m_minDisplWin), float(self.m_maxDisplWin)],
			'wboit_pass': AP.wboit_pass, 'gl_error': int(glGetError())})
		self._surface_diag_completed_contexts.add(context_id)

	def _report_surface_splat_failure(self, reason):
		"""Report a suppressed surface render without falling back to expensive HQ."""
		_PERFORMANCE_LOGGER.warning("SPLAT-SURFACE unavailable: %s", reason)
		main_window = AP.mainWin
		status_bar = getattr(main_window, "statusBar", None) if main_window else None
		if callable(status_bar):
			try:
				status_bar().showMessage(f"SPLAT-SURFACE unavailable: {reason}", 10000)
			except (RuntimeError, AttributeError):
				pass

	def _render_splat(self):
		"""Renderowanie wokseli jako Gaussian splaty (analogicznie do SphereGrid)."""
		if not self._has_supported_legacy_render_geometry():
			return
		if self.m_splat_hq_sort and not self.m_splat_transparent:
			self._render_splat_hq()
			return

		if self.splat_shader is None:
			self._compile_splat_shader()
		if self.splat_shader is None:
			return

		glEnable(GL_PROGRAM_POINT_SIZE)

		glUseProgram(self.splat_shader)

		if self.splat_vbo is None:
			self.splat_vbo = glGenBuffers(1)
		glBindBuffer(GL_ARRAY_BUFFER, self.splat_vbo)
		glEnableVertexAttribArray(0)
		glVertexAttribPointer(0, 1, GL_FLOAT, GL_FALSE, 0, None)

		modelview = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float32)
		glUniformMatrix4fv(glGetUniformLocation(self.splat_shader, "modelviewMatrix"),
		                   1, GL_FALSE, modelview)

		projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32)
		glUniformMatrix4fv(glGetUniformLocation(self.splat_shader, "projectionMatrix"),
		                   1, GL_FALSE, projection)

		glUniform1f(glGetUniformLocation(self.splat_shader, "minColor"), self.m_minDisplWin)
		glUniform1f(glGetUniformLocation(self.splat_shader, "maxColor"), self.m_maxDisplWin)

		glUniform3fv(glGetUniformLocation(self.splat_shader, "f"),       7, self.m_filters)
		glUniform3fv(glGetUniformLocation(self.splat_shader, "fcolors"), 7, self.m_fcolors)

		viewport = glGetIntegerv(GL_VIEWPORT)
		glUniform1f(glGetUniformLocation(self.splat_shader, "u_viewport_h"), float(viewport[3]))
		glUniform1f(glGetUniformLocation(self.splat_shader, "u_focal_y"),    float(projection[1, 1]))
		glUniform1f(glGetUniformLocation(self.splat_shader, "u_splat_scale"), float(self.m_splat_scale))
		glUniform1f(glGetUniformLocation(self.splat_shader, "u_depth_cutoff"), float(self.m_splat_depth_cutoff))
		glUniform1i(glGetUniformLocation(self.splat_shader, "u_depth_prepass"), 0)
		glUniform3fv(glGetUniformLocation(self.splat_shader, "u_tint"), 1,
		             np.array(self.m_splat_tint, dtype=np.float32))

		if not self.m_fastDraw and not AP.mouse_key_pressed:
			factor = 1
		elif len(self.m_volume) < 1536:
			factor = 4
		else:
			factor = 8

		glUniform1i(glGetUniformLocation(self.splat_shader, "factor"), factor)

		first_slice  = int(self.m_minSlice)
		first_row    = int(self.m_minRow)
		first_column = int(self.m_minColumn)

		subvolume = [
			s[first_row:self.m_maxRow+1:factor, first_column:self.m_maxColumn+1:factor]
			for s in self.m_volume[first_slice:self.m_maxSlice+1:factor]
		]
		small_shape = (len(subvolume), subvolume[0].shape[0], subvolume[0].shape[1])

		glUniform1i(glGetUniformLocation(self.splat_shader, "sizeX"), small_shape[2])
		glUniform1i(glGetUniformLocation(self.splat_shader, "sizeY"), small_shape[1])

		# Sort by rendered eye-space depth, from far to near.
		slice_origins = []
		slice_spacings = []
		for idx_in_subvolume in range(small_shape[0]):
			true_index = first_slice + idx_in_subvolume * factor
			metadata = self.metadata[true_index]
			slice_origins.append([
				metadata.image_position_patient[0] + metadata.pixel_spacing[0] * float(first_column),
				metadata.image_position_patient[1] + metadata.pixel_spacing[1] * float(first_row),
				metadata.image_position_patient[2]
			])
			slice_spacings.append(metadata.pixel_spacing[:2])
		slice_indices = _splat_slice_sort_indices(
			slice_origins,
			slice_spacings,
			small_shape[1:], factor, modelview)
		image_position_loc = glGetUniformLocation(self.splat_shader, "imagePosition")
		voxel_size_loc = glGetUniformLocation(self.splat_shader, "voxelSize")

		def _draw_sorted_slices():
			for idx_in_subvolume in slice_indices:
				true_index = first_slice + idx_in_subvolume * factor

				colors = np.ascontiguousarray(
					subvolume[idx_in_subvolume], dtype=np.float32).reshape(-1)
				glBufferData(GL_ARRAY_BUFFER, colors.nbytes, colors, GL_STATIC_DRAW)

				metadata = self.metadata[true_index]
				imagePosition = [
					metadata.image_position_patient[0] + metadata.pixel_spacing[0] * float(first_column),
					metadata.image_position_patient[1] + metadata.pixel_spacing[1] * float(first_row),
					metadata.image_position_patient[2]
				]
				if os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1":
					context = QOpenGLContext.currentContext()
					context_id = self._native_context_id(context) if context is not None else None
					seen = getattr(self, "_surface_diag_legacy_matrix_contexts", set())
					if context_id not in seen:
						seen.add(context_id)
						self._surface_diag_legacy_matrix_contexts = seen
						matrix_values = []
						matrix_locations = []
						for name in ("modelviewMatrix", "projectionMatrix"):
							location = glGetUniformLocation(self.splat_shader, name)
							values = np.zeros(16, dtype=np.float32)
							glGetUniformfv(self.splat_shader, location, values)
							matrix_locations.append(location)
							matrix_values.append(values)
						gpu_values = _surface_transform_feedback_sample(
							matrix_values[0], matrix_values[1], imagePosition)
						world_h = np.append(np.asarray(imagePosition, dtype=np.float32), np.float32(1.0))
						modelview_gpu = matrix_values[0].reshape(4, 4, order="F")
						projection_gpu = matrix_values[1].reshape(4, 4, order="F")
						cpu_eye = modelview_gpu @ world_h
						cpu_clip = projection_gpu @ cpu_eye
						_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
							"stage": "legacy_splat_matrix_gpu_transform_feedback",
							"program": int(glGetIntegerv(GL_CURRENT_PROGRAM)),
							"modelview_location": matrix_locations[0],
							"projection_location": matrix_locations[1],
							"modelview_gpu_uniform_flat": matrix_values[0].tolist(),
							"projection_gpu_uniform_flat": matrix_values[1].tolist(),
							"upload_dtype": str(modelview.dtype),
							"upload_shape": modelview.shape,
							"upload_c_contiguous": bool(modelview.flags.c_contiguous),
							"upload_f_contiguous": bool(modelview.flags.f_contiguous),
							"upload_transpose": False, "world_cpu": world_h.tolist(),
							"eye_gpu": gpu_values[1].tolist(), "clip_gpu": gpu_values[2].tolist(),
							"eye_cpu_from_gpu_uniforms": cpu_eye.tolist(),
							"clip_cpu_from_gpu_uniforms": cpu_clip.tolist(),
							"eye_max_abs_error": float(np.max(np.abs(gpu_values[1] - cpu_eye))),
							"clip_max_abs_error": float(np.max(np.abs(gpu_values[2] - cpu_clip)))})
				voxel_size = [
					metadata.pixel_spacing[0],
					metadata.pixel_spacing[1],
					self._visual_slice_thickness(true_index)
				]
				glUniform3fv(image_position_loc, 1, imagePosition)
				glUniform3fv(voxel_size_loc, 1, voxel_size)

				glDrawArrays(GL_POINTS, 0, colors.shape[0])

		if self.m_splat_depth_prepass:
			glDisable(GL_BLEND)
			glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE)
			glDepthMask(GL_TRUE)
			glDepthFunc(GL_LEQUAL)
			glUniform1i(glGetUniformLocation(self.splat_shader, "u_depth_prepass"), 1)
			_draw_sorted_slices()
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE)

		glEnable(GL_BLEND)
		if self.m_splat_additive:
			glBlendFunc(GL_SRC_ALPHA, GL_ONE)
		else:
			glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
		glDepthMask(GL_FALSE)
		glDepthFunc(GL_LEQUAL)
		glUniform1i(glGetUniformLocation(self.splat_shader, "u_depth_prepass"), 0)
		_draw_sorted_slices()

		glBindBuffer(GL_ARRAY_BUFFER, 0)
		glUseProgram(0)
		glDepthFunc(GL_LEQUAL)
		glDepthMask(GL_TRUE)
		glDisable(GL_BLEND)
		glDisable(GL_PROGRAM_POINT_SIZE)

	def _build_hq_splat_points(self, factor, modelview):
		debug = _PERFORMANCE_LOGGER.isEnabledFor(logging.DEBUG)
		started = time.perf_counter() if debug else None
		context_id = _hq_context_id() if debug else None
		if debug:
			_PERFORMANCE_LOGGER.debug("VOLUMETRIC_HQ %s", {
				"event": "BUILD_START", "object_id": id(self),
				"context_id": context_id, "mode": "SPLAT-HQ",
				"factor": int(factor), "window": [self.m_minDisplWin, self.m_maxDisplWin],
				"filter_6_enabled": bool(self.m_filters and self.m_filters[6][0]),
			})
		first_slice  = int(self.m_minSlice)
		first_row    = int(self.m_minRow)
		first_column = int(self.m_minColumn)

		# Count first so HQ construction can fill one output array directly. This
		# avoids retaining every per-slice point block while vstack allocates a
		# second full-size copy; the trade-off is a second bounded slice pass.
		point_count = 0
		sampled_count = 0
		for true_index in range(first_slice, self.m_maxSlice + 1, factor):
			slice_2d = np.asarray(
				self.m_volume[true_index][first_row:self.m_maxRow+1:factor, first_column:self.m_maxColumn+1:factor],
				dtype=np.float32
			)
			if slice_2d.size == 0:
				continue

			sampled_count += int(slice_2d.size)
			mask = _hq_splat_selection_mask(
				slice_2d, self.m_minDisplWin, self.m_maxDisplWin, self.m_filters)
			point_count += int(np.count_nonzero(mask))
		if debug:
			_PERFORMANCE_LOGGER.debug("VOLUMETRIC_HQ %s", {
				"event": "SELECTION_COMPLETE", "object_id": id(self),
				"context_id": context_id, "mode": "SPLAT-HQ", "factor": int(factor),
				"sampled_count": sampled_count, "selected_count": point_count,
				"elapsed_seconds": time.perf_counter() - started,
			})

		if point_count == 0:
			return np.empty((0, 4), dtype=np.float32)

		coordinate_started = time.perf_counter() if debug else None
		points = np.empty((point_count, 4), dtype=np.float32)
		point_offset = 0
		for true_index in range(first_slice, self.m_maxSlice + 1, factor):
			slice_2d = np.asarray(
				self.m_volume[true_index][first_row:self.m_maxRow+1:factor, first_column:self.m_maxColumn+1:factor],
				dtype=np.float32
			)
			mask = _hq_splat_selection_mask(
				slice_2d, self.m_minDisplWin, self.m_maxDisplWin, self.m_filters)
			if not np.any(mask):
				continue

			metadata = self.metadata[true_index]
			row_idx, col_idx = np.nonzero(mask)
			values = slice_2d[mask]

			x = metadata.image_position_patient[0] + metadata.pixel_spacing[0] * (first_column + col_idx * factor)
			y = metadata.image_position_patient[1] + metadata.pixel_spacing[1] * (first_row + row_idx * factor)
			z = np.full_like(values, metadata.image_position_patient[2], dtype=np.float32)

			block_end = point_offset + values.shape[0]
			point_block = points[point_offset:block_end]
			point_block[:, 0] = x.astype(np.float32)
			point_block[:, 1] = y.astype(np.float32)
			point_block[:, 2] = z
			point_block[:, 3] = values
			point_offset = block_end

		if point_offset != point_count:
			raise RuntimeError("HQ point count changed during construction")

		coordinate_seconds = time.perf_counter() - coordinate_started if debug else None
		depth_started = time.perf_counter() if debug else None
		eye_z = _splat_eye_space_z(points[:, :3], modelview)
		depth_seconds = time.perf_counter() - depth_started if debug else None
		sort_started = time.perf_counter() if debug else None
		order = np.argsort(eye_z, kind='stable')
		sort_seconds = time.perf_counter() - sort_started if debug else None
		sorted_points = points[order]
		if debug:
			_PERFORMANCE_LOGGER.debug("VOLUMETRIC_HQ %s", {
				"event": "BUILD_COMPLETE", "object_id": id(self),
				"context_id": context_id, "mode": "SPLAT-HQ", "factor": int(factor),
				"sampled_count": sampled_count, "selected_count": point_count,
				"coordinate_seconds": coordinate_seconds,
				"depth_seconds": depth_seconds, "stable_sort_seconds": sort_seconds,
				"total_seconds": time.perf_counter() - started,
				"point_array_bytes": int(points.nbytes),
				"homogeneous_depth_bytes": int(point_count * 4 * np.dtype(np.float32).itemsize),
				"depth_result_bytes": int(point_count * np.dtype(np.float32).itemsize),
				"sort_index_bytes": int(order.nbytes),
				"sorted_copy_bytes": int(sorted_points.nbytes),
			})
		return sorted_points

	def _render_splat_hq(self):
		if not self._has_supported_legacy_render_geometry():
			return
		import ctypes

		if self.splat_hq_shader is None:
			self._compile_splat_hq_shader()
		if self.splat_hq_shader is None:
			return

		modelview = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float32)
		projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32)

		if not self.m_fastDraw and not AP.mouse_key_pressed:
			factor = 1
		elif len(self.m_volume) < 1536:
			factor = 4
		else:
			factor = 8

		points = self._build_hq_splat_points(factor, modelview)
		if len(points) == 0:
			return

		if self.splat_hq_vbo is None:
			self.splat_hq_vbo = glGenBuffers(1)

		glEnable(GL_PROGRAM_POINT_SIZE)
		glEnable(GL_BLEND)
		if self.m_splat_additive:
			glBlendFunc(GL_SRC_ALPHA, GL_ONE)
		else:
			glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
		glDepthMask(GL_FALSE)
		glDepthFunc(GL_LEQUAL)

		glUseProgram(self.splat_hq_shader)

		glUniformMatrix4fv(glGetUniformLocation(self.splat_hq_shader, "modelviewMatrix"),
		                   1, GL_FALSE, modelview)
		glUniformMatrix4fv(glGetUniformLocation(self.splat_hq_shader, "projectionMatrix"),
		                   1, GL_FALSE, projection)
		glUniform1f(glGetUniformLocation(self.splat_hq_shader, "minColor"), self.m_minDisplWin)
		glUniform1f(glGetUniformLocation(self.splat_hq_shader, "maxColor"), self.m_maxDisplWin)
		glUniform3fv(glGetUniformLocation(self.splat_hq_shader, "f"), 7, self.m_filters)
		glUniform3fv(glGetUniformLocation(self.splat_hq_shader, "fcolors"), 7, self.m_fcolors)
		viewport = glGetIntegerv(GL_VIEWPORT)
		glUniform1f(glGetUniformLocation(self.splat_hq_shader, "u_viewport_h"), float(viewport[3]))
		glUniform1f(glGetUniformLocation(self.splat_hq_shader, "u_focal_y"), float(projection[1, 1]))
		px = float(self.metadata[0].pixel_spacing[0]) if self.metadata else 1.0
		py = float(self.metadata[0].pixel_spacing[1]) if self.metadata else 1.0
		pz = self._visual_slice_thickness(0) if self.metadata else 1.0
		glUniform3f(glGetUniformLocation(self.splat_hq_shader, "u_voxel_size"), px * factor, py * factor, pz * factor)
		glUniform1f(glGetUniformLocation(self.splat_hq_shader, "u_splat_scale"), float(self.m_splat_scale))
		glUniform3fv(glGetUniformLocation(self.splat_hq_shader, "u_tint"), 1,
		             np.array(self.m_splat_tint, dtype=np.float32))
		glUniform1f(glGetUniformLocation(self.splat_hq_shader, "u_depth_cutoff"), float(self.m_splat_depth_cutoff))
		glUniform1i(glGetUniformLocation(self.splat_hq_shader, "u_depth_prepass"), 0)
		if os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1":
			context = QOpenGLContext.currentContext()
			context_id = self._native_context_id(context) if context is not None else None
			seen = getattr(self, "_surface_diag_hq_matrix_contexts", set())
			if context_id not in seen:
				seen.add(context_id)
				self._surface_diag_hq_matrix_contexts = seen
				program = self.splat_hq_shader
				locations = [glGetUniformLocation(program, name) for name in (
					"modelviewMatrix", "projectionMatrix")]
				uniform_values = [np.zeros(16, dtype=np.float32) for _ in locations]
				for location, values in zip(locations, uniform_values):
					glGetUniformfv(program, location, values)
				world_h = np.append(np.asarray(points[0, :3], dtype=np.float32), np.float32(1.0))
				gpu_values = _surface_transform_feedback_sample(
					uniform_values[0], uniform_values[1], world_h[:3])
				modelview_gpu = uniform_values[0].reshape(4, 4, order="F")
				projection_gpu = uniform_values[1].reshape(4, 4, order="F")
				cpu_eye = modelview_gpu @ world_h
				cpu_clip = projection_gpu @ cpu_eye
				_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
					"stage": "legacy_hq_matrix_gpu_transform_feedback",
					"program": int(glGetIntegerv(GL_CURRENT_PROGRAM)),
					"modelview_location": locations[0],
					"projection_location": locations[1],
					"modelview_gpu_uniform_flat": uniform_values[0].tolist(),
					"projection_gpu_uniform_flat": uniform_values[1].tolist(),
					"upload_dtype": str(modelview.dtype), "upload_shape": modelview.shape,
					"upload_strides": modelview.strides,
					"upload_c_contiguous": bool(modelview.flags.c_contiguous),
					"upload_f_contiguous": bool(modelview.flags.f_contiguous),
					"upload_transpose": False, "world_cpu": world_h.tolist(),
					"eye_gpu": gpu_values[1].tolist(), "clip_gpu": gpu_values[2].tolist(),
					"eye_cpu_from_gpu_uniforms": cpu_eye.tolist(),
					"clip_cpu_from_gpu_uniforms": cpu_clip.tolist(),
					"eye_max_abs_error": float(np.max(np.abs(gpu_values[1] - cpu_eye))),
					"clip_max_abs_error": float(np.max(np.abs(gpu_values[2] - cpu_clip)))})

		glBindBuffer(GL_ARRAY_BUFFER, self.splat_hq_vbo)
		upload_started = time.perf_counter() if _PERFORMANCE_LOGGER.isEnabledFor(logging.DEBUG) else None
		glBufferData(GL_ARRAY_BUFFER, points.nbytes, points, GL_DYNAMIC_DRAW)
		if upload_started is not None:
			_PERFORMANCE_LOGGER.debug("VOLUMETRIC_HQ %s", {
				"event": "UPLOAD_COMPLETE", "object_id": id(self),
				"context_id": _hq_context_id(), "mode": "SPLAT-HQ", "factor": int(factor),
				"submitted_count": int(points.shape[0]), "upload_bytes": int(points.nbytes),
				"gl_call_seconds": time.perf_counter() - upload_started,
				"buffer_id": int(self.splat_hq_vbo),
			})
		stride = 4 * 4
		glEnableVertexAttribArray(0)
		glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
		glEnableVertexAttribArray(1)
		glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(12))
		glDrawArrays(GL_POINTS, 0, points.shape[0])

		glDisableVertexAttribArray(0)
		glDisableVertexAttribArray(1)
		glBindBuffer(GL_ARRAY_BUFFER, 0)
		glUseProgram(0)
		glDepthMask(GL_TRUE)
		glDisable(GL_BLEND)
		glDisable(GL_PROGRAM_POINT_SIZE)

	def _compile_wboit_splat_shader(self):
		from .shaders import load_and_compile_shader
		try:
			vs = load_and_compile_shader('volumetricSplat.vert', GL_VERTEX_SHADER)
			fs = load_and_compile_shader('wboit_splat.frag',     GL_FRAGMENT_SHADER)
			prog = glCreateProgram()
			glAttachShader(prog, vs)
			glAttachShader(prog, fs)
			glLinkProgram(prog)
			if not glGetProgramiv(prog, GL_LINK_STATUS):
				print(glGetProgramInfoLog(prog))
				glDeleteProgram(prog)
				return
			glDeleteShader(vs)
			glDeleteShader(fs)
			self.wboit_splat_shader = prog
		except Exception as e:
			print(f'WBOIT splat shader error: {e}')

	def render_wboit(self, pass_idx):
		"""WBOIT rendering of gaussian splats (called by workspace in WBOIT passes)."""
		if not self._has_supported_legacy_render_geometry():
			return
		self._track_current_gl_context()
		if not self.m_renderSplats:
			return
		if self.wboit_splat_shader is None:
			self._compile_wboit_splat_shader()
		if self.wboit_splat_shader is None:
			return

		glEnable(GL_PROGRAM_POINT_SIZE)
		glUseProgram(self.wboit_splat_shader)

		if self.splat_vbo is None:
			self.splat_vbo = glGenBuffers(1)
		glBindBuffer(GL_ARRAY_BUFFER, self.splat_vbo)
		glEnableVertexAttribArray(0)
		glVertexAttribPointer(0, 1, GL_FLOAT, GL_FALSE, 0, None)

		modelview  = np.array(glGetFloatv(GL_MODELVIEW_MATRIX),  dtype=np.float32)
		projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32)
		glUniformMatrix4fv(glGetUniformLocation(self.wboit_splat_shader, 'modelviewMatrix'),  1, GL_FALSE, modelview)
		glUniformMatrix4fv(glGetUniformLocation(self.wboit_splat_shader, 'projectionMatrix'), 1, GL_FALSE, projection)

		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'minColor'), self.m_minDisplWin)
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'maxColor'), self.m_maxDisplWin)
		glUniform3fv(glGetUniformLocation(self.wboit_splat_shader, 'f'),       7, self.m_filters)
		glUniform3fv(glGetUniformLocation(self.wboit_splat_shader, 'fcolors'), 7, self.m_fcolors)

		viewport = glGetIntegerv(GL_VIEWPORT)
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_viewport_h'), float(viewport[3]))
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_focal_y'),    float(projection[1, 1]))
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_splat_scale'), float(self.m_splat_scale))
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_alpha_scale'), float(self.m_wboit_alpha_scale))
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_alpha_gamma'), float(self.m_wboit_alpha_gamma))
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_alpha_cutoff'), float(self.m_wboit_alpha_cutoff))
		glUniform1f(glGetUniformLocation(self.wboit_splat_shader, 'u_front_weight'), float(self.m_wboit_front_weight))
		glUniform3fv(glGetUniformLocation(self.wboit_splat_shader, 'u_tint'), 1,
		             np.array(self.m_splat_tint, dtype=np.float32))
		glUniform1i(glGetUniformLocation(self.wboit_splat_shader, 'u_wboit_pass'), pass_idx)

		if not self.m_fastDraw and not AP.mouse_key_pressed:
			factor = 1
		elif len(self.m_volume) < 1536:
			factor = 4
		else:
			factor = 8
		glUniform1i(glGetUniformLocation(self.wboit_splat_shader, 'factor'), factor)

		first_slice  = int(self.m_minSlice)
		first_row    = int(self.m_minRow)
		first_column = int(self.m_minColumn)

		subvolume = [
			s[first_row:self.m_maxRow+1:factor, first_column:self.m_maxColumn+1:factor]
			for s in self.m_volume[first_slice:self.m_maxSlice+1:factor]
		]
		small_shape = (len(subvolume), subvolume[0].shape[0], subvolume[0].shape[1])

		glUniform1i(glGetUniformLocation(self.wboit_splat_shader, 'sizeX'), small_shape[2])
		glUniform1i(glGetUniformLocation(self.wboit_splat_shader, 'sizeY'), small_shape[1])

		# Back-to-front layer sort
		slice_origins = []
		slice_spacings = []
		for idx_in_subvolume in range(small_shape[0]):
			true_index = first_slice + idx_in_subvolume * factor
			metadata = self.metadata[true_index]
			slice_origins.append([
				metadata.image_position_patient[0] + metadata.pixel_spacing[0] * float(first_column),
				metadata.image_position_patient[1] + metadata.pixel_spacing[1] * float(first_row),
				metadata.image_position_patient[2]
			])
			slice_spacings.append(metadata.pixel_spacing[:2])
		slice_indices = _splat_slice_sort_indices(
			slice_origins,
			slice_spacings,
			small_shape[1:], factor, modelview)
		image_position_loc = glGetUniformLocation(self.wboit_splat_shader, 'imagePosition')
		voxel_size_loc = glGetUniformLocation(self.wboit_splat_shader, 'voxelSize')

		for idx_in_subvolume in slice_indices:
			true_index = first_slice + idx_in_subvolume * factor
			colors = np.ascontiguousarray(
				subvolume[idx_in_subvolume], dtype=np.float32).reshape(-1)
			glBufferData(GL_ARRAY_BUFFER, colors.nbytes, colors, GL_STATIC_DRAW)

			metadata = self.metadata[true_index]
			imagePosition = [
				metadata.image_position_patient[0] + metadata.pixel_spacing[0] * float(first_column),
				metadata.image_position_patient[1] + metadata.pixel_spacing[1] * float(first_row),
				metadata.image_position_patient[2]
			]
			voxel_size = [
				metadata.pixel_spacing[0],
				metadata.pixel_spacing[1],
				self._visual_slice_thickness(true_index)
			]
			glUniform3fv(image_position_loc, 1, imagePosition)
			glUniform3fv(voxel_size_loc, 1, voxel_size)
			glDrawArrays(GL_POINTS, 0, colors.shape[0])

		glBindBuffer(GL_ARRAY_BUFFER, 0)
		glUseProgram(0)
		glDisable(GL_PROGRAM_POINT_SIZE)

	def create_program(self):
		# Inicjalizacja i konfiguracja shaderów
		geom_filename = 'volumetric_box.geom' if self.m_renderBoxes else 'volumetric.geom'
		try:
			vertex_shader = load_and_compile_shader('volumetric.vert', GL_VERTEX_SHADER)
			geometry_shader = load_and_compile_shader(geom_filename, GL_GEOMETRY_SHADER)
			fragment_shader = load_and_compile_shader('volumetric.frag', GL_FRAGMENT_SHADER)
		except Exception as e:
			print( e )
			return
		
		# Tworzenie programu shaderów
		self.shader_program = glCreateProgram()
		
		glAttachShader(self.shader_program, vertex_shader)
		glAttachShader(self.shader_program, geometry_shader)
		glAttachShader(self.shader_program, fragment_shader)
		
		glLinkProgram(self.shader_program)
		
		# Sprawdzanie, czy program został powiązany poprawnie
		if not glGetProgramiv(self.shader_program, GL_LINK_STATUS):
			info = glGetProgramInfoLog(self.shader_program)
			if isinstance(info, bytes):
				info = info.decode('utf-8')
			print(f"Shader program link failed:\n{info}")
			glDeleteProgram(self.shader_program)
			self.shader_program = None
			return
		
		# Usuwanie shaderów (już nie są potrzebne po powiązaniu programu)
		glDeleteShader(vertex_shader)
		glDeleteShader(geometry_shader)
		glDeleteShader(fragment_shader)


	def _hq_splat_mode_active(self):
		"""Return whether this render path can currently draw opaque HQ splats."""
		from .globals import AP
		if self.m_renderSurfaceSplats:
			return False
		wboit_suppresses_hq = AP.wboit_pass is not None and (
			AP.wboit_pass >= 0 or self.is_transparent)
		return (
			not wboit_suppresses_hq and self.m_renderSplats
			and self.m_splat_hq_sort and not self.m_splat_transparent)

	def _has_supported_legacy_render_geometry(self):
		"""Legacy OpenGL paths support positive axis-aligned XY placement only."""
		try:
			self._validate_volume_storage()
			geometry = self._volume_geometry
			if not isinstance(geometry, RegularGridGeometry) or geometry.kind is not GeometryKind.G1:
				return False
			steps = geometry.matrix_xyz
			lengths = geometry.step_lengths
			axes = steps / lengths[None, :]
			# The legacy shaders advance image samples along positive world X/Y.
			# Slice placement itself uses the full per-slice physical origin.
			return (np.allclose(axes[:, 0], (1., 0., 0.), rtol=0., atol=1e-8)
				and np.allclose(axes[:, 1], (0., 1., 0.), rtol=0., atol=1e-8))
		except (GeometryError, TypeError, ValueError):
			return False

	def _has_supported_surface_render_geometry(self):
		"""Surface splats map each slice's full in-plane axes and origin."""
		try:
			self._validate_volume_storage()
			geometry = self._volume_geometry
			return (isinstance(geometry, (RegularGridGeometry, SliceStackGeometry))
				and self._geometry_status in (GeometryKind.G1, GeometryKind.G2))
		except (GeometryError, TypeError, ValueError):
			return False

	def _visual_slice_thickness(self, slice_index):
		"""Return a rendering footprint only; never treats it as acquisition thickness."""
		geometry = self._volume_geometry
		if isinstance(geometry, RegularGridGeometry):
			if geometry.acquisition_slice_thickness_mm is not None:
				return float(geometry.acquisition_slice_thickness_mm[slice_index])
			return float(np.linalg.norm(geometry.matrix_xyz[:, 2]))
		if isinstance(geometry, SliceStackGeometry) and geometry.shape_zyx[0] > 1:
			neighbor = slice_index + 1 if slice_index + 1 < geometry.shape_zyx[0] else slice_index - 1
			return float(np.linalg.norm(geometry.origins_xyz[neighbor] - geometry.origins_xyz[slice_index]))
		return 1.0

	def renderSelf(self):
		from .globals import AP
		if self.m_renderSurfaceSplats:
			supported = self._has_supported_surface_render_geometry()
		else:
			supported = self._has_supported_legacy_render_geometry()
		if not supported:
			return
		self._track_current_gl_context()
		if (os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1"
				and not self.m_renderSurfaceSplats and self.m_renderSplats):
			context = QOpenGLContext.currentContext()
			context_id = self._native_context_id(context) if context is not None else None
			seen = getattr(self, "_surface_diag_legacy_state_contexts", set())
			if context_id not in seen:
				seen.add(context_id)
				self._surface_diag_legacy_state_contexts = seen
				_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
					"stage": "legacy_splat_state_before_draw", "object_id": id(self),
					"context": context_id,
					"depth_test": bool(glIsEnabled(GL_DEPTH_TEST)),
					"depth_write": bool(glGetBooleanv(GL_DEPTH_WRITEMASK)),
					"blend": bool(glIsEnabled(GL_BLEND)),
					"scissor": bool(glIsEnabled(GL_SCISSOR_TEST)),
					"scissor_box": [int(v) for v in glGetIntegerv(GL_SCISSOR_BOX)],
					"stencil": bool(glIsEnabled(GL_STENCIL_TEST)),
					"rasterizer_discard": bool(glIsEnabled(GL_RASTERIZER_DISCARD)),
					"sample_coverage": bool(glIsEnabled(GL_SAMPLE_COVERAGE)),
					"sample_mask": bool(glIsEnabled(GL_SAMPLE_MASK)),
					"multisample": bool(glIsEnabled(GL_MULTISAMPLE)),
					"draw_fbo": int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
					"read_fbo": int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING)),
					"draw_buffer": int(glGetIntegerv(GL_DRAW_BUFFER)),
					"samples": int(glGetIntegerv(GL_SAMPLES)),
					"sample_buffers": int(glGetIntegerv(GL_SAMPLE_BUFFERS)),
					"color_mask": [bool(v) for v in glGetBooleanv(GL_COLOR_WRITEMASK)],
					"blend_func": [int(glGetIntegerv(name)) for name in (
						GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_ALPHA)]})
		collect_metrics = metrics_enabled()
		if self.splat_hq_vbo is not None and not self._hq_splat_mode_active():
			glDeleteBuffers(1, [self.splat_hq_vbo])
			self.splat_hq_vbo = None
		if self.m_renderSurfaceSplats:
			if AP.wboit_pass is not None and AP.wboit_pass >= 0:
				return
			self._render_surface_splats()
			return
		self._apply_pending_shader_invalidation()

		if AP.wboit_pass is not None:
			if AP.wboit_pass >= 0:
				if self.is_transparent:
					self.render_wboit(AP.wboit_pass)
				return
			if self.is_transparent:
				return

		if self.m_renderSplats:
			self._render_splat()
			return

		glEnable(GL_PROGRAM_POINT_SIZE)
		if self.shader_program is None:
			if collect_metrics:
				import time
				started = time.perf_counter()
				self.create_program()
				record_metric("volumetric.shader_initializations")
				record_metric("volumetric.shader_initialization_seconds",
				              sample=time.perf_counter() - started)
			else:
				self.create_program()

		# Używanie programu shaderów
		glUseProgram(self.shader_program)

		if self.v_vbo is None:
			self.v_vbo = glGenBuffers(1)

		glBindBuffer(GL_ARRAY_BUFFER, self.v_vbo)
		
		# Konfiguracja atrybutów wierzchołka
		glEnableVertexAttribArray(0)  # np. dla pozycji wierzchołka
		glVertexAttribPointer(0, 1, GL_FLOAT, GL_FALSE, 0, None)

		modelview = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float32)
		modelview_loc = glGetUniformLocation(self.shader_program, "modelviewMatrix")
		glUniformMatrix4fv(modelview_loc, 1, GL_FALSE, modelview)

		projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32)
		projection_loc = glGetUniformLocation(self.shader_program, "projectionMatrix")
		glUniformMatrix4fv(projection_loc, 1, GL_FALSE, projection)

		minColor_loc = glGetUniformLocation(self.shader_program, "minColor")
		glUniform1f( minColor_loc, self.m_minDisplWin )

		maxColor_loc = glGetUniformLocation(self.shader_program, "maxColor")
		glUniform1f( maxColor_loc, self.m_maxDisplWin )

		f_loc = glGetUniformLocation(self.shader_program, "f")
		glUniform3fv(f_loc, 7, self.m_filters)

		fcolors_loc = glGetUniformLocation(self.shader_program, "fcolors")
		glUniform3fv(fcolors_loc, 7, self.m_fcolors)

		if not self.m_fastDraw and not AP.mouse_key_pressed:
			factor = 1
		elif len(self.m_volume) < 1536:
			factor = 4
		else:
			factor = 8

		factor_loc = glGetUniformLocation(self.shader_program, "factor")
		glUniform1i( factor_loc, factor )
		
		first_slice = int(self.m_minSlice)
		first_row = int(self.m_minRow)
		first_column = int(self.m_minColumn)

		# subvolume = self.m_volume[
		# 	first_slice:self.m_maxSlice+1:factor,
		# 	first_row:self.m_maxRow+1:factor,
		# 	first_column:self.m_maxColumn+1:factor
		# 	]

		if collect_metrics:
			import time
			prepare_started = time.perf_counter()
		subvolume = [slice[first_row:self.m_maxRow+1:factor,first_column:self.m_maxColumn+1:factor] for slice in self.m_volume[first_slice:self.m_maxSlice+1:factor]]
		if collect_metrics:
			record_metric("volumetric.render_calls")
			record_metric("volumetric.selected_slices", len(subvolume))
			record_metric("volumetric.slice_selection_seconds",
			              sample=time.perf_counter() - prepare_started)
#		subvolume = np.array(subvolume, dtype=np.float32)

		# small_shape = subvolume.shape
		small_shape = (len(subvolume), subvolume[0].shape[0], subvolume[0].shape[1])
		
		sizeX_loc = glGetUniformLocation(self.shader_program, "sizeX")
		glUniform1i( sizeX_loc, small_shape[2] )

		sizeY_loc = glGetUniformLocation(self.shader_program, "sizeY")
		glUniform1i( sizeY_loc, small_shape[1] )
		imagePosition_loc = glGetUniformLocation(self.shader_program, "imagePosition")
		voxelSize_loc = glGetUniformLocation(self.shader_program, "voxelSize")

		for idx_in_subvolume in range(small_shape[0]):
			true_index_of_slice = first_slice + idx_in_subvolume * factor
			if collect_metrics:
				prepare_started = time.perf_counter()
			colors = np.ascontiguousarray(
				subvolume[idx_in_subvolume], dtype=np.float32).reshape(-1)
			if collect_metrics:
				record_metric("volumetric.slice_conversion_seconds",
				              sample=time.perf_counter() - prepare_started)
				upload_started = time.perf_counter()
				glBufferData(GL_ARRAY_BUFFER, colors.nbytes, colors, GL_STATIC_DRAW)
				record_upload("volumetric_slice", colors.nbytes,
				              time.perf_counter() - upload_started)
			else:
				glBufferData(GL_ARRAY_BUFFER, colors.nbytes, colors, GL_STATIC_DRAW)
		
			metadata = self.metadata[true_index_of_slice]

			imagePosition = [
				metadata.image_position_patient[0] + metadata.pixel_spacing[0] * float(first_column),
				metadata.image_position_patient[1] + metadata.pixel_spacing[1] * float(first_row),
				metadata.image_position_patient[2]
			]
			
			voxel_size = [
				metadata.pixel_spacing[0],
				metadata.pixel_spacing[1],
				self._visual_slice_thickness(true_index_of_slice)
			]

			glUniform3fv( imagePosition_loc, 1, imagePosition )
			
			glUniform3fv( voxelSize_loc, 1, voxel_size )

			glDrawArrays(GL_POINTS, 0, colors.shape[0])

		glBindBuffer(GL_ARRAY_BUFFER, 0)
		glUseProgram(0) # Wyłączenie programu shaderów
		glDisable(GL_PROGRAM_POINT_SIZE)


	# Domyślne ustawienie parametrów dla algorytmu SIFT
	# nfeatures - Liczba kluczowych punktów do zachowania. Domyślnie 0, co oznacza, że nie ma limitu.
	# nOctaveLayers - Liczba warstw w każdej oktawie. Domyślnie 3
	# contrastThreshold - Próg eliminacji kluczowych punktów o niskim kontraście. Domyślnie 0.04
	# edgeThreshold - Próg eliminacji kluczowych punktów na krawędziach. Domyślnie 10
	# sigma - Początkowa sigma dla Gaussowskiego rozmycia. Domyślnie 1.6
	def sift_cloud(self, nfeatures = 0, nOctaveLayers = 3, contrastThreshold = 0.04, edgeThreshold = 10, sigma = 1.6, factor=1):
		self._validate_volume_storage()
		if not isinstance(self._volume_geometry, RegularGridGeometry) or self._geometry_status is not GeometryKind.G1:
			raise GeometryError("SIFT physical point output requires explicit orthogonal G1 geometry")
		vertices = []

		for idx_of_slice in range(self.m_minSlice, self.m_maxSlice+1):
			image = self.m_volume[idx_of_slice][self.m_minRow:self.m_maxRow+1, self.m_minColumn:self.m_maxColumn+1]

			# if gauss:
			# 	image = gaussian_filter(image, sigma=gauss)

			image = [ [min(max(self.m_minDisplWin,i),self.m_maxDisplWin) for i in row] for row in image]

			# Normalizuj dane obrazu do zakresu 0-255
			obraz = cv2.normalize(np.array(image), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


			# Domyślne ustawienie parametrów dla algorytmu SIFT
			
			# Liczba kluczowych punktów do zachowania. Domyślnie 0, co oznacza, że nie ma limitu.
			nfeatures = 0
			
			# Liczba warstw w każdej oktawie. Domyślnie 3
			nOctaveLayers = 5
			
			# Próg eliminacji kluczowych punktów o niskim kontraście. Domyślnie 0.04
			contrastThreshold = 0.05
			
			# Próg eliminacji kluczowych punktów na krawędziach. Domyślnie 10
			edgeThreshold = 10
			
			# Początkowa sigma dla Gaussowskiego rozmycia. Domyślnie 1.6
			sigma = 0.4

			# Tworzenie obiektu SIFT z ustawionymi parametrami
			sift = cv2.SIFT_create(	nfeatures=nfeatures, nOctaveLayers=nOctaveLayers, 
			 						contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, sigma=sigma)

			# Znajdź punkty kluczowe i deskryptory za pomocą SIFT
			keypoints, descriptors = sift.detectAndCompute(obraz, None)

			# orb = cv2.ORB_create()
			# keypoints, descriptors = orb.detectAndCompute(obraz, None)

			for key in keypoints:
				indices = np.asarray((self.m_minColumn + key.pt[0],
					self.m_minRow + key.pt[1], idx_of_slice), dtype=np.float64)
				vertices.append(np.asarray(self.voxel_to_local_affine(indices), dtype=np.float32))

		cloud = PointCloud()
		cloud.m_vertices = np.array(vertices, dtype=np.float32)
		return cloud

	# Wersja wyjściowa algorytmu marching cubes, bez dodatkowego filtrowania trójkątów.
	def marching_cube(self, factor=1, close_boundary=True, sigma_mm=None, threshold=None, threshold_min=300.0,
	                  min_volume=50, sharpening=False, taubin_iterations=10, denoise=True, fill_holes=True,
	                  denoise_iter=50, denoise_3d=False):
		vertices, faces = self.marching_cube_compute(
			factor=factor, close_boundary=close_boundary, sigma_mm=sigma_mm,
			threshold=threshold, threshold_min=threshold_min, min_volume=min_volume,
			sharpening=sharpening, taubin_iterations=taubin_iterations,
			denoise=denoise, fill_holes=fill_holes, denoise_3d=denoise_3d)
		mesh = Mesh.create(vertices=vertices, faces=faces, invert_normals=True)
		AP.addObject(mesh, self)

	def marching_cube_compute(self, factor=1, close_boundary=True, sigma_mm=None, threshold=None,
	                          threshold_min=300.0, min_volume=50, sharpening=False,
	                          taubin_iterations=10, denoise=True, fill_holes=True, denoise_iter=50,
	                          denoise_3d=False, progress_cb=None, status_cb=None):
		self._validate_volume_storage()
		geometry = self._volume_geometry
		if not isinstance(geometry, RegularGridGeometry) or self._geometry_status is not GeometryKind.G1:
			raise GeometryError("marching cubes physical output requires an explicitly supported G1 grid")
		if geometry.shape_zyx[0] < 2:
			raise GeometryError("marching cubes requires at least two slices")
		matrix = geometry.matrix_xyz
		if (np.any(np.diag(matrix) <= 0.0)
				or not np.allclose(matrix, np.diag(np.diag(matrix)), rtol=0.0, atol=1e-12)
				or not np.isclose(matrix[0, 0], matrix[1, 1], rtol=0.0, atol=1e-12)
				or any(abs(float(meta.gantry_detector_tilt)) > 1e-12 for meta in self.metadata)):
			raise GeometryError("marching cubes currently supports positive axis-aligned isotropic XY G1 geometry")
		"""Całkowite obliczenia MC – bez Qt. Bezpieczne do uruchomienia w wątku.
		Zwraca (vertices, faces) gotowe do Mesh.create()."""
		import time
		import mcubes
		import numpy as np
		from scipy.ndimage import map_coordinates
		from .marchingCubes import (mc_preprocess, mc_gradient, mc_estimate_threshold,
		                             mc_segment, mc_sharpen, mc_to_world, taubin_smooth)

		t0 = t = time.perf_counter()
		def _log(msg):
			nonlocal t
			now = time.perf_counter()
			print(f"[MC] {msg}  ({now-t:.1f}s / total {now-t0:.1f}s)")
			t = now

		def _set_progress(value, text=None):
			if text and status_cb is not None:
				status_cb(text)
			if progress_cb is not None:
				progress_cb(value)

		px = self.metadata[1].pixel_spacing[0]
		py = self.metadata[1].pixel_spacing[1]
		pz = self.metadata[1].slice_distance
		print(f"[MC] start  voxel={px:.3f}x{py:.3f}x{pz:.3f}mm")
		_set_progress(2, "Przygotowuję marching cubes...")

		# 1. ROI
		_set_progress(5, "Wycinam ROI...")
		first_slice = int(self.m_minSlice)
		first_row   = int(self.m_minRow)
		first_col   = int(self.m_minColumn)
		image = np.array([
			s[first_row:self.m_maxRow+1, first_col:self.m_maxColumn+1]
			for s in self.m_volume[first_slice:self.m_maxSlice+1]
		], dtype=np.float32)
		_log(f"1. ROI  {image.shape}")

		# 2. Preprocessing
		_set_progress(15, "Preprocessing wolumenu...")
		def _preprocess_progress(local_value):
			local_value = max(0, min(int(local_value), 100))
			_set_progress(15 + int(local_value * 13 / 100))

		image, image_full, zoom_z, pz_eff = mc_preprocess(
				image, px, py, pz, factor, sigma_mm, sharpening, denoise,
				denoise_iter, denoise_3d,
				progress_cb=_preprocess_progress,
				status_cb=status_cb)
		_log(f"2. preprocess  shape={image.shape}  denoise={denoise}  denoise_3d={denoise_3d}")

		# 3. Gradient
		_set_progress(28, "Liczę gradient...")
		grad, gx_full, gy_full, gz_full = mc_gradient(
			image, image_full, pz_eff, py, px, sharpening)
		_log("3. gradient")

		# 4. Threshold
		_set_progress(40, "Wyznaczam threshold...")
		threshold = mc_estimate_threshold(image, grad, threshold, threshold_min)
		_log(f"4. threshold={threshold:.1f}")

		# 5. Segmentacja
		_set_progress(50, "Segmentuję wolumen...")
		image_clean = mc_segment(image, threshold, px, py, pz_eff, min_volume, fill_holes)
		_log("5. segmentation")

		# 6. Marching cubes
		_set_progress(65, "Uruchamiam marching cubes...")
		image_mc = np.pad(image_clean, 1, mode='constant') if close_boundary else image_clean
		points, faces = mcubes.marching_cubes(image_mc, threshold)
		offset = 1 if close_boundary else 0
		_log(f"6. marching cubes  {len(points)} vertices, {len(faces)} faces")

		# 7. Voxel sharpening (opcjonalne)
		if sharpening:
			_set_progress(78, "Wyostrzam powierzchnię...")
			points = mc_sharpen(
				points, offset, factor, image_full, gx_full, gy_full, gz_full, threshold)
			_log("7. sharpening")

		# 8. Gradient confidence (diagnostyka)
		_set_progress(84, "Analizuję gradient na powierzchni...")
		coords = np.vstack([points[:,0]-offset, points[:,1]-offset, points[:,2]-offset])
		gv = map_coordinates(grad, coords, order=1, mode='nearest')
		_log(f"8. gradient on surface  min={gv.min():.1f}  mean={gv.mean():.1f}  max={gv.max():.1f}")

		# 9. Transformacja do układu world
		_set_progress(90, "Transformuję siatkę do world coordinates...")
		origin = [
			self.metadata[first_slice].image_position_patient[0] + px * float(first_col),
			self.metadata[first_slice].image_position_patient[1] + py * float(first_row),
			self.metadata[first_slice].image_position_patient[2],
		]
		if first_slice > 0:
			slice_distance = (self.metadata[first_slice  ].image_position_patient[2] -
			                  self.metadata[first_slice-1].image_position_patient[2])
		else:
			slice_distance = (self.metadata[first_slice+1].image_position_patient[2] -
			                  self.metadata[first_slice  ].image_position_patient[2])

		vertices = mc_to_world(
			points, origin, slice_distance, self.metadata[0].gantry_detector_tilt,
			px, py, zoom_z, factor, close_boundary, offset)

		# 10. Taubin smoothing
		if taubin_iterations > 0:
			_set_progress(95, "Wygładzam siatkę...")
			vertices = taubin_smooth(vertices, faces, iterations=taubin_iterations)
			_log(f"10. Taubin smoothing  iterations={taubin_iterations}")

		_set_progress(100, "Marching cubes zakończony")
		_log("done")
		return vertices, faces

	def adjustMinMax(self, calc_color=True, winMin=None, winMax=None, min_slice=None, max_slice=None, min_row=None, max_row=None, min_column=None, max_column=None):
		if calc_color:
			self.m_min = np.min(self.m_volume[0])
			self.m_max = np.max(self.m_volume[0])
			for i in tqdm(range(len(self.m_volume)), desc='Processing'):
				self.m_min = min(self.m_min, np.min(self.m_volume[i]))
				self.m_max = max(self.m_max, np.max(self.m_volume[i]))
		self.m_minDisplWin = winMin if winMin is not None else self.m_min
		self.m_maxDisplWin = winMax if winMax is not None else self.m_max
		self.m_minSlice = min_slice if min_slice is not None else 0
		self.m_maxSlice = max_slice if max_slice is not None else self.shape[0]-1
		self.m_minRow = min_row if min_row is not None else 0
		self.m_maxRow = max_row if max_row is not None else self.shape[1]-1
		self.m_minColumn = min_column if min_column is not None else 0
		self.m_maxColumn = max_column if max_column is not None else self.shape[2]-1

	def adjustMinMaxColor(self, color):
		self.m_min = min(self.m_min, color)
		self.m_max = max(self.m_max, color)
		self.m_minDisplWin = self.m_min
		self.m_maxDisplWin = self.m_max

	@staticmethod
	def create(layers=256, rows=256, columns=256):
		volum = Volumetric()
		volum.m_volume = [] #np.zeros((layers, rows, columns), dtype=np.float32)

		for i in tqdm(range(layers), desc=f"creating volume ({layers}, {rows}, {columns})..."):
			try:
				subarray = np.zeros((rows,columns), dtype='float32')
			except MemoryError:
				print("\nBRAK PAMIĘCI !!!")
				return None
			# subarray[:,:] = i
			volum.m_volume.append(subarray)

		volum.shape = (layers, rows, columns)

		for l in range(layers):
			mdata = SliceMetadata()
			mdata.image_position_patient[2] = float(l)
			mdata.geometry_declared = True
			volum.metadata.append(mdata)
		volum.finalize_geometry()

		volum.m_min, volum.m_max = 0., 0.
		volum.adjustMinMax(calc_color=False)

		for filter in volum.m_filters:
			filter[1] = max(filter[1], volum.m_minDisplWin)
			filter[2] = min(filter[2], volum.m_maxDisplWin)
		return volum
	
	def drawBox(self, origin=[0,0,0], size=[10,10,10], color=1000.):
		self._promote_integer_volume_for_draw_color(color)
		layers, rows, cols = self.shape
		for z in tqdm(range(size[0]), desc=f"drawing volumetric box: origin = {origin}, size = {size}..."):
			for y in range(size[1]):
				for x in range(size[2]):
					if (col := origin[2] + x) < cols and (row := origin[1] + y) < rows and (layer := origin[0] + z) < layers:
						self.m_volume[layer][row, col] = color
		self.adjustMinMaxColor(color)
		self.mark_dicom_pixel_data_modified()

	def drawSphere(self, origin=[0,0,0], radius=1, color=1000.):
		self._promote_integer_volume_for_draw_color(color)
		origin_z, origin_y, origin_x = origin
		z_min = max(0, origin_z - radius)
		z_max = min(self.shape[0], origin_z + radius + 1)
		y_min = max(0, origin_y - radius)
		y_max = min(self.shape[1], origin_y + radius + 1)
		x_min = max(0, origin_x - radius)
		x_max = min(self.shape[2], origin_x + radius + 1)

		# Przygotowanie danych wejściowych
		radius_squared = radius**2

		# Tworzenie siatki współrzędnych
		z = np.arange(z_min, z_max)
		y = np.arange(y_min, y_max)
		x = np.arange(x_min, x_max)
		zv, yv, xv = np.meshgrid(z, y, x, indexing='ij')

		# Obliczanie maski dla sfer
		mask = (xv - origin_x)**2 + (yv - origin_y)**2 + (zv - origin_z)**2 <= radius_squared

		# Rysowanie sfery
		for z_idx in tqdm(range(z_min,z_max), desc=f"drawing volumetric sphere: origin = {origin}, radius = {radius}..."):
			slice_mask = mask[z_idx - z_min,:,:]

			shifted_mask = np.zeros_like(self.m_volume[z_idx], dtype=bool)
			shifted_mask[y_min:y_min+slice_mask.shape[0], x_min:x_min+slice_mask.shape[1]] = slice_mask

			self.m_volume[z_idx][shifted_mask] = color			
		self.adjustMinMaxColor(color)
		self.mark_dicom_pixel_data_modified()


	# def drawEllipsoid(self, origin=[0,0,0], radii=[1,1,1], color=1000.):
	# 	origin_z, origin_y, origin_x = origin
	# 	radius_z, radius_y, radius_x = radii
	# 	for z in range(self.shape[0]):
	# 		for y in range(self.shape[1]):
	# 			for x in range(self.shape[2]):
	# 				if ((x - origin_x) / radius_x) ** 2 + ((y - origin_y) / radius_y) ** 2 + ((z - origin_z) / radius_z) ** 2 <= 1:
	# 					self.m_volume[z, y, x] = color
	# 	# self.m_volume.flush()
	# 	self.adjustMinMax()

	def drawCylinder(self, origin=[0,0,0], radius=1, height=1, axis='z', color=1000.):
		self._promote_integer_volume_for_draw_color(color)
		origin_z, origin_y, origin_x = origin
		#radius = float(radius)
		height = int(height)
		
		if axis == 'z':
			for z in range(origin_z - height // 2, origin_z + height // 2 + 1):
				for y in range(origin_y - radius, origin_y + radius + 1):
					for x in range(origin_x - radius, origin_x + radius + 1):
						if ((y - origin_y) ** 2 + (x - origin_x) ** 2 <= radius ** 2):
							self.m_volume[z][y, x] = color
		elif axis == 'y':
			for z in range(origin_z - radius, origin_z + radius + 1):
				for y in range(origin_y - height // 2, origin_y + height // 2 + 1):
					for x in range(origin_x - radius, origin_x + radius + 1):
						if ((z - origin_z) ** 2 + (x - origin_x) ** 2 <= radius ** 2):
							self.m_volume[z][y, x] = color
		elif axis == 'x':
			for z in range(origin_z - radius, origin_z + radius + 1):
				for y in range(origin_y - radius, origin_y + radius + 1):
					for x in range(origin_x - height // 2, origin_x + height // 2 + 1):
						if ((z - origin_z) ** 2 + (y - origin_y) ** 2 <= radius ** 2):
							self.m_volume[z][y, x] = color
		else:
			raise ValueError("Axis must be one of 'x', 'y', or 'z'.")
		# self.m_volume.flush()
		self.adjustMinMaxColor(color)
		self.mark_dicom_pixel_data_modified()

	def _promote_integer_volume_for_draw_color(self, color):
		"""Keep built-in drawing values lossless in compact integer volumes."""
		if not isinstance(self.m_volume, np.ndarray) or self.m_volume.dtype.kind not in 'iu':
			return
		try:
			if isinstance(color, (int, np.integer)):
				value = int(color)
				is_integer = True
			elif isinstance(color, (float, np.floating)):
				value = float(color)
				is_integer = np.isfinite(value) and value.is_integer()
			else:
				return
			limits = np.iinfo(self.m_volume.dtype)
			if is_integer and limits.min < 0:
				if -(2 ** (limits.bits - 1)) <= value < 2 ** (limits.bits - 1):
					return
			elif is_integer and 0 <= value < 2 ** limits.bits:
				return
		except (OverflowError, TypeError, ValueError):
			pass
		if isinstance(color, (int, np.integer)):
			try:
				representable_in_float64 = int(float(value)) == value
			except (OverflowError, ValueError):
				representable_in_float64 = False
			if not representable_in_float64:
				raise OverflowError(
					"Cannot represent the requested drawing value in float64.")
		# DICOM's established decoded values are float64 expressions. Promote only
		# when this requested edit cannot be stored exactly by the current integer
		# dtype, preserving compact storage for ordinary in-range edits.
		if self.m_volume.dtype.itemsize > 4:
			chunk_size = 1_000_000
			with np.errstate(over='ignore', invalid='ignore'):
				for start in range(0, self.m_volume.size, chunk_size):
					chunk = self.m_volume.flat[start:start + chunk_size]
					if not np.array_equal(
						chunk.astype(np.float64).astype(self.m_volume.dtype), chunk
					):
						raise OverflowError(
							"Cannot promote this integer volume for drawing without losing voxel values.")
		promoted = self.m_volume.astype(np.float64)
		self.m_volume = promoted

	def set_pixel_size(self, image_x=1.0, image_y=1.0, slice_thickness=1.0):
		"""Scale regular-grid center steps, retaining direction and origin.

		The historical third argument is the Z center-to-center step. Existing
		acquisition thickness is retained independently.
		"""
		self.set_voxel_spacing_xyz((image_x, image_y, slice_thickness))

	def set_voxel_spacing_xyz(self, spacing_xyz):
		"""Set positive XYZ center-step lengths while retaining affine directions."""
		geometry = self._volume_geometry
		if not isinstance(geometry, RegularGridGeometry):
			raise GeometryError("spacing edits require a regular G1/G2 affine")
		spacing = np.asarray(spacing_xyz, dtype=np.float64)
		if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0):
			raise GeometryError("spacing_xyz must contain three positive finite values")
		old = geometry.step_lengths
		matrix = geometry.matrix_xyz * (spacing / old)[None, :]
		self.replace_geometry(RegularGridGeometry(
			geometry.shape_zyx, geometry.origin_xyz, matrix,
			geometry.acquisition_slice_thickness_mm, geometry.frame_of_reference,
			geometry.coordinate_convention, geometry.provenance,
		))

	def set_acquisition_thickness(self, thickness_mm):
		"""Edit per-slice acquisition thickness without changing voxel center steps."""
		geometry = self._volume_geometry
		if not isinstance(geometry, RegularGridGeometry):
			raise GeometryError("thickness edits require regular G1/G2 geometry")
		self.replace_geometry(RegularGridGeometry(
			geometry.shape_zyx, geometry.origin_xyz, geometry.matrix_xyz,
			thickness_mm, geometry.frame_of_reference,
			geometry.coordinate_convention, geometry.provenance,
		))

	def set_position(self, x=0.0, y=0.0, z=0.0):
		geometry = self._volume_geometry
		if isinstance(geometry, RegularGridGeometry):
			self.replace_geometry(RegularGridGeometry(
				geometry.shape_zyx, (float(x), float(y), float(z)), geometry.matrix_xyz,
				geometry.acquisition_slice_thickness_mm, geometry.frame_of_reference,
				geometry.coordinate_convention, geometry.provenance,
			))
		elif isinstance(geometry, SliceStackGeometry):
			if geometry.shape_zyx[0] == 0:
				return
			translation = np.asarray((x, y, z), dtype=np.float64) - geometry.origins_xyz[0]
			self.replace_geometry(SliceStackGeometry(
				geometry.shape_zyx, geometry.origins_xyz + translation,
				geometry.step_x_xyz, geometry.step_y_xyz,
				geometry.acquisition_slice_thickness_mm, geometry.frame_of_reference,
				geometry.coordinate_convention, geometry.provenance,
			))
		else:
			raise GeometryError(f"position edit requires known geometry ({self._geometry_status.value})")

	# def export(self, dir="v:/test/", file_base="image_", ext=".png"):
	# 	from PIL import Image
	# 	import os
	# 	for i,layer in enumerate(self.m_volume):
	# 		# stwórz obraz
	# 		img = Image.fromarray(layer.astype(np.uint8))

	# 		# Utwórz nazwę pliku zgodnie z formatem "file_base_numer.ext"
	# 		filename = os.path.join(dir, f"{file_base}{i:03}{ext}")

	# 		# Zapisz obraz na dysku
	# 		img.save(filename)			

	def export(self, dir="v:/test/", file_base="image_", ext=".dcm"):
		from .parsers.parserDICOM import ParserDICOM

		ParserDICOM.export_series(
			self,
			output_dir=dir,
			file_base=file_base,
			ext=ext,
		)
