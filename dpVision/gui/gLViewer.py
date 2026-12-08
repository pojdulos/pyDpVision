# -*- coding: utf-8 -*-
"""
Created on Thu Nov 23 20:04:44 2023

@author: darek
"""
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5 import sip

from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

import numpy as np
from scipy.spatial.transform import Rotation

from math import tan, pi
from enum import Enum
import weakref
import logging
import os

from .. import AP, Transform
from ..view_transform import (
	ViewTransformSnapshot,
	camera_basis,
	look_at_matrix,
	millimeters_to_display_scale,
	orthographic_projection_matrix,
	perspective_frustum_matrix,
)
from ..performance import metrics_enabled, record_frame

_PERFORMANCE_LOGGER = logging.getLogger("dpVision.performance")


def _framebuffer_pixels(width, height, dpr):
	"""Convert Qt logical size to device pixels using Qt's positive qRound rule."""
	return (int(width * dpr + 0.5), int(height * dpr + 0.5))

class NavigationRejected(ValueError):
	"""A requested navigation step cannot be applied to the current view or object."""


class Camera:
	"""Camera inputs in display space; ``dir`` is the look-at target point."""
	positionChanged = pyqtSignal(list)
	directionChanged = pyqtSignal(list)

	def __init__(self):
		self.pos = [0.0, 0.0, 200.0]
		self.dir = [0.0, 0.0, -1.0]
		self.up = [0.0, 1.0, 0.0]

	# @pyqtProperty(list, notify=positionChanged)
	# def position(self):
	# 	return self._pos

	# @position.setter
	# def position(self, pos):
	# 	if self._pos != pos:
	# 		self._pos = pos
	# 		self.positionChanged.emit(pos)

	# @pyqtProperty(list, notify=directionChanged)
	# def direction(self):
	# 	return self._dir

	# @position.setter
	# def direction(self, dir):
	# 	if self._pos != dir:
	# 		self._pos = dir
	# 		self.directionChanged.emit(dir)


	# def reset(self):
	# 	self.position = [0.0, 0.0, 200.0]
	# 	self.direction = [0.0, 0.0, -1.0]
	# 	self._up = [0.0, 1.0, 0.0]



class GLViewer(QOpenGLWidget):
	ORTHO_VIEW_SIZE_MIN = 1e-6
	ORTHO_VIEW_SIZE_MAX = 1e12
	OBSERVER_FOV_MIN_DEG = 5.0
	OBSERVER_FOV_MAX_DEG = 120.0
	OBSERVER_FOV_PER_DETENT = 0.9
	class NavigationMode(Enum):
		ORBIT = "orbit"
		LOOK_AROUND = "look_around"
	class ReferenceUp(Enum):
		WORKSPACE_X = "x"
		WORKSPACE_Y = "y"
		WORKSPACE_Z = "z"
		SCAN = "scan"
		FREE = "free"
	class Projection(Enum):
		PERSPECTIVE = 0
		ORTHOGONAL = 128
	
	transformChanged = pyqtSignal(QObject)

	mouseMovedSignal = pyqtSignal(tuple)
	mousePressedSignal = pyqtSignal(tuple)
	
	def __init__( self, win, parent = None ):
		super( GLViewer, self ).__init__( parent )
		
		self.mainWindow = win
		self._fixed_orientation = None
		self._fixed_center = None
		
		self.setAttribute(Qt.WA_DeleteOnClose)
		
		self.transform = Transform()
		
		self.lastPos = None
		self._mouse_gesture_owner = None
		self._mouse_gesture_button = None
		self._mouse_gesture_destroyed_callback = None
		self._mouse_gesture_object_id = None
		self._navigation_rejection_reported = False
		self._mesh_context_cleanup_ids = set()
		self._wboit_context = None
		self._wboit_context_id = None
		self._wboit_fbo = None
		self._wboit_accum_tex = None
		self._wboit_reveal_tex = None
		self._wboit_depth_rb = None
		self._wboit_composite_prog = None
		self._wboit_empty_vao = None
		self._wboit_accum_loc = None
		self._wboit_reveal_loc = None
		self._wboit_w = self._wboit_h = 0
		
		self.m_drawAxes = True

		self._camera = Camera()
		self.navigation_mode = GLViewer.NavigationMode.ORBIT
		self.reference_up = GLViewer.ReferenceUp.WORKSPACE_Z
		self._scan_reference_up_workspace = np.array([0.0, 0.0, 1.0])
		self.movement_scale = 200.0
		self.movement_speed = 1.0
		self._projection_reference_distance = 200.0
		self.near_plane_mm = 10.0
		self._scene_workspace_corners = None

		self._fBgColor = QColor(78, 78, 78)
		
		self._dViewingAngle = 50
		self._dOrthoViewSize = 90
	
		self._near = 0.1
		self._far = 100000.1

		# Bazowy rozmiar przestrzeni zainteresowania (w jednostkach świata).
		# Steruje pozycją kamery, near/far i skalą ortho.
		# setViewScale(200) → odtwarza domyślne ustawienia 1:1.
		self._dDefaultViewSize = 200.0
		self._dCurrentViewSize = 200.0

		# Jednostka wyświetlania — obiekty przechowują dane w µm (Surface),
		# a viewer skaluje do wybranej jednostki świata.
		# Mapowanie: nazwa → współczynnik (ile µm = 1 jednostka docelowa)
		self._UNIT_SCALES = {
			'nm':  0.001,
			'µm':  1.0,
			'mm':  1_000.0,
			'cm':  10_000.0,
			'm':   1_000_000.0,
		}
		self.display_unit = 'mm'  # domyślna jednostka świata viewera

		# _fAspect potrzebny przez recalcView(); właściwa wartość ustawiana w resizeGL
		self._fAspect = 1.0
		self._render_viewport = None

		self._projection = GLViewer.Projection.PERSPECTIVE

		# Zastosuj domyślną skalę — ustawia kamerę, near/far, orthoViewSize
		self.setViewScale(self._dCurrentViewSize)
		
		# Selection area mode
		self.selection_mode = False
		self.selection_pixmap = QPixmap()
		self.selection_path = QPainterPath()
		self.is_drawing_selection = False
		self.brush_size = 5  # Grubość pędzla
		self.cursor_pos = QPoint()  # Pozycja kursora dla rysowania kółka

		self.transformChanged.connect(self.mainWindow.onCurrentObjectUpdated)
		self.mouseMovedSignal.connect(AP.mainApp.onMouseMoveSlot)
		self.mousePressedSignal.connect(AP.mainApp.onMousePressSlot)
		

	@property
	def unit_scale(self) -> float:
		"""Współczynnik skali µm → jednostka viewera (do wbudowania w MVP)."""
		return 1.0 / self._UNIT_SCALES.get(self.display_unit, 1_000.0)

	def view_transform_snapshot(self) -> ViewTransformSnapshot:
		"""Return detached matrices for the ordinary mono scene view.

		The snapshot covers the camera, viewer transform and millimeter display
		scale used by ``renderScene``. It does not describe axes, WBOIT's
		composite pass, stereo or the commented multi-view render paths. Sizes
		separate Qt logical screen coordinates from framebuffer pixels.
		"""
		if self._projection == GLViewer.Projection.ORTHOGONAL:
			projection_mode = "orthographic"
			projection_function = orthographic_projection_matrix
		elif self._projection == GLViewer.Projection.PERSPECTIVE:
			projection_mode = "perspective"
			projection_function = perspective_frustum_matrix
		else:
			raise ValueError(f"unsupported viewer projection: {self._projection!r}")
		projection = projection_function(
			self._left, self._right, self._bottom, self._top, self._near, self._far)
		view = look_at_matrix(self._camera.pos, self._camera.dir, self._camera.up)
		logical_size = (self.width(), self.height())
		dpr = float(self.devicePixelRatioF())
		estimated_framebuffer_size = _framebuffer_pixels(*logical_size, dpr)
		framebuffer_size = (estimated_framebuffer_size if self._render_viewport is None
		                    else self._render_viewport[2:])
		return ViewTransformSnapshot(
			projection=projection,
			view=view,
			viewer_transform=self.transform.toNumPy(),
			display_scale=millimeters_to_display_scale(self.display_unit),
			display_unit=self.display_unit,
			projection_mode=projection_mode,
			logical_size=logical_size,
			framebuffer_size=framebuffer_size,
			viewport=(0, 0, *framebuffer_size),
			framebuffer_size_source=("dpr_estimate" if self._render_viewport is None else "resizeGL"),
		)

	# def resetGeometry(self):
	# 	m_transform.translation() = CVector3d(0.0, 0.0, 0.0);
	# 	m_transform.scale() = CPoint3d(1.0, 1.0, 1.0);
	# 	m_transform.rotation().setIdentity();
	
	# 	cam.reset();
	
	# 	update();


	def initializeGL(self):
		#QOpenGLWidget.initializeGL(self)
		print("initializeGL")
		if os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1":
			context = self.context()
			actual_format = context.format()
			profile_names = {
				QSurfaceFormat.NoProfile: "NoProfile",
				QSurfaceFormat.CoreProfile: "CoreProfile",
				QSurfaceFormat.CompatibilityProfile: "CompatibilityProfile",
			}
			# initializeGL runs with this context current. Capture negotiated Qt
			# format and GL identity before the first legacy fixed-function call.
			gl_context_flags = int(glGetIntegerv(GL_CONTEXT_FLAGS))
			gl_profile_mask = int(glGetIntegerv(GL_CONTEXT_PROFILE_MASK))
			def gl_text(value):
				return value.decode("ascii", "replace") if value else None
			logging.getLogger("dpVision.surface_diagnostics").warning(
				"GLViewer context before legacy GL: valid=%s current=%s "
				"qt_version=%s.%s qt_profile=%s qt_options=%s "
				"gl_version=%s gl_vendor=%s gl_renderer=%s "
				"gl_profile_mask=0x%x gl_context_flags=0x%x",
				context.isValid(), QOpenGLContext.currentContext() is context,
				actual_format.majorVersion(), actual_format.minorVersion(),
				profile_names.get(actual_format.profile(), str(actual_format.profile())),
				int(actual_format.options()), gl_text(glGetString(GL_VERSION)),
				gl_text(glGetString(GL_VENDOR)), gl_text(glGetString(GL_RENDERER)),
				gl_profile_mask, gl_context_flags)
		self._register_mesh_context_cleanup()
		self._register_wboit_context_cleanup()
		
		format = QSurfaceFormat()

		format.setDepthBufferSize(24) # Włącz bufor głębokości z rozmiarem 24 bity
		format.setRenderableType(QSurfaceFormat.OpenGL) # Używa OpenGL (zamiast np. OpenGLES)
		format.setStencilBufferSize(8)
		format.setVersion(3, 3)
		format.setProfile(QSurfaceFormat.CoreProfile)
# 		format.setStereo(True) # Włącz buforowanie stereo
# 		format.setSwapBehavior(QSurfaceFormat.DoubleBuffer) # Włącz podwójne buforowanie
# 		format.setRedBufferSize(8) # Ustaw rozmiar bufora czerwieni na 8 bitów (dla formatu RGBA)
# 		format.setGreenBufferSize(8) # Ustaw rozmiar bufora zieleni na 8 bitów
# 		format.setBlueBufferSize(8) # Ustaw rozmiar bufora niebieskiego na 8 bitów
# 		format.setAlphaBufferSize(8) # Ustaw rozmiar bufora alfa na 8 bitów
	
		self.context().setFormat(format)
		#QOpenGLContext.currentContext().setFormat(format)

		#self.glClearColor(_fBgColor.fR(), _fBgColor.fG(), _fBgColor.fB(), 0.0f)
	
		#self.glSetFont();
	
		#glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
		glEnable(GL_DEPTH_TEST)
	
		# Włączenie normalizacji wektorów normalnych
		glEnable(GL_NORMALIZE)

		self.setMouseTracking(True)

	def _register_mesh_context_cleanup(self):
		"""Connect one viewer-owned cleanup callback for its native GL context."""
		context = self.context()
		context_id = int(sip.unwrapinstance(context))
		if context_id in self._mesh_context_cleanup_ids:
			return
		self._mesh_context_cleanup_ids.add(context_id)
		viewer_ref = weakref.ref(self)

		def forget_context_records(native_id=context_id, viewer_ref=viewer_ref):
			viewer = viewer_ref()
			if viewer is not None:
				viewer._forget_mesh_context_records(native_id)

		try:
			context.aboutToBeDestroyed.connect(forget_context_records)
		except RuntimeError:
			self._mesh_context_cleanup_ids.discard(context_id)

	def _forget_mesh_context_records(self, context_id):
		"""Clear Mesh VAO records when this viewer's native context is destroyed."""
		self._mesh_context_cleanup_ids.discard(context_id)
		workspace = getattr(self.mainWindow, 'workspace', None)
		if workspace is None:
			return
		from ..mesh import Mesh
		from ..sphereGrid import SphereGrid
		for obj in workspace._get_all_objects_recursive():
			if isinstance(obj, Mesh):
				obj._forget_context_resources(context_id)
			elif isinstance(obj, SphereGrid):
				obj._forget_context_resources(context_id)

	def recalcView(self):
		if self._projection == GLViewer.Projection.ORTHOGONAL:
			# viewSize is always the vertical half-extent; aspect changes width only.
			self._top = self._dOrthoViewSize
			self._right = self._fAspect * self._top
		else:
			self._top = self._near * tan(pi * self._dViewingAngle / 360.0)
			self._right = self._fAspect * self._top
	
		self._bottom = -self._top
		self._left = -self._right

	def _set_clipping(self, near, far):
		"""Update clipping and the dependent frustum extents in one operation."""
		near, far = float(near), float(far)
		if not np.isfinite((near, far)).all() or near <= 0.0 or far <= near:
			raise NavigationRejected("clipping planes must be finite, positive and ordered")
		self._near, self._far = near, far
		self.recalcView()

	def _near_plane_in_camera_units(self, forward=None):
		"""Convert the requested physical near plane through the viewer mapping."""
		self._validate_observer_mapping()
		matrix = self.transform.toNumPy()
		mapping = matrix[:3, :3] * millimeters_to_display_scale(self.display_unit)
		if forward is None:
			_, _, forward, _ = self._camera_basis()
		else:
			forward = np.asarray(forward, dtype=np.float64)
			length = float(np.linalg.norm(forward))
			if not np.isfinite(length) or length <= 0.0:
				raise NavigationRejected("camera direction cannot be mapped to Workspace millimeters")
			forward = forward / length
		workspace_per_camera_unit = np.linalg.solve(mapping, forward)
		mm_per_camera_unit = float(np.linalg.norm(workspace_per_camera_unit))
		if not np.isfinite(mm_per_camera_unit) or mm_per_camera_unit <= 0.0:
			raise NavigationRejected("camera direction cannot be mapped to Workspace millimeters")
		return self.near_plane_mm / mm_per_camera_unit

	def set_near_plane_mm(self, value):
		"""Set the preferred physical near-plane target in Workspace millimeters."""
		value = float(value)
		if not np.isfinite(value) or value <= 0.0:
			raise ValueError("near plane target must be finite and positive")
		self.near_plane_mm = value
		self._update_observer_clipping()
		self.update()
		self._refresh_active_viewer_properties()

	@staticmethod
	def preserve_view_when_changing_units_setting():
		"""Read the persisted camera preference, defaulting to legacy behavior."""
		settings = AP.settings
		if settings is None:
			return True
		value = settings.value("camera/preserveViewWhenChangingUnits", True)
		if isinstance(value, str):
			return value.strip().lower() not in ("0", "false", "no", "off", "")
		return bool(value)

	@staticmethod
	def set_preserve_view_when_changing_units_setting(enabled):
		"""Persist the application-wide camera unit-switching preference."""
		if AP.settings is not None:
			AP.settings.setValue("camera/preserveViewWhenChangingUnits", bool(enabled))

	def set_display_unit(self, unit, preserve_view=None):
		"""Change the camera display unit, optionally keeping its view unchanged.

		When ``preserve_view`` is false, camera values remain numerically
		unchanged and the visible magnification changes with the display unit.
		"""
		new_scale = millimeters_to_display_scale(unit)
		old_scale = millimeters_to_display_scale(self.display_unit)
		if new_scale == old_scale:
			return
		if preserve_view is None:
			preserve_view = self.preserve_view_when_changing_units_setting()
		if preserve_view:
			ratio = new_scale / old_scale
			camera_pos = np.asarray(self._camera.pos, dtype=np.float64) * ratio
			camera_dir = np.asarray(self._camera.dir, dtype=np.float64) * ratio
			translation = np.asarray(self.transform.getTranslation(), dtype=np.float64) * ratio
			lengths = np.asarray((self._near, self._far, self._dOrthoViewSize,
			                      self.movement_scale, self._dCurrentViewSize,
			                      self._dDefaultViewSize,
			                      self._projection_reference_distance), dtype=np.float64) * ratio
			if (not np.isfinite(ratio) or ratio <= 0.0 or
					not np.isfinite(camera_pos).all() or not np.isfinite(camera_dir).all() or
					not np.isfinite(translation).all() or not np.isfinite(lengths).all() or
					lengths[0] <= 0.0 or lengths[1] <= lengths[0] or np.any(lengths[2:] <= 0.0)):
				raise NavigationRejected("display-unit conversion exceeds the supported range")
			self._camera.pos = camera_pos.tolist()
			self._camera.dir = camera_dir.tolist()
			self.transform.m_translation[:] = translation
			self.transform.matrix[:3, 3] = translation
			(self._near, self._far, self._dOrthoViewSize,
			 self.movement_scale, self._dCurrentViewSize,
			 self._dDefaultViewSize, self._projection_reference_distance) = lengths.tolist()
		self.display_unit = unit
		self.recalcView()
		self.update()
		self._refresh_active_viewer_properties()

	def setViewScale(self, size):
		"""Dopasowuje widok kamery do sceny o podanym rozmiarze.

		Parametry są dobrane tak, że setViewScale(200) odtwarza dokładnie
		domyślne ustawienia, więc zmiana nie psuje istniejącego zachowania.

		size : float
		    Przybliżona średnica / bok obszaru zainteresowania w jednostkach
		    świata.  Przykłady:
		      • skan głowy (~250 mm)  → setViewScale(250)
		      • próbka 10×10 mm       → setViewScale(10)
		      • dane w skali [0,1]    → setViewScale(1)
		Raises ValueError for nonfinite or nonpositive sizes.
		"""
		size = float(size)
		if not np.isfinite(size) or size <= 0.0:
			raise ValueError("view scale must be finite and positive")
		self._dCurrentViewSize = size
		if self.navigation_mode == GLViewer.NavigationMode.ORBIT:
			self._camera.pos = [0.0, 0.0, size]
		if self._fixed_orientation is not None:
			eye, up = self._fixed_orientation
			self._camera.pos = (np.asarray(eye, dtype=float) * size).tolist()
			self._camera.dir = [0.0, 0.0, 0.0]
			self._camera.up = list(up)
		if self._fixed_orientation is not None:
			self._dOrthoViewSize = float(np.clip(
				size * 0.45, self.ORTHO_VIEW_SIZE_MIN, self.ORTHO_VIEW_SIZE_MAX))
		if self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND and self._fixed_orientation is None:
			near, far = self._observer_clipping()
			self._set_clipping(near, far)
		else:
			near = max(0.001, size * 0.0005)
			self._set_clipping(near, max(size * 500.0, near * 2.0))
		self.update()
		self._refresh_active_viewer_properties(camera_pose_only=True)

	def resetView(self):
		"""Restore the viewer's default camera, mode, movement speed and transform."""
		self.transform.reset()
		self.navigation_mode = GLViewer.NavigationMode.ORBIT
		self.movement_speed = 1.0
		self.movement_scale = self._dDefaultViewSize
		self._projection_reference_distance = self._dDefaultViewSize
		self._camera.dir = [0.0, 0.0, -1.0]
		self._camera.up = [0.0, 1.0, 0.0]
		self.setViewScale(self._dDefaultViewSize)
		if self._fixed_center is not None:
			self.transform.setTranslation(*(-self._fixed_center *
				millimeters_to_display_scale(self.display_unit)))
		self.update()
		self._refresh_active_viewer_properties(camera_pose_only=True)

	def set_navigation_mode(self, mode):
		"""Change navigation policy without changing the rendered camera view."""
		if isinstance(mode, str):
			mode = GLViewer.NavigationMode(mode)
		if mode == GLViewer.NavigationMode.LOOK_AROUND and self._fixed_orientation is not None:
			raise NavigationRejected("observer navigation is unavailable in fixed orthographic views")
		if mode not in tuple(GLViewer.NavigationMode):
			raise NavigationRejected("unsupported navigation mode")
		self.navigation_mode = mode
		self.update()
		self._refresh_active_viewer_properties()

	def _move_observer(self, displacement):
		"""Translate eye and target together, validating before either changes."""
		displacement = np.asarray(displacement, dtype=np.float64)
		pos = np.asarray(self._camera.pos, dtype=np.float64)
		target = np.asarray(self._camera.dir, dtype=np.float64)
		if (displacement.shape != (3,) or not np.isfinite(displacement).all() or
				not np.isfinite(pos).all() or not np.isfinite(target).all()):
			raise NavigationRejected("observer translation must be finite")
		new_pos, new_target = pos + displacement, target + displacement
		if not np.isfinite(new_pos).all() or not np.isfinite(new_target).all():
			raise NavigationRejected("observer translation exceeds the supported range")
		near, far = self._observer_clipping(new_pos, target - pos)
		self._camera.pos = new_pos.tolist()
		self._camera.dir = new_target.tolist()
		self._set_clipping(near, far)
		self._refresh_active_viewer_properties(camera_pose_only=True)

	def _observer_clipping(self, eye=None, direction=None):
		"""Compute clipping from cached bounds without querying scene geometry."""
		eye = np.asarray(self._camera.pos if eye is None else eye, dtype=np.float64)
		direction = np.asarray(
			(np.asarray(self._camera.dir) - self._camera.pos) if direction is None else direction,
			dtype=np.float64)
		length = float(np.linalg.norm(direction))
		if (eye.shape != (3,) or not np.isfinite(eye).all() or
			direction.shape != (3,) or not np.isfinite(direction).all() or
			not np.isfinite(length) or length <= 0.0):
			raise NavigationRejected("observer clipping requires a valid camera direction")
		forward = direction / length
		near_target = self._near_plane_in_camera_units(forward)
		corners = self._scene_workspace_corners
		if corners is not None and len(corners):
			matrix = self.transform.toNumPy()
			linear = matrix[:3, :3] * millimeters_to_display_scale(self.display_unit)
			camera_corners = corners @ linear.T + matrix[:3, 3]
			center = (camera_corners.min(axis=0) + camera_corners.max(axis=0)) * 0.5
			radius = float(np.max(np.linalg.norm(camera_corners - center, axis=1)))
			if not np.isfinite(radius):
				raise NavigationRejected("scene bounds exceed the supported clipping range")
			near = min(near_target, max(radius * 0.002, near_target * 1e-6))
			depth = (camera_corners - eye) @ forward
			far = max(float(np.max(depth)) + max(radius * 0.05, near * 2.0), near * 2.0)
		else:
			scale = float(self.movement_scale)
			if not np.isfinite(scale) or scale <= 0.0:
				raise NavigationRejected("observer movement scale must be finite and positive")
			near = near_target
			far = max(float(self._far), scale * 100.0, near * 2.0)
		if not np.isfinite((near, far)).all() or near <= 0.0 or far <= near:
			raise NavigationRejected("observer clipping range exceeds the supported range")
		return near, far

	def _update_observer_clipping(self):
		near, far = self._observer_clipping()
		self._set_clipping(near, far)

	def _update_orbit_clipping(self):
		"""Refresh depth limits after orbit movement from the last cached bounds."""
		if self._scene_workspace_corners is not None:
			near, far = self._observer_clipping()
			self._set_clipping(near, far)

	def rotate_observer(self, dx, dy, dz=0.0):
		"""Apply an unrestricted camera rotation while holding its eye fixed.

		This general operation remains suitable for programmatic camera paths.
		Interactive horizon constraints are applied only by
		:meth:`rotate_observer_interactive`.
		"""
		if self.width() <= 0 or self.height() <= 0 or not np.isfinite((dx, dy, dz)).all():
			raise NavigationRejected("observer rotation requires finite deltas and a nonempty viewport")
		pos = np.asarray(self._camera.pos, dtype=np.float64)
		target = np.asarray(self._camera.dir, dtype=np.float64)
		up = np.asarray(self._camera.up, dtype=np.float64)
		return self._rotate_observer_free(pos, target, up, dx, dy, dz)

	def rotate_observer_interactive(self, dx, dy, dz=0.0):
		"""Rotate from a Look around gesture under the selected horizon policy.

		Changing reference-up or entering Look around does not align the camera;
		alignment begins with the next yaw or pitch gesture. Explicit roll and
		Free orientation retain the unrestricted camera-local operation.
		"""
		if self.width() <= 0 or self.height() <= 0 or not np.isfinite((dx, dy, dz)).all():
			raise NavigationRejected("observer rotation requires finite deltas and a nonempty viewport")
		if self.reference_up == GLViewer.ReferenceUp.FREE:
			return self.rotate_observer(dx, dy, dz)
		if dx == 0.0 and dy == 0.0:
			return
		pos = np.asarray(self._camera.pos, dtype=np.float64)
		target = np.asarray(self._camera.dir, dtype=np.float64)
		up = np.asarray(self._camera.up, dtype=np.float64)
		if self.reference_up != GLViewer.ReferenceUp.FREE and (dx != 0.0 or dy != 0.0):
			new_target, new_up = self._rotate_observer_horizon(pos, target, up, dx, dy)
			self._commit_observer_rotation(pos, new_target, new_up)
			return
		return self._rotate_observer_free(pos, target, up, dx, dy, dz)

	def _rotate_observer_free(self, pos, target, up, dx, dy, dz):
		"""Apply the unrestricted camera-local yaw, pitch and roll operation."""
		right, camera_up, forward, _ = self._camera_basis()
		rotation = Rotation.identity()
		with np.errstate(over="ignore", invalid="ignore"):
			angles = ((-dy / self.height() * 180.0, right),
			          (-dx / self.width() * 180.0, camera_up),
			          (dz / self.width() * 180.0, forward))
		for angle, axis in angles:
			if not np.isfinite(angle) or abs(angle) > 1e6:
				raise NavigationRejected("observer rotation exceeds the supported range")
			if angle:
				with np.errstate(over="ignore", invalid="ignore"):
					rotvec = axis * np.radians(angle)
				if not np.isfinite(rotvec).all():
					raise NavigationRejected("observer rotation exceeds the supported range")
				try:
					step_rotation = Rotation.from_rotvec(rotvec)
				except (ValueError, OverflowError) as error:
					raise NavigationRejected("observer rotation is not representable") from error
				rotation = step_rotation * rotation
		new_target = pos + rotation.apply(target - pos)
		new_up = rotation.apply(up)
		self._commit_observer_rotation(pos, new_target, new_up)

	def _reference_up_camera(self):
		"""Map the selected Workspace axis through display and viewer transforms."""
		axes = {
			GLViewer.ReferenceUp.WORKSPACE_X: np.array([1.0, 0.0, 0.0]),
			GLViewer.ReferenceUp.WORKSPACE_Y: np.array([0.0, 1.0, 0.0]),
			GLViewer.ReferenceUp.WORKSPACE_Z: np.array([0.0, 0.0, 1.0]),
			GLViewer.ReferenceUp.SCAN: self._scan_reference_up_workspace,
		}
		try:
			axis = axes[self.reference_up]
		except KeyError as error:
			raise NavigationRejected("unsupported horizon reference-up axis") from error
		mapping = self.transform.toNumPy()[:3, :3] * millimeters_to_display_scale(self.display_unit)
		mapped = mapping @ axis
		length = float(np.linalg.norm(mapped))
		if not np.isfinite(length) or length <= 1e-12:
			raise NavigationRejected("reference-up axis cannot be mapped into camera space")
		return mapped / length

	def _rotate_observer_horizon(self, pos, target, up, dx, dy):
		"""Apply world-up yaw and pole-limited pitch, then remove ordinary roll."""
		self._validate_observer_mapping()
		ref_up = self._reference_up_camera()
		forward = target - pos
		forward /= np.linalg.norm(forward)
		current_right, _, _, _ = self._camera_basis()
		yaw = -dx / self.width() * 180.0
		if not np.isfinite(yaw) or abs(yaw) > 1e6:
			raise NavigationRejected("observer rotation exceeds the supported range")
		if yaw:
			forward = Rotation.from_rotvec(ref_up * np.radians(yaw)).apply(forward)
		elevation = float(np.degrees(np.arcsin(np.clip(np.dot(forward, ref_up), -1.0, 1.0))))
		pitch_request = -dy / self.height() * 180.0
		if not np.isfinite(pitch_request) or abs(pitch_request) > 1e6:
			raise NavigationRejected("observer rotation exceeds the supported range")
		pitch_limit = 89.0
		desired_elevation = float(np.clip(elevation + pitch_request, -pitch_limit, pitch_limit))
		if dy:
			right = np.cross(forward, ref_up)
			right_length = float(np.linalg.norm(right))
			if not np.isfinite(right_length) or right_length <= 1e-8:
				# At a pole heading is undefined; retain the current screen-right
				# direction as the deterministic pitch axis for this gesture.
				right = current_right - np.dot(current_right, forward) * forward
				right_length = float(np.linalg.norm(right))
			if not np.isfinite(right_length) or right_length <= 1e-12:
				raise NavigationRejected("camera right is undefined at the selected horizon pole")
			right /= right_length
			pitch = desired_elevation - elevation
			forward = Rotation.from_rotvec(right * np.radians(pitch)).apply(forward)
		if dx or dy:
			new_up = ref_up - np.dot(ref_up, forward) * forward
			up_length = float(np.linalg.norm(new_up))
			if up_length <= 1e-8:
				# A pure yaw at the exact pole has no defined horizon projection;
				# leave the current roll unchanged until pitch leaves the pole.
				new_up = up - np.dot(up, forward) * forward
				up_length = float(np.linalg.norm(new_up))
			if not np.isfinite(up_length) or up_length <= 1e-12:
				raise NavigationRejected("horizon alignment is undefined at the selected pole")
			new_up /= up_length
		else:
			new_up = up
		return pos + forward * np.linalg.norm(target - pos), new_up

	def _commit_observer_rotation(self, pos, new_target, new_up):
		"""Validate and commit a fixed-eye camera rotation atomically."""
		forward_new = new_target - pos
		length = np.linalg.norm(forward_new)
		if not np.isfinite(length) or length <= 1e-12:
			raise NavigationRejected("observer rotation produced a degenerate sight line")
		forward_new /= length
		new_up -= np.dot(new_up, forward_new) * forward_new
		up_length = np.linalg.norm(new_up)
		if not np.isfinite(up_length) or up_length <= 1e-12:
			raise NavigationRejected("observer rotation produced a degenerate up vector")
		new_up /= up_length
		if not np.isfinite(new_target).all() or not np.isfinite(new_up).all():
			raise NavigationRejected("observer rotation produced non-finite camera state")
		near, far = self._observer_clipping(pos, new_target - pos)
		self._camera.dir = new_target.tolist()
		self._camera.up = new_up.tolist()
		self._set_clipping(near, far)
		self.update()
		self._refresh_active_viewer_properties(camera_pose_only=True)

	def set_reference_up(self, reference_up):
		"""Set the viewer-local horizon policy without reorienting the camera."""
		if isinstance(reference_up, str):
			try:
				reference_up = GLViewer.ReferenceUp(reference_up.lower())
			except ValueError:
				raise NavigationRejected("unsupported horizon reference-up axis") from None
		if reference_up not in tuple(GLViewer.ReferenceUp):
			raise NavigationRejected("unsupported horizon reference-up axis")
		self.reference_up = reference_up
		self.update()
		self._refresh_active_viewer_properties()

	def invalidate_scene_bounds(self):
		"""Drop stale Workspace bounds and keep depth coverage conservative.

		Scene mutation paths call this through ``AP.updateAllViews``. Bounds are
		rebuilt on explicit fit and viewpoint operations, never during mouse motion.
		"""
		self._scene_workspace_corners = None
		if (np.isfinite(self.movement_scale) and self.movement_scale > 0.0 and
				np.isfinite((self._near, self._far)).all()):
			far = max(self._far, self.movement_scale * 100.0, self._near * 2.0)
			if np.isfinite(far):
				self._set_clipping(self._near, far)

	def translate_observer(self, dx, dy, dz=0.0):
		"""Translate camera-relatively at a target-distance-independent rate."""
		if self.width() <= 0 or self.height() <= 0 or not np.isfinite((dx, dy, dz)).all():
			raise NavigationRejected("observer translation requires finite deltas and a nonempty viewport")
		if not np.isfinite(self.movement_scale) or self.movement_scale <= 0.0:
			raise NavigationRejected("observer movement scale must be finite and positive")
		if not np.isfinite(self.movement_speed) or self.movement_speed <= 0.0:
			raise NavigationRejected("observer speed must be finite and positive")
		self._validate_observer_mapping()
		right, up, forward, _ = self._camera_basis()
		step = self.movement_scale * self.movement_speed * 0.75
		move = step * (dx / self.width() * right - dy / self.height() * up -
		              dz / self.height() * forward)
		self._move_observer(move)
		self.update()

	def _validate_observer_mapping(self):
		"""Reject singular Workspace-to-camera mappings before changing the eye."""
		try:
			matrix = np.asarray(self.transform.toNumPy(), dtype=np.float64)
			if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
					not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), rtol=0.0, atol=1e-12)):
				raise ValueError("viewer transform must be finite and affine")
			mapping = matrix[:3, :3] * millimeters_to_display_scale(self.display_unit)
			condition = np.linalg.cond(mapping) if np.isfinite(mapping).all() else np.inf
		except (TypeError, ValueError, np.linalg.LinAlgError) as error:
			raise NavigationRejected(f"unsupported observer mapping: {error}") from error
		if not np.isfinite(condition) or condition > 1e12:
			raise NavigationRejected("observer mapping must be finite and invertible")

	def _camera_workspace_pose(self):
		"""Express camera eye and forward vector in Workspace millimeters."""
		linear = self.transform.toNumPy()[:3, :3]
		display_scale = millimeters_to_display_scale(self.display_unit)
		try:
			eye = np.linalg.solve(
				linear, np.asarray(self._camera.pos, dtype=float) - self.transform.toNumPy()[:3, 3]
			) / display_scale
			forward = np.linalg.solve(
				linear, np.asarray(self._camera.dir, dtype=float) - self._camera.pos
			) / display_scale
		except (ValueError, np.linalg.LinAlgError):
			return None, None
		if not np.isfinite(eye).all() or not np.isfinite(forward).all():
			return None, None
		return eye.tolist(), forward.tolist()

	def _camera_workspace_direction(self, direction):
		"""Map a camera-input direction to a normalized Workspace direction."""
		linear = self.transform.toNumPy()[:3, :3]
		try:
			workspace_direction = np.linalg.solve(linear, np.asarray(direction, dtype=float))
		except (ValueError, np.linalg.LinAlgError):
			return None
		length = float(np.linalg.norm(workspace_direction))
		if not np.isfinite(workspace_direction).all() or not np.isfinite(length) or length <= 1e-12:
			return None
		return (workspace_direction / length).tolist()

	def _scene_camera_bounds(self):
		"""Return scene AABB corners in camera-input coordinates, if nonempty."""
		linear = self.transform.toNumPy()[:3, :3] * millimeters_to_display_scale(self.display_unit)
		translation = self.transform.toNumPy()[:3, 3]
		workspace_corners = []
		for root in self.mainWindow.workspace.m_data:
			if root is None:
				continue
			bb = root.getHierarchyBBInParentSpace()
			if bb is None or not bb[0] or bb[1] is None or bb[2] is None:
				continue
			lo, hi = np.asarray(bb[1], dtype=float), np.asarray(bb[2], dtype=float)
			if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite((lo, hi)).all():
				continue
			for x in (lo[0], hi[0]):
				for y in (lo[1], hi[1]):
					for z in (lo[2], hi[2]):
						workspace_corners.append((x, y, z))
		self._scene_workspace_corners = (
			np.asarray(workspace_corners, dtype=np.float64) if workspace_corners else None)
		if self._scene_workspace_corners is None:
			return np.empty((0, 3))
		return self._scene_workspace_corners @ linear.T + translation

	def fit_scene(self):
		"""Fit cached Workspace bounds using the current perspective and aspect."""
		if self._fixed_orientation is not None:
			return False
		corners = self._scene_camera_bounds()
		if not len(corners):
			return False
		with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
			low, high = corners.min(axis=0), corners.max(axis=0)
			center = low * 0.5 + high * 0.5
			radius = float(np.max(np.linalg.norm(corners - center, axis=1)))
			if not np.isfinite(radius):
				return False
			radius = max(radius, 1e-6)
			fov = np.radians(float(self._dViewingAngle))
			aspect = max(float(self._fAspect), 1e-6)
			vertical_half = fov * 0.5
			horizontal_half = np.arctan(np.tan(vertical_half) * aspect)
			right, camera_up, _, backward = self._camera_basis()
			ortho_size = self._dOrthoViewSize
			if self._projection == GLViewer.Projection.ORTHOGONAL:
				half_width = float(np.max(np.abs((corners - center) @ right)))
				half_height = float(np.max(np.abs((corners - center) @ camera_up)))
				ortho_size = max(half_height, half_width / aspect, 1e-6) * 1.05
				distance = max(2.0 * radius, 1.0)
			else:
				distance = radius / max(np.sin(min(vertical_half, horizontal_half)), 1e-6) * 1.05
			new_pos = center + backward * distance
			near = max(radius * 0.002, 1e-9)
			far = max(distance + radius * 1.1, near * 2.0)
		if (not np.isfinite(center).all() or not np.isfinite(new_pos).all() or
				not np.isfinite((near, far, ortho_size)).all() or far <= near):
			return False
		self._camera.dir = center.tolist()
		self._camera.pos = new_pos.tolist()
		self._dOrthoViewSize = float(np.clip(
			ortho_size, self.ORTHO_VIEW_SIZE_MIN, self.ORTHO_VIEW_SIZE_MAX))
		self._dCurrentViewSize = max(2.0 * radius, 1e-6)
		self._projection_reference_distance = float(np.linalg.norm(new_pos - center))
		self._update_observer_clipping()
		self.update()
		self._refresh_active_viewer_properties()
		return True

	def move_observer_to_workspace_origin(self):
		"""Move the eye to Workspace origin while preserving camera orientation."""
		if self._fixed_orientation is not None:
			raise NavigationRejected("observer viewpoints are unavailable in fixed orthographic views")
		self._camera_basis()
		self._validate_observer_mapping()
		self._scene_camera_bounds()
		origin = self.transform.toNumPy() @ np.array([0.0, 0.0, 0.0, 1.0])
		self._move_observer(origin[:3] - np.asarray(self._camera.pos, dtype=float))
		self.update()

	def move_observer_to_scan(self, obj=None):
		"""Restore a deterministic inspection view at the scan acquisition origin.

		SphereGrid's documented local frame uses +Z for elevation and +X for zero
		azimuth. This defines a scan-relative frame, not physical gravity. E57
		PointClouds without this angular frame use Workspace Z and +X as fallback.
		"""
		if self._fixed_orientation is not None:
			raise NavigationRejected("observer viewpoints are unavailable in fixed orthographic views")
		self._camera_basis()
		self._validate_observer_mapping()
		if obj is None:
			selected = self.mainWindow.dock["workspace"].getSelectedObjects()
			if len(selected) != 1:
				raise NavigationRejected("select exactly one scan to use its viewpoint")
			obj = selected[0]
		from ..sphereGrid import SphereGrid
		from ..pointCloud import PointCloud
		if isinstance(obj, SphereGrid):
			local_origin = np.asarray(obj.origin, dtype=float)
		elif isinstance(obj, PointCloud) and getattr(obj, "e57_acquisition_origin_known", False):
			local_origin = np.asarray(obj.e57_acquisition_origin, dtype=float)
		else:
			raise NavigationRejected("the selected object has no known scan viewpoint")
		global_transform = np.asarray(obj.getGlobalTransformation(), dtype=float)
		if (global_transform.shape != (4, 4) or not np.isfinite(global_transform).all() or
				not np.allclose(global_transform[3], (0.0, 0.0, 0.0, 1.0), atol=1e-12, rtol=0.0)):
			raise NavigationRejected("scan hierarchy transform must be finite and affine")
		point = global_transform @ np.r_[local_origin, 1.0]
		matrix = self.transform.toNumPy()
		display_scale = millimeters_to_display_scale(self.display_unit)
		display_point = matrix @ np.r_[point[:3] * display_scale, 1.0]
		if not np.isfinite(display_point).all():
			raise NavigationRejected("scan acquisition origin cannot be mapped into the active viewer")
		viewer_mapping = matrix[:3, :3] * display_scale
		if isinstance(obj, SphereGrid):
			up_workspace = global_transform[:3, :3] @ np.array([0.0, 0.0, 1.0])
			forward_workspace = global_transform[:3, :3] @ np.array([1.0, 0.0, 0.0])
			up_length = float(np.linalg.norm(up_workspace))
			forward_length = float(np.linalg.norm(forward_workspace))
			if (not np.isfinite((up_length, forward_length)).all() or
					up_length <= 1e-12 or forward_length <= 1e-12):
				raise NavigationRejected("scan orientation cannot be mapped into Workspace")
			up_workspace /= up_length
			new_reference_up = GLViewer.ReferenceUp.SCAN
			new_scan_up = up_workspace.copy()
		else:
			up_workspace = np.array([0.0, 0.0, 1.0])
			forward_workspace = np.array([1.0, 0.0, 0.0])
			new_reference_up = GLViewer.ReferenceUp.WORKSPACE_Z
			new_scan_up = self._scan_reference_up_workspace
		up_camera = viewer_mapping @ up_workspace
		forward_camera = viewer_mapping @ forward_workspace
		up_length = float(np.linalg.norm(up_camera))
		forward_length = float(np.linalg.norm(forward_camera))
		if (not np.isfinite((up_length, forward_length)).all() or
				up_length <= 1e-12 or forward_length <= 1e-12):
			raise NavigationRejected("scan frame cannot be mapped into the active viewer")
		up_camera /= up_length
		forward_camera /= forward_length
		forward_camera -= np.dot(forward_camera, up_camera) * up_camera
		forward_length = float(np.linalg.norm(forward_camera))
		if not np.isfinite(forward_length) or forward_length <= 1e-12:
			raise NavigationRejected("scan forward and reference-up directions are parallel")
		forward_camera /= forward_length
		camera_up = up_camera - np.dot(up_camera, forward_camera) * forward_camera
		up_length = float(np.linalg.norm(camera_up))
		if not np.isfinite(up_length) or up_length <= 1e-12:
			raise NavigationRejected("scan reference-up cannot be made perpendicular to its view")
		camera_up /= up_length
		bounds = self._scene_camera_bounds()
		if len(bounds):
			center = (bounds.min(axis=0) + bounds.max(axis=0)) * 0.5
			radius = float(np.max(np.linalg.norm(bounds - center, axis=1)))
		else:
			radius = 0.5
		if not np.isfinite(radius):
			raise NavigationRejected("scene bounds exceed the supported navigation range")
		camera_eye = display_point[:3]
		reference_depth = self._representative_acquisition_range(
			obj, global_transform, viewer_mapping, sample_count=4096)
		if reference_depth is None:
			reference_depth = max(radius, 1e-6)
		camera_target = camera_eye + forward_camera * reference_depth
		if not np.isfinite(camera_target).all():
			raise NavigationRejected("scan viewpoint exceeds the supported navigation range")
		near, far = self._observer_clipping(camera_eye, forward_camera)
		self.reference_up = new_reference_up
		self._scan_reference_up_workspace = np.array(new_scan_up, dtype=np.float64, copy=True)
		self._camera.pos = camera_eye.tolist()
		self._camera.dir = camera_target.tolist()
		self._camera.up = camera_up.tolist()
		if self._projection == GLViewer.Projection.ORTHOGONAL:
			self._dOrthoViewSize = float(np.clip(
				reference_depth * tan(pi * self._dViewingAngle / 360.0),
				self.ORTHO_VIEW_SIZE_MIN, self.ORTHO_VIEW_SIZE_MAX))
		self.navigation_mode = GLViewer.NavigationMode.LOOK_AROUND
		self._dCurrentViewSize = max(radius * 2.0, 1e-6)
		self._projection_reference_distance = reference_depth
		self._set_clipping(near, far)
		self.update()
		self._refresh_active_viewer_properties()
		update_toolbar = getattr(self.mainWindow, "updateNavigationToolbar", None)
		if callable(update_toolbar):
			update_toolbar()

	def _representative_acquisition_range(self, obj, global_transform,
	                                      viewer_mapping, sample_count=4096):
		"""Return a bounded median valid range in active camera coordinates."""
		from ..sphereGrid import SphereGrid
		from ..pointCloud import PointCloud
		if isinstance(obj, SphereGrid):
			valid = np.asarray(obj.validity).reshape(-1)
			if not valid.size:
				return None
			indices = np.linspace(0, valid.size - 1,
			                      min(int(sample_count), valid.size), dtype=np.int64)
			indices = indices[valid[indices]]
			if not indices.size:
				return None
			rows, columns = np.unravel_index(indices, obj.shape)
			points = np.asarray(obj.get_xyz_at_indices(rows, columns), dtype=np.float64)
			origin = np.asarray(obj.acquisition_origin, dtype=np.float64)
		elif isinstance(obj, PointCloud):
			vertices = np.asarray(obj.m_vertices)
			if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
				return None
			indices = np.linspace(0, len(vertices) - 1,
			                      min(int(sample_count), len(vertices)), dtype=np.int64)
			points = np.asarray(vertices[indices], dtype=np.float64)
			origin = np.asarray(getattr(
				obj, "e57_acquisition_origin", (0.0, 0.0, 0.0)), dtype=np.float64)
		else:
			return None
		vectors = points - origin
		finite = np.isfinite(vectors).all(axis=1)
		if not finite.any():
			return None
		linear = viewer_mapping @ global_transform[:3, :3]
		camera_vectors = vectors[finite] @ linear.T
		ranges = np.linalg.norm(camera_vectors, axis=1)
		ranges = ranges[np.isfinite(ranges) & (ranges > 0.0)]
		return None if not ranges.size else float(np.median(ranges))

	@staticmethod
	def can_use_scan_viewpoint(obj):
		"""Return whether an object has a supported local acquisition origin."""
		from ..sphereGrid import SphereGrid
		from ..pointCloud import PointCloud
		return isinstance(obj, SphereGrid) or (
			isinstance(obj, PointCloud) and
			getattr(obj, "e57_acquisition_origin_known", False))

	def set_fixed_orientation(self, eye, up, size=200.0, center=None):
		"""Lock this viewer to a workspace-aligned orthographic plane."""
		self._dDefaultViewSize = float(size)
		self._fixed_orientation = (tuple(eye), tuple(up))
		self._fixed_center = np.asarray(center if center is not None else (0, 0, 0), dtype=float)
		self._projection = GLViewer.Projection.ORTHOGONAL
		self.setViewScale(size)
		self.transform.reset()
		self.transform.setTranslation(*(-self._fixed_center))
		self.recalcView()
		self.update()

	def zoom_orthographic(self, wheel_delta):
		"""Change apparent scale in a fixed view without moving scene objects."""
		if not np.isfinite(wheel_delta):
			return
		factor = 0.9 ** (wheel_delta / 120.0)
		self._dOrthoViewSize = float(np.clip(
			self._dOrthoViewSize * factor, self.ORTHO_VIEW_SIZE_MIN, self.ORTHO_VIEW_SIZE_MAX))
		self.recalcView()
		self.update()
		self._refresh_active_viewer_properties()

	def set_orthographic_view_size(self, half_height):
		"""Set the vertical orthographic half-height in viewer units."""
		half_height = float(half_height)
		if (not np.isfinite(half_height) or
			half_height < self.ORTHO_VIEW_SIZE_MIN or
			half_height > self.ORTHO_VIEW_SIZE_MAX):
			raise ValueError("orthographic half-height is outside the supported range")
		self._dOrthoViewSize = half_height
		self.recalcView()
		self.update()
		self._refresh_active_viewer_properties()

	def zoom_observer_fov(self, wheel_delta):
		"""Optically zoom the observer while keeping its acquisition position fixed."""
		if not np.isfinite(wheel_delta) or wheel_delta == 0.0:
			return
		old_fov = float(self._dViewingAngle)
		new_fov = float(np.clip(
			old_fov * (self.OBSERVER_FOV_PER_DETENT ** (float(wheel_delta) / 120.0)),
			self.OBSERVER_FOV_MIN_DEG, self.OBSERVER_FOV_MAX_DEG))
		if new_fov == old_fov:
			return
		self._dViewingAngle = new_fov
		self.recalcView()
		self.update()
		self._refresh_active_viewer_properties()

	def _projection_reference_depth(self):
		"""Return the separately stored camera plane depth for projection changes."""
		depth = float(self._projection_reference_distance)
		if not np.isfinite(depth) or depth <= 1e-9:
			depth = float(np.linalg.norm(np.asarray(self._camera.dir, dtype=float)
									 - np.asarray(self._camera.pos, dtype=float)))
		if not np.isfinite(depth) or depth <= 1e-9:
			depth = max(float(self._dCurrentViewSize), 1e-6)
		return depth

	def set_projection_reference_depth(self, depth):
		"""Set projection-conversion reference distance in active camera units."""
		depth = float(depth)
		if not np.isfinite(depth) or depth <= 0.0:
			raise ValueError("projection reference depth must be finite and positive")
		self._projection_reference_distance = depth
		self._refresh_active_viewer_properties()

	def set_navigation_scale(self, scale):
		"""Set translation scale independently from scene and projection scales."""
		scale = float(scale)
		if not np.isfinite(scale) or scale <= 0.0:
			raise ValueError("navigation scale must be finite and positive")
		self.movement_scale = scale
		self.update()
		self._refresh_active_viewer_properties()

	def set_navigation_speed(self, speed):
		"""Set dimensionless navigation speed without changing camera framing."""
		speed = float(speed)
		if not np.isfinite(speed) or speed <= 0.0:
			raise ValueError("navigation speed must be finite and positive")
		self.movement_speed = speed
		self._refresh_active_viewer_properties()

	def _refresh_active_viewer_properties(self, camera_pose_only=False):
		"""Refresh viewer controls without replacing a selected object's panel."""
		window = self.mainWindow
		try:
			current_viewer = window.currentGLViewer() if hasattr(window, "currentGLViewer") else None
		except AttributeError:
			# The viewer may be created before the window selects its first view.
			return
		if (window.workspace.m_currentObject is not None or
				current_viewer is not self):
			return
		properties = window.dock["properties"]
		if properties.isShowingViewer(self):
			if camera_pose_only:
				properties.updateCameraPose()
			else:
				properties.updateProperties()

	def pan_to_bounding_box(self, bb_min, bb_max):
		"""Przesuwa scenę (pan) tak by środek AABB znalazł się w punkcie [0,0,0]
		widoku — bez zmiany odległości kamery ani skali.

		bb_min, bb_max – współrzędne w jednostkach danych obiektów (np. m dla E57).
		"""
		s = 1000.0 / self._UNIT_SCALES[self.display_unit]
		cx = (bb_min[0] + bb_max[0]) / 2.0 * s
		cy = (bb_min[1] + bb_max[1]) / 2.0 * s
		cz = (bb_min[2] + bb_max[2]) / 2.0 * s
		self.transform.reset()
		self.transform.setTranslation(-cx, -cy, -cz)
		self.update()


	def resizeGL( self, w, h):
		QOpenGLWidget.resizeGL(self, w, h)
		# Qt passes logical size here; GL viewport and widget FBO use device pixels.
		dpr = self.devicePixelRatioF()
		fb_w, fb_h = _framebuffer_pixels(w, h, dpr)
	
		glMatrixMode( GL_PROJECTION )
		glLoadIdentity()

		# sL=sB=0;
		# sW=w;
		# sH=h;
	
		glViewport( 0, 0, fb_w, fb_h )
		self._render_viewport = (0, 0, fb_w, fb_h)
		glScissor( 0, 0, fb_w, fb_h )
	
		if w > 0 and h > 0:
			self._fAspect = float(w) / h
			self.recalcView()
	
		glMatrixMode( GL_MODELVIEW )
	
		# if (m_selectionMode != 0)
		# {
		# 	//double scale = ((double)this->height()) / m_mask.height();
		# 	//m_mask = m_mask.scaled(scale*m_mask.width(),this->height());
		# 	m_mask = m_mask.scaled(this->size());
		# }

	def paintGL(self):
		if os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1":
			self._surface_diag_paint_serial = getattr(self, "_surface_diag_paint_serial", 0) + 1
		collect_metrics = metrics_enabled()
		debug_log = logging.getLogger("dpVision.performance")
		log_paints = debug_log.isEnabledFor(logging.DEBUG)
		if collect_metrics or log_paints:
			import time
			t_paint_start = time.perf_counter()
		if log_paints:
			debug_log.debug("VOLUMETRIC_HQ %s", {
				"event": "PAINT_START", "viewer_id": id(self),
				"repaint_reason": "Qt paintGL callback; initiating update reason unavailable",
			})
		
		painter = QPainter()
		painter.begin(self)
	
		self.draw3Dcontent()
		if (os.environ.get("DPVISION_SURFACE_DIAGNOSTICS") == "1"
				and not getattr(self, "_surface_diag_final_captured", False)
				and getattr(self, "_surface_diag_draw_paint_serial", None)
				== getattr(self, "_surface_diag_paint_serial", -1)):
			context = QOpenGLContext.currentContext()
			if context is not None and context.isValid():
				viewport = tuple(int(value) for value in glGetIntegerv(GL_VIEWPORT))
				pixel = getattr(self, "_surface_diag_probe_pixel", None)
				if pixel is None:
					pixel = (viewport[0] + viewport[2] // 2, viewport[1] + viewport[3] // 2)
				color = None
				neighborhood = None
				if (viewport[0] <= pixel[0] < viewport[0] + viewport[2]
						and viewport[1] <= pixel[1] < viewport[1] + viewport[3]):
					draw_fb = int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING))
					read_fb = int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING))
					draw_buffer = int(glGetIntegerv(GL_DRAW_BUFFER))
					read_buffer = int(glGetIntegerv(GL_READ_BUFFER))
					try:
						if read_fb != draw_fb:
							glBindFramebuffer(GL_READ_FRAMEBUFFER, draw_fb)
						glReadBuffer(draw_buffer)
						color = np.frombuffer(glReadPixels(pixel[0], pixel[1], 1, 1,
							GL_RGBA, GL_UNSIGNED_BYTE), dtype=np.uint8).tolist()
						x0, y0 = max(viewport[0], pixel[0] - 4), max(viewport[1], pixel[1] - 4)
						x1, y1 = min(viewport[0] + viewport[2], pixel[0] + 5), min(viewport[1] + viewport[3], pixel[1] + 5)
						pixels = np.frombuffer(glReadPixels(x0, y0, x1 - x0, y1 - y0,
							GL_RGBA, GL_UNSIGNED_BYTE), dtype=np.uint8).reshape(y1 - y0, x1 - x0, 4)
						neighborhood = {"origin": [x0, y0], "size": [x1 - x0, y1 - y0],
							"unique_rgba": np.unique(pixels.reshape(-1, 4), axis=0).tolist()[:16]}
					finally:
						if int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING)) != read_fb:
							glBindFramebuffer(GL_READ_FRAMEBUFFER, read_fb)
						glReadBuffer(read_buffer)
				_PERFORMANCE_LOGGER.warning("SURFACE_DIAGNOSTIC %s", {
					"stage": "viewer_paint_after_scene_and_wboit_composition",
					"viewer_id": id(self), "object_id": getattr(self, "_surface_diag_object_id", None),
					"paint_serial": self._surface_diag_paint_serial,
					"pixel": pixel, "rgba": color, "neighborhood": neighborhood,
					"framebuffer": int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)),
					"viewport": viewport,
					"draw_buffer": int(glGetIntegerv(GL_DRAW_BUFFER)),
					"read_buffer": int(glGetIntegerv(GL_READ_BUFFER)),
					"samples": int(glGetIntegerv(GL_SAMPLES)),
					"sample_buffers": int(glGetIntegerv(GL_SAMPLE_BUFFERS)),
					"color_mask": [bool(v) for v in glGetBooleanv(GL_COLOR_WRITEMASK)],
					"depth_test": bool(glIsEnabled(GL_DEPTH_TEST)),
					"scissor": bool(glIsEnabled(GL_SCISSOR_TEST)),
					"camera": {"position": list(self._camera.pos), "target": list(self._camera.dir),
						"up": list(self._camera.up)},
					"gl_error": int(glGetError())})
				self._surface_diag_final_captured = True
		
		# if (m_redraw3d)
		# {
		# 	draw3Dcontent();
		# }
		# else
		# {
		# 	painter.drawImage(0, 0, m_im);
		# }
	
		# drawOverlays(painter);
		
		# Rysuj warstwę zaznaczenia jeśli aktywna
		if self.selection_mode:
			if not self.selection_pixmap.isNull():
				painter.drawPixmap(0, 0, self.selection_pixmap)
			
			# Rysuj kółko kursora pokazujące rozmiar pędzla
			painter.setRenderHint(QPainter.Antialiasing)
			pen = QPen(QColor(0, 255, 255, 128), 2, Qt.SolidLine)
			painter.setPen(pen)
			painter.setBrush(Qt.NoBrush)
			radius = self.brush_size / 2.0
			painter.drawEllipse(self.cursor_pos, radius, radius)
			
			# Rysuj krzyżyk w środku
			cross_size = 3
			painter.drawLine(self.cursor_pos.x() - cross_size, self.cursor_pos.y(), 
			                 self.cursor_pos.x() + cross_size, self.cursor_pos.y())
			painter.drawLine(self.cursor_pos.x(), self.cursor_pos.y() - cross_size,
			                 self.cursor_pos.x(), self.cursor_pos.y() + cross_size)
	
		painter.end()
		if collect_metrics or log_paints:
			elapsed = time.perf_counter() - t_paint_start
			if log_paints:
				debug_log.debug("VOLUMETRIC_HQ %s", {
					"event": "PAINT_COMPLETE", "viewer_id": id(self),
					"callback_seconds": elapsed,
					"repaint_reason": "Qt paintGL callback; initiating update reason unavailable",
				})
		if collect_metrics:
			record_frame(self, elapsed)

	def switchBB(self):
		self.m_drawAxes = not self.m_drawAxes
	
	def enableSelectionMode(self):
		"""Włącza tryb zaznaczania obszaru"""
		self.selection_mode = True
		self.selection_pixmap = QPixmap(self.size())
		self.selection_pixmap.fill(Qt.transparent)
		self.selection_path = QPainterPath()
		self.is_drawing_selection = False
		self.update()
	
	def disableSelectionMode(self):
		"""Wyłącza tryb zaznaczania i czyści zaznaczenie"""
		self.selection_mode = False
		self.is_drawing_selection = False
		self.selection_pixmap = QPixmap()
		self.selection_path = QPainterPath()
		self.update()

	def applyProjection(self, projection=None):
		if self._fixed_orientation is not None and projection not in (None, GLViewer.Projection.ORTHOGONAL):
			return
		if projection is not None:
			if isinstance(projection, int):
				projection = GLViewer.Projection(projection)
			if projection not in (GLViewer.Projection.PERSPECTIVE,
								  GLViewer.Projection.ORTHOGONAL):
				raise ValueError("unsupported camera projection")
			if projection != self._projection:
				depth = self._projection_reference_depth()
				if projection == GLViewer.Projection.ORTHOGONAL:
					# _dOrthoViewSize is the half vertical extent in Workspace units.
					self._dOrthoViewSize = float(np.clip(
						depth * tan(pi * self._dViewingAngle / 360.0),
						self.ORTHO_VIEW_SIZE_MIN, self.ORTHO_VIEW_SIZE_MAX))
				else:
					self._dViewingAngle = float(np.clip(
						2.0 * np.degrees(np.arctan(self._dOrthoViewSize / depth)),
						self.OBSERVER_FOV_MIN_DEG, self.OBSERVER_FOV_MAX_DEG))
				self._projection = projection
				self.recalcView()
				self.update()
			return

		if not ( self._projection == GLViewer.Projection.ORTHOGONAL ):
			# //gluPerspective( _dViewingAngle, _fAspect, _near, _far );
			glFrustum( self._left, self._right, self._bottom, self._top, self._near, self._far )
		else:
			glOrtho( self._left, self._right, self._bottom, self._top, self._near, self._far )


	def rotate_object(self, obj:Transform, xAngle, yAngle, zAngle=0.0):
		"""Rotate an object about its midpoint around screen axes.

		The object stores a parent-space TRS. The orthogonality check determines
		whether the step is a pure parent-space rotation while retaining the
		object's scale. It does not test TRS decompositions with altered scale.
		Unsupported steps are rejected before any object state changes.
		"""
		if obj.locked:
			return
		right, up, _, backward = self._camera_basis()
		mapping = self._object_parent_to_camera_linear(obj)
		steps = []
		for angle, camera_axis in ((xAngle, right), (yAngle, up), (zAngle, backward)):
			if not np.isfinite(angle):
				raise NavigationRejected("rotation angle must be finite")
			if angle == 0.0:
				continue
			rotvec = camera_axis * np.radians(angle)
			if not np.isfinite(rotvec).all():
				raise NavigationRejected("rotation angle must be finite")
			camera_rotation = Rotation.from_rotvec(rotvec).as_matrix()
			parent_rotation = np.linalg.solve(mapping, camera_rotation @ mapping)
			if not np.allclose(parent_rotation.T @ parent_rotation, np.eye(3), atol=1e-10, rtol=0.0):
				raise NavigationRejected("camera-relative rotation requires shear in the object parent space")
			rotvec = Rotation.from_matrix(parent_rotation).as_rotvec()
			magnitude = np.linalg.norm(rotvec)
			if magnitude:
				steps.append((np.degrees(magnitude), rotvec / magnitude))
		pivot = obj.toNumPy() @ np.array([*obj.getMidpoint(), 1.0])
		for angle, axis in steps:
			obj.rotate(angle, axis, origin=pivot[:3])

	def _camera_basis(self):
		"""Validate the look-at inputs before using camera axes for navigation."""
		try:
			return camera_basis(self._camera.pos, self._camera.dir, self._camera.up)
		except ValueError as error:
			raise NavigationRejected(str(error)) from error

	def _object_parent_to_camera_linear(self, obj):
		"""Map vectors in an object's parent frame into camera-input space."""
		parent = obj.parent
		parent_matrix = (np.eye(4) if parent is None
		                 else np.asarray(parent.getGlobalTransformation(), dtype=float))
		try:
			display_scale = millimeters_to_display_scale(self.display_unit)
		except ValueError as error:
			raise NavigationRejected(str(error)) from error
		mapping = self.transform.toNumPy()[:3, :3] @ (display_scale * parent_matrix[:3, :3])
		condition = np.linalg.cond(mapping) if np.isfinite(mapping).all() else np.inf
		if not np.isfinite(condition) or condition > 1e12:
			raise NavigationRejected("object parent-to-camera mapping must be finite and invertible")
		return mapping


	def rotate_scene(self, xAngle, yAngle, zAngle=0.0):
		"""Pre-multiply viewer rotations around camera right, up and backward."""
		right, up, _, backward = self._camera_basis()
		if not np.isfinite((xAngle, yAngle, zAngle)).all():
			raise NavigationRejected("rotation angles must be finite")
		for angle, axis in ((xAngle, right), (yAngle, up), (zAngle, backward)):
			if angle:
				self.transform.rotate(angle, axis)


	def rotate(self, dx, dy, dz=0.0):
		if self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND:
			self.rotate_observer(dx, dy, dz)
			return
		if self.width() <= 0 or self.height() <= 0 or not np.isfinite((dx, dy, dz)).all():
			raise NavigationRejected("rotation requires finite deltas and a nonempty viewport")
		# przeliczenie pikseli na stopnie
		xAngle = (dy / self.height()) * 180.0
		yAngle = (dx / self.width())  * 180.0
		# zAngle = (dz / min(self.width(), self.height())) * 180.0  # np. obrót "skrętny"
		zAngle = (dz / self.width()) * 180.0

		# obj = self.mainWindow.workspace.m_currentObject
		objs = self.mainWindow.dock["workspace"].getSelectedObjects()
		obj = objs[0] if len(objs) == 1 else None

		if obj is not None and isinstance(obj, Transform):
			self.rotate_object(obj, xAngle, yAngle, zAngle)
			self.transformChanged.emit(obj)
		else:
			if self._fixed_orientation is not None:
				return
			self.rotate_scene(xAngle, yAngle, zAngle)
			self.transformChanged.emit(self)

		self.update()
		self._refresh_active_viewer_properties()

	def translate(self, dx, dy, dz=0.0):
		"""Move the viewer or current object along camera right, up and forward."""
		if self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND:
			self.translate_observer(dx, dy, dz)
			return
		right, up, forward, _ = self._camera_basis()
		if not np.isfinite((dx, dy, dz)).all() or self.width() <= 0 or self.height() <= 0:
			raise NavigationRejected("translation requires finite deltas and a nonempty viewport")
		dist = np.linalg.norm(np.asarray(self._camera.dir) - self._camera.pos)
		scale = dist * 0.75                       # współczynnik czułości
		if self._fixed_orientation is not None:
			stepX = (self._right - self._left) * dx / self.width()
			stepY = (self._top - self._bottom) * dy / self.height()
		else:
			stepX = scale * dx / self.width()
			stepY = scale * dy / self.height()
		stepZ = scale * dz / self.height()
		if not np.isfinite((stepX, stepY, stepZ)).all():
			raise NavigationRejected("translation step must be finite")

		obj = self.mainWindow.workspace.m_currentObject
		if self._fixed_orientation is not None and obj is None and dz != 0.0:
			return

		if obj is None:
			# --- przesuwanie kamery ---
			# używamy czystych osi kamery → typowy screen-space
			move = stepX * right + stepY * up + stepZ * forward
			if not np.isfinite(move).all():
				raise NavigationRejected("viewer translation must be finite")
			self.transform.translate(*move)
			self._update_orbit_clipping()
			self.transformChanged.emit(self)
			#print("translacja KAMERY:", move)
		elif isinstance(obj, Transform) and not obj.locked:
			# Map the camera-space step through viewer, unit and parent transforms.
			mapping = self._object_parent_to_camera_linear(obj)
			move = np.linalg.solve(mapping, stepX * right + stepY * up + stepZ * forward)
			if not np.isfinite(move).all():
				raise NavigationRejected("object translation must be finite")
			obj.translate(*move)
			self.transformChanged.emit(obj)
			#print("translacja OBIEKTU:", move)

		self.update()
		self._refresh_active_viewer_properties()

	def drawSelectionPath(self, pos=None):
		if self.selection_mode:
			painter = QPainter(self.selection_pixmap)
			painter.setRenderHint(QPainter.Antialiasing)
			# Użyj CompositionMode_Source aby nie sumować alfa przy nakładaniu
			painter.setCompositionMode(QPainter.CompositionMode_Source)
			pen = QPen(QColor(0, 255, 255, 64), self.brush_size, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
			painter.setPen(pen)
			if pos is not None:
				if self.lastPos is not None:
					painter.drawLine(self.lastPos, pos)
				else:
					painter.drawPoint(pos)
			painter.end()

	def _navigate_left_drag(self, dx, dy, modifiers):
		"""Dispatch the existing left-drag gestures without handling their errors."""
		vertical_delta = (dy if self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND
		                  else -dy)
		if modifiers == Qt.ShiftModifier:
			self.translate(0.0, 0.0, vertical_delta)
		elif modifiers == Qt.ControlModifier:
			self.translate(dx, vertical_delta, 0.0)
		elif modifiers == Qt.AltModifier:
			if self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND:
				self.rotate_observer_interactive(0.0, 0.0, dx)
			else:
				self.rotate(0.0, 0.0, dx)
		else:
			if self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND:
				self.rotate_observer_interactive(dx, dy, 0.0)
			else:
				self.rotate(dx, dy, 0.0)

	def _report_navigation_rejection(self, error):
		"""Show at most one transient status message during a rejected gesture."""
		if self._navigation_rejection_reported:
			return
		self._navigation_rejection_reported = True
		status_bar = getattr(self.mainWindow, "statusBar", None)
		if callable(status_bar):
			status_bar().showMessage(str(error), 3000)
				
	def mouseMoveEvent(self, event):
		# Zapisz pozycję kursora (dla rysowania kółka)
		self.cursor_pos = event.pos()
		if self._mouse_gesture_owner is not None and self.selection_mode:
			self._cancel_mouse_gesture(event)
		
		if self.selection_mode and self.is_drawing_selection:
			# Rysowanie ścieżki zaznaczenia
			if self.lastPos is not None:
				self.drawSelectionPath(event.pos())
				
				# Dodaj do ścieżki
				if self.selection_path.isEmpty():
					self.selection_path.moveTo(self.lastPos)
				self.selection_path.lineTo(event.pos())
				
				self.update()
			self.lastPos = event.pos()
		elif self.selection_mode:
			# W trybie zaznaczania, ale nie rysujemy - odświeżamy dla kółka kursora
			self.update()
		elif self._mouse_gesture_owner is not None:
			if self._get_mouse_gesture_owner() is None or not (event.buttons() & self._mouse_gesture_button):
				self._cancel_mouse_gesture(event)
			else:
				owner = self._get_mouse_gesture_owner()
				if owner is not None:
					try:
						owner.on_mouse_drag(self, event)
					except RuntimeError:
						self._cancel_mouse_gesture()
			self.lastPos = event.pos()
		elif self.lastPos is not None:
			dx = float(event.pos().x()) - float(self.lastPos.x())
			dy = float(event.pos().y()) - float(self.lastPos.y())

			if event.buttons() & Qt.MouseButton.LeftButton:
				modifiers = QApplication.keyboardModifiers()
				try:
					self._navigate_left_drag(dx, dy, modifiers)
				except NavigationRejected as error:
					self._report_navigation_rejection(error)

			elif event.buttons() & Qt.MouseButton.RightButton:
				obj = self.mainWindow.workspace.m_currentObject
				if obj is not None:
					obj.on_mouse_move(dx, dy)

			self.lastPos = event.pos()
		
		self.mouseMovedSignal.emit((self, event))
		

	def mousePressEvent(self, event ):
		self._navigation_rejection_reported = False
		if self.selection_mode and event.button() == Qt.MouseButton.LeftButton:
			self._cancel_mouse_gesture(event)
			self.is_drawing_selection = True
			self.lastPos = None
			self.drawSelectionPath(event.pos())
			self.lastPos = event.pos()
			self.update()
		else:
			if self._mouse_gesture_owner is not None:
				self._cancel_mouse_gesture(event)
			obj = self.mainWindow.workspace.m_currentObject
			handled = obj is not None and bool(obj.on_mouse_press(self, event))
			if handled:
				self._claim_mouse_gesture(obj, event.button())
			else:
				AP.mouse_key_pressed = True
				self.lastPos = event.pos()
		# Existing press and move signals include consumed events. There is no
		# release signal in the legacy interface.
		self.mousePressedSignal.emit((self,event))

	def mouseReleaseEvent(self, event ):
		self._navigation_rejection_reported = False
		if self._mouse_gesture_owner is not None:
			if event.button() == self._mouse_gesture_button:
				self._release_mouse_gesture(event)
			else:
				self._cancel_mouse_gesture(event)
			AP.mouse_key_pressed = False
		elif self.selection_mode and event.button() == Qt.MouseButton.LeftButton:
			self.is_drawing_selection = False
			self.lastPos = None
		else:
			AP.mouse_key_pressed = False
		self.update()

	def _get_mouse_gesture_owner(self):
		"""Return the live owner of the current mouse gesture, if any."""
		if self._mouse_gesture_owner is None:
			return None
		try:
			return self._mouse_gesture_owner()
		except RuntimeError:
			return None

	def _claim_mouse_gesture(self, obj, button):
		"""Track a gesture owner without keeping a deleted scene object alive."""
		viewer_ref = weakref.ref(self)
		obj_id = id(obj)
		def clear_on_destroy(*_):
			viewer = viewer_ref()
			if viewer is not None and viewer._mouse_gesture_object_id == obj_id:
				viewer._clear_mouse_gesture()
		try:
			obj.destroyed.connect(clear_on_destroy)
		except (AttributeError, RuntimeError):
			pass
		self._mouse_gesture_owner = weakref.ref(obj)
		self._mouse_gesture_button = button
		self._mouse_gesture_destroyed_callback = clear_on_destroy
		self._mouse_gesture_object_id = obj_id

	def _clear_mouse_gesture(self):
		owner = self._get_mouse_gesture_owner()
		callback = self._mouse_gesture_destroyed_callback
		if owner is not None and callback is not None:
			try:
				owner.destroyed.disconnect(callback)
			except (AttributeError, RuntimeError, TypeError):
				pass
		self._mouse_gesture_owner = None
		self._mouse_gesture_button = None
		self._mouse_gesture_destroyed_callback = None
		self._mouse_gesture_object_id = None

	def _release_mouse_gesture(self, event):
		owner = self._get_mouse_gesture_owner()
		self._clear_mouse_gesture()
		if owner is not None:
			try:
				owner.on_mouse_release(self, event)
			except RuntimeError:
				pass

	def _cancel_mouse_gesture(self, event=None):
		"""Clear ownership and notify a live owner when a Qt event is available."""
		if self._mouse_gesture_owner is None:
			return
		if event is None:
			self._clear_mouse_gesture()
		else:
			self._release_mouse_gesture(event)

	def event(self, event):
		if event.type() in (
			QEvent.UngrabMouse, QEvent.WindowDeactivate, QEvent.ApplicationDeactivate
		):
			self._cancel_mouse_gesture(event)
		return super().event(event)

	def focusOutEvent(self, event):
		self._cancel_mouse_gesture(event)
		super().focusOutEvent(event)

	def closeEvent(self, event):
		self._cancel_mouse_gesture(event)
		self._release_wboit_with_current_context()
		super().closeEvent(event)

	def wheelEvent(self, event):
		self._navigation_rejection_reported = False
		angle_delta = float(event.angleDelta().y())
		pixel_delta = float(event.pixelDelta().y())
		# Qt high-resolution pixel events use 40 px as one conventional 120-unit detent.
		wheel_delta = angle_delta if angle_delta != 0.0 else pixel_delta * 3.0
		if self.selection_mode:
			# W trybie zaznaczania zmień grubość pędzla.
			if wheel_delta > 0:
				self.brush_size = min(self.brush_size + 1, 300)  # Maksymalnie 50
			elif wheel_delta < 0:
				self.brush_size = max(self.brush_size - 1, 1)   # Minimalnie 1
			self.update()
		elif self._fixed_orientation is not None:
			self.zoom_orthographic(wheel_delta)
		elif self._projection == GLViewer.Projection.ORTHOGONAL:
			self.zoom_orthographic(wheel_delta)
		elif self.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND:
			self.zoom_observer_fov(wheel_delta)
		else:
			# Normalny zoom.
			try:
				self.translate(0.0, 0.0, -wheel_delta)
			except NavigationRejected as error:
				if self.navigation_mode != GLViewer.NavigationMode.LOOK_AROUND:
					raise
				self._report_navigation_rejection(error)

	def _drainGLAttribStack(self):
		"""Opróżnia stos atrybutów GL w przypadku niesparowanych Push/Pop
		z poprzednich klatek (np. po wyjątkach w renderSelf obiektów)."""
		while True:
			try:
				glPopAttrib()
			except Exception:
				break

	def draw3Dcontent(self):
		glClearColor(
			self._fBgColor.redF(),
			self._fBgColor.greenF(),
			self._fBgColor.blueF(),
			self._fBgColor.alphaF() )

		glClear( GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
	
		# Wyczyść stos atrybutów GL przed każdą klatką
		# (zabezpieczenie przed wyciekami stosu z poprzednich klatek)
		self._drainGLAttribStack()

		glMatrixMode(GL_PROJECTION)
		glLoadIdentity()
		
		self.render()

	def render(self):
		self.applyProjection()
	
		glMatrixMode(GL_MODELVIEW)
		glLoadIdentity()
	
		glInitNames()
		glPushName( 0 )
	
		self.renderSceneMono()
		# if ( ! bStereo )
		# {
		# 	RenderSceneMono();
		# }
		# else if ( STEREO_QUADBUFF == iStereoMode )
		# 	RenderSceneQuadBuff();
		# else if ( STEREO_INTERLACED == iStereoMode )
		# 	RenderSceneInterlaced();
		# else if ( STEREO_COLUMNINTERLACED == iStereoMode )
		# 	RenderSceneColumnInterlaced();
		# else if ( STEREO_SIDEBYSIDE == iStereoMode )
		# 	RenderSceneSideBySide();
		# else if ( STEREO_ABOVEBELOW == iStereoMode )
		# 	RenderSceneAboveBelow();
		# else
		# {
		# 	RenderSceneAnaglyph();
		# }
	
		glPopName()

	def renderSceneMono(self):
		#glDrawBuffer(GL_BACK)
		glClear(GL_DEPTH_BUFFER_BIT)
		self.renderScene()

	def renderScene(self):
		glEnable (GL_BLEND);
		glBlendFunc (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	
		glEnable(GL_DEPTH_TEST)
		glDepthMask(GL_TRUE)
		glDepthFunc(GL_LEQUAL)
	
		glShadeModel( GL_SMOOTH )
	
		glEnable(GL_NORMALIZE)
		glEnable(GL_RESCALE_NORMAL)
	
		glEnable(GL_SCISSOR_TEST)
	
		glEnable(GL_LIGHTING)
	
		glMatrixMode( GL_MODELVIEW )
		glLoadIdentity()
	
		gluLookAt(
			self._camera.pos[0], self._camera.pos[1], self._camera.pos[2], \
			self._camera.dir[0], self._camera.dir[1], self._camera.dir[2], \
			self._camera.up[0], self._camera.up[1], self._camera.up[2] )
		#gluLookAt(0.0, 0.0, 200, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0)
	
		#self.renderLights( False )
		self.renderLights( True )
	
		# // OPCJONALNIE TU MOZNA WYSWIETLAC OBRAZEK TLA
		# // NP. AP::mainApp().GetBGplaneRef().Render( SINGLE_IMAGE ); 
	
		glMultMatrixf(self.transform.toGLMatrix())
		# cameraTransformations();


		if self.m_drawAxes:
			self.rysujOsie()
		
		# Skalowanie świata: obiekty trzymają dane w mm (world unit);
		# viewer skaluje mm → jednostkę wyświetlania jednym glScalef.
		# GridData64 sam konwertuje µm→mm przez własny MVP — modelview które odczytuje
		# zawiera już tę skalę, więc jest obsłużony automatycznie.
		s_mm = 1000.0 / self._UNIT_SCALES[self.display_unit]  # mm → viewer unit
		glPushMatrix()
		if s_mm != 1.0:
			glScalef(s_mm, s_mm, s_mm)
		try:
			cam_pos, view_dir = self._camera_workspace_pose()
			ws = self.mainWindow.workspace
			from ..renderPolicy import rendering_in_viewer
			viewer_policy = rendering_in_viewer(self)
			viewer_policy.__enter__()

			# Pass 1: normalny render dla obiektów nieprzezroczystych.
			# Renderuje opaque geometry i zapełnia depth buffer.
			ws.render(opaque_only=True, camera_pos=cam_pos, view_dir=view_dir)

			# Pass 2 (opcjonalnie): WBOIT dla przezroczystych obiektów.
			# Uruchamiamy tylko jeśli scena ma przezroczyste obiekty.
			if ws.has_transparent():
				# resizeGL records the full framebuffer, not a sub-viewport.
				w, h = (self._render_viewport[2:] if self._render_viewport is not None
					else _framebuffer_pixels(self.width(), self.height(),
					                         self.devicePixelRatioF()))
				if (not all((self._wboit_fbo, self._wboit_accum_tex,
					self._wboit_reveal_tex, self._wboit_depth_rb,
					self._wboit_composite_prog, self._wboit_empty_vao)) or
					self._wboit_accum_loc is None or self._wboit_reveal_loc is None or
					self._wboit_w != w or self._wboit_h != h):
					self._init_wboit_resources(w, h)

				if (self._wboit_fbo is not None and self._wboit_w == w and
					self._wboit_h == h and self._wboit_composite_prog is not None):
					# Zapamiętaj bieżący FBO (może być Qt-internal FBO, nie 0)
					prev_fb = glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING)
					prev_read_fb = glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING)
					prev_draw_buffer = glGetIntegerv(GL_DRAW_BUFFER)
					prev_read_buffer = glGetIntegerv(GL_READ_BUFFER)
					viewport = glGetIntegerv(GL_VIEWPORT)
					vx, vy, vw, vh = map(int, viewport)

					glBindFramebuffer(GL_READ_FRAMEBUFFER, prev_fb)
					glBindFramebuffer(GL_DRAW_FRAMEBUFFER, self._wboit_fbo)
					glBlitFramebuffer(
						vx, vy, vx + vw, vy + vh,
						vx, vy, vx + vw, vy + vh,
						GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT,
						GL_NEAREST
					)

					glBindFramebuffer(GL_FRAMEBUFFER, self._wboit_fbo)

					glDrawBuffer(GL_COLOR_ATTACHMENT0)
					glClearColor(0.0, 0.0, 0.0, 0.0)
					glClear(GL_COLOR_BUFFER_BIT)

					glDrawBuffer(GL_COLOR_ATTACHMENT1)
					glClearColor(1.0, 1.0, 1.0, 1.0)
					glClear(GL_COLOR_BUFFER_BIT)

					# Pass 0: accum (blend: GL_ONE, GL_ONE)
					glDrawBuffer(GL_COLOR_ATTACHMENT0)
					glDepthMask(GL_FALSE)
					glEnable(GL_DEPTH_TEST)
					glDepthFunc(GL_LEQUAL)
					glEnable(GL_BLEND)
					glBlendFunc(GL_ONE, GL_ONE)
					ws.render_transparent_wboit(0, camera_pos=cam_pos, view_dir=view_dir)

					# Pass 1: reveal (blend: GL_ZERO, GL_ONE_MINUS_SRC_COLOR)
					glDrawBuffer(GL_COLOR_ATTACHMENT1)
					glDepthMask(GL_FALSE)
					glEnable(GL_DEPTH_TEST)
					glDepthFunc(GL_LEQUAL)
					glBlendFunc(GL_ZERO, GL_ONE_MINUS_SRC_COLOR)
					ws.render_transparent_wboit(1, camera_pos=cam_pos, view_dir=view_dir)

					# Composite: nałóż WBOIT transparent na główny bufor
					glBindFramebuffer(GL_FRAMEBUFFER, prev_fb)
					glDrawBuffer(prev_draw_buffer)
					glReadBuffer(prev_read_buffer)
					glDepthMask(GL_TRUE)
					glDisable(GL_DEPTH_TEST)
					glEnable(GL_BLEND)
					glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
					glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
					self._composite_wboit()
					glEnable(GL_DEPTH_TEST)
					glDepthFunc(GL_LEQUAL)
					glBindFramebuffer(GL_READ_FRAMEBUFFER, prev_read_fb)
					glBindFramebuffer(GL_DRAW_FRAMEBUFFER, prev_fb)

					glClearColor(
						self._fBgColor.redF(),
						self._fBgColor.greenF(),
						self._fBgColor.blueF(),
						self._fBgColor.alphaF())
		finally:
			if 'viewer_policy' in locals():
				viewer_policy.__exit__(None, None, None)
			glPopMatrix()
			# Upewnij się że stos attribs jest czysty po renderowaniu obiektów
			self._drainGLAttribStack()
	
		# //rysujGimbal();
	
		glDisable(GL_LIGHTING)
		glDisable( GL_DEPTH_TEST )
	
		glDisable(GL_BLEND);

	# ---------- WBOIT helpers ----------

	def _wboit_context_matches(self):
		"""Require the original live native context for viewer-local GL handles."""
		context = self._wboit_context
		current = QOpenGLContext.currentContext()
		return (context is not None and current is not None and
				not sip.isdeleted(context) and
				int(sip.unwrapinstance(current)) == self._wboit_context_id and
				current == context)

	def _register_wboit_context_cleanup(self):
		"""Own WBOIT handles for this widget's native context only."""
		context = self.context()
		context_id = int(sip.unwrapinstance(context))
		if self._wboit_context is context:
			return
		# A lost context cannot be used to delete its handles.
		self._clear_wboit_handles()
		self._wboit_context = context
		self._wboit_context_id = context_id
		viewer_ref = weakref.ref(self)

		def context_destroyed(context=context, viewer_ref=viewer_ref):
			viewer = viewer_ref()
			if viewer is not None and viewer._wboit_context is context:
				viewer._release_wboit_with_current_context()
				viewer._clear_wboit_handles()
				viewer._wboit_context = None
				viewer._wboit_context_id = None

		context.aboutToBeDestroyed.connect(context_destroyed)

	def _clear_wboit_handles(self, attachments_only=False):
		"""Invalidate cached names even if the native context is unavailable."""
		self._wboit_fbo = None
		self._wboit_accum_tex = None
		self._wboit_reveal_tex = None
		self._wboit_depth_rb = None
		self._wboit_w = self._wboit_h = 0
		if not attachments_only:
			self._wboit_composite_prog = None
			self._wboit_empty_vao = None
			self._wboit_accum_loc = None
			self._wboit_reveal_loc = None

	def _release_wboit_resources(self, attachments_only=False):
		"""Delete this viewer's handles only in their originating GL context."""
		allowed = self._wboit_context_matches()
		handles = (self._wboit_fbo, self._wboit_accum_tex,
				self._wboit_reveal_tex, self._wboit_depth_rb,
				self._wboit_composite_prog, self._wboit_empty_vao)
		self._clear_wboit_handles(attachments_only)
		if not allowed:
			return False
		errors = []
		for handle, delete in zip(handles, (glDeleteFramebuffers, glDeleteTextures,
				glDeleteTextures, glDeleteRenderbuffers)):
			if handle:
				try:
					delete(1, [handle])
				except Exception as error:
					errors.append(error)
		if not attachments_only:
			if handles[4]:
				try:
					glDeleteProgram(handles[4])
				except Exception as error:
					errors.append(error)
			if handles[5]:
				try:
					glDeleteVertexArrays(1, [handles[5]])
				except Exception as error:
					errors.append(error)
		if errors:
			print(f'WBOIT cleanup errors: {errors!r}')
		return not errors

	def _release_wboit_with_current_context(self):
		"""Make the owning widget current for close and Qt destruction signals."""
		context = self._wboit_context
		if context is None:
			return
		made_current = False
		if not self._wboit_context_matches():
			try:
				if sip.isdeleted(context) or self.context() != context:
					self._clear_wboit_handles()
					return
				self.makeCurrent()
				made_current = True
			except RuntimeError:
				self._clear_wboit_handles()
				return
		try:
			self._release_wboit_resources()
		finally:
			if made_current and self._wboit_context_matches():
				self.doneCurrent()

	def _init_wboit_resources(self, w, h):
		"""Create a complete per-view WBOIT set; retain context objects on resize."""
		from ..shaders import create_program
		if w <= 0 or h <= 0:
			return False
		current = QOpenGLContext.currentContext()
		if current is None:
			return False
		if self._wboit_context is not current:
			self._register_wboit_context_cleanup()
		if not self._wboit_context_matches():
			return False
		if (all((self._wboit_fbo, self._wboit_accum_tex,
				self._wboit_reveal_tex, self._wboit_depth_rb,
				self._wboit_composite_prog, self._wboit_empty_vao)) and
				self._wboit_accum_loc is not None and self._wboit_reveal_loc is not None and
				self._wboit_w == w and self._wboit_h == h):
			return True
		read_fb = int(glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING))
		draw_fb = int(glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING))
		texture = int(glGetIntegerv(GL_TEXTURE_BINDING_2D))
		renderbuffer = int(glGetIntegerv(GL_RENDERBUFFER_BINDING))
		# Decide restoration before deletion: GL may reuse a deleted numeric name.
		old_fbo = self._wboit_fbo
		old_textures = (self._wboit_accum_tex, self._wboit_reveal_tex)
		old_renderbuffer = self._wboit_depth_rb
		qt_fbo = int(self.defaultFramebufferObject()) if old_fbo else 0
		restore_read_fb = qt_fbo if old_fbo and read_fb == old_fbo else read_fb
		restore_draw_fb = qt_fbo if old_fbo and draw_fb == old_fbo else draw_fb
		restore_texture = (0 if texture and texture in old_textures else texture)
		restore_renderbuffer = (0 if old_renderbuffer and renderbuffer == old_renderbuffer
			else renderbuffer)
		if self._wboit_fbo:
			self._release_wboit_resources(attachments_only=True)
		try:
			if not self._wboit_composite_prog:
				self._wboit_composite_prog = create_program(
					vertex_shader_name='wboit_composite.vert',
					fragment_shader_name='wboit_composite.frag')
				self._wboit_accum_loc = glGetUniformLocation(self._wboit_composite_prog, 'u_accum')
				self._wboit_reveal_loc = glGetUniformLocation(self._wboit_composite_prog, 'u_reveal')
				if self._wboit_accum_loc < 0 or self._wboit_reveal_loc < 0:
					raise RuntimeError('WBOIT composite uniform is missing')
			if not self._wboit_empty_vao:
				self._wboit_empty_vao = glGenVertexArrays(1)
			if not self._wboit_empty_vao:
				raise RuntimeError('WBOIT VAO creation failed')
			self._wboit_fbo = glGenFramebuffers(1)
			if not self._wboit_fbo:
				raise RuntimeError('WBOIT framebuffer creation failed')
			glBindFramebuffer(GL_FRAMEBUFFER, self._wboit_fbo)
			self._wboit_accum_tex = glGenTextures(1)
			if not self._wboit_accum_tex:
				raise RuntimeError('WBOIT accumulation texture creation failed')
			glBindTexture(GL_TEXTURE_2D, self._wboit_accum_tex)
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, None)
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
				self._wboit_accum_tex, 0)
			self._wboit_reveal_tex = glGenTextures(1)
			if not self._wboit_reveal_tex:
				raise RuntimeError('WBOIT revealage texture creation failed')
			glBindTexture(GL_TEXTURE_2D, self._wboit_reveal_tex)
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D,
				self._wboit_reveal_tex, 0)
			self._wboit_depth_rb = glGenRenderbuffers(1)
			if not self._wboit_depth_rb:
				raise RuntimeError('WBOIT depth buffer creation failed')
			glBindRenderbuffer(GL_RENDERBUFFER, self._wboit_depth_rb)
			glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h)
			glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
				GL_RENDERBUFFER, self._wboit_depth_rb)
			status = int(glCheckFramebufferStatus(GL_FRAMEBUFFER))
			if status != GL_FRAMEBUFFER_COMPLETE:
				raise RuntimeError(f'WBOIT framebuffer incomplete: 0x{status:X}')
			self._wboit_w, self._wboit_h = w, h
			return True
		except Exception as error:
			self._release_wboit_resources()
			print(f'WBOIT unavailable; opaque objects remain visible: {error!r}')
			return False
		finally:
			glBindFramebuffer(GL_READ_FRAMEBUFFER, restore_read_fb)
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, restore_draw_fb)
			glBindTexture(GL_TEXTURE_2D, restore_texture)
			glBindRenderbuffer(GL_RENDERBUFFER, restore_renderbuffer)

	def _composite_wboit(self):
		"""Rysuje fullscreen quad łącząc WBOIT accum+reveal z tłem opaque."""
		if getattr(self, '_wboit_composite_prog', None) is None:
			return

		# Tymczasowo wyzeruj macierze (shader używa gl_VertexID, nie zależy od GL matrix)
		glMatrixMode(GL_PROJECTION)
		glPushMatrix()
		glLoadIdentity()
		glMatrixMode(GL_MODELVIEW)
		glPushMatrix()
		glLoadIdentity()

		previous_unit = int(glGetIntegerv(GL_ACTIVE_TEXTURE))
		glActiveTexture(GL_TEXTURE0)
		previous_texture0 = int(glGetIntegerv(GL_TEXTURE_BINDING_2D))
		glActiveTexture(GL_TEXTURE1)
		previous_texture1 = int(glGetIntegerv(GL_TEXTURE_BINDING_2D))
		try:
			glUseProgram(self._wboit_composite_prog)
			glActiveTexture(GL_TEXTURE0)
			glBindTexture(GL_TEXTURE_2D, self._wboit_accum_tex)
			glUniform1i(self._wboit_accum_loc, 0)
			glActiveTexture(GL_TEXTURE1)
			glBindTexture(GL_TEXTURE_2D, self._wboit_reveal_tex)
			glUniform1i(self._wboit_reveal_loc, 1)
			glBindVertexArray(self._wboit_empty_vao)
			glDrawArrays(GL_TRIANGLES, 0, 3)
		finally:
			glBindVertexArray(0)
			glUseProgram(0)
			glActiveTexture(GL_TEXTURE0)
			glBindTexture(GL_TEXTURE_2D, previous_texture0)
			glActiveTexture(GL_TEXTURE1)
			glBindTexture(GL_TEXTURE_2D, previous_texture1)
			glActiveTexture(previous_unit)

		# Przywróć macierze
		glMatrixMode(GL_PROJECTION)
		glPopMatrix()
		glMatrixMode(GL_MODELVIEW)
		glPopMatrix()

	def renderLights(self, perm ):
		if perm:
			#glDisable( GL_LIGHT0 )
			glLightfv( GL_LIGHT0, GL_AMBIENT, [ 0.3, 0.3, 0.3, 1.0 ] )
			glLightfv( GL_LIGHT0, GL_DIFFUSE, [ 0.3, 0.3, 0.3, 1.0 ] )
			glLightfv( GL_LIGHT0, GL_SPECULAR, [ 0.0, 0.0, 0.0, 1.0 ] )
			glLightfv( GL_LIGHT0, GL_POSITION, [0.0, 0.0, 200.0, 0.0] )
			#glLightfv( GL_LIGHT0, GL_SPOT_DIRECTION, [-5.0, -20.0, -100.0] )
			#glLightfv( GL_LIGHT0, GL_SPOT_DIRECTION, [0.0,-0.4472,-0.8944] )
			glLightfv( GL_LIGHT0, GL_SPOT_DIRECTION, [0.0,0.0,-1.0] )
			glLightf( GL_LIGHT0, GL_SPOT_CUTOFF, 60.0 );
			glEnable( GL_LIGHT0 )
# 		else:
# 			glDisable( GL_LIGHT1 )
# 			glLightfv( GL_LIGHT1, GL_AMBIENT, [ 0.2, 0.2, 0.2, 1.0 ] )
# 			glLightfv( GL_LIGHT1, GL_DIFFUSE, [ 0.4, 0.4, 0.4, 1.0 ] )
# 			glLightfv( GL_LIGHT1, GL_SPECULAR, [ 0.6, 0.6, 0.6, 1.0 ] )
# 			glLightfv( GL_LIGHT1, GL_POSITION, [20.0, 0.0, -20.0, 1.0] )
# 			glLightfv( GL_LIGHT1, GL_SPOT_DIRECTION, [-20.0, 0.0, 20.0] )
# 			glLightf( GL_LIGHT1, GL_SPOT_CUTOFF, 60.0 );
# 			glEnable( GL_LIGHT1 )


	def rysujOsie(self):
		zCol = [ 0.2, 0.2, 0.8 ]
		yCol = [ 0.2, 0.8, 0.2 ]
		xCol = [ 0.8, 0.2, 0.2 ]
	
		glPushAttrib(GL_ALL_ATTRIB_BITS)
	
		g0 = 0.5
		g1 = 1.0
		a = 1.0
		s0 = 32
	
		glDisable(GL_TEXTURE_2D);
		glEnable(GL_COLOR_MATERIAL);
	
		glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
	
		glEnable(GL_LINE_SMOOTH);
	
		# Skala osi proporcjonalna do rozmiaru sceny
		# przy _defaultViewSize=200 → mnożnik=1.0 (zachowane oryginalne rozmiary)
		axis_scale = self._dCurrentViewSize / self._dDefaultViewSize
		glPushMatrix()
		glScalef(axis_scale, axis_scale, axis_scale)
		self.triad3D( 0.1, 45.0, 0.4, 5.0, True )
		glPopMatrix()
		# if (m_drawAxes == AxesStyle_ARROWS)
		# {
		# 	triad3D( 0.1, 45.0, 0.4, 5.0, (AP::WORKSPACE::getCurrentModelId() < 0) );
		# }
		# else if (m_drawAxes == AxesStyle_PLANES)
		# {
		# 	bool active = (AP::WORKSPACE::getCurrentModelId() < 0);
	
		# 	glColor3f(0.2f, 0.2f, 0.2f);
	
		# 	// X
		# 	if (active) glColor3fv(xCol);
	
		# 	glLineWidth(0.3);
		# 	glBegin(GL_LINES);
		# 	for (auto n = -100; n < 101; n += 10)
		# 	{
		# 		glVertex3f(-100, 0, n); glVertex3f(100, 0, n);
		# 	}
		# 	glEnd();
	
		# 	glLineWidth(3);
		# 	glBegin(GL_LINES);
		# 	glVertex3f(-1000, 0, 0); glVertex3f(1000, 0, 0);
		# 	glEnd();
	
		# 	// Y
		# 	if (active) glColor3fv(yCol);
	
		# 	glLineWidth(3);
		# 	glBegin(GL_LINES);
		# 	glVertex3f(0, -1000, 0); glVertex3f(0, 1000, 0);
		# 	glEnd();
	
		# 	// Z
		# 	if (active) glColor3fv(zCol);
	
		# 	glLineWidth(0.3);
		# 	glBegin(GL_LINES);
		# 	for (auto n = -100; n < 101; n += 10)
		# 	{
		# 		glVertex3f(n, 0, -100); glVertex3f(n, 0, 100);
		# 	}
		# 	glEnd();
	
		# 	glLineWidth(3);
		# 	glBegin(GL_LINES);
		# 	glVertex3f(0, 0, -1000); glVertex3f(0, 0, 1000);
		# 	glEnd();
	
		# }
		# else if (m_drawAxes == AxesStyle_LINES)
		# {
		# 	bool active = (AP::WORKSPACE::getCurrentModelId() < 0);
	
		# 	glColor3f(0.2f, 0.2f, 0.2f);
		# 	glLineWidth(1);
		# 	glBegin(GL_LINES);
	
		# 	// X
		# 	if (active) glColor3fv(xCol);
		# 	glVertex3f(-10000, 0, 0); glVertex3f(10000, 0, 0);
	
		# 	// Y
		# 	if (active) glColor3fv(yCol);
		# 	glVertex3f(0, -10000, 0); glVertex3f(0, 10000, 0);
	
		# 	// Z
		# 	if (active) glColor3fv(zCol);
		# 	glVertex3f(0, 0, -10000); glVertex3f(0, 0, 10000);
	
		# 	glEnd();
		# }
	
		glDisable(GL_COLOR_MATERIAL)
	
		glPopAttrib()

	def triad3D(self,  W1, L1, W2, L2, active):
		zCol = [ 0.2, 0.2, 0.8 ]
		yCol = [ 0.2, 0.8, 0.2 ]
		xCol = [ 0.8, 0.2, 0.2 ]
	
		glColor3f( 0.2, 0.2, 0.2 )
	
		if (active):
			glColor3fv( zCol ) # Z axis in red.
		self.axis3D( W1, L1, W2, L2)
	
		if (active):
			glColor3fv( yCol ) # Y axis is green.
		glPushMatrix()
		glRotatef(-90, 1, 0, 0)
		self.axis3D(W1, L1, W2, L2)
		glPopMatrix()
	
		if (active):
			glColor3fv( xCol ) # X axis is blue.
		glPushMatrix()
		glRotatef(90, 0, 1, 0)
		self.axis3D(W1, L1, W2, L2)
		glPopMatrix()
	
		# //GLUquadric* sph = gluNewQuadric();
		if (active):
			glColor3f( 0.7, 0.7, 0.7 )
		# //gluSphere(sph, W2, 16, 16);
		# //gluDeleteQuadric(sph);
	
		glEnable(GL_POINT_SMOOTH)
		glPointSize(5)
		glBegin(GL_POINTS)
		glVertex3f(0, 0, 0)
		glEnd()

	def drawLine(self, width, start, end):
		glLineWidth(width)
		glBegin(GL_LINES)
		glVertex3f(0, 0, start)
		glVertex3f(0, 0, end)
		glEnd()

	def axis3D(self, W1, L1, W2, L2 ):
		self.drawLine( 1, 0, 47)
		self.drawLine(11, 47, 47.5)
		self.drawLine( 9, 47.5, 48)
		self.drawLine( 7, 48, 48.5)
		self.drawLine( 5, 48.5, 49)
		self.drawLine( 3, 49, 49.5)
		self.drawLine( 1, 49.5, 50)

	def calculate_frustum_matrix(self, left, right, bottom, top, near, far):
		# Inicjalizacja macierzy 4x4 zerami
		frustum_matrix = np.zeros((4, 4), dtype=np.float32)
		
		# Wypełnianie wartościami zgodnie ze wzorem dla macierzy perspektywy
		frustum_matrix[0, 0] = 2 * near / (right - left)
		frustum_matrix[1, 1] = 2 * near / (top - bottom)
		frustum_matrix[0, 2] = (right + left) / (right - left)
		frustum_matrix[1, 2] = (top + bottom) / (top - bottom)
		frustum_matrix[2, 2] = -(far + near) / (far - near)
		frustum_matrix[3, 2] = -1
		frustum_matrix[2, 3] = -(2 * far * near) / (far - near)
		
		return frustum_matrix

	def calculate_ortho_matrix(self, left, right, bottom, top, near, far):
		# Inicjalizacja macierzy 4x4 zerami
		ortho_matrix = np.zeros((4, 4), dtype=np.float32)
		
		# Wypełnianie wartościami zgodnie ze wzorem dla macierzy ortogonalnej
		ortho_matrix[0, 0] = 2.0 / (right - left)
		ortho_matrix[1, 1] = 2.0 / (top - bottom)
		ortho_matrix[2, 2] = -2.0 / (far - near)
		
		ortho_matrix[0, 3] = -(right + left) / (right - left)
		ortho_matrix[1, 3] = -(top + bottom) / (top - bottom)
		ortho_matrix[2, 3] = -(far + near) / (far - near)
		
		ortho_matrix[3, 3] = 1.0
		
		return ortho_matrix

	def look_at(self, eye, center, up):
		f = np.array(center) - np.array(eye)
		f = f / np.linalg.norm(f)

		u = np.array(up)
		u = u / np.linalg.norm(u)

		s = np.cross(f, u)
		u = np.cross(s, f)

		m = np.identity(4, dtype=np.float32)
		m[0, :3] = s
		m[1, :3] = u
		m[2, :3] = -f
		m[3, 3] = 1.0

		translation = np.identity(4, dtype=np.float32)
		translation[:3, 3] = -np.array(eye)

		return np.dot(m, translation)

	def get_mouse_ray(self, x, y):
			"""Return near/far points from the same camera and scene transform used to render."""
			from ..view_transform import unproject_segment
			segment = unproject_segment(self.view_transform_snapshot(), (x, y))
			return np.r_[segment.start, 1.0], np.r_[segment.end, 1.0]
