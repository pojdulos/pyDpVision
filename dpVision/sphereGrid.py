# -*- coding: utf-8 -*-
"""
SphereGrid — sferyczna siatka danych (Range Image).

Układ osi:
  - kolumna j  : kąt azymutu  φ [°], zakres azimuth_range
  - wiersz  i  : kąt elewacji θ [°], zakres elevation_range
  - wartość    : zasięg r (odległość od origin) [jedn.]

Konwencja kartezjańska:
  x = r · cos(θ) · cos(φ)   (Az 0° = +X)
  y = r · cos(θ) · sin(φ)   (Az 90° = +Y)
  z = r · sin(θ)             (El +90° = +Z / zenit)

Typowe zastosowania: skanery LiDAR (Velodyne, Ouster, Hesai),
sferyczne skanery naziemne, panoramiczne kamery głębi.
"""

import numpy as np
import logging
import time
from enum import IntEnum
from OpenGL.GL import *
from PyQt5.QtGui import QOpenGLContext

from .object import Object
from .shaders import create_program
from .colormaps import make_colormap

_perf_logger = logging.getLogger("dpVision.performance")

# Maksymalna liczba pikseli wgrywanej do GPU tekstury RGBA32F.
_GPU_MAX_PIXELS = 16 * 1024 * 1024
_CARTESIAN_PREP_BLOCK_CELLS = 65536
_SPLAT_POINT_SIZE_MIN = 1.0
_SPLAT_POINT_SIZE_MAX = 200.0


def _splat_point_size_px(range_value, depth, angular_step_rad, scale,
						 focal_y, viewport_height, orthographic=False,
						 modelview_linear=None):
	"""Return the shader point size using local-to-eye volume-equivalent scale.

	Nonuniform transforms use the geometric mean of their three singular values.
	This preserves volume-equivalent isotropic splat size; GL_POINTS cannot show
	the physically anisotropic ellipse produced by a nonuniform transform.
	"""
	requested = _splat_point_size_unclamped_px(
		range_value, depth, angular_step_rad, scale, focal_y,
		viewport_height, orthographic, modelview_linear)
	return float(np.clip(requested, _SPLAT_POINT_SIZE_MIN, _SPLAT_POINT_SIZE_MAX))


def _splat_point_size_unclamped_px(range_value, depth, angular_step_rad, scale,
								   focal_y, viewport_height, orthographic=False,
								   modelview_linear=None):
	"""Return the unbounded point-size calculation used before GPU limits."""
	if modelview_linear is None:
		local_to_eye_scale = 1.0
	else:
		determinant = abs(float(np.linalg.det(np.asarray(modelview_linear)[:3, :3])))
		local_to_eye_scale = determinant ** (1.0 / 3.0)
	depth_scale = 1.0 if orthographic else 1.0 / max(float(depth), 0.001)
	return (float(focal_y) * float(viewport_height) * float(range_value)
			* float(angular_step_rad) * float(scale) * local_to_eye_scale
			* depth_scale)


class DisplayMode(IntEnum):
    RGB          = 0   # kolor z pliku JPG / E57 (wymaga _rgb)
    INTENSITY    = 1   # intensywnosc (wymaga _intensity)
    GREYSCALE    = 2   # jasnosc z RGB lub intensity jako skala szarosci
    RANGE_COLOR  = 3   # colormap wg odleglosci od skanera
    UNIFORM      = 4   # staly kolor
    SPLAT        = 5   # Gaussian splat (rozmiar splatu wg zasiegu i kroku katowego)
    UNCERTAINTY  = 6   # miara niepewnosci: sigma = range * d_theta [m]


class SphereGrid(Object):
    """Organized range or Cartesian scan with one authoritative geometry mode.

    Existing construction with ``range_map`` remains spherical. Use
    :meth:`from_cartesian_xyz` for organized Cartesian samples; it accepts only
    float32 or float64 XYZ arrays and owns its geometry and validity arrays.
    Cartesian coordinates are already expressed in the object's scan-local
    frame. The acquisition origin is metadata and is not added to those points.
    """

    def __setattr__(self, name, value):
        """Keep scientific metadata immutable while disk-backed data is mapped."""
        if (name in {"unit", "local_coordinate_system", "_row_index_offset",
                     "_column_index_offset"}
                and getattr(self, "_storage", None) is not None
                and name in self.__dict__):
            raise NotImplementedError(
                f"{name} replacement is not supported for read-only disk-backed SphereGrid")
        super().__setattr__(name, value)

    REGULAR_SPHERICAL = "regular_spherical"
    SEPARABLE_SPHERICAL = "separable_spherical"
    CARTESIAN_XYZ32 = "cartesian_xyz32"
    CARTESIAN_XYZ64 = "cartesian_xyz64"

    _FINGERPRINT_EXCLUSIONS = frozenset({
        "shader_program", "palette_tex", "tex", "fast_shader", "splat_shader",
        "wboit_splat_shader", "_fast_vbo", "_fast_vbo_count",
        "_render_h", "_render_w", "_splat_diag_done",
        "_geometry_revision", "_uploaded_geometry_revision",
        "_fast_vbo_stride", "_cartesian_render_anchor",
        "_cartesian_range_bounds", "_cartesian_intensity_bounds",
        "_cartesian_sample_step", "_cartesian_footprint_policy",
        "_spherical_sample_step",
        "_acquisition_azimuth_step_deg", "_acquisition_elevation_step_deg",
        "_manual_colormap_range",
        "_gl_share_group", "_gl_context_ids",
        "e57_import_measurements",
        "e57_acquisition_angle_provenance",
        "e57_color_provenance", "e57_original_point_rgb_present",
        "e57_source_path",
        "_storage",
    })

    """
    Sferyczna siatka danych (range image).

    Parametry
    ----------
    range_map : array_like, shape (H, W)
        Macierz zasięgów [jedn.]. NaN / <=0 oznacza punkt nieważny.
    azimuth_range : (float, float)
        Zakres azymutu [°]: (min, max). Domyślnie (0, 360).
    elevation_range : (float, float)
        Zakres elewacji [°]: (min, max). Domyślnie (-90, 90).
    intensity : array_like shape (H, W) or None
        Intensywność odbicia [0..1] — typowy kanał LiDAR. Opcjonalne.
    rgb : array_like shape (H, W, 3) uint8 or None
        Kolor z kamery RGB (po kalibracji z sensorem). Opcjonalne.
    origin : (float, float, float)
        Pozycja czujnika w przestrzeni świata. Domyślnie (0, 0, 0).
    parent : Object or None
    unit : str
        Jednostka zasięgu ('m', 'mm', ...).
    """

    def __init__(self,
                 range_map,
                 azimuth_range=(0.0, 360.0),
                 elevation_range=(-90.0, 90.0),
                 intensity=None,
                 rgb=None,
                 origin=(0.0, 0.0, 0.0),
                 parent=None,
                 unit="m",
                 az_per_col=None,
                 el_per_row=None,
                 validity=None,
                 row_index_offset=0,
                 column_index_offset=0,
                 local_coordinate_system="scan-local"):

        Object.__init__(self, parent)

        self._range = np.array(range_map, dtype=np.float32, order="C", copy=True)
        if self._range.ndim != 2:
            raise ValueError("range_map musi być macierzą 2D (H × W)")

        self._geometry_mode = (self.SEPARABLE_SPHERICAL
                               if az_per_col is not None or el_per_row is not None
                               else self.REGULAR_SPHERICAL)
        self._range.setflags(write=False)
        self._mask = self._make_spherical_validity(self._range, validity)
        self._source_record_mask = None

        self._azimuth_range = self._validated_angle_range(azimuth_range, "azimuth_range")
        self._elevation_range = self._validated_angle_range(
            elevation_range, "elevation_range")
        self._acquisition_origin = self._readonly_origin(origin, dtype=np.float32,
                                                         name="origin")
        self.unit            = unit
        self.row_index_offset = self._index_offset(row_index_offset, "row_index_offset")
        self.column_index_offset = self._index_offset(
            column_index_offset, "column_index_offset")
        self.local_coordinate_system = self._coordinate_system_name(
            local_coordinate_system)

        # Mapy kątowe (1D) — eliminują zniekształcenia przy rekonstrukcji sferycznej
        self._az_per_col = (self._readonly_array(az_per_col, dtype=np.float32,
                                                 shape=(self.w,), name="az_per_col")
                            if az_per_col is not None else None)
        self._el_per_row = (self._readonly_array(el_per_row, dtype=np.float32,
                                                 shape=(self.h,), name="el_per_row")
                            if el_per_row is not None else None)
        if self._az_per_col is not None:
            self._mask = self._readonly_array(
                self._mask & np.isfinite(self._az_per_col)[np.newaxis, :],
                dtype=np.bool_, name="validity")
        if self._el_per_row is not None:
            self._mask = self._readonly_array(
                self._mask & np.isfinite(self._el_per_row)[:, np.newaxis],
                dtype=np.bool_, name="validity")

        # Opcjonalne kanały dodatkowe
        self._initialize_display_and_attributes(intensity, rgb)
        self._initialize_render_state()

    @staticmethod
    def _readonly_array(value, *, dtype=None, shape=None, name="array"):
        """Return an owned C-order array that cannot be changed through its view."""
        array = np.array(value, dtype=dtype, order="C", copy=True, subok=False)
        if shape is not None and array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
        array.setflags(write=False)
        return array

    @classmethod
    def _readonly_origin(cls, value, *, dtype, name="acquisition_origin"):
        """Validate origin metadata fully before storing an immutable copy."""
        origin = np.asarray(value, dtype=dtype)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError(f"{name} must contain three finite coordinates")
        return cls._readonly_array(origin, dtype=dtype, shape=(3,), name=name)

    @staticmethod
    def _readonly_view(array):
        view = array.view()
        view.setflags(write=False)
        return view

    @staticmethod
    def _index_offset(value, name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        return int(value)

    @staticmethod
    def _coordinate_system_name(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("local_coordinate_system must be a non-empty string")
        return value.strip()

    @staticmethod
    def _validated_angle_range(value, name):
        """Normalize finite angular bounds used by regular spherical samples."""
        try:
            bounds = tuple(float(v) for v in value)
        except (TypeError, ValueError):
            raise TypeError(f"{name} must contain two finite numbers") from None
        if len(bounds) != 2 or not np.isfinite(bounds).all():
            raise ValueError(f"{name} must contain two finite numbers")
        return bounds

    @classmethod
    def _make_spherical_validity(cls, ranges, validity):
        finite = np.isfinite(ranges)
        if validity is None:
            valid = finite & (ranges > 0.0)
        else:
            supplied = np.asarray(validity)
            if supplied.dtype != np.bool_:
                raise TypeError("validity must be a boolean array")
            if supplied.shape != ranges.shape:
                raise ValueError("validity must have the same shape as range_map")
            valid = supplied & finite & (ranges >= 0.0)
        return cls._readonly_array(valid, dtype=np.bool_, name="validity")

    def _initialize_display_and_attributes(self, intensity, rgb):
        """Initialize existing per-cell display attributes without changing their meaning."""
        if intensity is not None:
            self._intensity = np.asarray(intensity, dtype=np.float32)
            if self._intensity.shape != self.shape:
                raise ValueError("intensity must have the same grid shape as geometry")
        else:
            self._intensity = None

        if rgb is not None:
            self._rgb = np.asarray(rgb, dtype=np.uint8)
            if self._rgb.ndim != 3 or self._rgb.shape[2] != 3:
                raise ValueError("rgb must have shape (H, W, 3)")
            rh, rw = self._rgb.shape[:2]
            if not ((rh, rw) == self.shape
                    or (rh, rw) == (self.h - 1, self.w - 1)):
                raise ValueError("rgb must match the grid or its between-point cells")
        else:
            self._rgb = None

        if self._rgb is not None:
            self.display_mode = DisplayMode.RGB
        elif self._intensity is not None:
            self.display_mode = DisplayMode.INTENSITY
        else:
            self.display_mode = DisplayMode.RANGE_COLOR
        self.uniform_color = [0.6, 0.6, 0.6]
        self._colormap_name = 'skala'
        self.vmin = None
        self.vmax = None
        self.splat_scale = 1.0

    def _initialize_render_state(self):
        """Initialize GL handles as viewer-owned, non-content state."""
        self._geometry_revision = 0
        self._uploaded_geometry_revision = -1
        self.shader_program = None
        self.tex = None
        self.palette_tex = None
        self._render_h = None
        self._render_w = None
        self.fast_shader = None
        self._fast_vbo = None
        self._fast_vbo_count = 0
        self._fast_vbo_stride = 8 * 4
        self._cartesian_render_anchor = np.zeros(3, dtype=np.float64)
        self._cartesian_range_bounds = None
        self._cartesian_intensity_bounds = None
        self._cartesian_sample_step = 1
        self._spherical_sample_step = 1
        self._cartesian_footprint_policy = None
        self._acquisition_azimuth_step_deg = None
        self._acquisition_elevation_step_deg = None
        self._manual_colormap_range = False
        self._gl_share_group = None
        self._gl_context_ids = set()
        self.splat_shader = None
        self.wboit_splat_shader = None

    def _after_deep_copy(self, clone):
        """Drop copied GL handles so the clone uploads within its own context."""
        clone._geometry_revision = 0
        clone._uploaded_geometry_revision = -1
        clone.shader_program = None
        clone.palette_tex = None
        clone.tex = None
        clone.fast_shader = None
        clone._fast_vbo = None
        clone._fast_vbo_count = 0
        clone._fast_vbo_stride = 8 * 4
        clone.splat_shader = None
        clone.wboit_splat_shader = None
        clone._gl_share_group = None
        clone._gl_context_ids = set()

    def _copy_attribute(self, name, value, memo):
        """Share immutable mapped arrays while copying resident scientific data."""
        if getattr(self, "_storage", None) is not None and name in {
                "_storage", "_xyz", "_mask", "_source_record_mask",
                "_intensity", "_rgb"}:
            memo[id(value)] = value
            return value
        return super()._copy_attribute(name, value, memo)

    def _require_mutable_storage(self, operation):
        if getattr(self, "_storage", None) is not None:
            raise NotImplementedError(
                f"{operation} is not supported for read-only disk-backed SphereGrid")

    def _mark_geometry_changed(self):
        """Invalidate geometry-derived CPU bounds and mark spherical GL data stale."""
        self._geometry_revision += 1
        self._reset_auto_colormap_range(force=True)
        self._cartesian_range_bounds = None
        self._cartesian_intensity_bounds = None
        self.invalidate_bb()

    def _mark_attributes_changed(self):
        """Invalidate VBO attributes and automatic color statistics."""
        self._geometry_revision += 1
        self._cartesian_range_bounds = None
        self._cartesian_intensity_bounds = None
        self._reset_auto_colormap_range()

    def _reset_auto_colormap_range(self, *, force=False):
        if force or not self._manual_colormap_range:
            self._vmin = self._vmax = None
            self._manual_colormap_range = False

    @property
    def vmin(self):
        return getattr(self, "_vmin", None)

    @vmin.setter
    def vmin(self, value):
        self._vmin = None if value is None else float(value)
        self._manual_colormap_range = self._vmin is not None and self._vmax is not None

    @property
    def vmax(self):
        return getattr(self, "_vmax", None)

    @vmax.setter
    def vmax(self, value):
        self._vmax = None if value is None else float(value)
        self._manual_colormap_range = self._vmin is not None and self._vmax is not None

    @staticmethod
    def _native_context_id(context):
        """Return a stable native Qt context ID despite wrapper recreation."""
        from PyQt5 import sip
        return int(sip.unwrapinstance(context))

    def _track_current_gl_context(self):
        """Validate SphereGrid's share-group ownership and remember its context."""
        from PyQt5.QtGui import QOpenGLContext
        context = QOpenGLContext.currentContext()
        if context is None or not context.isValid():
            return False
        share_group = context.shareGroup()
        if share_group is None:
            return False
        if self._gl_share_group is not None and share_group != self._gl_share_group:
            raise RuntimeError(
                "SphereGrid GPU resources cannot be used from a non-sharing OpenGL context")
        self._gl_share_group = share_group
        self._gl_context_ids.add(self._native_context_id(context))
        return True

    def _forget_context_resources(self, context_id):
        """Forget context tracking and rely on GL teardown to release dead groups."""
        context_id = int(context_id)
        if context_id not in self._gl_context_ids:
            return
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
                    # A destroyed Qt wrapper can remain in the share-group list
                    # during its teardown signal. Ignore that stale entry.
                    continue
        except (RuntimeError, AttributeError):
            remaining = []
        self._gl_context_ids.discard(context_id)
        if remaining:
            return
        # OpenGL owns final cleanup when the last context in this share group dies.
        self._clear_gl_handles()

    def _clear_gl_handles(self):
        """Clear stale native names without issuing GL calls in a dead context."""
        self.shader_program = None
        self.fast_shader = None
        self.splat_shader = None
        self.wboit_splat_shader = None
        self.palette_tex = None
        self.tex = None
        self._fast_vbo = None
        self._fast_vbo_count = 0
        self._fast_vbo_stride = 8 * 4
        self._uploaded_geometry_revision = -1
        self._gl_share_group = None
        self._gl_context_ids.clear()

    def release_gl_resources(self):
        """Delete SphereGrid's shareable GL resources from an owning group.

        Call with a live sharing context current. The regular scene-removal path
        uses the first viewer context that can release this grid's allocation.
        """
        from PyQt5.QtGui import QOpenGLContext
        context = QOpenGLContext.currentContext()
        if context is None or not context.isValid():
            return False
        current_group = context.shareGroup()
        if (self._gl_share_group is None or current_group is None
                or current_group != self._gl_share_group):
            return False
        if self._fast_vbo is not None:
            glDeleteBuffers(1, [self._fast_vbo])
        textures = [handle for handle in (self.tex, self.palette_tex) if handle]
        if textures:
            glDeleteTextures(len(textures), textures)
        for program in (self.shader_program, self.fast_shader,
                        self.splat_shader, self.wboit_splat_shader):
            if program:
                glDeleteProgram(program)
        self._clear_gl_handles()
        return True

    def _refresh_stale_gpu_geometry(self):
        """Refresh an existing GPU allocation after geometry mutation."""
        if ((self.tex is not None or self._fast_vbo is not None)
                and self._uploaded_geometry_revision != self._geometry_revision):
            self.upload_to_gpu()

    @classmethod
    def from_cartesian_xyz(cls, xyz, *, validity=None, row_index_offset=0,
                           column_index_offset=0, acquisition_origin=(0.0, 0.0, 0.0),
                           local_coordinate_system="scan-local", intensity=None,
                           rgb=None, source_record_mask=None, parent=None, unit="m"):
        """Create an organized scan from authoritative local Cartesian XYZ.

        ``xyz`` must be `(H, W, 3)` float32 or float64. One owned copy is
        retained, preserving its floating dtype. ``validity`` is an optional
        boolean `(H, W)` mask; non-finite coordinates are invalid regardless
        of that mask, while finite zero coordinates remain valid by default.
        Grid offsets map local array indices to source row/column indices.
        When ``source_record_mask`` is provided, validity is intersected with
        record presence and missing cells can never become valid source points.
        ``acquisition_origin`` is metadata and is not added to XYZ.
        """
        source = np.asarray(xyz)
        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("xyz must have shape (H, W, 3)")
        if source.dtype.kind != "f" or source.dtype.itemsize not in (4, 8):
            raise TypeError("xyz dtype must be float32 or float64")

        instance = cls.__new__(cls)
        Object.__init__(instance, parent)
        instance._geometry_mode = (cls.CARTESIAN_XYZ32 if source.dtype.itemsize == 4
                                  else cls.CARTESIAN_XYZ64)
        instance._xyz = cls._readonly_array(source, name="xyz")
        instance._range = None
        instance._az_per_col = None
        instance._el_per_row = None

        finite = np.empty(source.shape[:2], dtype=np.bool_)
        np.isfinite(instance._xyz[:, :, 0], out=finite)
        np.logical_and(finite, np.isfinite(instance._xyz[:, :, 1]), out=finite)
        np.logical_and(finite, np.isfinite(instance._xyz[:, :, 2]), out=finite)
        if validity is None:
            valid = finite
        else:
            supplied = np.asarray(validity)
            if supplied.dtype != np.bool_:
                raise TypeError("validity must be a boolean array")
            if supplied.shape != source.shape[:2]:
                raise ValueError("validity must have shape (H, W)")
            np.logical_and(finite, supplied, out=finite)
            valid = finite
        instance._mask = cls._readonly_array(valid, dtype=np.bool_, name="validity")
        if source_record_mask is not None:
            records = np.asarray(source_record_mask)
            if records.dtype != np.bool_:
                raise TypeError("source_record_mask must be a boolean array")
            if records.shape != source.shape[:2]:
                raise ValueError("source_record_mask must have shape (H, W)")
            instance._source_record_mask = cls._readonly_array(
                records, dtype=np.bool_, name="source_record_mask")
            instance._mask = cls._readonly_array(
                instance._mask & instance._source_record_mask,
                dtype=np.bool_, name="validity")
        else:
            instance._source_record_mask = None
        instance._acquisition_origin = cls._readonly_origin(
            acquisition_origin, dtype=np.float64)
        instance.unit = unit
        instance.row_index_offset = cls._index_offset(row_index_offset, "row_index_offset")
        instance.column_index_offset = cls._index_offset(
            column_index_offset, "column_index_offset")
        instance.local_coordinate_system = cls._coordinate_system_name(
            local_coordinate_system)
        instance._initialize_display_and_attributes(intensity, rgb)
        instance._initialize_render_state()
        return instance

    @classmethod
    def from_cartesian_npy(cls, directory, *, parent=None, unit=None):
        """Open an explicit read-only ``.npy`` organized Cartesian storage.

        Arrays remain memory-mapped and are not copied into resident NumPy
        storage. ``directory`` contains ``spheregrid-storage.json`` and the
        named C-contiguous NPY arrays. ``unit`` optionally asserts the stored
        unit; a mismatch is rejected. External backing files must not be
        changed, truncated, replaced, or removed while a grid or exported
        array view is alive. Read-only mapping prevents writes through this
        object, not writes by other processes. Directories opened here are
        externally owned and are never deleted.
        """
        from .cartesianStorage import CartesianGridStorage

        storage = CartesianGridStorage.open(directory, temporary=False)
        return cls._from_cartesian_storage(storage, parent=parent, unit=unit)

    @classmethod
    def _from_temporary_cartesian_npy(cls, directory, *, parent=None, unit=None):
        """Open an application-created directory and transfer cleanup ownership.

        Only use this for a newly created, exclusively owned temporary
        directory. Normal mapped-array lifetime rules govern its cleanup.
        """
        from .cartesianStorage import CartesianGridStorage

        storage = CartesianGridStorage.open(directory, temporary=True)
        return cls._from_cartesian_storage(storage, parent=parent, unit=unit)

    @classmethod
    def _from_cartesian_storage(cls, storage, *, parent=None, unit=None):
        arrays = storage.arrays
        metadata = storage.manifest.get("metadata", {})
        instance = cls.__new__(cls)
        Object.__init__(instance, parent)
        xyz = arrays["xyz"]
        instance._geometry_mode = (cls.CARTESIAN_XYZ32 if xyz.dtype == np.dtype("float32")
                                   else cls.CARTESIAN_XYZ64)
        instance._xyz = xyz
        instance._range = None
        instance._az_per_col = None
        instance._el_per_row = None
        instance._mask = arrays["validity"]
        instance._source_record_mask = arrays["source_record_mask"]
        instance._intensity = arrays["intensity"]
        instance._rgb = arrays["rgb"]
        instance._acquisition_origin = cls._readonly_origin(
            metadata.get("acquisition_origin", (0.0, 0.0, 0.0)), dtype=np.float64)
        stored_unit = metadata.get("unit", "m")
        if unit is not None and unit != stored_unit:
            raise ValueError(
                f"requested unit {unit!r} does not match stored unit {stored_unit!r}")
        instance.unit = stored_unit
        instance.row_index_offset = cls._index_offset(
            metadata.get("row_index_offset", 0), "row_index_offset")
        instance.column_index_offset = cls._index_offset(
            metadata.get("column_index_offset", 0), "column_index_offset")
        instance.local_coordinate_system = cls._coordinate_system_name(
            metadata.get("local_coordinate_system", "scan-local"))
        instance._storage = storage
        instance._initialize_display_and_attributes(None, None)
        instance._intensity = arrays["intensity"]
        instance._rgb = arrays["rgb"]
        if instance._rgb is not None:
            instance.display_mode = DisplayMode.RGB
        elif instance._intensity is not None:
            instance.display_mode = DisplayMode.INTENSITY
        instance._initialize_render_state()
        return instance

    @classmethod
    def create_cartesian_npy(cls, xyz, *, directory=None, validity=None,
                             source_record_mask=None, intensity=None, rgb=None,
                             acquisition_origin=(0.0, 0.0, 0.0),
                             row_index_offset=0, column_index_offset=0,
                             local_coordinate_system="scan-local", parent=None,
                             unit="m", temporary=False):
        """Write then map an explicit NPY copy of existing Cartesian arrays.

        Construction reads the existing input arrays in row blocks and may
        have a peak proportional to the already resident inputs; it is not a
        bounded or streaming importer. Omitted validity is derived in bounded
        blocks from finite XYZ and optional source-record presence. Temporary
        storage belongs to this constructor. Reopening its path through
        :meth:`from_cartesian_npy` creates an external, non-owning mapping and
        must not be used to extend temporary storage lifetime.
        """
        from .cartesianStorage import CartesianGridStorage

        if temporary and directory is not None:
            raise ValueError("temporary storage does not accept a caller-owned directory")
        source = np.asarray(xyz)
        if source.ndim != 3 or source.shape[2] != 3 or source.dtype not in (
                np.dtype("float32"), np.dtype("float64")):
            raise ValueError("xyz must be (H, W, 3) float32 or float64")
        shape = source.shape[:2]
        if source_record_mask is not None:
            records = np.asarray(source_record_mask)
            if records.dtype != np.bool_ or records.shape != shape:
                raise ValueError("source_record_mask must be boolean and match the grid")
        else:
            records = None
        valid = None if validity is None else np.asarray(validity)
        if valid is not None and (valid.dtype != np.bool_ or valid.shape != shape):
            raise ValueError("validity must be boolean and match the grid")
        origin = cls._readonly_origin(acquisition_origin, dtype=np.float64)
        metadata = {"acquisition_origin": origin.tolist(),
                    "unit": unit,
                    "row_index_offset": cls._index_offset(row_index_offset, "row_index_offset"),
                    "column_index_offset": cls._index_offset(column_index_offset, "column_index_offset"),
                    "local_coordinate_system": cls._coordinate_system_name(local_coordinate_system)}
        storage = CartesianGridStorage.create(
            directory, xyz=source, validity=valid, source_record_mask=records,
            intensity=intensity, rgb=rgb, metadata=metadata, temporary=temporary)
        return cls._from_cartesian_storage(storage, parent=parent, unit=unit)

    # ------------------------------------------------------------------
    # Właściwości geometryczne
    # ------------------------------------------------------------------

    @property
    def shape(self):
        """(H, W) — liczba wierszy (elewacja) × kolumn (azymut)."""
        if self._geometry_mode in (self.CARTESIAN_XYZ32, self.CARTESIAN_XYZ64):
            return self._xyz.shape[:2]
        return self._range.shape

    @property
    def h(self):
        return self.shape[0]

    @property
    def w(self):
        return self.shape[1]

    @property
    def geometry_mode(self):
        """Return the authoritative storage mode as a stable string."""
        return self._geometry_mode

    @property
    def is_cartesian(self):
        """Whether this grid stores authoritative Cartesian XYZ samples."""
        return self._geometry_mode in (self.CARTESIAN_XYZ32, self.CARTESIAN_XYZ64)

    @property
    def azimuth_range(self):
        """Finite regular-grid azimuth bounds in degrees."""
        return self._azimuth_range

    @azimuth_range.setter
    def azimuth_range(self, value):
        bounds = self._validated_angle_range(value, "azimuth_range")
        if bounds != getattr(self, "_azimuth_range", None):
            self._azimuth_range = bounds
            if hasattr(self, "_geometry_revision"):
                self._mark_geometry_changed()

    @property
    def elevation_range(self):
        """Finite regular-grid elevation bounds in degrees."""
        return self._elevation_range

    @elevation_range.setter
    def elevation_range(self, value):
        bounds = self._validated_angle_range(value, "elevation_range")
        if bounds != getattr(self, "_elevation_range", None):
            self._elevation_range = bounds
            if hasattr(self, "_geometry_revision"):
                self._mark_geometry_changed()

    @property
    def row_index_offset(self):
        """Original source row corresponding to local grid row zero."""
        return self._row_index_offset

    @row_index_offset.setter
    def row_index_offset(self, value):
        self._row_index_offset = self._index_offset(value, "row_index_offset")

    @property
    def column_index_offset(self):
        """Original source column corresponding to local grid column zero."""
        return self._column_index_offset

    @column_index_offset.setter
    def column_index_offset(self, value):
        self._column_index_offset = self._index_offset(value, "column_index_offset")

    @property
    def cartesian_xyz(self):
        """Read-only view of authoritative XYZ; unavailable for spherical modes."""
        self._require_cartesian("cartesian_xyz")
        return self._readonly_view(self._xyz)

    @property
    def source_record_mask(self):
        """Read-only mask distinguishing imported E57 records from empty cells.

        ``None`` means the grid was not populated from a record-preserving E57
        import. When present, false cells are absent source records; true but
        invalid cells represent explicit invalid source records.
        """
        value = getattr(self, "_source_record_mask", None)
        return None if value is None else self._readonly_view(value)

    @property
    def acquisition_origin(self):
        """Read-only acquisition-origin metadata in this scan's local frame."""
        return self._readonly_view(self._acquisition_origin)

    @acquisition_origin.setter
    def acquisition_origin(self, value):
        self.set_acquisition_origin(value)

    @property
    def origin(self):
        """Compatibility alias for acquisition origin.

        Spherical geometry adds this offset during reconstruction. Cartesian
        XYZ is already in its local frame, so its points are never shifted.
        """
        return self._readonly_view(self._acquisition_origin)

    @origin.setter
    def origin(self, value):
        self.set_acquisition_origin(value)

    def set_acquisition_origin(self, value):
        """Replace acquisition-origin metadata and invalidate cached bounds."""
        self._require_mutable_storage("set_acquisition_origin")
        dtype = np.dtype(np.float64) if self.is_cartesian else np.dtype(np.float32)
        origin = self._readonly_origin(value, dtype=dtype)
        self._acquisition_origin = origin
        self._mark_geometry_changed()

    @property
    def range_map(self):
        """Read-only spherical ranges; Cartesian mode has no stored range map."""
        self._require_spherical("range_map")
        return self._readonly_view(self._range)

    @range_map.setter
    def range_map(self, value):
        self._require_spherical("range_map assignment")
        new_range = self._readonly_array(value, dtype=np.float32, name="range_map")
        if new_range.ndim != 2 or new_range.shape != self.shape:
            raise ValueError("replacement range_map must keep the existing 2D grid shape")
        self._range = new_range
        self._mask = self._make_spherical_validity(self._range, None)
        if self._az_per_col is not None:
            self._mask = self._readonly_array(
                self._mask & np.isfinite(self._az_per_col)[np.newaxis, :], dtype=np.bool_)
        if self._el_per_row is not None:
            self._mask = self._readonly_array(
                self._mask & np.isfinite(self._el_per_row)[:, np.newaxis], dtype=np.bool_)
        self._mark_geometry_changed()

    @property
    def mask(self):
        """Read-only geometry-validity mask, independent of range positivity in XYZ mode."""
        return self._readonly_view(self._mask)

    @property
    def validity(self):
        """Read-only `(H, W)` geometry-validity mask."""
        return self._readonly_view(self._mask)

    def set_geometry_validity(self, validity):
        """Replace validity, constrained by finite geometry and source presence."""
        self._require_mutable_storage("set_geometry_validity")
        supplied = np.asarray(validity)
        if supplied.dtype != np.bool_:
            raise TypeError("validity must be a boolean array")
        if supplied.shape != self.shape:
            raise ValueError("validity must match the geometry grid shape")
        if self.is_cartesian:
            finite = np.empty(self.shape, dtype=np.bool_)
            np.isfinite(self._xyz[:, :, 0], out=finite)
            np.logical_and(finite, np.isfinite(self._xyz[:, :, 1]), out=finite)
            np.logical_and(finite, np.isfinite(self._xyz[:, :, 2]), out=finite)
            np.logical_and(finite, supplied, out=finite)
            if self._source_record_mask is not None:
                np.logical_and(finite, self._source_record_mask, out=finite)
            new_validity = finite
        else:
            new_validity = np.asarray(
                supplied & np.isfinite(self._range) & (self._range >= 0.0),
                dtype=np.bool_)
            if self._az_per_col is not None:
                np.logical_and(new_validity, np.isfinite(self._az_per_col)[None, :],
                               out=new_validity)
            if self._el_per_row is not None:
                np.logical_and(new_validity, np.isfinite(self._el_per_row)[:, None],
                               out=new_validity)
        self._mask = self._readonly_array(new_validity, dtype=np.bool_, name="validity")
        self._mark_geometry_changed()

    def get_validity_at_indices(self, rows, columns):
        """Return validity for broadcastable grid-local integer indices."""
        rows, columns = self._validated_index_arrays(rows, columns)
        return self._mask[rows, columns]

    def get_source_record_presence_at_indices(self, rows, columns):
        """Return source-record presence, or ``None`` when it is unknown."""
        rows, columns = self._validated_index_arrays(rows, columns)
        if self._source_record_mask is None:
            return None
        return self._source_record_mask[rows, columns]

    def _validated_index_arrays(self, rows, columns):
        rows, columns = np.broadcast_arrays(np.asarray(rows), np.asarray(columns))
        for value in (rows, columns):
            if (not np.issubdtype(value.dtype, np.integer)
                    or np.issubdtype(value.dtype, np.bool_)):
                raise TypeError("row and column indices must be integers")
        if (np.any(rows < 0) or np.any(rows >= self.h)
                or np.any(columns < 0) or np.any(columns >= self.w)):
            raise IndexError("grid-local row or column is out of bounds")
        return rows, columns

    def _indexed_optional_attribute(self, values, rows, columns):
        rows, columns = self._validated_index_arrays(rows, columns)
        if values is None:
            return None
        return values[rows, columns]

    def get_intensity_at_indices(self, rows, columns):
        """Read intensity values at grid-local indices without a full copy."""
        return self._indexed_optional_attribute(self._intensity, rows, columns)

    def get_rgb_at_indices(self, rows, columns):
        """Read or interpolate RGB values at grid-local indices without a full copy."""
        rows, columns = self._validated_index_arrays(rows, columns)
        if self._rgb is None:
            return None
        if self._rgb.shape[:2] == self.shape:
            return self._rgb[rows, columns]
        if self._rgb.shape[:2] != (self.h - 1, self.w - 1):
            raise ValueError("RGB dimensions no longer match the organized grid")
        if self.h < 2 or self.w < 2:
            return np.zeros(rows.shape + (3,), dtype=np.float32)
        rows0 = np.clip(rows - 1, 0, self.h - 2)
        rows1 = np.clip(rows, 0, self.h - 2)
        columns0 = np.clip(columns - 1, 0, self.w - 2)
        columns1 = np.clip(columns, 0, self.w - 2)
        return (self._rgb[rows0, columns0].astype(np.float32)
                + self._rgb[rows0, columns1].astype(np.float32)
                + self._rgb[rows1, columns0].astype(np.float32)
                + self._rgb[rows1, columns1].astype(np.float32)) * 0.25

    def replace_cartesian_geometry(self, xyz, *, validity=None):
        """Replace Cartesian samples without changing source-record presence."""
        self._require_mutable_storage("replace_cartesian_geometry")
        self._require_cartesian("replace_cartesian_geometry")
        source = np.asarray(xyz)
        if source.shape != self.shape + (3,):
            raise ValueError("replacement xyz must keep the existing (H, W, 3) shape")
        if source.dtype.kind != "f" or source.dtype.itemsize not in (4, 8):
            raise TypeError("xyz dtype must be float32 or float64")
        new_xyz = self._readonly_array(source, name="xyz")
        finite = np.empty(self.shape, dtype=np.bool_)
        np.isfinite(new_xyz[:, :, 0], out=finite)
        np.logical_and(finite, np.isfinite(new_xyz[:, :, 1]), out=finite)
        np.logical_and(finite, np.isfinite(new_xyz[:, :, 2]), out=finite)
        if validity is not None:
            supplied = np.asarray(validity)
            if supplied.dtype != np.bool_ or supplied.shape != self.shape:
                raise ValueError("validity must be a boolean array matching the grid shape")
            np.logical_and(finite, supplied, out=finite)
        else:
            np.logical_and(finite, self._mask, out=finite)
        if self._source_record_mask is not None:
            np.logical_and(finite, self._source_record_mask, out=finite)
        self._xyz = new_xyz
        self._geometry_mode = (self.CARTESIAN_XYZ32 if source.dtype.itemsize == 4
                               else self.CARTESIAN_XYZ64)
        self._mask = self._readonly_array(finite, dtype=np.bool_, name="validity")
        self._mark_geometry_changed()

    def _require_cartesian(self, operation):
        if not self.is_cartesian:
            raise TypeError(f"{operation} requires an organized Cartesian SphereGrid")

    def _require_spherical(self, operation):
        if self.is_cartesian:
            raise NotImplementedError(
                f"{operation} is not implemented for Cartesian SphereGrid geometry")

    def _geometry_xyz_at_indices(self, rows, columns):
        """Return geometry at matching grid-local index arrays."""
        rows, columns = self._validated_index_arrays(rows, columns)
        if (np.any(rows < 0) or np.any(rows >= self.h)
                or np.any(columns < 0) or np.any(columns >= self.w)):
            raise IndexError("grid-local row or column is out of bounds")
        if self.is_cartesian:
            return self._xyz[rows, columns]

        ranges = self._range[rows, columns]
        if self._az_per_col is None:
            azimuth = (self.azimuth_range[0]
                       + (columns.astype(np.float32) + 0.5)
                       * (self.azimuth_range[1] - self.azimuth_range[0]) / self.w)
        else:
            azimuth = self._az_per_col[columns]
        if self._el_per_row is None:
            elevation = (self.elevation_range[0]
                         + (rows.astype(np.float32) + 0.5)
                         * (self.elevation_range[1] - self.elevation_range[0]) / self.h)
        else:
            elevation = self._el_per_row[rows]
        azimuth = np.deg2rad(azimuth)
        elevation = np.deg2rad(elevation)
        cos_elevation = np.cos(elevation)
        coordinates = np.stack((
            ranges * cos_elevation * np.cos(azimuth) + self._acquisition_origin[0],
            ranges * cos_elevation * np.sin(azimuth) + self._acquisition_origin[1],
            ranges * np.sin(elevation) + self._acquisition_origin[2],
        ), axis=-1)
        return coordinates.astype(np.float32, copy=False)

    def get_xyz(self, row, column):
        """Return one cell's XYZ without filtering by validity.

        Row and column are grid-local array indices. Use :meth:`is_valid` and
        :meth:`get_grid_indices` to inspect validity and source correspondence.
        Cartesian mode returns the authoritative dtype and values unchanged.
        """
        row = self._index_offset(row, "row")
        column = self._index_offset(column, "column")
        if row < 0 or row >= self.h or column < 0 or column >= self.w:
            raise IndexError("grid-local row or column is out of bounds")
        if self.is_cartesian:
            return self._xyz[row, column]
        result = self._geometry_xyz_at_indices(np.asarray(row), np.asarray(column))
        result.setflags(write=False)
        return result

    def get_xyz_at_indices(self, rows, columns):
        """Return XYZ for broadcastable grid-local row and column arrays.

        Cartesian reads preserve the authoritative dtype. Spherical reads are
        derived float32 coordinates. The returned array is read-only and has
        shape ``broadcast(rows, columns).shape + (3,)``.
        """
        rows, columns = self._validated_index_arrays(rows, columns)
        result = self._geometry_xyz_at_indices(rows, columns)
        result.setflags(write=False)
        return result

    def is_valid(self, row, column):
        """Return geometry validity for one grid-local cell."""
        row = self._index_offset(row, "row")
        column = self._index_offset(column, "column")
        if row < 0 or row >= self.h or column < 0 or column >= self.w:
            raise IndexError("grid-local row or column is out of bounds")
        return bool(self._mask[row, column])

    def get_grid_indices(self, row, column):
        """Map grid-local indices to the original source row and column."""
        row = self._index_offset(row, "row")
        column = self._index_offset(column, "column")
        if row < 0 or row >= self.h or column < 0 or column >= self.w:
            raise IndexError("grid-local row or column is out of bounds")
        return row + self.row_index_offset, column + self.column_index_offset

    def get_range(self, row, column):
        """Return stored spherical range or distance from Cartesian XYZ to origin."""
        row = self._index_offset(row, "row")
        column = self._index_offset(column, "column")
        if row < 0 or row >= self.h or column < 0 or column >= self.w:
            raise IndexError("grid-local row or column is out of bounds")
        if not self.is_cartesian:
            return self._range[row, column]
        delta = self._xyz[row, column].astype(np.float64) - self._acquisition_origin
        return float(np.hypot(np.hypot(delta[0], delta[1]), delta[2]))

    def iter_xyz_blocks(self, block_size=65536):
        """Yield `(source_rows, source_columns, xyz, validity)` bounded blocks.

        Every grid cell is yielded, including invalid cells. Cartesian XYZ
        blocks are read-only views with the authoritative dtype; spherical
        blocks are derived in float32 from their stored angles or regular cell
        centers. The row/column arrays contain original source indices.
        """
        if isinstance(block_size, (bool, np.bool_)) or not isinstance(
                block_size, (int, np.integer)) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        cell_count = self.h * self.w
        xyz_flat = self._xyz.reshape((-1, 3)) if self.is_cartesian else None
        validity_flat = self._mask.reshape(-1)
        for start in range(0, cell_count, int(block_size)):
            stop = min(start + int(block_size), cell_count)
            flat_indices = np.arange(start, stop, dtype=np.int64)
            rows, columns = np.divmod(flat_indices, self.w)
            if self.is_cartesian:
                points = xyz_flat[start:stop]
            else:
                points = self._geometry_xyz_at_indices(rows, columns)
                points.setflags(write=False)
            source_rows = rows + self.row_index_offset
            source_columns = columns + self.column_index_offset
            source_rows.setflags(write=False)
            source_columns.setflags(write=False)
            yield (source_rows, source_columns, points,
                   validity_flat[start:stop])

    @property
    def intensity(self):
        return self._intensity

    @intensity.setter
    def intensity(self, value):
        self._require_mutable_storage("intensity replacement")
        new_value = np.asarray(value, dtype=np.float32) if value is not None else None
        if new_value is not None and new_value.shape != self.shape:
            raise ValueError("intensity must have the same grid shape as geometry")
        self._intensity = new_value
        if hasattr(self, "_geometry_revision"):
            self._mark_attributes_changed()

    @property
    def rgb(self):
        return self._rgb

    @rgb.setter
    def rgb(self, value):
        self._require_mutable_storage("RGB replacement")
        new_value = np.asarray(value, dtype=np.uint8) if value is not None else None
        if new_value is not None and (
                new_value.ndim != 3 or new_value.shape[2] != 3
                or not (new_value.shape[:2] == self.shape
                        or new_value.shape[:2] == (self.h - 1, self.w - 1))):
            raise ValueError("rgb must match the grid or its between-point cells")
        self._rgb = new_value
        if hasattr(self, "_geometry_revision"):
            self._mark_attributes_changed()

    def mark_attributes_changed(self):
        """Notify the renderer after mutating writable intensity/RGB arrays in place.

        Attribute getters retain their existing writable-array behavior for
        compatibility. Replacing an array through its setter invalidates render
        data automatically; in-place edits require this explicit notification.
        """
        self._require_mutable_storage("mark_attributes_changed")
        self._mark_attributes_changed()

    # ------------------------------------------------------------------
    # Kroki kątowe (computed)
    # ------------------------------------------------------------------

    @property
    def d_azimuth(self):
        """Krok kątowy jednej kolumny [°]."""
        self._require_spherical("d_azimuth")
        if self.w == 0:
            return 0.0
        return (self.azimuth_range[1] - self.azimuth_range[0]) / self.w

    @property
    def d_elevation(self):
        """Krok kątowy jednego wiersza [°]."""
        self._require_spherical("d_elevation")
        if self.h == 0:
            return 0.0
        return (self.elevation_range[1] - self.elevation_range[0]) / self.h

    # ------------------------------------------------------------------
    # Fabryki
    # ------------------------------------------------------------------

    @classmethod
    def from_point_cloud(cls, pc, azimuth_range=(0.0, 360.0), elevation_range=(-90.0, 90.0),
                         width=360, height=180, origin=(0, 0, 0), parent=None, unit="m"):
        """
        Utwórz SphereGrid przez rzutowanie chmury punktów na siatkę sferyczną.

        pc : PointCloud
        width, height : rozdzielczość siatki (kolumny × wiersze)
        """
        pts = pc.m_vertices - np.asarray(origin, dtype=np.float32)

        r   = np.linalg.norm(pts, axis=1)
        az  = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))   # −180..+180
        el  = np.degrees(np.arcsin(np.clip(pts[:, 2] / np.where(r > 0, r, 1), -1, 1)))

        # Normalizuj azymut do zakresu azimuth_range
        az = az % 360.0
        az_min, az_max = azimuth_range
        el_min, el_max = elevation_range

        range_map = np.full((height, width), np.nan, dtype=np.float32)

        j_idx = ((az - az_min) / (az_max - az_min) * width).astype(int)
        i_idx = ((el - el_min) / (el_max - el_min) * height).astype(int)

        valid = (j_idx >= 0) & (j_idx < width) & (i_idx >= 0) & (i_idx < height) & (r > 0)

        # Dla punktów trafniętych do tego samego piksela zostawiamy bliższy
        for k in np.where(valid)[0]:
            ii, jj = i_idx[k], j_idx[k]
            if np.isnan(range_map[ii, jj]) or r[k] < range_map[ii, jj]:
                range_map[ii, jj] = r[k]

        intens = None
        if pc.m_vcolors.shape[0] == pc.m_vertices.shape[0]:
            intens_full = pc.m_vcolors[:, :3].mean(axis=1).astype(np.float32) / 255.0
            intens_map  = np.full((height, width), 0.0, dtype=np.float32)
            for k in np.where(valid)[0]:
                intens_map[i_idx[k], j_idx[k]] = intens_full[k]
            intens = intens_map

        return cls(range_map, azimuth_range=azimuth_range, elevation_range=elevation_range,
                   intensity=intens, origin=origin, parent=parent, unit=unit)

    # ------------------------------------------------------------------
    # Konwersja do PointCloud
    # ------------------------------------------------------------------

    def to_point_cloud(self):
        """Convert valid samples to a PointCloud in the same local coordinates."""
        from .pointCloud import PointCloud

        point_dtype = self._xyz.dtype if self.is_cartesian else np.dtype(np.float32)
        points = np.empty((int(np.count_nonzero(self._mask)), 3), dtype=point_dtype)
        cursor = 0
        for _source_rows, _source_columns, block_xyz, block_validity in self.iter_xyz_blocks():
            selected = block_xyz[block_validity]
            points[cursor:cursor + len(selected)] = selected
            cursor += len(selected)

        pc = PointCloud()
        pc.m_vertices = points

        # Kolory: preferuj RGB → intensywność → brak
        if self._rgb is not None:
            if self._rgb.shape[:2] != self.shape:
                raise NotImplementedError(
                    "between-point RGB conversion is not supported by to_point_cloud")
            rgb_valid = self._rgb[self._mask]
            pc.m_vcolors = np.column_stack([
                rgb_valid,
                np.full(len(rgb_valid), 255, dtype=np.uint8)
            ])
        elif self._intensity is not None:
            c = (np.clip(self._intensity[self._mask], 0.0, 1.0) * 255).astype(np.uint8)
            pc.m_vcolors = np.column_stack([c, c, c, np.full_like(c, 255)])

        return pc

    # ------------------------------------------------------------------
    # Colormap
    # ------------------------------------------------------------------

    def get_colormap_range(self):
        """Zwraca (vmin, vmax) dla aktualnego kanalu koloru."""
        # Dla SPLAT uzyj trybu koloru splatu, nie samego SPLAT
        effective = self.display_mode
        if effective == DisplayMode.SPLAT:
            effective = self._splat_color_mode

        if self.is_cartesian:
            if effective == DisplayMode.UNCERTAINTY:
                raise NotImplementedError(
                    "UNCERTAINTY coloring requires a spherical angular sampling model")
            channel = ("intensity" if effective == DisplayMode.INTENSITY
                       and self._intensity is not None else "range")
            if self._manual_colormap_range:
                return self.vmin, self.vmax
            bounds = self._get_cartesian_color_bounds(channel)
            self._vmin, self._vmax = bounds
            return self.vmin, self.vmax

        self._require_spherical("get_colormap_range")

        if effective == DisplayMode.UNCERTAINTY:
            # sigma_lateral = range * d_theta_rad — obliczane zawsze swiezo
            ang = float(np.deg2rad(max(abs(self.d_azimuth), abs(self.d_elevation))))
            valid_r = self._range[self._mask]
            if len(valid_r):
                return float(np.min(valid_r) * ang), float(np.max(valid_r) * ang)
            return 0.0, 1.0

        if self.vmin is None or self.vmax is None:
            if effective == DisplayMode.INTENSITY and self._intensity is not None:
                data = self._intensity[self._mask]
            else:
                data = self._range[self._mask]
            if len(data):
                self.vmin = float(np.min(data))
                self.vmax = float(np.max(data))
            else:
                self.vmin, self.vmax = 0.0, 1.0
        return self.vmin, self.vmax

    def _get_cartesian_color_bounds(self, channel):
        """Compute global automatic color bounds in bounded authoritative blocks."""
        cache_name = ("_cartesian_intensity_bounds" if channel == "intensity"
                      else "_cartesian_range_bounds")
        cached = getattr(self, cache_name)
        if cached is not None:
            return cached
        if channel == "intensity" and self._intensity is None:
            channel = "range"
            cache_name = "_cartesian_range_bounds"
            cached = self._cartesian_range_bounds
            if cached is not None:
                return cached

        minimum, maximum = np.inf, -np.inf
        for rows, columns in self._iter_cartesian_selected_indices(
                stride=1, valid_only=True):
            if channel == "intensity":
                intensity = self.get_intensity_at_indices(rows, columns)
                finite = np.isfinite(intensity)
                if finite.any():
                    minimum = min(minimum, float(np.min(intensity[finite])))
                    maximum = max(maximum, float(np.max(intensity[finite])))
                continue
            points = self.get_xyz_at_indices(rows, columns)
            dx = np.subtract(points[:, 0], self._acquisition_origin[0],
                             dtype=np.float64)
            dy = np.subtract(points[:, 1], self._acquisition_origin[1],
                             dtype=np.float64)
            dz = np.subtract(points[:, 2], self._acquisition_origin[2],
                             dtype=np.float64)
            values = np.hypot(np.hypot(dx, dy), dz)
            if values.size:
                minimum = min(minimum, float(np.min(values)))
                maximum = max(maximum, float(np.max(values)))

        bounds = ((float(minimum), float(maximum)) if np.isfinite(minimum)
                  else (0.0, 1.0))
        setattr(self, cache_name, bounds)
        return bounds

    def set_colormap(self, name):
        """Ustaw colormapę (np. 'jet', 'skala', 'gray', ...)."""
        self._colormap_name = name
        if self.palette_tex is not None:
            self.upload_palette_to_gpu()

    # ------------------------------------------------------------------
    # OpenGL - inicjalizacja i rendering
    # ------------------------------------------------------------------

    def _build_texture_data(self):
        """Pakuje (range, intensity, 0, mask) → RGBA32F (rH × rW × 4).

        Jeśli siatka ma ponad _GPU_MAX_PIXELS pikseli, jest próbkowana co
        `step` wierszy/kolumn tak, by zmieścić się w limicie VRAM.
        Ustala self._render_h / self._render_w używane przez renderSelf().
        """
        self._require_spherical("texture rendering")
        H, W = self._range.shape
        step = 1
        if H * W > _GPU_MAX_PIXELS:
            import math
            step = max(2, math.ceil(math.sqrt(H * W / _GPU_MAX_PIXELS)))
            print(f"SphereGrid: siatka {W}×{H} ({H*W//1_000_000}M px) "
                  f"→ próbkowanie co {step} (GPU limit {_GPU_MAX_PIXELS//1_000_000}M px)")

        rng = self._range[::step, ::step]
        msk = self._mask [::step, ::step]
        rH, rW = rng.shape
        self._render_h = rH
        self._render_w = rW

        data = np.zeros((rH, rW, 4), dtype=np.float32)
        data[:, :, 0] = rng
        if self._intensity is not None:
            data[:, :, 1] = self._intensity[::step, ::step]
        data[:, :, 3] = msk.astype(np.float32)
        return data

    def upload_to_gpu(self):
        """Tworzy / aktualizuje teksturę RGBA32F w GPU."""
        self._track_current_gl_context()
        if not self.is_cartesian:
            print(f"  [SphereGrid.upload_to_gpu] {self.w}\u00d7{self.h}...", flush=True)
            data = self._build_texture_data()
            H, W = data.shape[:2]
            print(f"  [SphereGrid.upload_to_gpu] tekstura GPU: {W}\u00d7{H} ({W*H*16//1024//1024} MB)", flush=True)

            if self.tex is None:
                self.tex = glGenTextures(1)

            glBindTexture(GL_TEXTURE_2D, self.tex)
            texture_started = time.perf_counter() if _perf_logger.isEnabledFor(logging.DEBUG) else None
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F,
                         W, H, 0,
                         GL_RGBA, GL_FLOAT, data)
            if texture_started is not None:
                from .performance import object_operation_id, log_event
                operation_id = object_operation_id(self)
                if operation_id:
                    log_event(operation_id, "TEXTURE_UPLOAD_CALL_COMPLETE",
                              logical_bytes=int(data.nbytes),
                              upload_call_seconds=time.perf_counter() - texture_started,
                              completion_semantics="CPU OpenGL call returned")
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glBindTexture(GL_TEXTURE_2D, 0)
            print(f"  [SphereGrid.upload_to_gpu] tekstura OK", flush=True)

        # --- Pre-baked VBO (tylko ważne punkty, szybkie renderowanie) ---
        perf_enabled = _perf_logger.isEnabledFor(logging.DEBUG)
        prepare_started = time.perf_counter() if perf_enabled else None
        vbo_data = self._bake_vbo()
        n_pts = len(vbo_data)
        operation_id = None
        if perf_enabled:
            from .performance import object_operation_id
            operation_id = object_operation_id(self)
        if perf_enabled and operation_id:
            from .performance import log_event
            log_event(operation_id, "VBO_READY", grid_shape=self.shape,
                      coordinate_dtype=(self.cartesian_xyz.dtype.name if self.is_cartesian
                                        else self._range.dtype.name),
                      selected_point_count=n_pts,
                      render_stride=getattr(self, "_cartesian_sample_step", 1),
                      storage_representation=("disk-backed" if getattr(self, "_storage", None) is not None else "resident")
                      if self.is_cartesian else "spherical",
                      source_record_count=getattr(self, "e57_import_measurements", {}).get(
                          "source_record_count"),
                      valid_record_count=getattr(self, "e57_import_measurements", {}).get(
                          "source_valid_count"),
                      rgb_channel_available=self._rgb is not None,
                      rgb_logical_bytes=0 if self._rgb is None else int(self._rgb.nbytes),
                      rgb_attribute_offset_bytes=24 if self.is_cartesian else 20,
                      vbo_logical_bytes=int(vbo_data.nbytes),
                      requested_display_mode=self.display_mode.name,
                      cpu_prepare_seconds=time.perf_counter() - prepare_started)
        print(f"  [SphereGrid.upload_to_gpu] VBO: {n_pts:,} punktów", flush=True)
        if self._fast_vbo is None:
            self._fast_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self._fast_vbo)
        upload_started = time.perf_counter() if perf_enabled else None
        glBufferData(GL_ARRAY_BUFFER, vbo_data.nbytes, vbo_data, GL_STATIC_DRAW)
        if perf_enabled and operation_id:
            from .performance import log_event
            log_event(operation_id, "GPU_UPLOAD_CALL_COMPLETE",
                      upload_call_seconds=time.perf_counter() - upload_started,
                      vbo_logical_bytes=int(vbo_data.nbytes),
                      completion_semantics="CPU OpenGL call returned; GPU transfer completion is not measured")
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        self._fast_vbo_count = n_pts
        self._fast_vbo_stride = int(vbo_data.strides[0]) if n_pts else (
            9 * 4 if self.is_cartesian else 8 * 4)
        self._uploaded_geometry_revision = self._geometry_revision
        print(f"  [SphereGrid.upload_to_gpu] VBO OK", flush=True)

    def upload_palette_to_gpu(self):
        """Tworzy / aktualizuje 256×1 teksturę RGB z aktualną paletą."""
        colors = make_colormap(self._colormap_name)   # (256, 3) float32
        rgba = np.concatenate(
            [colors, np.ones((len(colors), 1), dtype=np.float32)], axis=1
        )
        if self.palette_tex is None:
            self.palette_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.palette_tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F,
                     len(colors), 1, 0,
                     GL_RGBA, GL_FLOAT, rgba)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)

    def _bake_vbo(self):
        """Pre-compute XYZ+value buffer dla ważnych komórek siatki.
        Korzysta z map kątowych (az_per_col, el_per_row) jeśli dostępne,
        co eliminuje zniekształcenia wynikające z liniowej interpolacji kątów.
        Zwraca tablicę float32 (N, 5): x, y, z, range, intensity."""
        if self.is_cartesian:
            return self._bake_cartesian_vbo()
        import math
        H, W = self.shape
        self._cartesian_render_anchor = np.zeros(3, dtype=np.float64)
        self._cartesian_range_bounds = None
        self._cartesian_intensity_bounds = None
        self._cartesian_footprint_policy = None
        step = 1
        if H * W > _GPU_MAX_PIXELS:
            step = max(2, math.ceil(math.sqrt(H * W / _GPU_MAX_PIXELS)))
        self._spherical_sample_step = step

        rng = self._range[::step, ::step]
        msk = self._mask[::step, ::step]
        rH, rW = rng.shape
        msk_f = msk.ravel()
        valid_count = int(np.count_nonzero(msk_f))
        r = rng.ravel()[msk_f].astype(np.float32)
        xyz = np.empty((valid_count, 3), dtype=np.float32)
        valid_cursor = 0
        flat_mask = msk_f
        for start in range(0, flat_mask.size, 65536):
            stop = min(start + 65536, flat_mask.size)
            selected = np.flatnonzero(flat_mask[start:stop]) + start
            if not len(selected):
                continue
            rows, columns = np.divmod(selected, rW)
            block_xyz = self._geometry_xyz_at_indices(
                rows * step, columns * step)
            xyz[valid_cursor:valid_cursor + len(selected)] = block_xyz
            valid_cursor += len(selected)
        x, y, z = xyz.T

        if self._intensity is not None:
            intens = self._intensity[::step, ::step].ravel()[msk_f].astype(np.float32)
        else:
            intens = np.zeros(len(r), dtype=np.float32)

        # RGB (0.0-1.0) — trafia do VBO jako atrybuty wierzchołka
        if self._rgb is not None:
            H_full, W_full = self._range.shape
            rh_t, rw_t = self._rgb.shape[:2]
            between_pts = (rh_t == H_full - 1 and rw_t == W_full - 1)

            if between_pts:
                # Tekstura leży między punktami pomiaru: piksel [i,j] → środek między
                # skanem (i,j) a (i+1,j+1). Biliniarne dostępowanie z offset 0.5:
                # dla punktu skanu [si*step, sj*step] interpolujemy między
                # wierszami/kolumnami [si*step-1] i [si*step] z wagami 0.5/0.5.
                i_orig = np.arange(rH) * step          # oryginalne wiersze skanu
                j_orig = np.arange(rW) * step

                # Elewacja nigdy się nie zapętla — clip
                i0 = np.clip(i_orig - 1, 0, rh_t - 1)  # (rH,)
                i1 = np.clip(i_orig,     0, rh_t - 1)

                # Azymut: przy skanach 360° kolumna 0 sąsiaduje z ostatnią → wrap
                az_span = self.azimuth_range[1] - self.azimuth_range[0]
                if az_span >= 359.9:
                    j0 = (j_orig - 1) % rw_t   # wrap: col 0 → rw_t-1 (piksel po drugiej stronie szwu)
                    j1 =  j_orig      % rw_t
                else:
                    j0 = np.clip(j_orig - 1, 0, rw_t - 1)
                    j1 = np.clip(j_orig,     0, rw_t - 1)
                # Średnio z 4 narożników (waga zawsze 0.25 bo offset = 0.5)
                rgb_2d = (
                    self._rgb[i0[:, None], j0[None, :], :].astype(np.float32) +
                    self._rgb[i0[:, None], j1[None, :], :].astype(np.float32) +
                    self._rgb[i1[:, None], j0[None, :], :].astype(np.float32) +
                    self._rgb[i1[:, None], j1[None, :], :].astype(np.float32)
                ) * 0.25  # (rH, rW, 3) float32
                rf = rgb_2d[:, :, 0].ravel()[msk_f] / 255.0
                gf = rgb_2d[:, :, 1].ravel()[msk_f] / 255.0
                bf = rgb_2d[:, :, 2].ravel()[msk_f] / 255.0
            else:
                rgb_sub = self._rgb[::step, ::step]  # (rH, rW, 3) uint8
                rf = rgb_sub[:, :, 0].ravel()[msk_f].astype(np.float32) / 255.0
                gf = rgb_sub[:, :, 1].ravel()[msk_f].astype(np.float32) / 255.0
                bf = rgb_sub[:, :, 2].ravel()[msk_f].astype(np.float32) / 255.0
        else:
            rf = gf = bf = np.zeros(len(r), dtype=np.float32)

        # Format VBO: x(0) y(4) z(8) range(12) intensity(16) r(20) g(24) b(28) → stride 32
        buf = np.empty((len(r), 8), dtype=np.float32)
        buf[:, 0] = x
        buf[:, 1] = y
        buf[:, 2] = z
        buf[:, 3] = r
        buf[:, 4] = intens
        buf[:, 5] = rf
        buf[:, 6] = gf
        buf[:, 7] = bf
        return buf

    def _choose_cartesian_sample_step(self):
        """Return the existing square-root pixel-cap sampling stride."""
        import math
        cells = self.h * self.w
        if cells <= _GPU_MAX_PIXELS:
            return 1
        return max(2, math.ceil(math.sqrt(cells / _GPU_MAX_PIXELS)))

    def _iter_cartesian_data_blocks(self, *, stride=1, valid_only=True,
                                    block_size=None, include_attributes=True):
        """Yield bounded selected samples through indexed geometry accessors."""
        for rows, columns in self._iter_cartesian_selected_indices(
                stride=stride, valid_only=valid_only, block_size=block_size):
            validity = self.get_validity_at_indices(rows, columns)
            presence = self.get_source_record_presence_at_indices(rows, columns)
            xyz = self.get_xyz_at_indices(rows, columns)
            if include_attributes:
                intensity = self.get_intensity_at_indices(rows, columns)
                rgb = self.get_rgb_at_indices(rows, columns)
            else:
                intensity = rgb = None
            yield rows, columns, xyz, validity, presence, intensity, rgb

    def _iter_cartesian_selected_indices(self, *, stride=1, valid_only=True,
                                         block_size=None):
        """Yield grid-local sampled indices with no block larger than its budget."""
        if isinstance(stride, (bool, np.bool_)) or not isinstance(
                stride, (int, np.integer)) or stride <= 0:
            raise ValueError("stride must be a positive integer")
        if block_size is None:
            block_size = _CARTESIAN_PREP_BLOCK_CELLS
        if isinstance(block_size, (bool, np.bool_)) or not isinstance(
                block_size, (int, np.integer)) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        sampled_height = (self.h - 1) // int(stride) + 1
        sampled_width = (self.w - 1) // int(stride) + 1
        total = sampled_height * sampled_width
        for start in range(0, total, int(block_size)):
            stop = min(start + int(block_size), total)
            flat = np.arange(start, stop, dtype=np.int64)
            sample_rows, sample_columns = np.divmod(flat, sampled_width)
            rows, columns = sample_rows * stride, sample_columns * stride
            validity = np.asarray(self.get_validity_at_indices(rows, columns),
                                  dtype=np.bool_)
            presence = self.get_source_record_presence_at_indices(rows, columns)
            if presence is not None:
                presence = np.asarray(presence, dtype=np.bool_)
                validity &= presence
            if valid_only:
                selected = np.flatnonzero(validity)
                if not selected.size:
                    continue
                rows, columns = rows[selected], columns[selected]
            yield rows, columns

    def _cartesian_neighbor_footprints(self, sample_rows, sample_columns,
                                       center_xyz, step):
        """Use estimated angular coverage or a conservative point-sized fallback.

        The E57 importer may infer nominal angular increments from bounded,
        regular organized Cartesian acquisition profiles. Euclidean neighbor
        distances are not used because they inflate footprints at depth edges.
        """
        azimuth = self._acquisition_azimuth_step_deg
        elevation = self._acquisition_elevation_step_deg
        if azimuth is None or elevation is None:
            return np.zeros(len(sample_rows), dtype=np.float32)
        azimuth = np.deg2rad(float(azimuth) * int(step))
        elevation = np.deg2rad(float(elevation) * int(step))
        delta = np.asarray(center_xyz, dtype=np.float64) - self._acquisition_origin
        ranges = np.linalg.norm(delta, axis=1)
        return (ranges * max(azimuth, elevation)).astype(np.float32)
    def _bake_cartesian_vbo(self):
        """Pack only valid visualization samples into a bounded float32 VBO.

        XYZ64 remains authoritative. Positions are rebased around the first
        selected sample for GPU precision; draw-time matrices restore that
        local anchor. Cartesian splat footprints use declared acquisition angle
        increments, or point-sized fallback when those increments are absent.
        """
        step = self._choose_cartesian_sample_step()
        sample_count = sum(len(block[0]) for block in
                           self._iter_cartesian_selected_indices(stride=step))
        self._cartesian_sample_step = step
        self._cartesian_footprint_policy = (
            "range*max(azimuth_step, elevation_step), "
            "scaled by visualization stride; zero when acquisition angles "
            "are unavailable")
        self._fast_vbo_stride = 9 * 4
        if not sample_count:
            self._cartesian_render_anchor = np.zeros(3, dtype=np.float64)
            return np.empty((0, 9), dtype=np.float32)

        first_block = next(self._iter_cartesian_data_blocks(stride=step))
        anchor_source = first_block[2][0]
        anchor = np.asarray(anchor_source, dtype=np.float64).copy()
        self._cartesian_render_anchor = anchor
        output = np.empty((sample_count, 9), dtype=np.float32)
        cursor = 0
        for (source_rows, source_columns, center_xyz, _validity, _presence,
             intensity, rgb) in self._iter_cartesian_data_blocks(stride=step):
            sample_rows = source_rows // step
            sample_columns = source_columns // step
            count = len(sample_rows)
            block = output[cursor:cursor + count]
            relative_xyz = np.subtract(center_xyz, anchor, dtype=np.float64)
            block[:, :3] = relative_xyz

            dx = np.subtract(center_xyz[:, 0], self._acquisition_origin[0],
                             dtype=np.float64)
            dy = np.subtract(center_xyz[:, 1], self._acquisition_origin[1],
                             dtype=np.float64)
            dz = np.subtract(center_xyz[:, 2], self._acquisition_origin[2],
                             dtype=np.float64)
            block[:, 3] = np.hypot(np.hypot(dx, dy), dz)
            if intensity is None:
                block[:, 4] = 0.0
            else:
                intensity = np.asarray(intensity, dtype=np.float32)
                np.copyto(block[:, 4], intensity, where=np.isfinite(intensity))
                block[~np.isfinite(intensity), 4] = 0.0
            block[:, 5] = self._cartesian_neighbor_footprints(
                sample_rows, sample_columns, center_xyz, step)
            if rgb is None:
                block[:, 6:9] = 0.0
            else:
                block[:, 6:9] = np.asarray(rgb, dtype=np.float32) / 255.0
            cursor += count

        if cursor != sample_count:
            raise RuntimeError("Cartesian VBO sample count changed during preparation")
        return output

    def _render_matrices(self):
        """Return MVP/modelview matrices adjusted for Cartesian GPU rebasing."""
        modelview = np.asarray(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float64).T
        projection = np.asarray(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).T
        if self.is_cartesian:
            translation = np.eye(4, dtype=np.float64)
            translation[:3, 3] = self._cartesian_render_anchor
            modelview = modelview @ translation
        return (projection @ modelview).astype(np.float32), modelview.astype(np.float32)

    def _render_vbo(self, mode_override=None):
        """Szybkie renderowanie z pre-baked VBO przy użyciu fast_shader."""
        self._refresh_stale_gpu_geometry()
        render_mode = self.display_mode if mode_override is None else DisplayMode(mode_override)
        if render_mode == DisplayMode.SPLAT:
            self._render_vbo_splat()
            return
        import ctypes
        glUseProgram(self.fast_shader)

        mvp, _modelview = self._render_matrices()
        glUniformMatrix4fv(glGetUniformLocation(self.fast_shader, "u_mvp"), 1, GL_FALSE, mvp.T)

        minVal, maxVal = self.get_colormap_range()
        glUniform1f(glGetUniformLocation(self.fast_shader, "u_minVal"), minVal)
        glUniform1f(glGetUniformLocation(self.fast_shader, "u_maxVal"), maxVal)
        glUniform1i(glGetUniformLocation(self.fast_shader, "u_mode"),   int(render_mode))
        glUniform3fv(glGetUniformLocation(self.fast_shader, "u_uniformColor"), 1, self.uniform_color)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.palette_tex)
        glUniform1i(glGetUniformLocation(self.fast_shader, "u_palette"), 0)

        glUniform1i(glGetUniformLocation(self.fast_shader, "u_hasRgb"),  int(self._rgb is not None))
        glUniform1i(glGetUniformLocation(self.fast_shader, "u_hasInten"), int(self._intensity is not None))

        # u_ang_step_rad — potrzebny dla trybu UNCERTAINTY (sigma = range * d_theta)
        if self.is_cartesian:
            ang_step_rad = 0.0
        else:
            ang_step_rad = float(np.deg2rad(
                max(abs(self.d_azimuth), abs(self.d_elevation))
                * self._spherical_sample_step))
        glUniform1f(glGetUniformLocation(self.fast_shader, "u_ang_step_rad"), ang_step_rad)

        stride = self._fast_vbo_stride
        glBindBuffer(GL_ARRAY_BUFFER, self._fast_vbo)
        # attr 0: xyz (offset 0)
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        # attr 1: range+intensity (offset 12)
        glVertexAttribPointer(1, 2, GL_FLOAT, False, stride, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)
        # attr 2: rgb 0.0-1.0 (offset 20)
        rgb_offset = 24 if self.is_cartesian else 20
        glVertexAttribPointer(2, 3, GL_FLOAT, False, stride, ctypes.c_void_p(rgb_offset))
        glEnableVertexAttribArray(2)

        glEnable(GL_PROGRAM_POINT_SIZE)
        glPointSize(1)
        glDrawArrays(GL_POINTS, 0, self._fast_vbo_count)
        self._log_first_draw_submission()

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glDisableVertexAttribArray(0)
        glDisableVertexAttribArray(1)
        glDisableVertexAttribArray(2)
        glUseProgram(0)

    def _render_vbo_splat(self):
        """Renderowanie Gaussian splat."""
        self._refresh_stale_gpu_geometry()
        import ctypes, traceback
        if self.splat_shader is None:
            # Proba ponownej kompilacji (np. po bledzie przy pierwszym initializeGL)
            self._compile_splat_shader()
        if self.splat_shader is None:
            print('[SphereGrid] SPLAT: brak splat_shader, pomijam render', flush=True)
            return
        try:
            self._render_vbo_splat_impl(ctypes)
        except Exception as e:
            print(f'[SphereGrid] SPLAT render ERROR: {e}', flush=True)
            traceback.print_exc()

    def _render_vbo_splat_impl(self, ctypes):
        glUseProgram(self.splat_shader)

        mvp, modelview = self._render_matrices()
        projection = np.asarray(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).T

        glUniformMatrix4fv(glGetUniformLocation(self.splat_shader, "u_mvp"),
                           1, GL_FALSE, mvp.T)
        glUniformMatrix4fv(glGetUniformLocation(self.splat_shader, "u_mv"),
                           1, GL_FALSE, modelview.T)

        if self.is_cartesian:
            ang_step = 0.0
            ang_step_rad = 0.0
        else:
            ang_step = (max(abs(self.d_azimuth), abs(self.d_elevation))
                        * self._spherical_sample_step)
            ang_step_rad = float(np.deg2rad(ang_step))
        glUniform1f(glGetUniformLocation(self.splat_shader, "u_ang_step_rad"), ang_step_rad)
        glUniform1f(glGetUniformLocation(self.splat_shader, "u_splat_scale"),
                    float(self.splat_scale))
        glUniform1i(glGetUniformLocation(self.splat_shader, "u_cartesian"),
                    int(self.is_cartesian))

        viewport = glGetIntegerv(GL_VIEWPORT)   # [x, y, w, h]
        glUniform1f(glGetUniformLocation(self.splat_shader, "u_viewport_h"),
                    float(viewport[3]))
        focal_y = float(projection[1, 1])
        glUniform1f(glGetUniformLocation(self.splat_shader, "u_focal_y"), focal_y)
        glUniform1i(glGetUniformLocation(self.splat_shader, "u_orthographic"),
                    int(abs(float(projection[3, 3]) - 1.0) < 1e-5))

        # --- diagnostyka przy pierwszym wywolaniu ---
        if not getattr(self, '_splat_diag_done', False):
            self._splat_diag_done = True
            import math
            sample_step = 1
            if self.shape[0] * self.shape[1] > _GPU_MAX_PIXELS:
                sample_step = max(2, math.ceil(math.sqrt(
                    self.shape[0] * self.shape[1] / _GPU_MAX_PIXELS)))
            chosen_footprint = 0.0
            if self.is_cartesian:
                bounds = self._cartesian_range_bounds or (0.0, 0.0)
                r_med = (bounds[0] + bounds[1]) * 0.5
                local_point = np.zeros(3, dtype=np.float64)
            else:
                sampled_range = self._range[::sample_step, ::sample_step]
                sampled_mask = self._mask[::sample_step, ::sample_step]
                sampled_valid = sampled_range[sampled_mask]
                r_med = float(np.median(sampled_valid)) if sampled_valid.size else 0.0
                if sampled_valid.size:
                    sampled_indices = np.flatnonzero(sampled_mask)
                    chosen = sampled_indices[int(np.argmin(np.abs(sampled_valid - r_med)))]
                    sample_row, sample_col = np.unravel_index(chosen, sampled_range.shape)
                    local_point = self._geometry_xyz_at_indices(
                        np.asarray([sample_row * sample_step]),
                        np.asarray([sample_col * sample_step]))[0]
                    chosen_footprint = r_med * ang_step_rad
                else:
                    local_point = np.zeros(3, dtype=np.float64)
            if self._fast_vbo_count:
                eye_point = modelview @ np.append(local_point, 1.0)
                eye_depth = max(-float(eye_point[2]), 0.001)
            else:
                eye_depth = 0.001
            local_to_eye_scale = abs(float(np.linalg.det(modelview[:3, :3]))) ** (1.0 / 3.0)
            size_unclamped = _splat_point_size_unclamped_px(
                chosen_footprint if self.is_cartesian else r_med,
                eye_depth, 1.0 if self.is_cartesian else ang_step_rad,
                self.splat_scale, focal_y,
                viewport[3], abs(float(projection[3, 3]) - 1.0) < 1e-5,
                modelview)
            size_apx = float(np.clip(size_unclamped, _SPLAT_POINT_SIZE_MIN,
                                     _SPLAT_POINT_SIZE_MAX))
            print(f'[SPLAT DIAG] ang_step={ang_step:.3f}deg  ang_step_rad={ang_step_rad:.5f}')
            print(f'[SPLAT DIAG] focal_y={focal_y:.3f}  viewport_h={viewport[3]}')
            print(f'[SPLAT DIAG] vbo_range_median_local={r_med:.6g} '
                  f'eye_depth_of_median_range_sample={eye_depth:.6g} '
                  f'local_to_eye_scale={local_to_eye_scale:.6g}')
            print(f'[SPLAT DIAG] requested_size_unclamped_px={size_unclamped:.4f} '
                  f'clamped_px={size_apx:.4f} n_pts={self._fast_vbo_count}', flush=True)

        # Colormap
        minVal, maxVal = self.get_colormap_range()
        glUniform1f(glGetUniformLocation(self.splat_shader, "u_minVal"), minVal)
        glUniform1f(glGetUniformLocation(self.splat_shader, "u_maxVal"), maxVal)
        color_mode = self._splat_color_mode
        glUniform1i(glGetUniformLocation(self.splat_shader, "u_color_mode"), int(color_mode))
        glUniform3fv(glGetUniformLocation(self.splat_shader, "u_uniformColor"), 1,
                     np.array(self.uniform_color, dtype=np.float32))
        glUniform1i(glGetUniformLocation(self.splat_shader, "u_hasRgb"),  int(self._rgb is not None))
        glUniform1i(glGetUniformLocation(self.splat_shader, "u_hasInten"), int(self._intensity is not None))

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.palette_tex)
        glUniform1i(glGetUniformLocation(self.splat_shader, "u_palette"), 0)

        stride = self._fast_vbo_stride
        glBindBuffer(GL_ARRAY_BUFFER, self._fast_vbo)
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, False, stride, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)
        if self.is_cartesian:
            glVertexAttribPointer(3, 1, GL_FLOAT, False, stride, ctypes.c_void_p(20))
            glEnableVertexAttribArray(3)
            rgb_offset = 24
        else:
            glVertexAttrib1f(3, 0.0)
            rgb_offset = 20
        glVertexAttribPointer(2, 3, GL_FLOAT, False, stride, ctypes.c_void_p(rgb_offset))
        glEnableVertexAttribArray(2)

        # GL_POINT_SPRITE jest wymagane w trybie kompatybilnosci OpenGL
        # (bez niego gl_PointCoord = (0,0) dla kazdego fragmentu -> wszystko discard)
        try:
            glEnable(GL_POINT_SPRITE)
        except Exception:
            pass   # core profile: GL_POINT_SPRITE nie istnieje — ignoruj

        glEnable(GL_PROGRAM_POINT_SIZE)
        glDepthMask(GL_FALSE)
        glDrawArrays(GL_POINTS, 0, self._fast_vbo_count)
        self._log_first_draw_submission()
        glDepthMask(GL_TRUE)

        try:
            glDisable(GL_POINT_SPRITE)
        except Exception:
            pass

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glDisableVertexAttribArray(0)
        glDisableVertexAttribArray(1)
        glDisableVertexAttribArray(2)
        if self.is_cartesian:
            glDisableVertexAttribArray(3)
        glUseProgram(0)

    def _log_first_draw_submission(self):
        """Record the first Cartesian draw call per grid and GL context."""
        if not _perf_logger.isEnabledFor(logging.DEBUG):
            return
        from .performance import object_operation_id
        operation_id = object_operation_id(self)
        if not operation_id:
            return
        from .performance import log_event, mark_once
        context = QOpenGLContext.currentContext()
        context_id = id(context) if context is not None else None
        from .renderPolicy import current_viewer
        viewer = current_viewer()
        if mark_once(self, ("first_draw_submission", context_id)):
            log_event(operation_id, "FIRST_DRAW_SUBMISSION",
                      object_id=id(self), object_label=self.label,
                      scan_index=getattr(self, "e57_scan_index", None),
                      viewer_id=id(viewer) if viewer is not None else None,
                      viewer_fixed=bool(viewer is not None and viewer._fixed_orientation is not None),
                      context_id=context_id,
                      rgb_channel_available=self._rgb is not None,
                      rgb_attribute_offset_bytes=24 if self.is_cartesian else 20,
                      requested_mode=self.display_mode.name,
                      effective_mode=(self._splat_color_mode.name
                                      if self.display_mode == DisplayMode.SPLAT
                                      and viewer is not None
                                      and viewer._fixed_orientation is not None
                                      and self._fixed_view_point_fallback()
                                      else self.display_mode.name),
                      selected_point_count=self._fast_vbo_count,
                      semantics="first point or splat draw submitted in this OpenGL context")

    @property
    def _splat_color_mode(self):
        """Tryb koloru używany wewnątrz SPLAT (oddzielna kontrolka w UI)."""
        return getattr(self, '_splat_color_mode_val', DisplayMode.RANGE_COLOR)

    @_splat_color_mode.setter
    def _splat_color_mode(self, value):
        self._splat_color_mode_val = DisplayMode(value)

    def initializeGL(self):
        self.upload_to_gpu()
        self.shader_program = create_program(
            vertex_shader_name='sphereGrid.vert',
            fragment_shader_name='sphereGrid.frag'
        )
        self.fast_shader = create_program(
            vertex_shader_name='sphereGridFast.vert',
            fragment_shader_name='sphereGridFast.frag'
        )
        self._compile_splat_shader()
        self.upload_palette_to_gpu()

    def _compile_splat_shader(self):
        """Kompiluje splat_shader. Oddzielna metoda, by blad nie crashowal reszty."""
        self._splat_diag_done = False   # reset diagnostyki przy recompile
        try:
            self.splat_shader = create_program(
                vertex_shader_name='sphereGridSplat.vert',
                fragment_shader_name='sphereGridSplat.frag'
            )
            print('[SphereGrid] splat_shader OK', flush=True)
        except Exception as e:
            print(f'[SphereGrid] BLAD kompilacji splat_shader: {e}', flush=True)
            self.splat_shader = None

    def _compile_wboit_splat_shader(self):
        try:
            self.wboit_splat_shader = create_program(
                vertex_shader_name='sphereGridSplat.vert',
                fragment_shader_name='wboit_sphereGridSplat.frag'
            )
            print('[SphereGrid] wboit_splat_shader OK', flush=True)
        except Exception as e:
            print(f'[SphereGrid] BLAD kompilacji wboit_splat_shader: {e}', flush=True)
            self.wboit_splat_shader = None

    def render_wboit(self, pass_idx):
        self._track_current_gl_context()
        self._refresh_stale_gpu_geometry()
        import ctypes

        if self.display_mode != DisplayMode.SPLAT:
            return
        if self._fast_vbo is None or self._fast_vbo_count <= 0:
            return
        if self.wboit_splat_shader is None:
            self._compile_wboit_splat_shader()
        if self.wboit_splat_shader is None:
            return

        glUseProgram(self.wboit_splat_shader)

        mvp, modelview = self._render_matrices()
        projection = np.asarray(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).T

        glUniformMatrix4fv(glGetUniformLocation(self.wboit_splat_shader, "u_mvp"),
                           1, GL_FALSE, mvp.T)
        glUniformMatrix4fv(glGetUniformLocation(self.wboit_splat_shader, "u_mv"),
                           1, GL_FALSE, modelview.T)

        if self.is_cartesian:
            ang_step_rad = 0.0
        else:
            ang_step_rad = float(np.deg2rad(
                max(abs(self.d_azimuth), abs(self.d_elevation))
                * self._spherical_sample_step))
        glUniform1f(glGetUniformLocation(self.wboit_splat_shader, "u_ang_step_rad"), ang_step_rad)
        glUniform1f(glGetUniformLocation(self.wboit_splat_shader, "u_splat_scale"),
                    float(self.splat_scale))
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_cartesian"),
                    int(self.is_cartesian))

        viewport = glGetIntegerv(GL_VIEWPORT)
        glUniform1f(glGetUniformLocation(self.wboit_splat_shader, "u_viewport_h"),
                    float(viewport[3]))
        glUniform1f(glGetUniformLocation(self.wboit_splat_shader, "u_focal_y"),
                    float(projection[1, 1]))
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_orthographic"),
                    int(abs(float(projection[3, 3]) - 1.0) < 1e-5))

        minVal, maxVal = self.get_colormap_range()
        glUniform1f(glGetUniformLocation(self.wboit_splat_shader, "u_minVal"), minVal)
        glUniform1f(glGetUniformLocation(self.wboit_splat_shader, "u_maxVal"), maxVal)
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_color_mode"),
                    int(self._splat_color_mode))
        glUniform3fv(glGetUniformLocation(self.wboit_splat_shader, "u_uniformColor"), 1,
                     np.array(self.uniform_color, dtype=np.float32))
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_hasRgb"), int(self._rgb is not None))
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_hasInten"), int(self._intensity is not None))
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_wboit_pass"), pass_idx)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.palette_tex)
        glUniform1i(glGetUniformLocation(self.wboit_splat_shader, "u_palette"), 0)

        stride = self._fast_vbo_stride
        glBindBuffer(GL_ARRAY_BUFFER, self._fast_vbo)
        glVertexAttribPointer(0, 3, GL_FLOAT, False, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 2, GL_FLOAT, False, stride, ctypes.c_void_p(12))
        glEnableVertexAttribArray(1)
        if self.is_cartesian:
            glVertexAttribPointer(3, 1, GL_FLOAT, False, stride, ctypes.c_void_p(20))
            glEnableVertexAttribArray(3)
            rgb_offset = 24
        else:
            glVertexAttrib1f(3, 0.0)
            rgb_offset = 20
        glVertexAttribPointer(2, 3, GL_FLOAT, False, stride, ctypes.c_void_p(rgb_offset))
        glEnableVertexAttribArray(2)

        try:
            glEnable(GL_POINT_SPRITE)
        except Exception:
            pass

        glEnable(GL_PROGRAM_POINT_SIZE)
        glDrawArrays(GL_POINTS, 0, self._fast_vbo_count)

        try:
            glDisable(GL_POINT_SPRITE)
        except Exception:
            pass

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glDisableVertexAttribArray(0)
        glDisableVertexAttribArray(1)
        glDisableVertexAttribArray(2)
        if self.is_cartesian:
            glDisableVertexAttribArray(3)
        glUseProgram(0)

    def _fixed_view_point_fallback(self):
        """Return whether the active fixed viewer requests point rendering."""
        from .renderPolicy import current_viewer
        viewer = current_viewer()
        if viewer is None or getattr(viewer, "_fixed_orientation", None) is None:
            return False
        from .globals import AP
        return not AP.settings.value("render/splatsInFixedViews", False, type=bool)

    @property
    def is_transparent(self):
        return (self.display_mode == DisplayMode.SPLAT
                and not self._fixed_view_point_fallback())

    def renderSelf(self):
        if self.is_cartesian and self.display_mode == DisplayMode.UNCERTAINTY:
            raise NotImplementedError(
                "UNCERTAINTY coloring requires a spherical angular sampling model")
        if (self.is_cartesian and self.display_mode == DisplayMode.SPLAT
                and self._splat_color_mode == DisplayMode.UNCERTAINTY):
            raise NotImplementedError(
                "UNCERTAINTY splat coloring requires a spherical angular sampling model")
        self._track_current_gl_context()
        from .globals import AP
        if self.shader_program is None:
            self.initializeGL()
        else:
            self._refresh_stale_gpu_geometry()

        effective_transparent = self.is_transparent
        if AP.wboit_pass is not None:
            if AP.wboit_pass >= 0:
                if effective_transparent:
                    self.render_wboit(AP.wboit_pass)
                return
            if effective_transparent:
                return

        if self.is_cartesian and self._fast_vbo_count <= 0:
            return

        # Preferuj szybki VBO (pre-baked XYZ, tylko ważne punkty)
        if self._fast_vbo is not None and self._fast_vbo_count > 0:
            mode_override = (self._splat_color_mode
                             if self.display_mode == DisplayMode.SPLAT
                             and not effective_transparent else None)
            self._render_vbo(mode_override=mode_override)
            return

        glUseProgram(self.shader_program)

        # --- MVP ---
        modelview  = np.array(glGetFloatv(GL_MODELVIEW_MATRIX),  dtype=np.float32).T
        projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32).T
        mvp = projection @ modelview

        glUniformMatrix4fv(
            glGetUniformLocation(self.shader_program, "u_mvp"),
            1, GL_FALSE, mvp.T
        )

        # --- Rozmiar siatki (renderowa, po ewentualnym próbkowaniu) ---
        rw = getattr(self, '_render_w', self.w)
        rh = getattr(self, '_render_h', self.h)
        glUniform1i(glGetUniformLocation(self.shader_program, "u_width"),  rw)
        glUniform1i(glGetUniformLocation(self.shader_program, "u_height"), rh)

        # --- Kąty (kroki kątowe dostosowane do rozdzielczości renderowej) ---
        d_az_render = (self.azimuth_range[1]   - self.azimuth_range[0])   / rw
        d_el_render = (self.elevation_range[1] - self.elevation_range[0]) / rh
        glUniform1f(glGetUniformLocation(self.shader_program, "u_az_min"), self.azimuth_range[0])
        glUniform1f(glGetUniformLocation(self.shader_program, "u_d_az"),   d_az_render)
        glUniform1f(glGetUniformLocation(self.shader_program, "u_el_min"), self.elevation_range[0])
        glUniform1f(glGetUniformLocation(self.shader_program, "u_d_el"),   d_el_render)

        # --- Origin ---
        glUniform3fv(glGetUniformLocation(self.shader_program, "u_origin"), 1,
                     self.origin.astype(np.float32))

        # --- Tekstura danych (unit 0) ---
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glUniform1i(glGetUniformLocation(self.shader_program, "u_gridTex"), 0)

        # --- Paleta kolorów (unit 1) ---
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, self.palette_tex)
        glUniform1i(glGetUniformLocation(self.shader_program, "u_palette"), 1)
        glActiveTexture(GL_TEXTURE0)

        # --- Tryb koloru ---
        minVal, maxVal = self.get_colormap_range()
        glUniform1f(glGetUniformLocation(self.shader_program, "u_minVal"), minVal)
        glUniform1f(glGetUniformLocation(self.shader_program, "u_maxVal"), maxVal)
        glUniform1i(glGetUniformLocation(self.shader_program, "u_mode"),   int(self.display_mode))
        glUniform3fv(glGetUniformLocation(self.shader_program, "u_uniformColor"), 1, self.uniform_color)
        glUniform1i(glGetUniformLocation(self.shader_program, "u_hasInten"),
                    1 if self._intensity is not None else 0)

        # --- Rysowanie (jeden punkt na każdą komórkę renderowej siatki) ---
        glEnable(GL_PROGRAM_POINT_SIZE)
        glPointSize(1)
        glDrawArrays(GL_POINTS, 0, rh * rw)

        # --- Sprzątanie ---
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glUseProgram(0)

    def update_data(self, range_map, intensity=None, rgb=None):
        """Aktualizuje dane i odświeża GPU (bez zmiany rozdzielczości / zakresów)."""
        self._require_spherical("update_data")
        new_intensity = (np.asarray(intensity, dtype=np.float32)
                         if intensity is not None else None)
        new_rgb = np.asarray(rgb, dtype=np.uint8) if rgb is not None else None
        if new_intensity is not None and new_intensity.shape != self.shape:
            raise ValueError("intensity must have the same grid shape as geometry")
        if new_rgb is not None and (
                new_rgb.ndim != 3 or new_rgb.shape[2] != 3
                or not (new_rgb.shape[:2] == self.shape
                        or new_rgb.shape[:2] == (self.h - 1, self.w - 1))):
            raise ValueError("rgb must match the grid or its between-point cells")
        self.range_map = range_map
        self._intensity = new_intensity
        self._rgb = new_rgb
        self.vmin = self.vmax = None
        if self.tex is not None:
            self.upload_to_gpu()
        self.invalidate_bb()

    # ------------------------------------------------------------------
    # Bounding box
    # ------------------------------------------------------------------

    def getLocalBB(self):
        if self.is_cartesian:
            pt_min = np.full(3, np.inf, dtype=np.float64)
            pt_max = np.full(3, -np.inf, dtype=np.float64)
            found = False
            for _rows, _columns, xyz, validity in self.iter_xyz_blocks():
                if not validity.any():
                    continue
                valid_xyz = xyz[validity]
                pt_min = np.minimum(pt_min, np.min(valid_xyz, axis=0))
                pt_max = np.maximum(pt_max, np.max(valid_xyz, axis=0))
                found = True
            if not found:
                return False, None, None
            return True, pt_min.tolist(), pt_max.tolist()

        pt_min = np.full(3, np.inf, dtype=np.float64)
        pt_max = np.full(3, -np.inf, dtype=np.float64)
        found = False
        for _rows, _columns, xyz, validity in self.iter_xyz_blocks():
            if not validity.any():
                continue
            valid_xyz = xyz[validity].astype(np.float64, copy=False)
            pt_min = np.minimum(pt_min, np.min(valid_xyz, axis=0))
            pt_max = np.maximum(pt_max, np.max(valid_xyz, axis=0))
            found = True
        if not found:
            return False, None, None
        return True, pt_min.tolist(), pt_max.tolist()

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self):
        return (f"SphereGrid(shape={self.shape}, mode={self.geometry_mode!r}, "
                f"az={self.azimuth_range}, el={self.elevation_range}, "
                f"unit='{self.unit}', valid={int(self._mask.sum())}pts)")
