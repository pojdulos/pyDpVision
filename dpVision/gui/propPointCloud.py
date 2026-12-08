# -*- coding: utf-8 -*-
"""Compact inspection and appearance controls for point clouds."""

import weakref

from PyQt5.QtCore import Qt, pyqtSlot
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
	QColorDialog,
	QComboBox,
	QDoubleSpinBox,
	QFormLayout,
	QGroupBox,
	QLabel,
	QPushButton,
	QVBoxLayout,
)

from .. import AP
from ..pointCloud import RenderMode
from .propBaseObject import PropBaseObject
from .propWidget import PropWidget


_MODES = (
	("Points", RenderMode.POINTS),
	("Gaussian splat", RenderMode.SPLAT),
)


class PropPointCloud(PropWidget):
	"""Inspect point-cloud data and edit supported render appearance state."""

	def __init__(self, _obj, parent=None):
		super().__init__(parent)
		self.obj_ref = weakref.ref(_obj)
		self._build_ui()

	@staticmethod
	def create(m, parent=None):
		"""Build standard object properties first, followed by cloud properties."""
		return PropWidget.build([PropBaseObject(m), PropPointCloud(m)], parent)

	def _build_ui(self):
		root = QVBoxLayout(self)
		root.setContentsMargins(0, 0, 0, 0)
		root.setSpacing(6)

		geometry = QGroupBox("Geometry and attributes", self)
		form = QFormLayout(geometry)
		form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
		form.setRowWrapPolicy(QFormLayout.WrapLongRows)
		self.geometry_form = form
		self.info_labels = {}
		for key, title in (
			("points", "Points"),
			("bounds", "Local extents"),
			("spacing", "Est. spacing"),
			("colors", "Point colors"),
			("normals", "Point normals"),
		):
			value = QLabel("-", geometry)
			value.setTextInteractionFlags(Qt.TextSelectableByMouse)
			value.setWordWrap(key != "bounds")
			form.addRow(title, value)
			self.info_labels[key] = value
			label = form.labelForField(value)
			if key == "bounds":
				tooltip = "Extents are measured in the point cloud's local coordinates."
				value.setToolTip(tooltip)
				label.setToolTip(tooltip)
			elif key == "spacing":
				tooltip = ("Approximate spacing estimate from the point cloud's local bounding box "
					"and point count; this is not an exact nearest-neighbor distance.")
				value.setToolTip(tooltip)
				label.setToolTip(tooltip)
		root.addWidget(geometry)

		appearance = QGroupBox("Appearance", self)
		form = QFormLayout(appearance)
		form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
		form.setRowWrapPolicy(QFormLayout.WrapLongRows)
		self.appearance_form = form
		self.mode_combo = QComboBox(appearance)
		for label, _ in _MODES:
			self.mode_combo.addItem(label)
		form.addRow("Render mode", self.mode_combo)
		self.point_size = QDoubleSpinBox(appearance)
		self.point_size.setRange(1.0, 20.0)
		self.point_size.setSingleStep(1.0)
		self.point_size.setDecimals(1)
		form.addRow("Point size", self.point_size)
		self.splat_scale = QDoubleSpinBox(appearance)
		self.splat_scale.setRange(0.1, 20.0)
		self.splat_scale.setSingleStep(0.1)
		self.splat_scale.setDecimals(2)
		form.addRow("Splat scale", self.splat_scale)
		self.color_source = QLabel("-", appearance)
		self.color_source.setWordWrap(True)
		form.addRow("Active color source", self.color_source)
		self.uniform_color_button = QPushButton("Choose uniform color", appearance)
		form.addRow("Uniform RGB color", self.uniform_color_button)
		root.addWidget(appearance)
		root.addStretch(1)

		self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)
		self.point_size.valueChanged.connect(self.on_point_size_changed)
		self.splat_scale.valueChanged.connect(self.on_splat_scale_changed)
		self.uniform_color_button.clicked.connect(self._on_uniform_color)

	@staticmethod
	def _attribute_state(array, expected_count, columns):
		"""Describe attribute count and row shape without touching source data."""
		if array is None:
			return "absent"
		try:
			count = len(array)
			dimensions = array.ndim
			shape = array.shape
		except (AttributeError, TypeError):
			return "inconsistent shape"
		if count == 0:
			return "absent"
		if dimensions != 2 or len(shape) != 2 or shape[1] != columns:
			return f"inconsistent shape {shape}"
		if count == expected_count:
			return f"available ({count:,})"
		return f"incomplete ({count:,} / {expected_count:,})"

	@staticmethod
	def _uses_uniform_color(obj):
		# This is the exact selection condition used by PointCloud's render paths.
		return len(obj.m_vcolors) < len(obj.m_vertices)

	def updateProperties(self):
		"""Refresh from the object without firing edit signals or changing it."""
		obj = self.obj_ref()
		if obj is None:
			self.setEnabled(False)
			return
		self.setEnabled(True)
		widgets = (self.mode_combo, self.point_size, self.splat_scale)
		previous = [widget.blockSignals(True) for widget in widgets]
		try:
			point_count = len(obj.m_vertices)
			self.info_labels["points"].setText(f"{point_count:,}")
			valid, bb_min, bb_max = obj.getLocalBB()
			if valid:
				extents = [float(bb_max[i] - bb_min[i]) for i in range(3)]
				self.info_labels["bounds"].setText("\n".join(
					f"{axis}: {value:.5g}" for axis, value in zip("XYZ", extents)))
			else:
				self.info_labels["bounds"].setText("empty")
			self.info_labels["spacing"].setText(
				f"{obj._estimate_point_spacing():.4f}" if point_count >= 2 else "N/A")
			self.info_labels["colors"].setText(
				self._attribute_state(obj.m_vcolors, point_count, 4))
			self.info_labels["normals"].setText(
				self._attribute_state(obj.m_vnormals, point_count, 3))

			mode_index = next((index for index, (_, mode) in enumerate(_MODES)
				if mode == obj.render_mode), 0)
			self.mode_combo.setCurrentIndex(mode_index)
			self.point_size.setValue(float(obj.point_size))
			self.splat_scale.setValue(float(obj.splat_scale))
			self._sync_mode_controls(obj)
			self._sync_color_controls(obj)
		finally:
			for widget, was_blocked in zip(widgets, previous):
				widget.blockSignals(was_blocked)

	def _sync_mode_controls(self, obj):
		is_splat = obj.render_mode == RenderMode.SPLAT
		self.point_size.setEnabled(not is_splat)
		self.splat_scale.setEnabled(is_splat)

	def _sync_color_controls(self, obj):
		color = QColor.fromRgbF(*obj.uniform_color[:3])
		self.uniform_color_button.setStyleSheet(
			f"background-color: rgb({color.red()}, {color.green()}, {color.blue()});")
		if len(obj.m_vertices) == 0:
			self.color_source.setText("No points")
			self.uniform_color_button.setEnabled(False)
			self.uniform_color_button.setToolTip("No points are available to render.")
			return
		use_uniform = self._uses_uniform_color(obj)
		if use_uniform:
			self.color_source.setText("Uniform color")
			self.uniform_color_button.setToolTip("")
		else:
			self.color_source.setText("Per-point colors")
			self.uniform_color_button.setToolTip(
				"The renderer uses per-point colors because the color array has at least one row per point.")
		self.uniform_color_button.setEnabled(use_uniform)

	def _active(self):
		obj = self.obj_ref()
		if obj is None:
			self.setEnabled(False)
		return obj

	@pyqtSlot(int)
	def on_mode_changed(self, index):
		obj = self._active()
		if obj is None or index < 0 or index >= len(_MODES):
			return
		obj.render_mode = _MODES[index][1]
		self._sync_mode_controls(obj)
		AP.updateAllViews()

	@pyqtSlot(float)
	def on_point_size_changed(self, value):
		obj = self._active()
		if obj is None:
			return
		obj.point_size = value
		AP.updateAllViews()

	@pyqtSlot(float)
	def on_splat_scale_changed(self, value):
		obj = self._active()
		if obj is None:
			return
		obj.splat_scale = value
		AP.updateAllViews()

	@pyqtSlot()
	def _on_uniform_color(self):
		obj = self._active()
		if obj is None or not self._uses_uniform_color(obj):
			return
		initial = QColor.fromRgbF(*obj.uniform_color[:3], float(obj.uniform_color[3]))
		selected = QColorDialog.getColor(initial, self, "Uniform RGB color",
			QColorDialog.DontUseNativeDialog)
		if selected.isValid():
			obj.uniform_color = [selected.redF(), selected.greenF(), selected.blueF(), obj.uniform_color[3]]
			self._sync_color_controls(obj)
			AP.updateAllViews()
