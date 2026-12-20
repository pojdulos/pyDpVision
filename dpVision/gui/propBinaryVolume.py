# -*- coding: utf-8 -*-
"""Compact read-only properties for packed BinaryVolume scene objects."""

import weakref

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
	QCheckBox, QColorDialog, QDoubleSpinBox, QFormLayout, QLabel, QPushButton,
	QSizePolicy, QSpinBox,
)

from .propBaseObject import PropBaseObject
from .propWidget import PropWidget
from ..globals import AP


class PropBinaryVolume(PropWidget):
	"""Display grid geometry and occupancy without unpacking the mask."""
	def __init__(self, obj, parent=None):
		super().__init__(parent)
		self.obj_ref = weakref.ref(obj)
		self._count_revision = None
		self._occupied_count = None
		self._values = {}
		layout = QFormLayout(self)
		layout.setContentsMargins(6, 6, 6, 6)
		layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
		layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
		layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignTop)
		for key, label in (
			("dimensions", "Dimensions (X, Y, Z)"),
			("total", "Voxel count"),
			("occupied", "Occupied voxels"),
			("percentage", "Occupancy"),
			("payload", "Packed payload"),
			("origin", "Grid origin"),
			("spacing", "Voxel spacing (XYZ)"),
			("voxel_volume", "Voxel volume (mm^3, object-local)"),
			("occupied_volume", "Occupied volume (mm^3, object-local)"),
		):
			value = QLabel(self)
			value.setTextInteractionFlags(Qt.TextSelectableByMouse)
			value.setWordWrap(True)
			value.setMinimumWidth(0)
			value.setMaximumWidth(220)
			value.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
			self._values[key] = value
			layout.addRow(label, value)
		self.surface_enabled = QCheckBox("Enabled", self)
		self.surface_enabled.setAccessibleName("Show opaque surface preview")
		self.surface_enabled.setToolTip("Show the opaque boundary-voxel surface preview.")
		self.surface_enabled.toggled.connect(self._display_changed)
		layout.addRow("Surface preview", self.surface_enabled)
		self.surface_lighting = QCheckBox("Enabled", self)
		self.surface_lighting.setAccessibleName("Camera-relative surface lighting")
		self.surface_lighting.setToolTip("Enable camera-relative lighting for the surface preview.")
		self.surface_lighting.toggled.connect(self._display_changed)
		layout.addRow("Camera-relative lighting", self.surface_lighting)
		self.color_button = QPushButton("Choose color", self)
		self.color_button.clicked.connect(self._choose_color)
		layout.addRow("Foreground", self.color_button)
		self.surface_scale = QDoubleSpinBox(self)
		self.surface_scale.setRange(0.1, 4.0)
		self.surface_scale.setSingleStep(0.1)
		self.surface_scale.valueChanged.connect(self._display_changed)
		layout.addRow("Splat scale", self.surface_scale)
		self.surface_budget = QSpinBox(self)
		self.surface_budget.setRange(4, 1024)
		self.surface_budget.setSuffix(" MiB")
		self.surface_budget.valueChanged.connect(self._display_changed)
		layout.addRow("GPU limit (all views)", self.surface_budget)
		self.quality = QLabel("Not prepared", self)
		self.quality.setWordWrap(True)
		self.quality.setMinimumWidth(0)
		self.quality.setMaximumWidth(220)
		self.quality.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
		layout.addRow("Preview quality", self.quality)
		self.preview_button = QPushButton("Open slices", self)
		self.preview_button.setAccessibleName("Open orthogonal slice previews")
		self.preview_button.setToolTip("Open the XY, XZ and YZ slice previews.")
		self.preview_button.setMinimumWidth(0)
		self.preview_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
		self.preview_button.clicked.connect(self._open_preview)
		layout.addRow(self.preview_button)
		for row in range(layout.rowCount()):
			label_item = layout.itemAt(row, QFormLayout.LabelRole)
			if label_item is not None and label_item.widget() is not None:
				label = label_item.widget()
				label.setWordWrap(True)
				label.setMinimumWidth(0)
				label.setMaximumWidth(160)
				label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

	@staticmethod
	def create(obj, parent=None):
		return PropWidget.build([PropBaseObject(obj), PropBinaryVolume(obj)], parent)

	@staticmethod
	def _vector_text(values):
		return "(" + ", ".join(f"{value:.9g}" for value in values) + ")"

	def updateProperties(self):
		obj = self.obj_ref()
		if obj is None:
			self.setEnabled(False)
			return
		self.setEnabled(True)
		if self._count_revision != obj.data_revision:
			self._occupied_count = obj.occupied_count()
			self._count_revision = obj.data_revision
		x, y, z = obj.shape_zyx[2], obj.shape_zyx[1], obj.shape_zyx[0]
		total = obj.voxel_count
		occupied = self._occupied_count
		values = {
			"dimensions": f"{x} x {y} x {z}",
			"total": f"{total:,}",
			"occupied": f"{occupied:,}",
			"percentage": f"{(100.0 * occupied / total) if total else 0.0:.6g}%",
			"payload": f"{obj.packed_payload_size:,} bytes",
			"origin": self._vector_text(obj.origin_xyz),
			"spacing": self._vector_text(obj.spacing_xyz),
			"voxel_volume": f"{obj.voxel_volume:.9g}",
			"occupied_volume": f"{occupied * obj.voxel_volume:.9g}",
		}
		for key, text in values.items():
			self._values[key].setText(text)
		for widget in (self.surface_enabled, self.surface_lighting, self.surface_scale, self.surface_budget):
			widget.blockSignals(True)
		self.surface_enabled.setChecked(obj.surface_display_enabled)
		self.surface_lighting.setChecked(obj.surface_lighting_enabled)
		self.surface_scale.setValue(obj.surface_scale)
		self.surface_budget.setValue(obj.surface_budget_mib)
		for widget in (self.surface_enabled, self.surface_lighting, self.surface_scale, self.surface_budget):
			widget.blockSignals(False)
		self.color_button.setStyleSheet("background-color: rgb(%d, %d, %d)" % tuple(
			round(channel * 255) for channel in obj.surface_color))
		self.quality.setText(self._quality_text(obj))

	@staticmethod
	def _quality_text(obj):
		from ..binaryVolumeRenderer import surface_quality_state
		state = surface_quality_state(obj)
		if state is None:
			return "Prepared on first draw"
		if state["budget_stale"]:
			return "Budget changed; preparation pending" + (
				f"; {len(state['pending_budget_releases'])} hidden/unavailable view(s) still releasing old buffers"
				if state["pending_budget_releases"] else "")
		if state["sampling_strategy"] == "spatial-grid":
			quality = f"Reduced spatial grid: {state['index_count']:,} of {state['total']:,} boundary voxels"
		elif state["stride"] > 1:
			quality = f"Reduced: {state['index_count']:,} of {state['total']:,} boundary voxels (stride {state['stride']})"
		else:
			quality = f"Full: {state['total']:,} boundary voxels"
		quality += f"; uploaded in {state['uploaded_context_count']}/{state['context_limit']} views"
		if state["pending_budget_releases"]:
			quality += f"; budget reduction pending in {len(state['pending_budget_releases'])} hidden/unavailable view(s)"
		if state["skipped_context_count"]:
			quality += f"; {state['skipped_context_count']} extra view(s) skipped"
		quality += f"; context limit {state['context_limit']}"
		return quality

	def _display_changed(self, *_):
		obj = self.obj_ref()
		if obj is None:
			return
		obj.set_surface_display(enabled=self.surface_enabled.isChecked(),
			lighting=self.surface_lighting.isChecked(),
			scale=self.surface_scale.value(), budget_mib=self.surface_budget.value())
		AP.updateAllViews()

	def _choose_color(self):
		obj = self.obj_ref()
		if obj is None:
			return
		color = QColorDialog.getColor(QColor(*(round(channel * 255) for channel in obj.surface_color)), parent=self)
		if color.isValid():
			obj.set_surface_display(color=(color.redF(), color.greenF(), color.blueF()))
			self.updateProperties()
			from ..globals import AP
			AP.updateAllViews()

	def _open_preview(self):
		obj = self.obj_ref()
		if obj is None:
			return
		from .dialogBinaryVolumePreview import DialogBinaryVolumePreview
		DialogBinaryVolumePreview(obj, self).exec_()
