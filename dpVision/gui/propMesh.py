# -*- coding: utf-8 -*-
"""Compact inspection and appearance controls for mesh objects."""

import os
import weakref

from OpenGL.GL import GL_LINES, GL_POINTS, GL_TRIANGLES
from PyQt5.QtCore import Qt, pyqtSlot
from PyQt5.QtGui import QColor, QPixmap
from PyQt5.QtWidgets import (
	QCheckBox,
	QColorDialog,
	QComboBox,
	QDoubleSpinBox,
	QFileDialog,
	QFormLayout,
	QGroupBox,
	QHBoxLayout,
	QLabel,
	QPushButton,
	QSizePolicy,
	QVBoxLayout,
	QWidget,
)

from .. import AP
from .propBaseObject import PropBaseObject
from .propWidget import PropWidget


_RENDER_MODES = (
	("Faces", "faces"),
	("Polygon edges", "edges"),
	("Faces + polygon edges", "faces_edges"),
	("Triangle edges", "triangles"),
	("Vertices", "vertices"),
)


class PropMesh(PropWidget):
	"""Inspect mesh topology and attributes and edit supported appearance state."""

	def __init__(self, _obj, parent=None):
		super().__init__(parent)
		self.obj_ref = weakref.ref(_obj)
		self._build_ui()

	@staticmethod
	def create(m, parent=None):
		"""Build mesh-specific controls together with standard object properties."""
		return PropWidget.build([PropBaseObject(m), PropMesh(m)], parent)

	def _build_ui(self):
		root = QVBoxLayout(self)
		root.setContentsMargins(0, 0, 0, 0)
		root.setSpacing(6)

		info = QGroupBox("Geometry and attributes", self)
		form = QFormLayout(info)
		form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
		self.info_labels = {}
		for key, label in (
			("vertices", "Vertices"), ("type", "Mesh type"),
			("polygons", "Source polygons"), ("triangles", "Source triangles"),
			("quads", "Source quads"), ("render_triangles", "Render triangles"),
			("bounds", "Local extents (mesh coordinates)"),
			("vertex_colors", "Vertex colors"), ("vertex_normals", "Vertex normals"),
			("face_colors", "Face colors"), ("face_normals", "Face normals"),
			("texcoords", "Texture coordinates (UV)"), ("texindices", "Texture corner indices"),
		):
			value = QLabel("-", info)
			value.setTextInteractionFlags(Qt.TextSelectableByMouse)
			form.addRow(label, value)
			self.info_labels[key] = value
		root.addWidget(info)

		appearance = QGroupBox("Appearance", self)
		form = QFormLayout(appearance)
		form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
		self.render_mode = QComboBox(appearance)
		for label, _ in _RENDER_MODES:
			self.render_mode.addItem(label)
		form.addRow("Render mode", self.render_mode)
		self.edge_color_button = QPushButton("Choose edge color", appearance)
		form.addRow("Edge color", self.edge_color_button)
		self.edge_width = QDoubleSpinBox(appearance)
		self.edge_width.setRange(1.0, 8.0)
		self.edge_width.setDecimals(1)
		self.edge_width.setSingleStep(0.5)
		self.edge_width.setToolTip("Width uses the current OpenGL line-width range and is clamped by the renderer.")
		form.addRow("Edge width", self.edge_width)
		self.edge_note = QLabel("Polygon edge overlays are not included in transparent WBOIT composition.", appearance)
		self.edge_note.setWordWrap(True)
		form.addRow(self.edge_note)
		self.smooth = QCheckBox("Smooth shading", appearance)
		form.addRow(self.smooth)
		self.texture_visible = QCheckBox("Show texture", appearance)
		form.addRow(self.texture_visible)
		self.color_mode = QLabel("Renderer uses available vertex colors before face colors", appearance)
		self.color_mode.setWordWrap(True)
		form.addRow("Mesh colors", self.color_mode)
		root.addWidget(appearance)

		material_box = QGroupBox("Material", self)
		form = QFormLayout(material_box)
		form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
		self.material_combo = QComboBox(material_box)
		form.addRow("Active material", self.material_combo)
		self.color_button = QPushButton("Choose diffuse color", material_box)
		self.color_button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
		form.addRow("Diffuse", self.color_button)
		self.opacity = QDoubleSpinBox(material_box)
		self.opacity.setRange(0.0, 100.0)
		self.opacity.setSuffix(" %")
		self.opacity.setDecimals(1)
		self.opacity.setSingleStep(5.0)
		form.addRow("Opacity", self.opacity)
		root.addWidget(material_box)

		texture_box = QGroupBox("Texture", self)
		texture_layout = QVBoxLayout(texture_box)
		self.texture_status = QLabel("No texture", texture_box)
		self.texture_status.setWordWrap(True)
		texture_layout.addWidget(self.texture_status)
		self.texture_preview = QLabel(texture_box)
		self.texture_preview.setAlignment(Qt.AlignCenter)
		self.texture_preview.setMinimumHeight(1)
		self.texture_preview.setMaximumHeight(96)
		self.texture_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
		texture_layout.addWidget(self.texture_preview)
		buttons = QHBoxLayout()
		self.load_texture = QPushButton("Load or replace", texture_box)
		self.remove_texture = QPushButton("Remove", texture_box)
		buttons.addWidget(self.load_texture)
		buttons.addWidget(self.remove_texture)
		texture_layout.addLayout(buttons)
		root.addWidget(texture_box)
		root.addStretch(1)

		self.render_mode.currentIndexChanged.connect(self._on_render_mode)
		self.edge_color_button.clicked.connect(self._on_edge_color)
		self.edge_width.valueChanged.connect(self._on_edge_width)
		self.smooth.toggled.connect(self._on_smooth)
		self.texture_visible.toggled.connect(self._on_texture_visible)
		self.material_combo.currentIndexChanged.connect(self._on_material)
		self.color_button.clicked.connect(self._on_color)
		self.opacity.valueChanged.connect(self._on_opacity)
		self.load_texture.clicked.connect(self._on_load_texture)
		self.remove_texture.clicked.connect(self._on_remove_texture)

	@staticmethod
	def _attribute_state(array, expected_count, columns=None):
		"""Summarize an attribute array without repairing or validating its contents."""
		count = len(array) if array is not None and hasattr(array, "__len__") else 0
		if count == 0:
			return "absent"
		if columns is not None and (getattr(array, "ndim", None) != 2
				or array.shape[1] != columns):
			return f"inconsistent shape {getattr(array, 'shape', None)}"
		if count == expected_count:
			return f"available ({count:,})"
		return f"incomplete ({count:,} / {expected_count:,})"

	@staticmethod
	def _texture_image(material):
		image = getattr(material, "dTexImage", None)
		return image if image is not None and not image.isNull() else None

	def updateProperties(self):
		"""Refresh from the selected mesh without firing edit signals."""
		obj = self.obj_ref()
		if obj is None:
			self.setEnabled(False)
			return
		self.setEnabled(True)
		widgets = (self.render_mode, self.edge_width, self.smooth, self.texture_visible,
			self.material_combo, self.opacity)
		previous = [widget.blockSignals(True) for widget in widgets]
		try:
			vertex_count = len(obj.m_vertices)
			polygon_mode = obj.hasPolygonTopology()
			if polygon_mode:
				triangles, quads = obj.sourcePolygonTypeCounts()
				derived_triangles = len(obj.m_faces)
				if obj.polygonCount() == 0:
					mesh_type = "authoritative polygon (empty)"
				elif triangles and not quads:
					mesh_type = "authoritative triangles"
				elif quads and not triangles:
					mesh_type = "quads"
				else:
					mesh_type = "mixed polygons"
				polygons = int(obj.polygonCount())
			else:
				triangles = len(obj.m_faces)
				quads = 0
				polygons = triangles
				derived_triangles = triangles
				mesh_type = "legacy triangles" if triangles else "legacy triangles (empty)"
			self.info_labels["vertices"].setText(f"{vertex_count:,}")
			self.info_labels["type"].setText(mesh_type)
			self.info_labels["polygons"].setText(f"{polygons:,}")
			self.info_labels["triangles"].setText(f"{triangles:,}" if polygon_mode else f"{triangles:,} (legacy faces)")
			self.info_labels["quads"].setText(f"{quads:,}" if polygon_mode else "—")
			self.info_labels["render_triangles"].setText(f"{derived_triangles:,}")
			valid, bb_min, bb_max = obj.getLocalBB()
			if valid:
				dimensions = [float(bb_max[i] - bb_min[i]) for i in range(3)]
				self.info_labels["bounds"].setText(" x ".join(f"{value:.5g}" for value in dimensions))
			else:
				self.info_labels["bounds"].setText("empty")
			self.info_labels["vertex_colors"].setText(self._attribute_state(obj.m_vcolors, vertex_count, 4))
			self.info_labels["vertex_normals"].setText(self._attribute_state(obj.m_vnormals, vertex_count, 3))
			self.info_labels["face_colors"].setText(self._attribute_state(obj.m_fcolors, len(obj.m_faces), 4))
			self.info_labels["face_normals"].setText(self._attribute_state(obj.m_fnormals, len(obj.m_faces), 3))
			self.info_labels["texcoords"].setText(self._attribute_state(obj.m_tcoords, len(obj.m_tcoords), 2))
			self.info_labels["texindices"].setText(self._attribute_state(obj.m_tindices, len(obj.m_faces), 3))

			legacy_mode = {GL_TRIANGLES: "faces", GL_LINES: "triangles", GL_POINTS: "vertices"}
			display_mode = obj.edge_display_mode or legacy_mode.get(obj.gl_renderAs, "faces")
			mode_index = next((i for i, (_, value) in enumerate(_RENDER_MODES)
				if value == display_mode), 0)
			self.render_mode.setCurrentIndex(mode_index)
			self.edge_color_button.setStyleSheet(
				"background-color: rgb({},{},{});".format(*[round(v * 255) for v in obj.edge_color]))
			self.edge_width.setValue(float(obj.edge_width))
			edge_controls = obj.edge_display_mode in ('edges', 'faces_edges')
			self.edge_color_button.setEnabled(edge_controls)
			self.edge_width.setEnabled(edge_controls)
			self.edge_note.setVisible(obj.edge_display_mode == 'faces_edges')
			self.smooth.setChecked(bool(obj.b_renderSmooth))
			self.texture_visible.setChecked(bool(obj.b_renderTexture))
			self.material_combo.clear()
			for name in obj.materials:
				self.material_combo.addItem(name if name else "Default", name)
			active_index = self.material_combo.findData(obj.currentMaterial)
			self.material_combo.setCurrentIndex(max(active_index, 0))
			material = obj.materials.get(obj.currentMaterial)
			self.material_combo.setEnabled(len(obj.materials) > 1)
			if material is not None:
				self.opacity.setValue(float(material.alpha) * 100.0)
				self._update_color_button(material)
				image = self._texture_image(material)
				filename = getattr(material, "dTexFileName", "") or ""
				if image is not None:
					self.texture_status.setText(
						f"{os.path.basename(filename) or 'Embedded image'} — {image.width()} × {image.height()} px")
					pixmap = QPixmap.fromImage(image)
					self.texture_preview.setPixmap(pixmap.scaled(
						self.texture_preview.sizeHint().width() or 240, 88,
						Qt.KeepAspectRatio, Qt.SmoothTransformation))
					self.texture_preview.setToolTip(filename)
					self.texture_visible.setEnabled(True)
					self.texture_visible.setToolTip("")
				else:
					self.texture_status.setText("No texture image")
					self.texture_preview.clear()
					has_uv = (len(obj.m_tindices) == len(obj.m_faces)
						and len(obj.m_tcoords) > 0)
					self.texture_visible.setEnabled(False)
					self.texture_visible.setToolTip("Load a texture image to enable texture rendering." if has_uv else
						"Texture rendering requires UV coordinates and a loaded texture image.")
				self.remove_texture.setEnabled(image is not None or bool(filename))
			self._sync_texture_uv_message(obj)
		finally:
			for widget, was_blocked in zip(widgets, previous):
				widget.blockSignals(was_blocked)

	def _sync_texture_uv_message(self, obj):
		material = obj.materials.get(obj.currentMaterial)
		if material is None or self._texture_image(material) is None:
			return
		has_uv = len(obj.m_tindices) == len(obj.m_faces) and len(obj.m_tcoords) > 0
		self.texture_visible.setEnabled(has_uv)
		self.texture_visible.setToolTip("" if has_uv else "Texture is loaded, but UV coordinates are missing or incomplete.")

	def _update_color_button(self, material):
		color = QColor.fromRgbF(*material.diffuse[:3], float(material.alpha))
		self.color_button.setStyleSheet(
			f"background-color: rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()});")
		self.color_button.setText(color.name(QColor.HexArgb))

	def _active(self):
		return self.obj_ref()

	@pyqtSlot(int)
	def _on_render_mode(self, index):
		obj = self._active()
		if obj is None or not 0 <= index < len(_RENDER_MODES):
			return
		obj.edge_display_mode = _RENDER_MODES[index][1]
		AP.updateAllViews()
		self.edge_color_button.setEnabled(obj.edge_display_mode in ('edges', 'faces_edges'))
		self.edge_width.setEnabled(obj.edge_display_mode in ('edges', 'faces_edges'))
		self.edge_note.setVisible(obj.edge_display_mode == 'faces_edges')

	@pyqtSlot()
	def _on_edge_color(self):
		obj = self._active()
		if obj is None:
			return
		initial = QColor.fromRgbF(*obj.edge_color)
		color = QColorDialog.getColor(initial, self, "Edge color")
		if color.isValid():
			obj.edge_color = (color.redF(), color.greenF(), color.blueF())
			self.edge_color_button.setStyleSheet(
				"background-color: rgb({},{},{});".format(color.red(), color.green(), color.blue()))
			AP.updateAllViews()

	@pyqtSlot(float)
	def _on_edge_width(self, width):
		obj = self._active()
		if obj is not None:
			obj.edge_width = float(width)
			AP.updateAllViews()

	@pyqtSlot(bool)
	def _on_smooth(self, enabled):
		obj = self._active()
		if obj is not None:
			obj.b_renderSmooth = enabled
			AP.updateAllViews()

	@pyqtSlot(bool)
	def _on_texture_visible(self, enabled):
		obj = self._active()
		if obj is not None:
			obj.b_renderTexture = enabled
			AP.updateAllViews()

	@pyqtSlot(int)
	def _on_material(self, index):
		obj = self._active()
		if obj is None or index < 0:
			return
		name = self.material_combo.itemData(index)
		if name not in obj.materials:
			return
		obj.currentMaterial = name
		self.updateProperties()
		AP.updateAllViews()

	@pyqtSlot()
	def _on_color(self):
		obj = self._active()
		if obj is None:
			return
		material = obj.materials.get(obj.currentMaterial)
		if material is None:
			return
		initial = QColor.fromRgbF(*material.diffuse[:3], float(material.alpha))
		selected = QColorDialog.getColor(initial, self, "Diffuse color",
			QColorDialog.ShowAlphaChannel | QColorDialog.DontUseNativeDialog)
		if selected.isValid():
			material.diffuse = [selected.redF(), selected.greenF(), selected.blueF()]
			material.alpha = selected.alphaF()
			self.updateProperties()
			AP.updateAllViews()

	@pyqtSlot(float)
	def _on_opacity(self, value):
		obj = self._active()
		if obj is None:
			return
		material = obj.materials.get(obj.currentMaterial)
		if material is not None:
			material.alpha = value / 100.0
			self._update_color_button(material)
			AP.updateAllViews()

	@pyqtSlot()
	def _on_load_texture(self):
		obj = self._active()
		if obj is None:
			return
		filename, _ = QFileDialog.getOpenFileName(self, "Load mesh texture", "",
			"Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*)")
		if not filename:
			return
		from PyQt5.QtGui import QImage
		image = QImage(filename)
		if image.isNull():
			self.texture_status.setText("Could not load image")
			return
		obj.setMaterialTextureImage(obj.currentMaterial, image, filename)
		self.updateProperties()
		AP.updateAllViews()

	@pyqtSlot()
	def _on_remove_texture(self):
		obj = self._active()
		if obj is None:
			return
		obj.removeMaterialTexture(obj.currentMaterial)
		self.updateProperties()
		AP.updateAllViews()
