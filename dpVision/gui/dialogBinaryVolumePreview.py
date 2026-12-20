"""Bounded orthogonal mask previews backed by BinaryVolume slice accessors."""

import numpy as np
from PyQt5.QtCore import Qt, QSize, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QDialog, QGridLayout, QLabel, QSlider, QVBoxLayout


class DialogBinaryVolumePreview(QDialog):
	"""Navigate XY, XZ and YZ binary mask slices without unpacking the volume."""
	def __init__(self, volume, parent=None):
		super().__init__(parent)
		self.volume = volume
		self._data_revision = volume.data_revision
		self._geometry_revision = volume.geometry_revision
		self.setWindowTitle(f"BinaryVolume slices: {volume.label}")
		self.resize(1000, 700)
		layout = QGridLayout(self)
		self.views = {}
		self.sliders = {}
		z_size, y_size, x_size = volume.shape_zyx
		definitions = (
			("XY", z_size, 0), ("XZ", y_size, 1), ("YZ", x_size, 2))
		for position, (plane, count, axis) in enumerate(definitions):
			group = QVBoxLayout()
			image = QLabel("Empty grid", self)
			image.setAlignment(Qt.AlignCenter)
			image.setMinimumSize(250, 220)
			image.setStyleSheet("background: #202020; color: white")
			index = QLabel(self)
			slider = QSlider(Qt.Horizontal, self)
			slider.setRange(0, max(0, count - 1))
			slider.setEnabled(count > 0)
			slider.valueChanged.connect(lambda value, p=plane: self.refresh(p, value))
			group.addWidget(image, stretch=1)
			group.addWidget(index)
			group.addWidget(slider)
			layout.addLayout(group, position // 2, position % 2)
			self.views[plane] = (image, index)
			self.sliders[plane] = slider
			if count:
				self.refresh(plane, 0)
		if not volume.voxel_count:
			for image, index in self.views.values():
				image.setText("Empty grid")
				index.setText("No slices")
		self._revision_timer = QTimer(self)
		self._revision_timer.setInterval(250)
		self._revision_timer.timeout.connect(self._refresh_if_modified)
		self._revision_timer.start()

	def _refresh_if_modified(self):
		"""Refresh visible planes after object data or physical geometry changes."""
		if (self._data_revision, self._geometry_revision) == (
			self.volume.data_revision, self.volume.geometry_revision):
			return
		self._data_revision = self.volume.data_revision
		self._geometry_revision = self.volume.geometry_revision
		for plane, slider in self.sliders.items():
			if slider.isEnabled():
				self.refresh(plane, slider.value())

	def resizeEvent(self, event):
		"""Refit physical pixel aspect to the resized view panels."""
		super().resizeEvent(event)
		QTimer.singleShot(0, self._refresh_all)

	def _refresh_all(self):
		for plane, slider in self.sliders.items():
			if slider.isEnabled():
				self.refresh(plane, slider.value())

	def refresh(self, plane, value):
		"""Render one bounded bool plane as black background and white foreground."""
		volume = self.volume
		if plane == "XY":
			data = volume.get_xy_slice(value)
			spacing = (volume.spacing_xyz[0], volume.spacing_xyz[1])
			axis = "Z"
		elif plane == "XZ":
			data = volume.get_xz_slice(value)
			spacing = (volume.spacing_xyz[0], volume.spacing_xyz[2])
			axis = "Y"
		else:
			data = volume.get_yz_slice(value)
			spacing = (volume.spacing_xyz[1], volume.spacing_xyz[2])
			axis = "X"
		image, index = self.views[plane]
		index.setText(f"{plane} at {axis} index {value}")
		if not data.size:
			image.setText("Empty slice")
			image.setPixmap(QPixmap())
			return
		pixels = np.ascontiguousarray(data, dtype=np.uint8) * 255
		height, width = pixels.shape
		qimage = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format_Grayscale8).copy()
		physical_ratio = (width * spacing[0]) / (height * spacing[1])
		view_width = max(1, image.width() - 8)
		view_height = max(1, image.height() - 8)
		if physical_ratio >= view_width / view_height:
			display_size = QSize(view_width, max(1, round(view_width / physical_ratio)))
		else:
			display_size = QSize(max(1, round(view_height * physical_ratio)), view_height)
		image.setText("")
		image.setPixmap(QPixmap.fromImage(qimage).scaled(display_size, Qt.IgnoreAspectRatio,
			Qt.FastTransformation))
