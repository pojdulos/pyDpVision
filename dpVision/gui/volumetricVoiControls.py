"""Shared inclusive voxel-range editor for properties and slice previews."""

from PyQt5.QtWidgets import QGroupBox, QGridLayout, QLabel, QSpinBox, QPushButton, QMessageBox

from ..globals import AP


class VolumetricVoiControls(QGroupBox):
	"""Edit a volume's VOI and create independent cropped scene objects."""

	def __init__(self, volumetric, parent=None, show_preview_button=False, update_views=True):
		super().__init__('VOI', parent)
		self.volumetric = volumetric
		self.update_views = bool(update_views)
		self.bounds_spins = []
		layout = QGridLayout(self)
		layout.addWidget(QLabel('From'), 0, 1)
		layout.addWidget(QLabel('Through'), 0, 2)
		for axis, label in enumerate(('X / columns', 'Y / rows', 'Z / slices')):
			layout.addWidget(QLabel(label), axis + 1, 0)
			spins = []
			for end in range(2):
				spin = QSpinBox()
				spin.setKeyboardTracking(False)
				spin.setToolTip('Voxel indices start at 0. Both endpoints are included.')
				spin.valueChanged.connect(self._bounds_edited)
				layout.addWidget(spin, axis + 1, end + 1)
				spins.append(spin)
			self.bounds_spins.append(spins)
		self.size_label = QLabel()
		self.size_label.setWordWrap(True)
		layout.addWidget(self.size_label, 4, 0, 1, 3)
		reset = QPushButton('Full volume')
		reset.clicked.connect(volumetric.reset_voi)
		layout.addWidget(reset, 5, 0)
		self.copy_button = QPushButton('Copy VOI')
		self.copy_button.setToolTip('Create a new volume in the workspace. Save it using the usual Save action.')
		self.copy_button.clicked.connect(self.copy_voi)
		layout.addWidget(self.copy_button, 5, 1, 1, 2)
		if show_preview_button:
			preview = QPushButton('Select VOI in 2D...')
			preview.clicked.connect(self.open_preview)
			layout.addWidget(preview, 6, 0, 1, 3)
		volumetric.voiChanged.connect(self.refresh)
		self.refresh()

	def refresh(self):
		"""Synchronize limits before values, including volumes larger than 99 voxels."""
		bounds = self.volumetric.get_voi_bounds()
		for (low, high), size, (begin, end) in zip(bounds, self.volumetric.shape[::-1], self.bounds_spins):
			begin.blockSignals(True)
			end.blockSignals(True)
			begin.setRange(0, high)
			end.setRange(low, size - 1)
			begin.setValue(low)
			end.setValue(high)
			begin.blockSignals(False)
			end.blockSignals(False)
		sizes = [high - low + 1 for low, high in bounds]
		self.size_label.setText('Size (X, Y, Z): ' + ' x '.join(map(str, sizes)) + ' voxels')

	def _bounds_edited(self):
		self.volumetric.set_voi_bounds([(lo.value(), hi.value()) for lo, hi in self.bounds_spins])
		if self.update_views:
			AP.updateAllViews()

	def copy_voi(self):
		"""Insert the crop beside its source so inherited transforms are preserved."""
		try:
			cropped = self.volumetric.extract_voi()
		except (ValueError, MemoryError) as error:
			QMessageBox.warning(self, 'Copy VOI', str(error))
			return
		AP.addObject(cropped, parent=self.volumetric.parent)

	def open_preview(self):
		"""Open the existing synchronized preview with rectangle selection enabled."""
		from .dialogVolumetricPreview import DialogVolumetricPreview
		dialog = DialogVolumetricPreview(self.volumetric, parent=AP.mainWin)
		dialog.voi_select_check.setChecked(True)
		dialog.show()
