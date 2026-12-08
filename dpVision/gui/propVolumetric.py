# -*- coding: utf-8 -*-
"""
Created on Sat Nov 25 20:40:37 2023

@author: darek
"""

from abc import ABC, abstractmethod
from PyQt5 import uic
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
import numpy as np

from .. import AP

from .propWidget import PropWidget
from .propBaseObject import PropBaseObject

import weakref
from .volumetricVoiControls import VolumetricVoiControls

class PropVolumetric(PropWidget):
	def __init__(self, _obj, parent=None):
		super( PropVolumetric, self ).__init__( parent )
		#uic.loadUi('dpVision/gui/forms/propVolumetric.ui', self)
		AP.loadUi('propVolumetric.ui', self)

		self.obj_ref = weakref.ref(_obj)
		self._pending_update_obj_ref = None
		self._pending_update_workspace_token = None
		self._expensive_update_timer = QTimer(self)
		self._expensive_update_timer.setSingleShot(True)
		self._expensive_update_timer.setInterval(300)
		self._expensive_update_timer.timeout.connect(self._apply_debounced_update)
		self._relax_ui_constraints()
		self.voi_controls = VolumetricVoiControls(
			_obj, self, show_preview_button=True, update_views=False)
		self.volTK.layout().insertWidget(1, self.voi_controls)
		self.surfaceSplatCheckBox = QCheckBox("SPLAT-SURFACE (opaque boundary)", self)
		self.surfaceSplatCheckBox.setChecked(_obj.m_renderSurfaceSplats)
		self.surfaceSplatCheckBox.toggled.connect(self.on_surface_splats_toggled)
		self.surfaceSplatSizeSpin = QDoubleSpinBox(self)
		self.surfaceSplatSizeSpin.setRange(1.0, 64.0)
		self.surfaceSplatSizeSpin.setValue(_obj.surface_splat_size)
		self.surfaceSplatSizeSpin.setPrefix("surface point size ")
		self.surfaceSplatSizeSpin.valueChanged.connect(self.on_surface_splat_size_changed)
		self.surfaceSplatLightingCheckBox = QCheckBox("SPLAT-SURFACE lighting", self)
		self.surfaceSplatLightingCheckBox.setChecked(_obj.surface_splat_lighting)
		self.surfaceSplatLightingCheckBox.toggled.connect(self.on_surface_splat_lighting_toggled)
		self.refreshSurfaceSplatButton = QPushButton("Refresh surface after direct data edits", self)
		self.refreshSurfaceSplatButton.clicked.connect(self.on_refresh_surface_splats)
		self.volTK.layout().insertWidget(4, self.surfaceSplatCheckBox)
		self.volTK.layout().insertWidget(5, self.surfaceSplatSizeSpin)
		self.volTK.layout().insertWidget(6, self.surfaceSplatLightingCheckBox)
		self.volTK.layout().insertWidget(7, self.refreshSurfaceSplatButton)
		_obj.voiChanged.connect(self._voi_changed)

		self.f_check = [self.f0CheckBox, self.f1CheckBox, self.f2CheckBox, self.f3CheckBox, self.f4CheckBox, self.f5CheckBox, self.f6CheckBox]
		self.spin_min = [self.f0SpinMin, self.f1SpinMin, self.f2SpinMin, self.f3SpinMin, self.f4SpinMin, self.f5SpinMin, self.f6SpinMin]
		self.spin_max = [self.f0SpinMax, self.f1SpinMax, self.f2SpinMax, self.f3SpinMax, self.f4SpinMax, self.f5SpinMax, self.f6SpinMax]
		for spin in ([self.spinWinMin, self.spinWinMax] + self.spin_min + self.spin_max
				+ [spin for bounds in self.voi_controls.bounds_spins for spin in bounds]):
			spin.editingFinished.connect(self.flush_debounced_update)

	@staticmethod
	def create(m, parent = 0):
		return PropWidget.build( [ PropBaseObject(m), PropVolumetric(m) ], parent )

	def blockAll(self, b):
		for w in {self.spinWinMin, self.spinWinMax,
			self.fastDrawCheckBox, self.renderBoxesCheckBox,
			self.renderSplatsCheckBox, self.splatTransparentCheckBox,
			self.splatHQSortCheckBox,
			self.splatAdditiveCheckBox, self.splatScaleSpin,
			self.surfaceSplatCheckBox, self.surfaceSplatSizeSpin,
			self.surfaceSplatLightingCheckBox,
			self.f0CheckBox, self.f0SpinMin, self.f0SpinMax,
			self.f1CheckBox, self.f1SpinMin, self.f1SpinMax,
			self.f2CheckBox, self.f2SpinMin, self.f2SpinMax,
			self.f3CheckBox, self.f3SpinMin, self.f3SpinMax,
			self.f4CheckBox, self.f4SpinMin, self.f4SpinMax,
			self.f5CheckBox, self.f5SpinMin, self.f5SpinMax,
			self.f6CheckBox, self.f6SpinMin, self.f6SpinMax }:
			w.blockSignals(b)

	def _relax_ui_constraints(self):
		"""Remove fixed-size limits inherited from the legacy volumetric `.ui`."""
		for widget in (self, getattr(self, "volTK", None), getattr(self, "info", None)):
			if widget is None:
				continue
			widget.setMinimumSize(0, 0)
			widget.setMaximumSize(16777215, 16777215)
			widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

		if self.layout() is None:
			self._root_layout = QVBoxLayout(self)
			self._root_layout.setContentsMargins(0, 0, 0, 0)
			self._root_layout.setSpacing(6)
			self.volTK.setParent(self)
			self._root_layout.addWidget(self.volTK)
		else:
			self._root_layout = self.layout()

	def updateProperties(self):
		obj = self.obj_ref()
		self.blockAll(True)

		self.spinWinMin.setValue(obj.m_minDisplWin)
		self.spinWinMin.setMinimum(obj.m_min)

		self.spinWinMax.setValue(obj.m_maxDisplWin)
		self.spinWinMax.setMaximum(obj.m_max)

		self.voi_controls.refresh()

		for idx in range(7):
			self.f_check[idx].setChecked(obj.m_filters[idx][0] != 0)

			self.spin_min[idx].setMinimum(obj.m_min)
			self.spin_min[idx].setValue(obj.m_filters[idx][1])

			self.spin_max[idx].setMaximum(obj.m_max)
			self.spin_max[idx].setValue(obj.m_filters[idx][2])

			self.spin_max[idx].setMinimum(max(obj.m_min,self.spin_min[idx].value()))
			self.spin_min[idx].setMaximum(min(obj.m_max,self.spin_max[idx].value()))

		self.fastDrawCheckBox.setChecked(obj.m_fastDraw)
		self.renderBoxesCheckBox.setChecked(obj.m_renderBoxes)
		self.renderSplatsCheckBox.setChecked(obj.m_renderSplats)
		self.surfaceSplatCheckBox.setChecked(obj.m_renderSurfaceSplats)
		self.surfaceSplatSizeSpin.setValue(obj.surface_splat_size)
		self.surfaceSplatLightingCheckBox.setChecked(obj.surface_splat_lighting)
		self.splatTransparentCheckBox.setChecked(obj.m_splat_transparent)
		self.splatTransparentCheckBox.setEnabled(obj.m_renderSplats)
		self.splatHQSortCheckBox.setChecked(obj.m_splat_hq_sort)
		self.splatHQSortCheckBox.setEnabled(obj.m_renderSplats and not obj.m_splat_transparent)
		self.splatAdditiveCheckBox.setChecked(obj.m_splat_additive)
		self.splatAdditiveCheckBox.setEnabled(obj.m_renderSplats and not obj.m_splat_transparent)
		self.splatScaleSpin.setValue(obj.m_splat_scale)
		self.splatScaleSpin.setEnabled(obj.m_renderSplats)
		self._update_splat_color_button()
		self.splatColorButton.setEnabled(obj.m_renderSplats)

		self.blockAll(False)

	def _workspace_update_token(self):
		"""Identify the current workspace and root collection for pending redraws."""
		workspace = getattr(AP.mainWin, "workspace", None)
		if workspace is None:
			return None
		return id(workspace), id(getattr(workspace, "m_data", None))

	def _object_still_in_workspace(self, obj):
		"""Avoid redrawing a replacement workspace for an object removed in place."""
		workspace = getattr(AP.mainWin, "workspace", None)
		if workspace is None:
			return False
		collect = getattr(workspace, "_get_all_objects_recursive", None)
		if callable(collect):
			return any(candidate is obj for candidate in collect())
		return any(candidate is obj for candidate in getattr(workspace, "m_data", ()))

	def _schedule_debounced_update(self):
		"""Coalesce expensive property redraws without delaying model values."""
		obj = self.obj_ref()
		if obj is None:
			return
		self._pending_update_obj_ref = weakref.ref(obj)
		self._pending_update_workspace_token = self._workspace_update_token()
		self._expensive_update_timer.start()

	def _apply_debounced_update(self):
		obj_ref = self._pending_update_obj_ref
		workspace_token = self._pending_update_workspace_token
		self._pending_update_obj_ref = None
		self._pending_update_workspace_token = None
		if obj_ref is None:
			return
		obj = obj_ref()
		if (obj is not None and self.obj_ref() is obj
				and workspace_token == self._workspace_update_token()
				and self._object_still_in_workspace(obj)):
			AP.updateAllViews()

	def flush_debounced_update(self):
		"""Apply the final property state immediately when editing ends."""
		if self._expensive_update_timer.isActive():
			self._expensive_update_timer.stop()
			self._apply_debounced_update()

	def hideEvent(self, event):
		self.flush_debounced_update()
		super().hideEvent(event)

	def closeEvent(self, event):
		self.flush_debounced_update()
		super().closeEvent(event)


	@pyqtSlot()
	def addColorWidgetButtonClicked(self):
		pass
	
	@pyqtSlot(float)
	def winMinValueChanged(self, val):
		obj = self.obj_ref()
		val = np.round(val,4)
		print(f"win min={val}")

		if val > obj.m_maxDisplWin:
			val = obj.m_maxDisplWin
		elif val < obj.m_min:
			val = obj.m_min

		obj.m_minDisplWin = val
		self.spinWinMax.blockSignals(True)
		self.spinWinMax.setMinimum(val)
		self.spinWinMax.blockSignals(False)
		self._schedule_debounced_update()

	@pyqtSlot(float)
	def winMaxValueChanged(self, val):
		obj = self.obj_ref()
		val = np.round(val,4)
		print(f"win max={val}")

		if val < obj.m_minDisplWin:
			val = obj.m_minDisplWin
		elif val > obj.m_max:
			val = obj.m_max

		obj.m_maxDisplWin = val
		self.spinWinMin.blockSignals(True)
		self.spinWinMin.setMaximum(val)
		self.spinWinMin.blockSignals(False)
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_render_boxes_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_renderBoxes = b
		print(f"render boxes: {b}")
		obj.remove_shader_program()
		AP.updateAllViews()

	@pyqtSlot(bool)
	def on_render_splats_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_renderSplats = b
		if b and obj.m_renderSurfaceSplats:
			obj.m_renderSurfaceSplats = False
			obj.release_surface_splat_gpu_resources()
			self.surfaceSplatCheckBox.blockSignals(True)
			self.surfaceSplatCheckBox.setChecked(False)
			self.surfaceSplatCheckBox.blockSignals(False)
		print(f"gaussian splats: {b}")
		self.splatTransparentCheckBox.setEnabled(b)
		self.splatHQSortCheckBox.setEnabled(b and not obj.m_splat_transparent)
		self.splatAdditiveCheckBox.setEnabled(b and not obj.m_splat_transparent)
		self.splatScaleSpin.setEnabled(b)
		self.splatColorButton.setEnabled(b)
		AP.updateAllViews()

	@pyqtSlot(bool)
	def on_splat_transparent_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_splat_transparent = b
		self.splatHQSortCheckBox.setEnabled(obj.m_renderSplats and not b)
		self.splatAdditiveCheckBox.setEnabled(obj.m_renderSplats and not b)
		AP.updateAllViews()

	@pyqtSlot(bool)
	def on_splat_hq_sort_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_splat_hq_sort = b
		AP.updateAllViews()

	@pyqtSlot(bool)
	def on_splat_additive_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_splat_additive = b
		AP.updateAllViews()

	@pyqtSlot(float)
	def on_splat_scale_changed(self, val):
		obj = self.obj_ref()
		obj.m_splat_scale = val
		AP.updateAllViews()

	def _update_splat_color_button(self):
		obj = self.obj_ref()
		r, g, b = (int(c * 255) for c in obj.m_splat_tint)
		self.splatColorButton.setStyleSheet(f"background-color: rgb({r},{g},{b});")

	@pyqtSlot()
	def on_splat_color_button(self):
		from PyQt5.QtWidgets import QColorDialog
		from PyQt5.QtGui import QColor
		obj = self.obj_ref()
		r, g, b = (int(c * 255) for c in obj.m_splat_tint)
		color = QColorDialog.getColor(QColor(r, g, b), self)
		if color.isValid():
			obj.m_splat_tint = [color.redF(), color.greenF(), color.blueF()]
			self._update_splat_color_button()
			AP.updateAllViews()


	@pyqtSlot(bool)
	def on_f0_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[0][0] = 1 if b else 0
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_f1_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[1][0] = 1 if b else 0
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_f2_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[2][0] = 1 if b else 0
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_f3_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[3][0] = 1 if b else 0
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_f4_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[4][0] = 1 if b else 0
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_f5_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[5][0] = 1 if b else 0
		self._schedule_debounced_update()

	@pyqtSlot(bool)
	def on_f6_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_filters[6][0] = 1 if b else 0
		self._schedule_debounced_update()


	def change_filter_min(self, idx, val):
		obj = self.obj_ref()
		val = np.round(val,4)
		print(f"f{idx} min={val}")

		if val > obj.m_filters[idx][2]:
			val = obj.m_filters[idx][2]
		elif val < obj.m_minDisplWin:
			val = obj.m_minDisplWin

		obj.m_filters[idx][1] = val
		self.spin_max[idx].blockSignals(True)
		self.spin_max[idx].setMinimum(val)
		self.spin_max[idx].blockSignals(False)
		self._schedule_debounced_update()


	@pyqtSlot(float)
	def on_f0_min_changed(self, val):
		self.change_filter_min(0, val)

	@pyqtSlot(float)
	def on_f1_min_changed(self, val):
		self.change_filter_min(1, val)

	@pyqtSlot(float)
	def on_f2_min_changed(self, val):
		self.change_filter_min(2, val)

	@pyqtSlot(float)
	def on_f3_min_changed(self, val):
		self.change_filter_min(3, val)

	@pyqtSlot(float)
	def on_f4_min_changed(self, val):
		self.change_filter_min(4, val)

	@pyqtSlot(float)
	def on_f5_min_changed(self, val):
		self.change_filter_min(5, val)

	@pyqtSlot(float)
	def on_f6_min_changed(self, val):
		self.change_filter_min(6, val)

	def change_filter_max(self, idx, val):
		obj = self.obj_ref()
		val = np.round(val,4)
		print(f"f{idx} max={val}")

		if val < obj.m_filters[idx][1]:
			val = obj.m_filters[idx][1]
		elif val > obj.m_maxDisplWin:
			val = obj.m_maxDisplWin

		obj.m_filters[idx][2] = val
		self.spin_min[idx].blockSignals(True)
		self.spin_min[idx].setMaximum(val)
		self.spin_min[idx].blockSignals(False)
		self._schedule_debounced_update()

	@pyqtSlot(float)
	def on_f0_max_changed(self, val):
		self.change_filter_max(0, val)

	@pyqtSlot(float)
	def on_f1_max_changed(self, val):
		self.change_filter_max(1, val)

	@pyqtSlot(float)
	def on_f2_max_changed(self, val):
		self.change_filter_max(2, val)

	@pyqtSlot(float)
	def on_f3_max_changed(self, val):
		self.change_filter_max(3, val)

	@pyqtSlot(float)
	def on_f4_max_changed(self, val):
		self.change_filter_max(4, val)

	@pyqtSlot(float)
	def on_f5_max_changed(self, val):
		self.change_filter_max(5, val)

	@pyqtSlot(float)
	def on_f6_max_changed(self, val):
		self.change_filter_max(6, val)

	@pyqtSlot(bool)
	def on_fast_draw_checkbox(self, b):
		obj = self.obj_ref()
		obj.m_fastDraw = b
		AP.updateAllViews()

	@pyqtSlot()
	def updateColorFilters():
		pass

	@pyqtSlot()
	def removeFilter():
		pass

	def _voi_changed(self):
		self._schedule_debounced_update()

	def on_surface_splats_toggled(self, enabled):
		obj = self.obj_ref()
		obj.m_renderSurfaceSplats = bool(enabled)
		if not enabled:
			obj.release_surface_splat_gpu_resources()
		if enabled and obj.m_renderSplats:
			obj.m_renderSplats = False
			self.renderSplatsCheckBox.blockSignals(True)
			self.renderSplatsCheckBox.setChecked(False)
			self.renderSplatsCheckBox.blockSignals(False)
		for widget in (self.splatTransparentCheckBox, self.splatHQSortCheckBox,
			self.splatAdditiveCheckBox, self.splatScaleSpin, self.splatColorButton):
			widget.setEnabled(obj.m_renderSplats)
		AP.updateAllViews()

	def on_surface_splat_size_changed(self, value):
		obj = self.obj_ref()
		obj.surface_splat_size = float(value)
		AP.updateAllViews()

	def on_surface_splat_lighting_toggled(self, enabled):
		obj = self.obj_ref()
		obj.surface_splat_lighting = bool(enabled)
		AP.updateAllViews()

	def on_refresh_surface_splats(self):
		obj = self.obj_ref()
		obj.refresh_surface_splats()
		AP.updateAllViews()
