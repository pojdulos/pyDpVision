# -*- coding: utf-8 -*-
"""
Created on Sat Nov 25 20:40:37 2023

@author: darek
"""

from abc import ABC, abstractmethod
import numpy as np
from PyQt5 import uic
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QVector3D

from .. import AP,Transform
import weakref
from .gLViewer import GLViewer
from .propWidget import PropWidget

class PropViewer(PropWidget):
	def __init__(self, _viewer : GLViewer, parent=None):
		super( PropViewer, self ).__init__( parent )
		AP.loadUi('propViewer.ui', self)
		panel_policy = self.sizePolicy()
		panel_policy.setHorizontalPolicy(QSizePolicy.Ignored)
		self.setSizePolicy(panel_policy)
		self.setMinimumWidth(0)
		for control in (
			self.spinDefaultViewSize, self.spinNearPlaneMm, self.spinAngleOfView,
			self.spinOrthoViewSize, self.spinProjectionReferenceDepth,
			self.spinNavigationScale, self.spinNavigationSpeed,
			self.spinViewRotX, self.spinViewRotY,
			self.spinViewRotZ, self.spinViewTransX, self.spinViewTransY,
			self.spinViewTransZ, self.checkPreserveViewWhenChangingUnits,
		):
			policy = control.sizePolicy()
			policy.setHorizontalPolicy(QSizePolicy.Ignored)
			control.setSizePolicy(policy)
			control.setMinimumWidth(0)
		for label in (self.label_displayUnit, self.label_nearPlane,
				self.labelCameraPosition, self.labelCameraForward, self.labelCameraUp,
				self.matrixLabel):
			label.setWordWrap(True)
		for control_type in (QLabel, QRadioButton):
			for control in self.findChildren(control_type):
				policy = control.sizePolicy()
				policy.setHorizontalPolicy(QSizePolicy.Ignored)
				control.setSizePolicy(policy)
				control.setMinimumWidth(0)
				if isinstance(control, QLabel):
					control.setWordWrap(True)
		policy = self.groupCameraPose.sizePolicy()
		policy.setHorizontalPolicy(QSizePolicy.Ignored)
		self.groupCameraPose.setSizePolicy(policy)
		self.groupCameraPose.setMinimumWidth(0)
		for group in self.findChildren(QGroupBox):
			policy = group.sizePolicy()
			policy.setHorizontalPolicy(QSizePolicy.Ignored)
			group.setSizePolicy(policy)
			group.setMinimumWidth(0)
		policy = self.widget_5.sizePolicy()
		policy.setHorizontalPolicy(QSizePolicy.Ignored)
		self.widget_5.setSizePolicy(policy)
		self.widget_5.setMinimumWidth(0)
		initialization_controls = (
			self.spinOrthoViewSize, self.spinProjectionReferenceDepth,
			self.spinNavigationScale, self.spinNavigationSpeed,
		)
		for control in initialization_controls:
			control.blockSignals(True)
		self.spinOrthoViewSize.setDecimals(6)
		self.spinOrthoViewSize.setRange(GLViewer.ORTHO_VIEW_SIZE_MIN, GLViewer.ORTHO_VIEW_SIZE_MAX)
		for control in (self.spinProjectionReferenceDepth, self.spinNavigationScale):
			control.setDecimals(9)
			control.setRange(1e-12, 1e12)
		self.spinNavigationSpeed.setDecimals(6)
		self.spinNavigationSpeed.setRange(1e-6, 1e6)
		print('PROP D', flush=True)
		self.spinNearPlaneMm.setRange(0.0001, 1e9)
		self.spinNearPlaneMm.setDecimals(4)
		self.spinDefaultViewSize.setDecimals(12)
		for control in initialization_controls:
			control.blockSignals(False)
		self.rot = _viewer.transform.getEulerAnglesDeg()
		self.tra = _viewer.transform.getTranslation()
		self.obj_ref = weakref.ref(_viewer)
		# wypełnij combobox jednostkami z viewera i podłącz slot
		self.comboDisplayUnit.clear()
		for unit in _viewer._UNIT_SCALES:
			self.comboDisplayUnit.addItem(unit)
		self.comboDisplayUnit.currentTextChanged.connect(self.onDisplayUnitChanged)
		self.spinNearPlaneMm.valueChanged.connect(self.onNearPlaneChanged)
		self.checkPreserveViewWhenChangingUnits.setChecked(
			GLViewer.preserve_view_when_changing_units_setting())
		self.checkPreserveViewWhenChangingUnits.toggled.connect(
			self.onPreserveViewWhenChangingUnitsChanged)
		self.btnResetScale.clicked.connect(self.onResetScale)

	@staticmethod
	def create(m, parent = 0):
		return PropWidget.build( [ PropViewer(m) ], parent )


	def updateProperties(self):
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return

		w = {	self.spinViewRotX, self.spinViewRotY, self.spinViewRotZ, \
	   			self.spinViewTransX, self.spinViewTransY, self.spinViewTransZ, \
			self.bgColorButton, self.radioOrtho, self.spinOrthoViewSize, \
			self.spinProjectionReferenceDepth, self.spinNavigationScale, \
			self.spinNavigationSpeed, \
			self.radioPersp, self.spinAngleOfView, self.spinDefaultViewSize, \
				self.comboDisplayUnit, self.spinNearPlaneMm,
				self.checkPreserveViewWhenChangingUnits }
		
		for i in w: i.blockSignals(True)

		self.updateBgColorButton( viewer._fBgColor )

		self.rot = viewer.transform.getEulerAnglesDeg()
		self.tra = viewer.transform.getTranslation()
		
		self.spinViewRotX.setValue( self.rot[0] )
		self.spinViewRotY.setValue( self.rot[1] )
		self.spinViewRotZ.setValue( self.rot[2] )

		self.spinViewTransX.setValue( self.tra[0] )
		self.spinViewTransY.setValue( self.tra[1] )
		self.spinViewTransZ.setValue( self.tra[2] )

		isOrtho = viewer._projection == GLViewer.Projection.ORTHOGONAL

		self.radioOrtho.setChecked(isOrtho)
		self.spinOrthoViewSize.setValue(viewer._dOrthoViewSize)
		self.spinProjectionReferenceDepth.setValue(float(getattr(
			viewer, "_projection_reference_distance", viewer._dCurrentViewSize)))
		self.spinNavigationScale.setValue(float(getattr(
			viewer, "movement_scale", viewer._dCurrentViewSize)))
		self.spinNavigationSpeed.setValue(float(getattr(viewer, "movement_speed", 1.0)))
		unit = getattr(viewer, "display_unit", "")
		self.labelProjectionReferenceDepth.setText(
			f"Projection reference depth ({unit}):" if unit else
			"Projection reference depth:")
		self.labelNavigationScale.setText(
			f"Navigation scale ({unit}):" if unit else "Navigation scale:")
		self.spinOrthoViewSize.setSingleStep(max(viewer._dOrthoViewSize * 0.01, GLViewer.ORTHO_VIEW_SIZE_MIN))
		self.spinOrthoViewSize.setEnabled(isOrtho)

		isPersp = not isOrtho

		self.radioPersp.setChecked(isPersp)
		fixed = viewer._fixed_orientation is not None
		self.radioPersp.setEnabled(not fixed)
		self.radioOrtho.setEnabled(not fixed)
		for control in (self.spinViewRotX, self.spinViewRotY, self.spinViewRotZ):
			control.setEnabled(not fixed)
		self.spinAngleOfView.setValue(viewer._dViewingAngle)
		self.spinAngleOfView.setEnabled(isPersp)
		self.spinNearPlaneMm.setValue(getattr(viewer, "near_plane_mm", 10.0))

		self.orthoWidget.setVisible(isOrtho)
		self.perspWidget.setVisible(isPersp)

		current_size = float(viewer._dCurrentViewSize)
		if np.isfinite(current_size) and current_size > 0.0:
			self.spinDefaultViewSize.setRange(min(1.0, current_size),
				max(1e7, current_size))
		self.spinDefaultViewSize.setValue(current_size)

		idx = self.comboDisplayUnit.findText(viewer.display_unit)
		if idx >= 0:
			self.comboDisplayUnit.setCurrentIndex(idx)
		self.checkPreserveViewWhenChangingUnits.setChecked(
			GLViewer.preserve_view_when_changing_units_setting())

		self.updateMatrix(viewer.transform)
		self.updateCameraPose()

		for i in w: i.blockSignals(False)

	def updateCameraPose(self):
		"""Refresh the read-only observer pose in Workspace coordinates."""
		viewer = self.obj_ref()
		if viewer is None:
			return
		if not hasattr(viewer, "_camera_workspace_pose"):
			return
		eye, forward = viewer._camera_workspace_pose()
		up = viewer._camera_workspace_direction(viewer._camera.up)
		if eye is None or forward is None or up is None:
			self.labelCameraPositionValue.setText("Unavailable")
			self.labelCameraForwardValue.setText("Unavailable")
			self.labelCameraUpValue.setText("Unavailable")
			return
		forward = np.asarray(forward, dtype=float)
		length = float(np.linalg.norm(forward))
		if not np.isfinite(length) or length <= 1e-12:
			self.labelCameraPositionValue.setText("Unavailable")
			self.labelCameraForwardValue.setText("Unavailable")
			self.labelCameraUpValue.setText("Unavailable")
			return
		forward /= length
		self.labelCameraPositionValue.setText(", ".join(f"{v:.3f}" for v in eye))
		self.labelCameraForwardValue.setText(", ".join(f"{v:.5f}" for v in forward))
		self.labelCameraUpValue.setText(", ".join(f"{v:.5f}" for v in up))

	def	updateMatrix(self, transform:Transform):
		mat	= transform.toNumPy()
		self.matrixTable.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
		self.matrixTable.blockSignals(True)
		for row in range(4):
			for	col in range(4):
				value = mat[row, col]
				item = self.matrixTable.item(row,	col)
				if	item is None:
					item = QTableWidgetItem()
					self.matrixTable.setItem(row, col, item)
				item.setText(f"{value:.6f}")
		self.matrixTable.blockSignals(False)


	def updateBgColorButton(self, col):
		s = "background-color: rgb(" + str(col.red()) + ", " + str(col.green()) + ", " + str(col.blue()) + ");"
		self.bgColorButton.setStyleSheet(s)

	@pyqtSlot(float)
	def changedRotX(self, d ):
		viewer : GLViewer = self.obj_ref()
		if viewer is None or viewer._fixed_orientation is not None:
			return
		r = d - self.rot[0]
		viewer.transform.rotate(r, [1, 0, 0])
		self.rot[0] = d
		viewer.update()
		viewer._refresh_active_viewer_properties(camera_pose_only=True)
	
	@pyqtSlot(float)
	def changedRotY(self, d ):
		viewer : GLViewer = self.obj_ref()
		if viewer is None or viewer._fixed_orientation is not None:
			return
		r = d - self.rot[1]
		viewer.transform.rotate(r, [0, 1, 0])
		self.rot[1] = d
		viewer.update()
		viewer._refresh_active_viewer_properties(camera_pose_only=True)

	@pyqtSlot(float)
	def changedRotZ(self, d ):
		viewer : GLViewer = self.obj_ref()
		if viewer is None or viewer._fixed_orientation is not None:
			return
		r = d - self.rot[2]
		viewer.transform.rotate(r, [0, 0, 1])
		self.rot[2] = d
		viewer.update()
		viewer._refresh_active_viewer_properties(camera_pose_only=True)

	@pyqtSlot(float)
	def onChangedRotation(self, d):
		viewer : GLViewer = self.obj_ref()
		if viewer is None or viewer._fixed_orientation is not None:
			return
		x, y, z = self.spinViewRotX.value(), self.spinViewRotY.value(), self.spinViewRotZ.value()
		rx, ry, rz = x - self.tra[0], y - self.tra[1], z - self.tra[2]
		
		viewer.transform.rotate(rz, [0, 0, 1])
		viewer.transform.rotate(ry, [0, 1, 0])
		viewer.transform.rotate(rx, [1, 0, 0])

		self.rot = [x, y, z]
		viewer.update()
		viewer._refresh_active_viewer_properties(camera_pose_only=True)

	@pyqtSlot(float)
	def changedTraXYZ(self, d):
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return
		x, y, z = self.spinViewTransX.value(), self.spinViewTransY.value(), self.spinViewTransZ.value()

		tx, ty, tz = x - self.tra[0], y - self.tra[1], z - self.tra[2]
		
		viewer.transform.translate(tx, ty, tz)
		self.tra = [x, y, z]
		viewer.update()
		viewer._refresh_active_viewer_properties(camera_pose_only=True)

	@pyqtSlot()
	def onBackgroundColorButton(self):
		viewer : GLViewer = self.obj_ref()
		color = QColorDialog.getColor( viewer._fBgColor, self, "Select background color", QColorDialog.DontUseNativeDialog)
		if color.isValid():
			viewer._fBgColor = color
			self.updateBgColorButton( color )
			viewer.update()
	
	@pyqtSlot(float)
	def changedAngle(self, angle):
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return
		viewer._dViewingAngle = float(np.clip(
			angle, GLViewer.OBSERVER_FOV_MIN_DEG, GLViewer.OBSERVER_FOV_MAX_DEG))
		viewer.recalcView()
		viewer.update()
	
	@pyqtSlot(float)
	def changedOrthoViewSize(self, d):
		viewer : GLViewer = self.obj_ref()
		if (viewer is None or not np.isfinite(d) or
				d < GLViewer.ORTHO_VIEW_SIZE_MIN or d > GLViewer.ORTHO_VIEW_SIZE_MAX):
			return
		viewer.set_orthographic_view_size(d)

	@pyqtSlot(float)
	def changedProjectionReferenceDepth(self, value):
		viewer = self.obj_ref()
		if viewer is None or not np.isfinite(value) or value <= 0.0:
			return
		viewer.set_projection_reference_depth(value)

	@pyqtSlot(float)
	def changedNavigationScale(self, value):
		viewer = self.obj_ref()
		if viewer is None or not np.isfinite(value) or value <= 0.0:
			return
		viewer.set_navigation_scale(value)

	@pyqtSlot(float)
	def changedNavigationSpeed(self, value):
		viewer = self.obj_ref()
		if viewer is None or not np.isfinite(value) or value <= 0.0:
			return
		viewer.set_navigation_speed(value)

	@pyqtSlot(bool)
	def radioPropToggled(self, t):
		viewer : GLViewer = self.obj_ref()
		if viewer is None or viewer._fixed_orientation is not None:
			return
		if t:
			viewer.applyProjection(GLViewer.Projection.PERSPECTIVE)
		else:
			viewer.applyProjection(GLViewer.Projection.ORTHOGONAL)
		viewer.recalcView()
		viewer.update()
		self.updateProperties()

	def onClearMatrixButton(self):
		viewer : GLViewer = self.obj_ref()
		viewer.transform.reset()
		if viewer._fixed_center is not None:
			viewer.transform.setTranslation(*(-viewer._fixed_center *
				viewer.view_transform_snapshot().display_scale))
		AP.mainWin.dock['properties'].updateProperties()
		AP.updateAllViews()

	@pyqtSlot(float)
	def onDefaultViewSizeChanged(self, val):
		"""Zapisuje nową domyślną skalę sceny i od razu przelicza widok."""
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return
		viewer._dCurrentViewSize = val
		if viewer._fixed_orientation is not None:
			viewer._dDefaultViewSize = val
		viewer.setViewScale(val)
		self.updateProperties()

	@pyqtSlot()
	def onResetView(self):
		"""Przywraca kamerę i transformację do stanu domyślnego dla bieżącej skali."""
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return
		viewer.resetView()
		self.updateProperties()

	@pyqtSlot()
	def onResetScale(self):
		"""Reset only the current scale while keeping unit and navigation mode."""
		viewer = self.obj_ref()
		if viewer is None:
			return
		self.spinDefaultViewSize.blockSignals(True)
		self.spinDefaultViewSize.setValue(1.0)
		self.spinDefaultViewSize.blockSignals(False)
		self.onDefaultViewSizeChanged(1.0)

	@pyqtSlot(bool)
	def onPreserveViewWhenChangingUnitsChanged(self, enabled):
		"""Save the camera interaction preference without changing the view."""
		GLViewer.set_preserve_view_when_changing_units_setting(enabled)

	@pyqtSlot(str)
	def onDisplayUnitChanged(self, unit: str):
		"""Zmiana jednostki wyświetlania viewera — odświeża wszystkie widoki."""
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return
		viewer.set_display_unit(
			unit, preserve_view=self.checkPreserveViewWhenChangingUnits.isChecked())
		viewer.update()
		self.updateProperties()

	@pyqtSlot(float)
	def onNearPlaneChanged(self, value):
		viewer: GLViewer = self.obj_ref()
		if viewer is not None:
			viewer.set_near_plane_mm(value)
