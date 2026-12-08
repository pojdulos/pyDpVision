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
		self.spinOrthoViewSize.blockSignals(True)
		self.spinOrthoViewSize.setDecimals(6)
		self.spinOrthoViewSize.setRange(GLViewer.ORTHO_VIEW_SIZE_MIN, GLViewer.ORTHO_VIEW_SIZE_MAX)
		self.spinNearPlaneMm.setRange(0.0001, 1e9)
		self.spinNearPlaneMm.setDecimals(4)
		self.spinDefaultViewSize.setDecimals(12)
		self.spinOrthoViewSize.blockSignals(False)
		self.rot = _viewer.transform.getEulerAnglesDeg()
		self.tra = _viewer.transform.getTranslation()
		self.obj_ref = weakref.ref(_viewer)
		# wypełnij combobox jednostkami z viewera i podłącz slot
		self.comboDisplayUnit.clear()
		for unit in _viewer._UNIT_SCALES:
			self.comboDisplayUnit.addItem(unit)
		self.comboDisplayUnit.currentTextChanged.connect(self.onDisplayUnitChanged)
		self.spinNearPlaneMm.valueChanged.connect(self.onNearPlaneChanged)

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
				self.radioPersp, self.spinAngleOfView, self.spinDefaultViewSize, \
				self.comboDisplayUnit, self.spinNearPlaneMm }
		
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

		self.updateMatrix(viewer.transform)

		for i in w: i.blockSignals(False)

	def	updateMatrix(self, transform:Transform):
		mat	= transform.toNumPy()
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
		if viewer._fixed_orientation is not None:
			return
		r = d - self.rot[0]
		viewer.transform.rotate(r, [1, 0, 0])
		self.rot[0] = d
		viewer.update()
	
	@pyqtSlot(float)
	def changedRotY(self, d ):
		viewer : GLViewer = self.obj_ref()
		if viewer._fixed_orientation is not None:
			return
		r = d - self.rot[1]
		viewer.transform.rotate(r, [0, 1, 0])
		self.rot[1] = d
		viewer.update()

	@pyqtSlot(float)
	def changedRotZ(self, d ):
		viewer : GLViewer = self.obj_ref()
		if viewer._fixed_orientation is not None:
			return
		r = d - self.rot[2]
		viewer.transform.rotate(r, [0, 0, 1])
		self.rot[2] = d
		viewer.update()

	@pyqtSlot(float)
	def onChangedRotation(self, d):
		viewer : GLViewer = self.obj_ref()
		if viewer._fixed_orientation is not None:
			return
		x, y, z = self.spinViewRotX.value(), self.spinViewRotY.value(), self.spinViewRotZ.value()
		rx, ry, rz = x - self.tra[0], y - self.tra[1], z - self.tra[2]
		
		viewer.transform.rotate(rz, [0, 0, 1])
		viewer.transform.rotate(ry, [0, 1, 0])
		viewer.transform.rotate(rx, [1, 0, 0])

		self.rot = [x, y, z]
		viewer.update()

	@pyqtSlot(float)
	def changedTraXYZ(self, d):
		viewer : GLViewer = self.obj_ref()
		x, y, z = self.spinViewTransX.value(), self.spinViewTransY.value(), self.spinViewTransZ.value()

		tx, ty, tz = x - self.tra[0], y - self.tra[1], z - self.tra[2]
		
		viewer.transform.translate(tx, ty, tz)
		self.tra = [x, y, z]
		viewer.update()

	@pyqtSlot()
	def onBackgroundColorButton(self):
		viewer : GLViewer = self.obj_ref()
		color = QColorDialog.getColor( viewer._fBgColor, self, "Select background color", QColorDialog.DontUseNativeDialog)
		if color.isValid():
			viewer._fBgColor = color
			self.updateBgColorButton( color )
			viewer.update()
	
	@pyqtSlot(int)
	def changedAngle(self, i ):
		viewer : GLViewer = self.obj_ref()
		viewer._dViewingAngle = i
		viewer.recalcView()
		viewer.update()
	
	@pyqtSlot(float)
	def changedOrthoViewSize(self, d):
		viewer : GLViewer = self.obj_ref()
		if (viewer is None or not np.isfinite(d) or
				d < GLViewer.ORTHO_VIEW_SIZE_MIN or d > GLViewer.ORTHO_VIEW_SIZE_MAX):
			return
		viewer._dOrthoViewSize = float(d)
		viewer.recalcView()
		viewer.update()

	@pyqtSlot(bool)
	def radioPropToggled(self, t):
		viewer : GLViewer = self.obj_ref()
		if viewer._fixed_orientation is not None:
			return
		if t:
			viewer._projection = GLViewer.Projection.PERSPECTIVE
		else:
			viewer._projection = GLViewer.Projection.ORTHOGONAL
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

	@pyqtSlot(str)
	def onDisplayUnitChanged(self, unit: str):
		"""Zmiana jednostki wyświetlania viewera — odświeża wszystkie widoki."""
		viewer : GLViewer = self.obj_ref()
		if viewer is None:
			return
		viewer.set_display_unit(unit)
		viewer.update()
		self.updateProperties()

	@pyqtSlot(float)
	def onNearPlaneChanged(self, value):
		viewer: GLViewer = self.obj_ref()
		if viewer is not None:
			viewer.set_near_plane_mm(value)
