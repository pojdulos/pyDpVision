# -*- coding: utf-8 -*-
"""
Created on Sat Nov 25 20:40:37 2023

@author: darek
"""

from abc import ABC, abstractmethod
from PyQt5 import uic
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *

from .propWidget import PropWidget
import weakref
from .. import AP

class PropBaseObject(PropWidget):
	def __init__(self, _obj, parent=None):
		super( PropBaseObject, self ).__init__( parent )
		AP.loadUi('propBaseObject.ui', self)
		self.obj_ref = weakref.ref(_obj)

	@staticmethod
	def create(m, parent = 0):
		return PropWidget.build( [ PropBaseObject(m) ], parent )

	def updateProperties(self):
		obj = self.obj_ref()
		if obj is None:
			self.setEnabled(False)
			return
		self.setEnabled(True)
		w = self.get_subwidgets()
		previous = [widget.blockSignals(True) for widget in w]
		try:
			self.selfVisibleCheck.setChecked(obj.getSelfVisibility())
			self.kidsVisibleCheck.setChecked(obj.getKidsVisibility())
			self.labelEdit.setText(obj.label)
			self.descrEdit.setText(obj.description)
			self.selectedCheck.setChecked(obj.checked)
		finally:
			for widget, was_blocked in zip(w, previous):
				widget.blockSignals(was_blocked)

	@pyqtSlot(bool)
	def onChangedKidsVisibility(self, b):
		obj = self.obj_ref()
		if obj is None:
			return
		obj.setKidsVisibility(b)
		AP.mainWin.dock["workspace"].refreshAll()
		AP.updateAllViews()

	@pyqtSlot(bool)
	def onChangedSelfVisibility(self, b):
		obj = self.obj_ref()
		if obj is None:
			return
		obj.setSelfVisibility(b)
		AP.mainWin.dock["workspace"].refreshAll()
		AP.updateAllViews()

	@pyqtSlot(bool)
	def onChangedSelection(self, b):
		print('PropBaseObject: checked' if b else 'PropBaseObject: unchecked')
		obj = self.obj_ref()
		if obj is None:
			return
		obj.checked = b
		self.object_updated.emit(obj)

	@pyqtSlot(str)
	def onChangedLabel(self, s):
		obj = self.obj_ref()
		if obj is None:
			return
		obj.label = s
		AP.mainWin.dock["workspace"].refreshAll()
		AP.updateAllViews()

	@pyqtSlot()
	def onDescrChanged(self):
		obj = self.obj_ref()
		if obj is None:
			return
		obj.description = self.descrEdit.toPlainText()


