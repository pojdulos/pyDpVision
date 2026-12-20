# -*- coding: utf-8 -*-

"""
Created on Thu Nov 23 13:51:54 2023

@author: pojdulos
"""
from PyQt5.QtCore import *
from PyQt5.QtWidgets import QDockWidget, QSizePolicy, QScrollArea, QVBoxLayout, QWidget
from PyQt5 import uic

from .propVolumetric import PropVolumetric
from .propBinaryVolume import PropBinaryVolume
from .propMotion import PropMotion
from .propWidget import PropWidget
from .propViewer import PropViewer
from .propBaseObject import PropBaseObject
from .propMesh import PropMesh
from .propPointCloud import PropPointCloud
from .propNDimCloud import PropNDimCloud
from .propTransform import PropTransform
from .propVirtualTransform import PropVirtualTransform
# PropVirtualXRay is registered by plugins/virtRTG/pluginMain.py when the plugin loads.
from .propAnnotation import PropAnnotation
from .propAnnotationElipsoide import PropAnnotationElipsoide
from .propAnnotationPlane import PropAnnotationPlane
from .propAnnotationPoint import PropAnnotationPoint
from .propAnnotationSphere import PropAnnotationSphere
from .propGridData64 import PropGridData64
from .propSphereGrid import PropSphereGrid
from .propDHJoint import PropDHJoint
from .propImage import PropImage

from .. import BaseObject, Object, Annotation, AP

class DockWidgetProperties(QDockWidget):
	object_updated = pyqtSignal(QObject)

	def __init__(self, parent):
		super().__init__(parent)
		#uic.loadUi('dpVision/gui/forms/dockWidgetProperties.ui', self)
		AP.loadUi('dockWidgetProperties.ui', self)
		
		self.m_scroll = QScrollArea()
	
		policy = self.m_scroll.sizePolicy()
	
		policy.setVerticalStretch(1)
		policy.setHorizontalStretch(1)
	
		self.m_layout = QVBoxLayout(self.m_scroll)
	
		self.setWidget(self.m_scroll)
	
		self.m_widget = PropWidget()

		
		self.properties_map = {
			Object: {
				'Transform': PropTransform,
				'DHJoint': PropDHJoint,
				'Mesh' : PropMesh,
				'PointCloud' : PropPointCloud,
				'GridData64' : PropGridData64,
				'SphereGrid' : PropSphereGrid,
				'NDimCloud': PropNDimCloud,
				'Image': PropImage,
				'Motion': PropMotion,
				'Volumetric': PropVolumetric,
				'BinaryVolume': PropBinaryVolume,
				# 'VirtualXRay' is injected here by the virtRTG plugin at runtime.
				'default': PropBaseObject,
			},
			Annotation: {
				'AnnotationElipsoide': PropAnnotationElipsoide,
				'AnnotationPlane': PropAnnotationPlane,
				'AnnotationPoint': PropAnnotationPoint,
				'AnnotationSphere': PropAnnotationSphere,
				'default': PropAnnotation,
			},
			BaseObject: {
				'VirtualTransform': PropVirtualTransform,
				'default': PropBaseObject
			},
		}

		self.addWidgetToScrollArea(self.m_widget)
	
	@pyqtSlot(QObject)	
	def selectionChanged( self, obj ):
		if obj is None:
			self.m_widget = PropWidget()
			self.m_widget.object_updated.connect(self.on_object_updated_by_widget)
			self.addWidgetToScrollArea(self.m_widget)
			return
		name = obj.__class__.__name__
		#print(name+" selected")

		if name == 'GLViewer':
			self.m_widget = PropViewer.create(obj, self)
		else:
			not_found = True
			for category in self.properties_map.keys():
				if obj.hasCategory(category):
					if name in self.properties_map[category].keys():
						self.m_widget = self.properties_map[category][name].create(obj, self)
					else:
						self.m_widget = self.properties_map[category]['default'].create(obj, self)
					not_found = False
					break
			if not_found:
				self.m_widget = PropWidget()

		self.m_widget.object_updated.connect(self.on_object_updated_by_widget)
		self.addWidgetToScrollArea(self.m_widget)
		self.updateProperties()

	@pyqtSlot(QObject)
	def on_object_updated_by_widget(self, obj):
		print('DockWidgetProperties.on_object_updated_by_widget()')
		self.object_updated.emit(obj)

	def updateProperties(self):
		if not self.m_widget is None:
			self.m_widget.updateProperties()
		self.update()

	def updateCameraPose(self):
		"""Refresh only the active viewer's read-only camera pose values."""
		if self.m_widget is None:
			return
		for widget in [self.m_widget] + self.m_widget.findChildren(QWidget):
			update_pose = getattr(widget, "updateCameraPose", None)
			if callable(update_pose):
				update_pose()

	def isShowingViewer(self, viewer):
		"""Return whether the current composite panel contains this viewer's controls."""
		widgets = [self.m_widget] + self.m_widget.findChildren(QWidget)
		for widget in widgets:
			viewer_ref = getattr(widget, "obj_ref", None)
			if callable(viewer_ref) and viewer_ref() is viewer:
				return True
		return False

	def addWidgetToScrollArea(self, widget):
		"""Install one property widget into the scroll area without vertically squashing it."""
		if not widget is None:
			widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
			widget.setMinimumWidth(0)
			widget.adjustSize()
	
		self.m_scroll.setWidgetResizable(True)
		self.m_scroll.setWidget(widget)


	def loadPlugin(self):
		pass
    
	def runSelectedPlugin(self):
		pass
    
	def removeSelectedPlugin(self):
		pass
    
	def currentItemChanged(self):
		pass
    
