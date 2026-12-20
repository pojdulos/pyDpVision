# -*- coding: utf-8 -*-
"""
Created on Fri Nov 24 10:50:11 2023

@author: pojdulos
"""

from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *

from dpVision.volumetric import Volumetric

from .dialogSiftParameters import DialogSiftParameters
from .dialogVolumetricPreview import DialogVolumetricPreview
from .dialogVolumetricMetadata import DialogVolumetricMetadata
from .taskManager import FunctionTaskRunner

import numpy as np
import traceback

from .. import AP, Transform, VirtualTransform, PointCloud

class ContextMenu(QMenu):
	extra_menu_factories = []

	@classmethod
	def register_extra_menu_factory(cls, factory):
		"""Register one callback returning an optional extra submenu for the current object."""
		if factory not in cls.extra_menu_factories:
			cls.extra_menu_factories.append(factory)

	@classmethod
	def unregister_extra_menu_factory(cls, factory):
		"""Remove one previously registered extra submenu factory."""
		if factory in cls.extra_menu_factories:
			cls.extra_menu_factories.remove(factory)

	def __init__(self, obj=None, parent=None):
		super( ContextMenu, self ).__init__( parent )
		self.m_obj = obj

		action = QAction("Create plane", self)
		action.triggered.connect(self.slot_create_plane)
		self.addAction(action)

		if self.m_obj is None:
			action = QAction("Create empty model", self)
			action.triggered.connect(self.slotCreateEmptyModel)
			self.addAction(action)

			self.addSeparator()
			self.addMenu(AP.mainWin.menuWorkspace)
			self.addMenu(AP.mainWin.menuCamera)
		else:
			action = QAction("Create empty submodel", self)
			action.triggered.connect(self.slotCreateEmptyModel)
			self.addAction(action)
			self.addSeparator()
			self.addMenu(self.create_move_menu())
			self.addMenu(self.create_copy_menu())
			if callable(getattr(self.m_obj, "addChild", None)):
				self.addMenu(self.create_virtual_transform_menu())
			if self.m_obj.hasType('GridData64'):
				self.addSeparator()
				self.addMenu(self.create_grid_menu())
			elif self.m_obj.hasType('PointCloud') or self.m_obj.hasType('Mesh'):
				self.addSeparator()
				self.addMenu(self.create_point_cloud_menu())
			elif self.m_obj.hasType('Volumetric'):
				self.addSeparator()
				self.addMenu(self.create_volumetric_menu())
			elif self.m_obj.hasType('DHJoint'):
				self.addSeparator()
				self.addMenu(self.create_dhjoint_menu())
			elif self.m_obj.hasType('DHModel'):
				self.addSeparator()
				self.addMenu(self.create_dhmodel_menu())
			elif self.m_obj.hasType('Image'):
				self.addSeparator()
				self.addMenu(self.create_image_menu())
			for factory in tuple(self.extra_menu_factories):
				extra_menu = factory(self, self.m_obj)
				if extra_menu is not None:
					self.addSeparator()
					self.addMenu(extra_menu)

		self.addSeparator()
		action = QAction("Refresh tree", self)
		action.triggered.connect(self.refreshTree)
		self.addAction(action)

	def create_dhmodel_menu(self):
		menu = QMenu("dh model...", self)
		action = QAction("export subtree", self)
		action.triggered.connect(self.export_DHModel)
		menu.addAction(action)
		return menu

	def create_dhjoint_menu(self):
		menu = QMenu("dh joint...", self)
		action = QAction("export subtree", self)
		action.triggered.connect(self.export_subtree)
		menu.addAction(action)
		action = QAction("view as vector", self)
		action.triggered.connect(
			lambda: (
				setattr(self.m_obj, 'view_as_vector', True), 
				AP.updateAllViews(), 
				AP.updateProperties()
			)
		)
		menu.addAction(action)
		action = QAction("view as arm", self)
		action.triggered.connect(
			lambda: (
				setattr(self.m_obj, 'view_as_vector', False),
				AP.updateAllViews(), 
				AP.updateProperties()
			)
		)
		menu.addAction(action)
		menu.addSeparator()
		set_menu = QMenu("set as...", self)
		menu.addMenu(set_menu)
		action = QAction("revolute", self)
		action.triggered.connect(
			lambda: (
				self.m_obj.set_type(type='R'), 
				AP.updateAllViews(), 
				AP.updateProperties()
			))
		set_menu.addAction(action)
		action = QAction("prismatic", self)
		action.triggered.connect(
			lambda: (
				self.m_obj.set_type(type='P'), 
				AP.updateAllViews(), 
				AP.updateProperties()
			))
		set_menu.addAction(action)
		action = QAction("fixed", self)
		action.triggered.connect(
			lambda: (
				self.m_obj.set_type(type='F'), 
				AP.updateAllViews(), 
				AP.updateProperties()
			))
		set_menu.addAction(action)

		add_menu = QMenu("add segment...", self)
		menu.addMenu(add_menu)
		action = QAction("revolute", self)
		action.triggered.connect(
			lambda: 
				self.dhjoint_add_segment(type='R')
			)
		add_menu.addAction(action)
		action = QAction("prismatic", self)
		action.triggered.connect(
			lambda: 
				self.dhjoint_add_segment(type='P')
			)
		add_menu.addAction(action)
		action = QAction("fixed", self)
		action.triggered.connect(
			lambda: 
				self.dhjoint_add_segment(type='F')
			)
		add_menu.addAction(action)
		return menu

	def export_subtree(self):
		fileName = QFileDialog.getSaveFileName( self, "Save File", "", "*.json")
		
		if fileName[0] != '':
			self.m_obj.export_subtree(fileName[0])

	def export_DHModel(self):
		fileName = QFileDialog.getSaveFileName( self, "Save File", "", "*.json")
		dict = self.m_obj.subtree_to_dict()
		with open(fileName[0], 'w') as f:
			import json
			json.dump(dict, f, indent=4)

	def create_image_menu(self):
		menu = QMenu("image...", self)
		action = QAction("save as PNG...", self)
		action.triggered.connect(self.image_save_as_png)
		menu.addAction(action)
		return menu

	def create_grid_menu(self):
		menu = QMenu("grid...", self)
		action = QAction("convert to mesh", self)
		action.triggered.connect(self.grid_convert_to_mesh)
		menu.addAction(action)
		return menu

	def create_point_cloud_menu(self):
		menu = QMenu("point cloud...", self)
		action = QAction("invert normals for vertices", self)
		action.triggered.connect(self.point_cloud_invert_normals)
		menu.addAction(action)
		action = QAction("export as .obj", self)
		action.triggered.connect(self.point_cloud_export_as_obj)
		menu.addAction(action)
		if self.m_obj.hasType('Mesh'):
			menu.addSeparator()
			action = QAction("convert to point cloud", self)
			action.triggered.connect(self.mesh_convert_to_point_cloud)
			menu.addAction(action)
			action = QAction("convert to grid 2.5D", self)
			action.triggered.connect(self.mesh_convert_to_grid)
			menu.addAction(action)
		return menu

	def create_volumetric_menu(self):
		menu = QMenu("volumetric...", self)
		action = QAction("slice preview", self)
		action.triggered.connect(self.volumetric_slice_preview)
		menu.addAction(action)
		menu.addSeparator()
		action = QAction("set metadata", self)
		action.triggered.connect(self.volumetric_set_metadata)
		menu.addAction(action)
		action = QAction("resample to global grid", self)
		action.triggered.connect(self.volumetric_resample_to_global_grid)
		menu.addAction(action)
		action = QAction("resample to another volume grid", self)
		action.triggered.connect(self.volumetric_resample_to_other_volume)
		menu.addAction(action)
		menu.addSeparator()
		action = QAction("create SIFT cloud", self)
		action.triggered.connect(self.volumetric_sift)
		menu.addAction(action)
		action = QAction("marching cube", self)
		action.triggered.connect(self.volumetric_marching_cube)
		menu.addAction(action)
		
		return menu

	def create_move_menu(self):
		menu = QMenu("move to...", self)
		menu.setIcon(QIcon(":/icons/MoveTo.ico"))
		action = QAction("...new model", self)
		action.setData(None)
		action.triggered.connect(self.move_to)
		menu.addAction(action)
		menu.addSeparator()

		for m in AP.mainWin.workspace.m_data:
			if m != self.m_obj and m != self.m_obj.parent: 
				if not len(m.children()):
					action = QAction(m.label, self)
					action.setData(m)
					action.triggered.connect(self.move_to)
					menu.addAction(action)
				else:
					menu.addMenu(self.create_move_submenu(m.label, m))
		return menu

	def create_copy_menu(self):
		"""Build copy-scope submenus, each with scene destinations."""
		menu = QMenu("copy...", self)
		menu.setIcon(QIcon(":/icons/Copy.ico"))
		menu.addMenu(self.create_copy_destination_menu("object only...", False))
		menu.addMenu(self.create_copy_destination_menu("object with descendants...", True))
		return menu

	def create_virtual_transform_menu(self):
		"""Offer scene objects as targets for a read-only virtual relation."""
		menu = QMenu("create virtual transform...", self)
		for obj in AP.mainWin.workspace.m_data:
			if isinstance(obj, VirtualTransform):
				continue
			if obj.children():
				menu.addMenu(self.create_virtual_transform_submenu(obj.label, obj))
			else:
				self._add_virtual_transform_target(menu, obj)
		return menu

	def create_virtual_transform_submenu(self, label, obj):
		"""Add a target and its descendants as nested menu choices."""
		menu = QMenu(label, self)
		self._add_virtual_transform_target(menu, obj, "... use this object")
		for child in obj.children():
			if isinstance(child, VirtualTransform):
				continue
			if child.children():
				menu.addMenu(self.create_virtual_transform_submenu(child.label, child))
			else:
				self._add_virtual_transform_target(menu, child)
		return menu

	def _add_virtual_transform_target(self, menu, target, label=None):
		if target is self.m_obj:
			return
		action = QAction(label or target.label, self)
		action.triggered.connect(
			lambda checked=False, child=target: self.create_virtual_transform(child)
		)
		menu.addAction(action)

	@pyqtSlot(object)
	def create_virtual_transform(self, child):
		if self.m_obj is None or child is None or child is self.m_obj:
			return
		virtual_transform = VirtualTransform(self.m_obj, child)
		AP.addObject(virtual_transform, self.m_obj)
		AP.updateProperties()

	def create_copy_destination_menu(self, title, copy_subtree):
		"""Build destination choices for one copy scope."""
		menu = QMenu(title, self)
		action = QAction("...workspace root", self)
		action.triggered.connect(
			lambda checked=False, target=None, include_children=copy_subtree:
				self.copy_to(target, include_children)
		)
		menu.addAction(action)
		menu.addSeparator()

		for obj in AP.mainWin.workspace.m_data:
			if obj is self.m_obj:
				continue
			if obj.children():
				menu.addMenu(self.create_copy_submenu(obj.label, obj, copy_subtree))
			else:
				action = QAction(obj.label, self)
				action.triggered.connect(
					lambda checked=False, target=obj, include_children=copy_subtree:
						self.copy_to(target, include_children)
				)
				menu.addAction(action)
		return menu

	def create_copy_submenu(self, label, obj, copy_subtree):
		"""Add one destination node and recursively expose its descendants."""
		menu = QMenu(label, self)
		action = QAction(".. here ..", self)
		action.triggered.connect(
			lambda checked=False, target=obj, include_children=copy_subtree:
				self.copy_to(target, include_children)
	)
		menu.addAction(action)
		menu.addSeparator()

		for child in obj.children():
			if child is self.m_obj:
				continue
			if child.children():
				menu.addMenu(self.create_copy_submenu(child.label, child, copy_subtree))
			else:
				action = QAction(child.label, self)
				action.triggered.connect(
					lambda checked=False, target=child, include_children=copy_subtree:
						self.copy_to(target, include_children)
				)
				menu.addAction(action)
		return menu

	def create_move_submenu(self, label, obj):
		menu2 = QMenu(label, self)
		action = QAction(".. here ..", self)
		action.setData(obj)
		action.triggered.connect(self.move_to)
		menu2.addAction(action)
		menu2.addSeparator()

		for m in obj.children():
			if m != self.m_obj and m != self.m_obj.parent: 
				if not len(m.children()):
					action = QAction(m.label, self)
					action.setData(m)
					action.triggered.connect(self.move_to)
					menu2.addAction(action)
				else:
					menu2.addMenu( self.create_move_submenu(m.label, m) )
		return menu2

	@pyqtSlot()
	def dhjoint_add_segment(self, type='R'):
		child = self.m_obj.create(type=type)
		AP.addObject( child, self.m_obj )
		AP.updateAllViews()

	@pyqtSlot()
	def point_cloud_export_as_obj(self):
		fileName = QFileDialog.getSaveFileName( self, "Save File", "", "*.obj")
		
		if fileName[0] != '':
			self.m_obj.export_as_obj(fileName[0])

	@pyqtSlot()
	def image_save_as_png(self):
		fileName, _ = QFileDialog.getSaveFileName(self, "Save Image", "", "PNG (*.png)")
		if fileName:
			if not fileName.lower().endswith('.png'):
				fileName += '.png'
			self.m_obj.save(fileName)

	@pyqtSlot()
	def point_cloud_invert_normals(self):
		self.m_obj.invert_normals()
		self.m_obj.vBuf = None
		AP.updateAllViews()

		
	@pyqtSlot()
	def volumetric_slice_preview(self):
		"""Open a 2D preview dialog for orthogonal volumetric slices."""
		dlg = DialogVolumetricPreview(self.m_obj, parent=AP.mainWin)
		dlg.exec_()

	@pyqtSlot()
	def volumetric_set_metadata(self):
		dlg = DialogVolumetricMetadata(self.m_obj)
		if dlg.exec():
			print("OK")
			AP.updateAllViews()

	@pyqtSlot()
	def volumetric_resample_to_global_grid(self):
		"""Resample the selected volume into an axis-aligned global grid using its current hierarchy transform."""
		vol : Volumetric = self.m_obj
		global_matrix = np.asarray(vol.getGlobalTransformation(), dtype=np.float64)
		source_origin_world, source_basis_world, source_spacing_xyz = vol.get_volume_geometry()
		linear_part = global_matrix[:3, :3]
		if np.linalg.det(linear_part) == 0.0:
			QMessageBox.warning(AP.mainWin, "Volumetric", "Global transformation is singular and cannot be resampled.")
			return

		source_shape_xyz = np.array([vol.shape[2], vol.shape[1], vol.shape[0]], dtype=np.float64)
		max_indices_xyz = np.maximum(source_shape_xyz - 1.0, 0.0)
		local_corners = []
		for x_idx in (0.0, max_indices_xyz[0]):
			for y_idx in (0.0, max_indices_xyz[1]):
				for z_idx in (0.0, max_indices_xyz[2]):
					local_corner = source_origin_world + source_basis_world @ np.array([
						x_idx * source_spacing_xyz[0],
						y_idx * source_spacing_xyz[1],
						z_idx * source_spacing_xyz[2],
					], dtype=np.float64)
					local_corners.append(local_corner)

		local_corners = np.asarray(local_corners, dtype=np.float64)
		global_corners = (global_matrix @ np.column_stack((local_corners, np.ones(len(local_corners), dtype=np.float64))).T).T[:, :3]
		global_min = global_corners.min(axis=0).astype(np.float32)
		global_max = global_corners.max(axis=0).astype(np.float32)

		source_step_world = np.column_stack([
			linear_part @ (source_basis_world[:, axis_idx] * source_spacing_xyz[axis_idx])
			for axis_idx in range(3)
		]).astype(np.float64)
		default_spacing = float(max(np.min(np.linalg.norm(source_step_world, axis=0)), 1e-3))
		voxel_size, ok = QInputDialog.getDouble(
			AP.mainWin,
			"Resample To Global Grid",
			"Target isotropic voxel size [world units]:",
			default_spacing,
			0.0001,
			1000.0,
			4,
		)
		if not ok:
			return

		target_spacing_xyz = np.array([voxel_size, voxel_size, voxel_size], dtype=np.float32)
		target_basis_world = np.eye(3, dtype=np.float32)
		target_extent_xyz = np.maximum(global_max - global_min, 0.0)
		target_shape_xyz = np.maximum(1, np.ceil(target_extent_xyz / target_spacing_xyz).astype(np.int32) + 1)
		target_origin_world = global_min

		QApplication.setOverrideCursor(Qt.WaitCursor)
		try:
			resampled = vol.resample_to_grid(
				target_origin_world=target_origin_world,
				target_basis_world=target_basis_world,
				target_spacing_xyz=target_spacing_xyz,
				target_shape_zyx=(int(target_shape_xyz[2]), int(target_shape_xyz[1]), int(target_shape_xyz[0])),
				interpolation="linear",
				fill_value=float(vol.m_min),
				label_suffix="global",
				source_world_from_target_world=np.linalg.inv(global_matrix),
			)
		except Exception as error:
			QApplication.restoreOverrideCursor()
			QMessageBox.critical(AP.mainWin, "Volumetric", str(error))
			return
		QApplication.restoreOverrideCursor()

		AP.addObject(resampled, parent=None)

	def _collect_objects_by_type_recursive(self, root, object_type):
		"""Collect objects of the requested type from the scene subtree rooted at `root`."""
		matches = []
		if isinstance(root, object_type):
			matches.append(root)
		for child in root.children():
			matches.extend(self._collect_objects_by_type_recursive(child, object_type))
		return matches

	def _object_path_label(self, obj):
		"""Build a readable path label for object pickers in context menus."""
		parts = []
		current = obj
		while current is not None:
			parts.append(current.label)
			current = current.parent
		return "/".join(reversed(parts))

	@pyqtSlot()
	def volumetric_resample_to_other_volume(self):
		"""Resample the selected volume directly into the voxel grid of another volume."""
		source_vol : Volumetric = self.m_obj
		all_volumes = self._collect_objects_by_type_recursive(AP.mainWin.workspace, Volumetric)
		candidate_volumes = [vol for vol in all_volumes if vol is not source_vol]
		if not candidate_volumes:
			QMessageBox.information(AP.mainWin, "Volumetric", "No other volumetric object is available in the workspace.")
			return

		path_labels = [self._object_path_label(vol) for vol in candidate_volumes]
		selected_label, ok = QInputDialog.getItem(
			AP.mainWin,
			"Resample To Another Volume Grid",
			"Target volume:",
			path_labels,
			0,
			False,
		)
		if not ok:
			return

		target_vol = candidate_volumes[path_labels.index(selected_label)]
		source_global_transform = np.asarray(source_vol.getGlobalTransformation(), dtype=np.float32)
		target_global_transform = np.asarray(target_vol.getGlobalTransformation(), dtype=np.float32)

		QApplication.setOverrideCursor(Qt.WaitCursor)
		try:
			resampled = source_vol.resample_like_global(
				other_volumetric=target_vol,
				source_global_transform=source_global_transform,
				target_global_transform=target_global_transform,
				interpolation="linear",
				fill_value=float(source_vol.m_min),
				label_suffix=f"as_{target_vol.label}",
			)
		except Exception as error:
			QApplication.restoreOverrideCursor()
			QMessageBox.critical(AP.mainWin, "Volumetric", str(error))
			return
		QApplication.restoreOverrideCursor()

		AP.addObject(resampled, parent=target_vol.parent)

	@pyqtSlot()
	def volumetric_sift(self):
		nfeatures=0
		nOctaveLayers=3
		contrastThreshold=0.04
		edgeThreshold=10.0
		sigma=1.6
		factor=1

		dlg = DialogSiftParameters(
			nfeatures=nfeatures, 
			nOctaveLayers=nOctaveLayers, 
			contrastThreshold=contrastThreshold, 
			edgeThreshold=edgeThreshold, 
			sigma=sigma, 
			factor=factor )

		if dlg.exec():
			nfeatures, nOctaveLayers, contrastThreshold, edgeThreshold, sigma, factor = dlg.get_fields()

			try:
				cloud = self.m_obj.sift_cloud(
					nfeatures=nfeatures, nOctaveLayers=nOctaveLayers,
					contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold,
					sigma=sigma, factor=factor)
			except (ValueError, TypeError) as error:
				QMessageBox.warning(AP.mainWin, "SIFT geometry unavailable", str(error))
				return

			AP.addObject(cloud, self.m_obj)
			AP.updateAllViews()

	@pyqtSlot()
	def volumetric_marching_cube(self):
		vol : Volumetric = self.m_obj
		
		dlg = QDialog()
		AP.loadUi('dlgMarchingCube.ui', dlg)

		dlg.factor_spin.setValue(1)

		dlg.thresh_auto_radio.setChecked(True)

		spin : QDoubleSpinBox = dlg.thresh_spin
		spin.setMinimum(vol.m_volume.min())
		spin.setMaximum(vol.m_volume.max())
		spin.setValue(vol.m_minDisplWin)

		dlg.sigma_auto_radio.setChecked(True)
		dlg.sigma_spin.setValue(0.0) # auto

		if dlg.exec():
			factor    = dlg.factor_spin.value()
			sigma     = None if dlg.sigma_auto_radio.isChecked() else dlg.sigma_spin.value()
			threshold = None if dlg.thresh_auto_radio.isChecked() else vol.m_minDisplWin if dlg.thresh_displ_radio.isChecked() else dlg.thresh_spin.value()
			close_boundary = dlg.closeBoundaryBox.isChecked()

			denoise_3d = dlg.denoise3dBox.isChecked()
			kwargs = dict(factor=factor, sigma_mm=sigma, threshold=threshold,
			              close_boundary=close_boundary, denoise_3d=denoise_3d)

			runner = FunctionTaskRunner(
				vol.marching_cube_compute,
				label=f"Marching Cube: {getattr(vol, 'label', 'Volumetric')}",
				kind="compute",
				progress_text="Obliczam marching cubes...",
				inject_progress=True,
				**kwargs,
			)

			def handle_success(result):
				from dpVision.mesh import Mesh
				vertices, faces = result
				mesh = Mesh.create(vertices=vertices, faces=faces, invert_normals=True)
				AP.addObject(mesh, vol)

			def handle_error(error):
				QMessageBox.critical(None, "Marching Cube – błąd", str(error))

			AP.mainWin.taskManager.start_runner(
				runner,
				on_success=handle_success,
				on_error=handle_error,
				kind="compute",
				label=f"Marching Cube: {getattr(vol, 'label', 'Volumetric')}",
			)

	@pyqtSlot()
	def refreshTree(self):
		AP.mainWin.dock["workspace"].refreshAll()

	@pyqtSlot()
	def mesh_convert_to_grid(self):
		grid = self.m_obj.to_grid25D()
		if grid is None:
			QMessageBox.warning(None, "Convert to grid", "Nie można przekonwertować — dane nie tworzą regularnego gridu 2.5D.")
			return
		parent = self.m_obj.parent
		AP.addObject(grid, parent)
		AP.updateAllViews()
		AP.updateProperties()

	@pyqtSlot()
	def mesh_convert_to_point_cloud(self):
		pc = PointCloud()
		pc.label = f"{self.m_obj.label}_cloud"
		pc.m_vertices = np.array(self.m_obj.m_vertices, dtype=np.float32, copy=True)
		if getattr(self.m_obj, 'm_vcolors', np.empty((0, 4))).shape[0] == len(pc.m_vertices):
			pc.m_vcolors = np.array(self.m_obj.m_vcolors, dtype=np.ubyte, copy=True)
		if getattr(self.m_obj, 'm_vnormals', np.empty((0, 3))).shape[0] == len(pc.m_vertices):
			pc.m_vnormals = np.array(self.m_obj.m_vnormals, dtype=np.float32, copy=True)
		parent = self.m_obj.parent
		AP.addObject(pc, parent)
		AP.updateAllViews()
		AP.updateProperties()

	@pyqtSlot()
	def grid_convert_to_mesh(self):
		mesh = self.m_obj.to_mesh()
		if mesh is None:
			QMessageBox.warning(None, "Convert to mesh", "Nie można przekonwertować gridu do siatki.")
			return
		parent = self.m_obj.parent
		AP.addObject(mesh, parent)
		AP.updateAllViews()
		AP.updateProperties()

	@pyqtSlot()
	def slotCreateEmptyModel(self):
		AP.addObject(Transform(), self.m_obj)

	@pyqtSlot()
	def slot_create_plane(self):
		from .. import AnnotationPlane
		AP.addObject(AnnotationPlane(), self.m_obj)

	@pyqtSlot()
	def move_to(self):
		if self.m_obj is None: return
		
		action = self.sender()
		newParent = action.data()
		oldParent = self.m_obj.parent

		_m0 = oldParent.getGlobalTransformation() if oldParent else np.eye(4, dtype=np.float64)
		_m1 = newParent.getGlobalTransformation() if newParent else np.eye(4, dtype=np.float64)

		newModel = Transform()
		newModel.matrix = Transform.fromTo(m0 = _m0, m1 = _m1)

		AP.removeObject(child=self.m_obj, parent=oldParent)
		AP.addObject(child=newModel, parent=newParent)
		AP.addObject(child=self.m_obj, parent=newModel)

		AP.updateAllViews()

	def copy_to(self, new_parent=None, copy_subtree=False):
		if self.m_obj is None: return
		try:
			clone = (self.m_obj.deep_copy_subtree() if copy_subtree
				else self.m_obj.deep_copy())
			base_label = f"{self.m_obj.label}_copy"
			siblings = (AP.mainWin.workspace.m_data if new_parent is None
				else new_parent.children())
			used_labels = {obj.label for obj in siblings}
			clone.label = base_label
			suffix = 2
			while clone.label in used_labels:
				clone.label = f"{base_label}_{suffix}"
				suffix += 1
			AP.addObject(child=clone, parent=new_parent)
			AP.updateProperties()
		except Exception as error:
			details = traceback.format_exc()
			print(details)
			message = QMessageBox(QMessageBox.Warning, "Copy object",
				"Could not copy object.", QMessageBox.Ok, self)
			message.setInformativeText(str(error))
			message.setDetailedText(details)
			message.exec_()
			return
