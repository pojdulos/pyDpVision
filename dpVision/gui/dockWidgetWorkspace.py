# -*- coding: utf-8 -*-

# import dpVision.gui.dpVision_rc
from .contextMenu import ContextMenu
import uuid

from PyQt5 import uic
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *

class DeselectableTreeView(QTreeView):
	clickedSomewhere = pyqtSignal(QModelIndex)

	def __init__(self, parent):
		super().__init__(parent)
		self.dragged_object = None
		self.drop_intent_resolver = None
		self.drop_handler = None
		self.drag_source_snapshot = None
		self.drag_source_is_current = None
		self._drag_mime_token = None
		self._drag_parent = None
		self._drag_siblings = None
		self._drop_line_y = None
		
	def mousePressEvent(self, event):
		index = self.indexAt(event.pos())

		if (not index.isValid()):
			self.selectionModel().clear()

		self.clickedSomewhere.emit(index)
		QTreeView.mousePressEvent(self, event)

	def startDrag(self, supportedActions):
		self._clearDragState()
		index = self.currentIndex()
		self.dragged_object = index.sibling(index.row(), 0).data(Qt.UserRole) if index.isValid() else None
		snapshot = self.drag_source_snapshot(self.dragged_object) if (
			self.drag_source_snapshot is not None and self.dragged_object is not None
		) else None
		if snapshot is None or not (supportedActions & Qt.MoveAction):
			self._clearDragState()
			return
		self._drag_parent, self._drag_siblings = snapshot
		self._drag_mime_token = uuid.uuid4().hex.encode("ascii")
		self._drop_line_y = None
		try:
			drag = QDrag(self)
			mime_data = QMimeData()
			mime_data.setData("application/x-pydpvision-workspace-sibling", QByteArray(self._drag_mime_token))
			drag.setMimeData(mime_data)
			item_rect = self.visualRect(index.sibling(index.row(), 0))
			if item_rect.isValid():
				drag.setPixmap(self.viewport().grab(item_rect))
				drag.setHotSpot(QPoint(12, max(1, item_rect.height() // 2)))
			# This explicit QDrag has no QAbstractItemView source-side row cleanup.
			drag.exec_(Qt.MoveAction, Qt.MoveAction)
		finally:
			self._clearDragState()

	def _clearDragState(self):
		self.dragged_object = None
		self._drag_mime_token = None
		self._drag_parent = None
		self._drag_siblings = None
		self._drop_line_y = None
		self.viewport().update()

	def _isValidInternalDrag(self, event):
		if self.dragged_object is None or event.source() is not self:
			return False
		mime_data = event.mimeData()
		mime_type = "application/x-pydpvision-workspace-sibling"
		if not mime_data.hasFormat(mime_type):
			return False
		if bytes(mime_data.data(mime_type)) != self._drag_mime_token:
			return False
		return self.drag_source_is_current is not None and self.drag_source_is_current(
			self.dragged_object, self._drag_parent, self._drag_siblings
		)

	def dragEnterEvent(self, event):
		if self._isValidInternalDrag(event):
			event.acceptProposedAction()
		else:
			event.ignore()

	def dragMoveEvent(self, event):
		if not self._isValidInternalDrag(event):
			self._drop_line_y = None
			event.ignore()
			self.viewport().update()
			return
		# Keep QAbstractItemView's edge auto-scroll timer; dropEvent remains fully
		# custom, so the Qt model never performs a second row mutation.
		super().dragMoveEvent(event)
		intent = self.drop_intent_resolver(event.pos(), self.dragged_object) if self.drop_intent_resolver else None
		if intent is None:
			self._drop_line_y = None
			event.ignore()
		else:
			_anchor, _after, self._drop_line_y = intent
			event.acceptProposedAction()
		self.viewport().update()

	def dragLeaveEvent(self, event):
		self._drop_line_y = None
		self.viewport().update()
		event.accept()

	def dropEvent(self, event):
		if not self._isValidInternalDrag(event):
			self._drop_line_y = None
			self.viewport().update()
			event.ignore()
			return
		intent = self.drop_intent_resolver(event.pos(), self.dragged_object) if self.drop_intent_resolver else None
		self._drop_line_y = None
		self.viewport().update()
		if intent is None:
			event.ignore()
			return
		anchor, after, _line_y = intent
		if self.drop_handler is None or not self.drop_handler(self.dragged_object, anchor, after):
			event.ignore()
			return
		event.setDropAction(Qt.MoveAction)
		event.accept()

	def paintEvent(self, event):
		super().paintEvent(event)
		if self._drop_line_y is not None:
			painter = QPainter(self.viewport())
			pen = QPen(QColor(40, 120, 215), 2)
			painter.setPen(pen)
			painter.drawLine(0, self._drop_line_y, self.viewport().width(), self._drop_line_y)
			painter.end()


class DockWidgetWorkspace(QDockWidget):
	object_updated = pyqtSignal(QObject)
	object_changed = pyqtSignal(QObject)

	def __init__(self, parent):
		super().__init__(parent)
		self.setupUi()
		self.mainWindow = parent


		
	def setupUi(self):
		if (self.objectName()==""):
			self.setObjectName("DockWidgetWorkspace")
		self.resize(885, 177)
		self.setMinimumSize(QSize(200, 168))
		self.setMaximumSize(QSize(524287, 524287))
		self.setFloating(False)
		self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
		
		self.dockWidgetContents = QWidget()
		self.dockWidgetContents.setObjectName("dockWidgetContents")
		
		self.gridLayout = QGridLayout(self.dockWidgetContents)
		self.gridLayout.setObjectName("gridLayout")
		self.gridLayout.setContentsMargins(0, 0, 0, 0)
		
		self.treeView = DeselectableTreeView(self.dockWidgetContents)
		self.treeView.setObjectName("treeView")
		self.treeView.setMouseTracking(False)
		self.treeView.setEditTriggers(QAbstractItemView.NoEditTriggers)
		self.treeView.setDragEnabled(True)
		self.treeView.viewport().setAcceptDrops(True)
		self.treeView.setDropIndicatorShown(False)
		self.treeView.setDragDropMode(QAbstractItemView.DragDrop)
		self.treeView.setDefaultDropAction(Qt.MoveAction)
		self.treeView.setAutoScroll(True)
		self.treeView.drop_intent_resolver = self.resolveDropIntent
		self.treeView.drop_handler = self.applyDrop
		self.treeView.drag_source_snapshot = self.snapshotDragSource
		self.treeView.drag_source_is_current = self.isDragSourceCurrent
		
		self.treeView.clickedSomewhere.connect(self.onTreeViewItemClicked)

		model = QStandardItemModel(self.treeView)
		model.setColumnCount(4)
		model.setHorizontalHeaderLabels(['', '', '', '' ]);
		self.treeView.setModel(model)
		self.treeView.setHeaderHidden(True)
	
		model.dataChanged.connect(self.on_data_changed)

		#//connect(model, SIGNAL(itemChanged(QStandardItem*)), SLOT(onItemChanged(QStandardItem*)));
		#//ui.treeView->setSelectionMode(QAbstractItemView::ExtendedSelection);
	
		self.treeView.setSelectionBehavior( QAbstractItemView.SelectionBehavior.SelectRows )
	
		self.treeView.setContextMenuPolicy( Qt.ContextMenuPolicy.CustomContextMenu )
		self.treeView.customContextMenuRequested.connect(self.onCustomContextMenu)
		
		self.treeView.header().setMinimumSectionSize(16)
		self.treeView.header().resizeSection(1, 32)
		self.treeView.header().resizeSection(2, 32)
		self.treeView.header().resizeSection(3, 32)
		
		self.treeView.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch )
		self.treeView.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed )
		self.treeView.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed )
		self.treeView.header().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed )
		
		self.treeView.header().setStretchLastSection(False)
		


		self.gridLayout.addWidget(self.treeView, 0, 0, 1, 1)
	
		self.setWidget(self.dockWidgetContents)
	
		self.setWindowTitle("Workspace")
	
		# QMetaObject.connectSlotsByName(self)

	# @pyqtSlot(QModelIndex,QModelIndex,list)
	def on_data_changed(self, topLeft, bottomRight, roles):
		# Sprawdzamy, czy zmienił się stan zaznaczenia (checkbox)
		if Qt.CheckStateRole in roles:
			# print("DockWidgetWorkspace.on_data_changed()")
			model = self.treeView.model()
			item = model.itemFromIndex(topLeft)
			obj = self.getItemObject(item)
			if obj is not None:
				obj.checked = model.itemFromIndex(topLeft).checkState() == Qt.Checked
				print(obj.checked)
				self.object_updated.emit(obj)

	@pyqtSlot(QModelIndex)
	def onTreeViewItemClicked(self, current):
		# print("DockWidgetWorkspace.onTreeViewItemClicked()")
		if current.isValid():
			model = self.treeView.model()
			clickedItem = model.itemFromIndex(current)

			clickedObject = self.getItemObject(clickedItem)

			if clickedObject is None:
				return

			col = current.column()
			if col == 1:
				clickedObject.setSelfVisibility(not clickedObject.getSelfVisibility())
			elif col == 2:
				clickedObject.setKidsVisibility(not clickedObject.getKidsVisibility())
			else:
				pass
			
			self.refreshAll()
			self.object_changed.emit(clickedObject)
		else:
			self.object_changed.emit(None)


	def onCustomContextMenu(self, point):
		index = self.treeView.indexAt(point)
		
		if index.isValid():
			model = self.treeView.model()
			clickedObject = self.getItemObject( model.itemFromIndex(index) )
			if clickedObject is None:
				return

			ContextMenu(clickedObject, self.treeView).exec(self.treeView.mapToGlobal(point))
		else:
			self.treeView.clearSelection()
			self.object_changed.emit(None)
			ContextMenu(None, self.treeView).exec(self.treeView.mapToGlobal(point))

	def setItemObject(self, item, obj):
		#item.setData(QVariant.fromValue(obj.id()), Qt.UserRole + 1)
		item.setData(obj, Qt.UserRole)
		pass

	def getItemObject(self, item):
		return item.data(Qt.UserRole)

	@staticmethod
	def getNewIcon(obj, col):
		if col == 1:
			if obj.hasType("Transform"):
				return QIcon(":/icons/VisibleMatrix.ico") if obj.getSelfVisibility() else QIcon(":/icons/HiddenMatrix.ico")
			else:
				return QIcon(":/icons/Visible.ico") if obj.getSelfVisibility() else QIcon(":/icons/Hidden.ico")
		elif col == 2:
			return QIcon(":/icons/VisibleKids.ico") if obj.getKidsVisibility() else QIcon(":/icons/HiddenKids.ico")
		elif col == 3:
			return QIcon(":/icons/Unlock.ico")
			#return QIcon(":/icons/Lock.ico") if obj.isLocked() else QIcon(":/icons/Unlock.ico")
		return QIcon()


	def addTreeItem(self,root,obj):
		item = QStandardItem(obj.label)
		item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable |
			Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled)
		item.setCheckable(True)
		item.setCheckState(Qt.Checked if obj.checked else Qt.Unchecked)
		self.setItemObject(item, obj)

		sV = QStandardItem()
		sV.setIcon(DockWidgetWorkspace.getNewIcon(obj, 1))
		sV.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
		sV.setToolTip("change own visibility")
		self.setItemObject(sV, obj)

		kV = QStandardItem()
		kV.setIcon(DockWidgetWorkspace.getNewIcon(obj, 2))
		kV.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
		kV.setToolTip("change kids visibility")
		self.setItemObject(kV, obj)

		lK = QStandardItem()
		lK.setIcon(DockWidgetWorkspace.getNewIcon(obj, 3))
		lK.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
		lK.setToolTip("Lock / Unlock")
		self.setItemObject(lK, obj)
		
		items = [item, sV, kV, lK] # all are QStandardItem type
		root.appendRow(items)	# root is QStandardItem type
		for child in obj.children():
			self.addTreeItem(item, child)
		
		return item
		
	def refreshAll(self, rootItem=None):
		model = self.treeView.model()
		if (rootItem is None):
			rootItem = model.invisibleRootItem()

		model.blockSignals(True)
		for row in range(rootItem.rowCount()):
			for col in range(4):
				childItem = rootItem.child(row,col)
				obj = self.getItemObject(childItem)

				if col == 0:
					# Rekurencyjne wywołanie dla dzieci, jeśli istnieją
					if childItem.hasChildren():
						self.refreshAll(childItem)

					childItem.setCheckState(Qt.Checked if obj.checked else Qt.Unchecked)
					childItem.setText(obj.label)
					# print('refresh Workspace: checked' if obj.checked else 'refresh Workspace: unchecked')
				elif col == 1:
					childItem.setIcon(DockWidgetWorkspace.getNewIcon(obj, 1))
				elif col == 2:
					childItem.setIcon(DockWidgetWorkspace.getNewIcon(obj, 2))
		model.blockSignals(False)
		self.treeView.viewport().update()

	def rebuildTree(self):
		self.treeView.reset()

		model = self.treeView.model()
		model.blockSignals(True)

		if model.hasChildren():
			model.removeRows(0, model.rowCount())
	
		for obj in self.mainWindow.workspace.m_data:
			self.addTreeItem(model.invisibleRootItem(), obj)
	
		model.blockSignals(False)

	def addNewItem(self, obj, parent=None):
		self.treeView.blockSignals(True)
		model = self.treeView.model()

		root = model.invisibleRootItem()
		
		if parent:
			index = self.findWorkspaceTreeModelIndex(parent)
			if index and index.isValid():
				root = model.itemFromIndex(index)

		self.addTreeItem(root, obj)

		self.treeView.blockSignals(False)
		self.mainWindow.update()


	def findWorkspaceTreeModelIndex(self, obj):
		model = self.treeView.model()
		root = model.invisibleRootItem()
		stack = [root]
		while stack:
			parent = stack.pop()
			for row in range(parent.rowCount() - 1, -1, -1):
				item = parent.child(row, 0)
				if item is None:
					continue
				if item.data(Qt.UserRole) is obj:
					return item.index()
				stack.append(item)

		return None

	@staticmethod
	def _identityIndex(items, target):
		matches = [index for index, item in enumerate(items) if item is target]
		return matches[0] if len(matches) == 1 else None

	def snapshotDragSource(self, moved):
		if moved is None:
			return None
		parent = moved.parent
		siblings = self.mainWindow.workspace.m_data if parent is None else parent.children()
		if self._identityIndex(siblings, moved) is None:
			return None
		parent_item = self._modelParentItem(moved)
		if parent_item is None or parent_item.rowCount() != len(siblings):
			return None
		for row, sibling in enumerate(siblings):
			item = parent_item.child(row, 0)
			if item is None or item.data(Qt.UserRole) is not sibling:
				return None
		return parent, tuple(siblings)

	def isDragSourceCurrent(self, moved, parent, sibling_snapshot):
		if moved is None or moved.parent is not parent:
			return False
		siblings = self.mainWindow.workspace.m_data if parent is None else parent.children()
		if len(siblings) != len(sibling_snapshot) or any(
			current is not original for current, original in zip(siblings, sibling_snapshot)
		):
			return False
		current_snapshot = self.snapshotDragSource(moved)
		return (
			current_snapshot is not None
			and current_snapshot[0] is parent
			and len(current_snapshot[1]) == len(sibling_snapshot)
			and all(current is original for current, original in zip(current_snapshot[1], sibling_snapshot))
		)

	def _modelParentItem(self, obj):
		if obj.parent is None:
			return self.treeView.model().invisibleRootItem()
		index = self.findWorkspaceTreeModelIndex(obj.parent)
		return self.treeView.model().itemFromIndex(index) if index is not None and index.isValid() else None

	def _lastVisibleIndexInSubtree(self, index):
		last = index
		while self.treeView.isExpanded(last) and self.treeView.model().rowCount(last):
			last = self.treeView.model().index(self.treeView.model().rowCount(last) - 1, 0, last)
		return last

	def resolveDropIntent(self, position, moved):
		"""Resolve a pointer position to a same-parent before/after insertion."""
		if moved is None:
			return None
		parent_item = self._modelParentItem(moved)
		if parent_item is None:
			return None
		siblings = self.mainWindow.workspace.m_data if moved.parent is None else moved.parent.children()
		if not siblings or not any(item is moved for item in siblings):
			return None
		index = self.treeView.indexAt(position)
		if index.isValid():
			anchor_index = index.sibling(index.row(), 0)
			anchor = anchor_index.data(Qt.UserRole)
			if anchor is None or anchor is moved or anchor.parent is not moved.parent:
				return None
			rect = self.treeView.visualRect(anchor_index)
			if not rect.isValid():
				return None
			margin = max(4, rect.height() // 4)
			relative_y = position.y() - rect.top()
			if relative_y <= margin:
				return (anchor, False, rect.top())
			if relative_y >= rect.height() - margin:
				return (anchor, True, rect.bottom() + 1)
			return None

		# Only a genuinely blank viewport position may append. A valid index in
		# another subtree was rejected above, even if it lies below our subtree.
		last_index = self.findWorkspaceTreeModelIndex(siblings[-1])
		if last_index is not None and last_index.isValid():
			last_visible = self._lastVisibleIndexInSubtree(last_index)
			last_rect = self.treeView.visualRect(last_visible)
			if last_rect.isValid() and position.y() >= last_rect.bottom():
				return (siblings[-1], True, last_rect.bottom() + 1)
		return None

	def _captureTreeState(self):
		selection = set()
		for index in self.treeView.selectionModel().selectedRows(0):
			obj = index.data(Qt.UserRole)
			if obj is not None:
				selection.add(obj)
		current = self.treeView.currentIndex()
		current_obj = current.sibling(current.row(), 0).data(Qt.UserRole) if current.isValid() else None
		expanded = set()
		def visit(parent):
			for row in range(self.treeView.model().rowCount(parent)):
				index = self.treeView.model().index(row, 0, parent)
				obj = index.data(Qt.UserRole)
				if obj is not None and self.treeView.isExpanded(index):
					expanded.add(obj)
				visit(index)
		visit(QModelIndex())
		return selection, current_obj, expanded

	def _restoreTreeState(self, state):
		selection, current_obj, expanded = state
		selection_model = self.treeView.selectionModel()
		selection_model.clearSelection()
		for obj in selection:
			index = self.findWorkspaceTreeModelIndex(obj)
			if index is not None and index.isValid():
				selection_model.select(index, QItemSelectionModel.Select | QItemSelectionModel.Rows)
		if current_obj is not None:
			index = self.findWorkspaceTreeModelIndex(current_obj)
			if index is not None and index.isValid():
				selection_model.setCurrentIndex(index, QItemSelectionModel.NoUpdate)
		for obj in expanded:
			index = self.findWorkspaceTreeModelIndex(obj)
			if index is not None and index.isValid():
				self.treeView.setExpanded(index, True)

	def applyDrop(self, moved, anchor, after):
		"""Apply a validated sibling move to scene data and its existing rows."""
		from ..workspace import move_sibling

		parent_item = self._modelParentItem(moved)
		if parent_item is None:
			return False
		siblings = self.mainWindow.workspace.m_data if moved.parent is None else moved.parent.children()
		if parent_item.rowCount() != len(siblings):
			return False
		for row, sibling in enumerate(siblings):
			if parent_item.child(row, 0).data(Qt.UserRole) is not sibling:
				return False
		moved_row = self._identityIndex(
			[parent_item.child(row, 0).data(Qt.UserRole) for row in range(parent_item.rowCount())],
			moved,
		)
		if moved_row is None:
			return False
		state = self._captureTreeState()
		original_order = tuple(siblings)
		try:
			changed = move_sibling(moved, anchor, after=after, workspace=self.mainWindow.workspace)
		except (TypeError, ValueError):
			return False
		if not changed:
			return False
		row_items = parent_item.takeRow(moved_row)
		destination_row = self._identityIndex(siblings, moved)
		if destination_row is None:
			siblings[:] = original_order
			parent_item.insertRow(moved_row, row_items)
			return False
		parent_item.insertRow(destination_row, row_items)
		self._restoreTreeState(state)
		from ..globals import AP
		AP.updateAllViews()
		return True

	def removeItem(self, obj):
		self.treeView.blockSignals(True)

		index = self.findWorkspaceTreeModelIndex(obj)

		if not index is None and index.isValid():
			model = self.treeView.model()
			model.removeRow(index.row(), index.parent())

		self.treeView.blockSignals(False)

	def getSelectedObjects(self):
		result = []

		indexes = self.treeView.selectionModel().selectedIndexes()
		
		for idx in indexes:
			if not idx.column(): #tylko zerowa kolumna
				model = self.treeView.model()
				item = model.itemFromIndex(idx)
				obj = self.getItemObject(item)
				parent = obj.parent

				if parent is None:
					result.append(obj)
				else:
					while not parent is None:
						if parent in result:
							break

						parent = parent.parent

						if parent is None:
							result.append(obj)
							break

		return result



