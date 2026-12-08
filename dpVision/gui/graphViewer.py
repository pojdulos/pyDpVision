"""Additional graphics view of scene hierarchy and virtual relations."""

from PyQt5.QtCore import QPointF, Qt, QLineF
from PyQt5.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import (
	QGraphicsItem,
	QGraphicsLineItem,
	QGraphicsScene,
	QGraphicsTextItem,
	QGraphicsView,
)

from ..baseObject import BaseObject
from ..motion import Motion
from ..transform import Transform
from ..virtualTransform import VirtualTransform


class GraphNode(QGraphicsTextItem):
	"""Movable scene-object node with an optional editable label."""

	PADDING = 12.0

	def __init__(self, obj, main_window):
		super().__init__(obj.label)
		self.obj = obj
		self.main_window = main_window
		self.edges = []
		self.setDefaultTextColor(Qt.black)
		self.setTextInteractionFlags(Qt.NoTextInteraction)
		self.setFlag(QGraphicsItem.ItemIsMovable, True)
		self.setFlag(QGraphicsItem.ItemIsSelectable, True)
		self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
		self.setZValue(1)

		if isinstance(obj, VirtualTransform):
			self.shape_name = "virtual"
			self.fill_color = QColor(195, 160, 225)
		elif isinstance(obj, Transform):
			self.shape_name = "rectangle"
			self.fill_color = QColor(120, 220, 230)
		elif isinstance(obj, Motion):
			self.shape_name = "diamond"
			self.fill_color = QColor(150, 225, 150)
		elif isinstance(obj, BaseObject) and not hasattr(obj, "m_data"):
			self.shape_name = "triangle"
			self.fill_color = QColor(210, 210, 210)
		else:
			self.shape_name = "ellipse"
			self.fill_color = QColor(245, 220, 90)

	def boundingRect(self):
		return super().boundingRect().adjusted(
			-self.PADDING, -self.PADDING, self.PADDING, self.PADDING
		)

	def _shape_path(self):
		rect = self.boundingRect()
		path = QPainterPath()
		if self.shape_name == "rectangle":
			path.addRect(rect)
		elif self.shape_name == "virtual":
			path.addRoundedRect(rect, 8, 8)
		elif self.shape_name == "diamond":
			polygon = QPolygonF([
				QPointF(rect.center().x(), rect.top()),
				QPointF(rect.right(), rect.center().y()),
				QPointF(rect.center().x(), rect.bottom()),
				QPointF(rect.left(), rect.center().y()),
			])
			path.addPolygon(polygon)
		elif self.shape_name == "triangle":
			polygon = QPolygonF([
				QPointF(rect.center().x(), rect.top()),
				QPointF(rect.right(), rect.bottom()),
				QPointF(rect.left(), rect.bottom()),
			])
			path.addPolygon(polygon)
		else:
			path.addEllipse(rect)
		return path

	def shape(self):
		return self._shape_path()

	def paint(self, painter, option, widget=None):
		painter.save()
		painter.setPen(QPen(QColor(30, 30, 30), 2 if self.isSelected() else 1))
		painter.setBrush(QBrush(self.fill_color))
		painter.drawPath(self._shape_path())
		painter.restore()
		super().paint(painter, option, widget)

	def add_edge(self, edge):
		self.edges.append(edge)

	def itemChange(self, change, value):
		if change == QGraphicsItem.ItemPositionHasChanged:
			for edge in tuple(self.edges):
				edge.update_position()
		return super().itemChange(change, value)

	def mouseDoubleClickEvent(self, event):
		self.setTextInteractionFlags(Qt.TextEditorInteraction)
		self.setFocus(Qt.MouseFocusReason)
		super().mouseDoubleClickEvent(event)

	def focusOutEvent(self, event):
		self.setTextInteractionFlags(Qt.NoTextInteraction)
		self.obj.label = self.toPlainText()
		for edge in tuple(self.edges):
			edge.update_position()
		self.main_window.dock["workspace"].refreshAll()
		self.main_window.dock["properties"].updateProperties()
		super().focusOutEvent(event)


class GraphEdge(QGraphicsLineItem):
	"""Edge that follows its endpoint nodes while they are moved."""

	def __init__(self, source, target, virtual=False):
		super().__init__()
		self.source = source
		self.target = target
		self.virtual = virtual
		source.add_edge(self)
		target.add_edge(self)
		pen = QPen(QColor(120, 55, 155) if virtual else QColor(45, 45, 45))
		pen.setWidthF(1.6 if virtual else 1.2)
		if virtual:
			pen.setStyle(Qt.DashLine)
		self.setPen(pen)
		self.setZValue(-1)
		self.update_position()

	def update_position(self):
		a = self.source.sceneBoundingRect()
		b = self.target.sceneBoundingRect()
		if self.virtual:
			line = QLineF(a.center(), b.center())
		else:
			line = QLineF(
				QPointF(a.center().x(), a.bottom()),
				QPointF(b.center().x(), b.top()),
			)
		self.setLine(line)


class GraphViewer(QGraphicsView):
	"""Display scene hierarchy and VirtualTransform relations as a graph."""

	def __init__(self, main_window, parent=None):
		super().__init__(parent)
		self.main_window = main_window
		self.graph_scene = QGraphicsScene(self)
		self.setScene(self.graph_scene)
		self.setRenderHint(QPainter.Antialiasing, True)
		self.setDragMode(QGraphicsView.ScrollHandDrag)
		self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
		self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
		self.node_by_object = {}
		self.graph_scene.selectionChanged.connect(self._on_selection_changed)
		self.rebuild_graph(fit=True)

	def rebuild_graph(self, fit=False):
		"""Rebuild the view from the current workspace objects."""
		for node in self.node_by_object.values():
			node.edges.clear()
		self.graph_scene.clear()
		self.node_by_object.clear()

		def add_hierarchy_node(obj, level, x):
			node = GraphNode(obj, self.main_window)
			self.graph_scene.addItem(node)
			self.node_by_object[obj] = node
			child_x = x
			child_nodes = []
			for child in obj.children():
				if isinstance(child, VirtualTransform):
					continue
				child_node, child_x = add_hierarchy_node(child, level + 1, child_x)
				child_nodes.append(child_node)
				self.graph_scene.addItem(GraphEdge(node, child_node))
			if child_nodes:
				center_x = (child_nodes[0].pos().x() + child_nodes[-1].pos().x()) / 2
			else:
				center_x = x
				child_x += 150
			node.setPos(center_x, level * 105 + 20)
			return node, child_x

		x = 30
		for root in self.main_window.workspace.m_data:
			if isinstance(root, VirtualTransform):
				continue
			_, x = add_hierarchy_node(root, 0, x)
			x += 70

		for obj in self._all_scene_objects():
			if not isinstance(obj, VirtualTransform):
				continue
			source = obj.source_parent
			target = obj.virtual_child
			if source in self.node_by_object and target in self.node_by_object:
				source_node = self.node_by_object[source]
				target_node = self.node_by_object[target]
				relation_node = GraphNode(obj, self.main_window)
				self.graph_scene.addItem(relation_node)
				self.node_by_object[obj] = relation_node

				midpoint = (source_node.scenePos() + target_node.scenePos()) / 2
				relation_node.setPos(midpoint + QPointF(75, 15))
				self.graph_scene.addItem(
					GraphEdge(source_node, relation_node, virtual=True)
				)
				self.graph_scene.addItem(
					GraphEdge(relation_node, target_node, virtual=True)
				)

		bounds = self.graph_scene.itemsBoundingRect().adjusted(-45, -45, 45, 45)
		self.graph_scene.setSceneRect(bounds)
		if fit and not bounds.isNull():
			self.fitInView(bounds, Qt.KeepAspectRatio)

	def _all_scene_objects(self):
		result = []

		def collect(obj):
			result.append(obj)
			for child in obj.children():
				collect(child)

		for root in self.main_window.workspace.m_data:
			collect(root)
		return result

	def fit_graph(self):
		bounds = self.graph_scene.itemsBoundingRect().adjusted(-45, -45, 45, 45)
		if not bounds.isNull():
			self.fitInView(bounds, Qt.KeepAspectRatio)

	def wheelEvent(self, event):
		factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
		self.scale(factor, factor)

	def _on_selection_changed(self):
		selected = self.graph_scene.selectedItems()
		if not selected or not isinstance(selected[0], GraphNode):
			return
		obj = selected[0].obj
		workspace_dock = self.main_window.dock["workspace"]
		index = workspace_dock.findWorkspaceTreeModelIndex(obj)
		if index is not None and index.isValid():
			workspace_dock.treeView.setCurrentIndex(index)
		self.main_window.onCurrentObjectChanged(obj)
