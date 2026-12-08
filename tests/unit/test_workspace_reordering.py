"""Regression tests for authoritative scene sibling order and its tree view."""

import numpy as np
import pytest

from dpVision.object import Object
from dpVision.transform import Transform
from dpVision.workspace import Workspace, move_sibling


def _workspace_tree():
	workspace = Workspace()
	first = Transform()
	first.label = "first"
	first.setTranslation(1, 2, 3)
	second = Transform()
	second.label = "second"
	third = Transform()
	third.label = "third"
	for obj in (first, second, third):
		workspace.m_data.append(obj)
	parent = Transform()
	parent.label = "parent"
	child_a, child_b, child_c = Transform(), Transform(), Transform()
	child_a.label, child_b.label, child_c.label = "child-a", "child-b", "child-c"
	for child in (child_a, child_b, child_c):
		parent.addChild(child)
	workspace.m_data.append(parent)
	return workspace, (first, second, third), parent, (child_a, child_b, child_c)


@pytest.mark.parametrize(
	"moved_index, anchor_index, after, expected",
	[
		(2, 0, False, (2, 0, 1)),
		(0, 2, True, (1, 2, 0)),
		(1, 0, True, (0, 1, 2)),
		(1, 2, False, (0, 1, 2)),
	],
)
def test_move_sibling_before_after_and_adjacent_noops(moved_index, anchor_index, after, expected):
	workspace, roots, _parent, _children = _workspace_tree()
	changed = move_sibling(roots[moved_index], roots[anchor_index], after=after, workspace=workspace)
	assert tuple(roots.index(obj) for obj in workspace.m_data[:3]) == expected
	assert workspace.m_data[3].label == "parent"
	assert changed is (expected != (0, 1, 2))


def test_move_sibling_to_beginning_and_end_preserves_other_order():
	workspace, roots, parent, children = _workspace_tree()
	assert move_sibling(roots[2], workspace=workspace)
	assert workspace.m_data == [roots[2], roots[0], roots[1], parent]
	assert move_sibling(roots[2], after=True, workspace=workspace)
	assert workspace.m_data == [roots[0], roots[1], parent, roots[2]]
	assert move_sibling(roots[2], parent, after=True, workspace=workspace) is False
	assert move_sibling(children[2], after=False)
	assert parent.children() == [children[2], children[0], children[1]]
	assert move_sibling(children[2], after=True)
	assert parent.children() == [children[0], children[1], children[2]]


def test_move_sibling_rejects_invalid_membership_and_cross_parent_without_mutation():
	workspace, roots, parent, children = _workspace_tree()
	other_parent = Transform()
	other = Transform()
	other_parent.addChild(other)
	before_roots = list(workspace.m_data)
	before_children = list(parent.children())
	for moved, anchor in ((roots[0], other), (Object(), roots[0]), (roots[0], object())):
		with pytest.raises(ValueError):
			move_sibling(moved, anchor, workspace=workspace)
	assert workspace.m_data == before_roots
	assert parent.children() == before_children
	assert children[0].parent is parent
	assert move_sibling(roots[0], roots[0], workspace=workspace) is False


def test_move_sibling_preserves_identity_transform_parent_and_state():
	workspace, roots, parent, children = _workspace_tree()
	moved = children[0]
	moved.locked = True
	moved.checked = True
	moved.visible = False
	parent_matrix = parent.toNumPy().copy()
	global_matrix = moved.getGlobalTransformation().copy()
	assert move_sibling(moved, children[2])
	assert parent.children()[1] is moved
	assert moved.parent is parent
	assert moved.locked and moved.checked and not moved.visible
	assert np.array_equal(parent.toNumPy(), parent_matrix)
	assert np.array_equal(moved.getGlobalTransformation(), global_matrix)
	assert workspace.m_data == [*roots, parent]


def test_atmdl_round_trip_preserves_reordered_root_and_nested_sibling_order(tmp_path):
	from dpVision.parsers.parserATMDL import ParserATMDL, WriterATMDL
	from dpVision.parsers.parserDPV import ParserDPV

	workspace, roots, parent, children = _workspace_tree()
	move_sibling(roots[2], roots[0], workspace=workspace)
	move_sibling(children[2], children[0])
	path = tmp_path / "ordered.atmdl"
	assert WriterATMDL.save(workspace.m_data, str(path))
	restored = ParserATMDL.load(str(path))
	assert [obj.label for obj in restored.children()] == ["third", "first", "second", "parent"]
	restored_parent = next(obj for obj in restored.children() if obj.label == "parent")
	assert [obj.label for obj in restored_parent.children()] == ["child-c", "child-a", "child-b"]
	archive_path = tmp_path / "ordered.dpvision"
	assert ParserDPV.save(parent, str(archive_path))
	restored_archive = ParserDPV.load(str(archive_path))
	assert [obj.label for obj in restored_archive.children()] == ["child-c", "child-a", "child-b"]


def test_tree_drop_updates_model_and_preserves_tree_state(monkeypatch, qapp):
	from PyQt5.QtCore import QPoint, Qt, QItemSelectionModel
	from PyQt5.QtWidgets import QApplication, QWidget
	from dpVision.globals import AP
	from dpVision.gui.dockWidgetWorkspace import DockWidgetWorkspace

	app = qapp or QApplication.instance() or QApplication([])
	workspace, roots, parent, children = _workspace_tree()
	workspace.m_currentObject = roots[1]
	roots[0].checked = True
	roots[2].checked = True
	roots[2].locked = True
	roots[2].visible = False
	main_window = QWidget()
	main_window.workspace = workspace
	dock = DockWidgetWorkspace(main_window)
	dock.rebuildTree()
	monkeypatch.setattr(AP, "updateAllViews", lambda: None)
	dock.treeView.resize(360, 300)
	dock.treeView.show()
	app.processEvents()

	root_index = dock.findWorkspaceTreeModelIndex(roots[0])
	parent_index = dock.findWorkspaceTreeModelIndex(parent)
	dock.treeView.setExpanded(parent_index, True)
	dock.treeView.setCurrentIndex(root_index)
	dock.treeView.selectionModel().select(root_index, QItemSelectionModel.Select | QItemSelectionModel.Rows)
	root_rect = dock.treeView.visualRect(root_index)
	assert dock.resolveDropIntent(root_rect.topLeft(), roots[2])[:2] == (roots[0], False)
	assert dock.resolveDropIntent(root_rect.bottomLeft(), roots[2])[:2] == (roots[0], True)
	last_child_index = dock.findWorkspaceTreeModelIndex(children[2])
	last_child_rect = dock.treeView.visualRect(last_child_index)
	assert dock.resolveDropIntent(
		last_child_rect.bottomLeft(), children[0]
	)[:2] == (children[2], True)
	last_root_subtree = dock._lastVisibleIndexInSubtree(
		dock.findWorkspaceTreeModelIndex(parent)
	)
	last_root_rect = dock.treeView.visualRect(last_root_subtree)
	append_position = last_root_rect.bottomLeft() + QPoint(0, 1)
	assert not dock.treeView.indexAt(append_position).isValid()
	assert dock.resolveDropIntent(append_position, roots[0])[:2] == (parent, True)
	assert dock.applyDrop(roots[2], roots[0], False)
	assert workspace.m_data == [roots[2], roots[0], roots[1], parent]
	assert [dock.treeView.model().item(row, 0).data(Qt.UserRole) for row in range(4)] == workspace.m_data
	assert dock.findWorkspaceTreeModelIndex(roots[0]).isValid()
	assert dock.findWorkspaceTreeModelIndex(parent).isValid()
	assert dock.treeView.isExpanded(dock.findWorkspaceTreeModelIndex(parent))
	assert dock.treeView.currentIndex().data(Qt.UserRole) is roots[0]
	assert workspace.m_currentObject is roots[1]
	assert dock.treeView.model().itemFromIndex(dock.findWorkspaceTreeModelIndex(roots[0])).checkState() == Qt.Checked
	assert dock.treeView.model().itemFromIndex(dock.findWorkspaceTreeModelIndex(roots[2])).checkState() == Qt.Checked
	assert roots[2].locked and not roots[2].visible
	assert [index.data(Qt.UserRole) for index in dock.treeView.selectionModel().selectedRows(0)] == [roots[0]]
	assert dock.applyDrop(children[2], children[0], False)
	parent_index = dock.findWorkspaceTreeModelIndex(parent)
	assert [parent_index.child(row, 0).data(Qt.UserRole) for row in range(3)] == [children[2], children[0], children[1]]
	assert dock.treeView.isExpanded(parent_index)
	assert dock.applyDrop(parent, roots[0], False)
	assert workspace.m_data == [roots[2], parent, roots[0], roots[1]]
	parent_index = dock.findWorkspaceTreeModelIndex(parent)
	assert dock.treeView.isExpanded(parent_index)
	assert [parent_index.child(row, 0).data(Qt.UserRole) for row in range(3)] == [children[2], children[0], children[1]]
	assert dock.treeView.currentIndex().data(Qt.UserRole) is roots[0]
	assert workspace.m_currentObject is roots[1]

	before = list(workspace.m_data)
	assert not dock.applyDrop(roots[0], children[0], False)
	assert workspace.m_data == before
	center = dock.treeView.visualRect(dock.findWorkspaceTreeModelIndex(roots[1])).center()
	assert dock.resolveDropIntent(center, roots[0]) is None
	dock.close()
	main_window.close()


def test_nested_source_rejects_every_drop_zone_in_a_later_unrelated_subtree(monkeypatch, qapp):
	from PyQt5.QtCore import Qt
	from PyQt5.QtWidgets import QWidget
	from dpVision.globals import AP
	from dpVision.gui.dockWidgetWorkspace import DockWidgetWorkspace

	workspace, roots, parent, children = _workspace_tree()
	early_child = Transform()
	roots[0].addChild(early_child)
	main_window = QWidget()
	main_window.workspace = workspace
	dock = DockWidgetWorkspace(main_window)
	dock.rebuildTree()
	monkeypatch.setattr(AP, "updateAllViews", lambda: None)
	dock.treeView.resize(360, 300)
	dock.treeView.show()
	qapp.processEvents()
	dock.treeView.setExpanded(dock.findWorkspaceTreeModelIndex(roots[0]), True)
	dock.treeView.setExpanded(dock.findWorkspaceTreeModelIndex(parent), True)
	qapp.processEvents()

	def model_order():
		result = []
		def visit(parent_index):
			for row in range(dock.treeView.model().rowCount(parent_index)):
				index = dock.treeView.model().index(row, 0, parent_index)
				result.append(index.data(Qt.UserRole))
				visit(index)
		visit(dock.treeView.rootIndex())
		return result

	scene_before = (tuple(workspace.m_data), tuple(roots[0].children()), tuple(parent.children()))
	model_before = tuple(model_order())
	for target in (parent, *children):
		index = dock.findWorkspaceTreeModelIndex(target)
		rect = dock.treeView.visualRect(index)
		for point in (rect.center(), rect.topLeft(), rect.bottomLeft()):
			assert dock.treeView.indexAt(point).isValid()
			assert dock.resolveDropIntent(point, early_child) is None
			assert not dock.applyDrop(early_child, target, False)
	assert scene_before == (tuple(workspace.m_data), tuple(roots[0].children()), tuple(parent.children()))
	assert model_before == tuple(model_order())
	dock.close()
	main_window.close()


def test_explicit_drag_lifecycle_mutates_scene_and_model_once(monkeypatch, qapp):
	from PyQt5.QtCore import Qt
	from PyQt5.QtWidgets import QTreeView, QWidget
	import dpVision.workspace as workspace_module
	import dpVision.gui.dockWidgetWorkspace as workspace_gui
	from dpVision.globals import AP
	from dpVision.gui.dockWidgetWorkspace import DockWidgetWorkspace

	class SyntheticDragEvent:
		def __init__(self, source, mime_data, position):
			self._source = source
			self._mime_data = mime_data
			self._position = position
			self.accepted = False

		def source(self):
			return self._source

		def mimeData(self):
			return self._mime_data

		def pos(self):
			return self._position

		def acceptProposedAction(self):
			self.accepted = True

		def setDropAction(self, _action):
			pass

		def accept(self):
			self.accepted = True

		def ignore(self):
			self.accepted = False

	class SyntheticDrag:
		def __init__(self, source):
			self.source = source

		def setMimeData(self, mime_data):
			self.mime_data = mime_data

		def setPixmap(self, _pixmap):
			pass

		def setHotSpot(self, _point):
			pass

		def exec_(self, *actions):
			assert actions == (Qt.MoveAction, Qt.MoveAction)
			view = self.source
			if getattr(view, "cancel_drag_for_test", False):
				return Qt.IgnoreAction
			position = view.drop_position_for_test
			external = SyntheticDragEvent(object(), self.mime_data, position)
			stale_mime = type("StaleMime", (), {
				"hasFormat": lambda _self, _mime: True,
				"data": lambda _self, _mime: b"stale-token",
			})()
			stale = SyntheticDragEvent(view, stale_mime, position)
			for event in (external, stale):
				view.dragEnterEvent(event)
				assert not event.accepted
				view.dragMoveEvent(event)
				assert not event.accepted
				view.dropEvent(event)
				assert not event.accepted
			valid = SyntheticDragEvent(view, self.mime_data, position)
			view.dragEnterEvent(valid)
			assert valid.accepted
			move = SyntheticDragEvent(view, self.mime_data, position)
			view.dragMoveEvent(move)
			assert move.accepted
			drop = SyntheticDragEvent(view, self.mime_data, position)
			view.dropEvent(drop)
			assert drop.accepted
			return Qt.MoveAction

	workspace, roots, parent, _children = _workspace_tree()
	main_window = QWidget()
	main_window.workspace = workspace
	dock = DockWidgetWorkspace(main_window)
	dock.rebuildTree()
	monkeypatch.setattr(AP, "updateAllViews", lambda: None)
	dock.treeView.resize(360, 300)
	dock.treeView.show()
	qapp.processEvents()
	moved_index = dock.findWorkspaceTreeModelIndex(roots[2])
	target_rect = dock.treeView.visualRect(dock.findWorkspaceTreeModelIndex(roots[0]))
	dock.treeView.setCurrentIndex(moved_index)
	dock.treeView.drop_position_for_test = target_rect.topLeft()
	monkeypatch.setattr(QTreeView, "dragMoveEvent", lambda _view, _event: None)
	monkeypatch.setattr(workspace_gui, "QDrag", SyntheticDrag)

	scene_calls = []
	move_sibling = workspace_module.move_sibling
	def count_scene_move(*args, **kwargs):
		scene_calls.append((args, kwargs))
		return move_sibling(*args, **kwargs)
	monkeypatch.setattr(workspace_module, "move_sibling", count_scene_move)
	removed_rows = []
	inserted_rows = []
	model = dock.treeView.model()
	model.rowsRemoved.connect(lambda *_args: removed_rows.append(True))
	model.rowsInserted.connect(lambda *_args: inserted_rows.append(True))

	dock.treeView.startDrag(Qt.MoveAction)
	assert len(scene_calls) == 1
	assert len(removed_rows) == 1
	assert len(inserted_rows) == 1
	assert workspace.m_data == [roots[2], roots[0], roots[1], parent]
	assert [model.item(row, 0).data(Qt.UserRole) for row in range(4)] == workspace.m_data
	assert dock.treeView.dragged_object is None
	assert dock.treeView._drag_mime_token is None
	assert dock.treeView._drag_parent is None
	assert dock.treeView._drag_siblings is None
	assert dock.treeView._drop_line_y is None

	order_after_move = tuple(workspace.m_data)
	dock.treeView.cancel_drag_for_test = True
	dock.treeView.setCurrentIndex(dock.findWorkspaceTreeModelIndex(roots[1]))
	dock.treeView.startDrag(Qt.MoveAction)
	assert tuple(workspace.m_data) == order_after_move
	assert len(scene_calls) == 1
	assert len(removed_rows) == 1
	assert len(inserted_rows) == 1
	assert dock.treeView.dragged_object is None
	assert dock.treeView._drag_mime_token is None
	assert dock.treeView._drag_parent is None
	assert dock.treeView._drag_siblings is None
	assert dock.treeView._drop_line_y is None
	dock.close()
	main_window.close()


@pytest.fixture
def qapp():
	from PyQt5.QtWidgets import QApplication

	return QApplication.instance() or QApplication([])
