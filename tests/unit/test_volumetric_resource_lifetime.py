from __future__ import annotations

from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QOpenGLContext
import numpy as np

import dpVision.volumetric as volumetric_module
from dpVision.volumetric import Volumetric


class _ShareGroup:
	def shares(self):
		return []

	def __deepcopy__(self, _memo):
		raise AssertionError("GL share groups must not be copied")


class _Context:
	def __init__(self, group):
		self.group = group

	def isValid(self):
		return True

	def shareGroup(self):
		return self.group


class _SignalContext(QObject):
	aboutToBeDestroyed = pyqtSignal()

	def __init__(self, group):
		super().__init__()
		self.group = group

	def isValid(self):
		return True

	def shareGroup(self):
		return self.group


def test_volumetric_resource_release_requires_owning_share_group(monkeypatch):
	owner_group, other_group = _ShareGroup(), _ShareGroup()
	current = [_Context(other_group)]
	deleted = []
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: current[0])
	monkeypatch.setattr(volumetric_module, "glDeleteBuffers",
						lambda *args: deleted.append(("buffers", args)))
	monkeypatch.setattr(volumetric_module, "glDeleteProgram",
						lambda *args: deleted.append(("program", args)))

	volume = Volumetric()
	volume._gl_share_group = owner_group
	volume.v_vbo, volume.splat_vbo, volume.splat_hq_vbo = 11, 12, 13
	volume.shader_program = volume.splat_shader = 21
	volume.splat_hq_shader, volume.wboit_splat_shader = 22, 23

	assert not volume.release_gl_resources()
	assert deleted == []
	current[0] = _Context(owner_group)
	assert volume.release_gl_resources()
	assert deleted == [
		("buffers", (3, [11, 12, 13])),
		("program", (21,)), ("program", (22,)), ("program", (23,)),
	]
	assert volume.v_vbo is None and volume.splat_vbo is None
	assert volume.splat_hq_vbo is None and volume.shader_program is None
	assert volume._gl_share_group is owner_group
	assert volume.release_gl_resources()


def test_remove_uninitialized_legacy_shader_is_safe_without_current_context(monkeypatch):
	deleted = []
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: None)
	monkeypatch.setattr(volumetric_module, "glDeleteProgram", lambda program: deleted.append(program))
	volume = Volumetric()
	assert not volume.remove_shader_program()
	assert volume.shader_program is None
	volume.shader_program = 12
	assert not volume.remove_shader_program()
	assert volume.shader_program == 12
	assert deleted == []


def test_remove_legacy_shader_deletes_only_in_owning_context(monkeypatch):
	owner_group, other_group = _ShareGroup(), _ShareGroup()
	current = [_Context(other_group)]
	deleted = []
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: current[0])
	monkeypatch.setattr(volumetric_module, "glDeleteProgram", lambda program: deleted.append(program))
	volume = Volumetric()
	volume._gl_share_group = owner_group
	volume.shader_program = 19
	assert not volume.remove_shader_program()
	assert volume.shader_program == 19
	assert volume._shader_program_invalidation_pending
	current[0] = _Context(owner_group)
	assert volume._apply_pending_shader_invalidation()
	assert volume.shader_program is None
	assert not volume._shader_program_invalidation_pending
	assert deleted == [19]


def test_box_transition_is_safe_from_each_renderer_mode(monkeypatch):
	from dpVision.globals import AP
	from dpVision.gui.propVolumetric import PropVolumetric
	monkeypatch.setattr(AP, "updateAllViews", lambda: None)
	states = {
		"POINTS": (False, False, False, False),
		"BOXES": (False, True, False, False),
		"SPLAT": (True, False, False, False),
		"SPLAT-HQ": (True, False, True, False),
		"WBOIT": (True, False, False, True),
		"SPLAT-SURFACE": (False, False, False, False),
	}
	for _name, (splats, boxes, hq, transparent) in states.items():
		obj = Volumetric()
		obj.m_renderBoxes = boxes
		obj.m_renderSplats = splats
		obj.m_splat_hq_sort = hq
		obj.m_splat_transparent = transparent
		obj.m_renderSurfaceSplats = _name == "SPLAT-SURFACE"
		panel = PropVolumetric.__new__(PropVolumetric)
		panel.obj_ref = lambda obj=obj: obj
		PropVolumetric.on_render_boxes_checkbox(panel, not boxes)
		assert obj.m_renderBoxes is (not boxes)


def test_volumetric_context_teardown_clears_names_only_after_last_sharer(monkeypatch):
	volume = Volumetric()
	group = _ShareGroup()
	volume._gl_share_group = group
	volume._gl_context_ids = {101, 202}
	volume.v_vbo = 11
	volume.splat_hq_shader = 22
	class LiveContext(QObject):
		def isValid(self):
			return True

	remaining_context = LiveContext()
	group.shares = lambda: [remaining_context]
	monkeypatch.setattr(volume, "_native_context_id", lambda context: 202)

	volume._forget_context_resources(101)
	assert volume.v_vbo == 11
	assert volume._gl_context_ids == {202}

	group.shares = lambda: []
	volume._forget_context_resources(202)
	assert volume.v_vbo is None
	assert volume.splat_hq_shader is None
	assert volume._gl_context_ids == set()
	assert volume._gl_share_group is None


def test_unrendered_sharing_context_is_tracked_until_group_destruction(monkeypatch):
	group = _ShareGroup()
	volume = Volumetric()
	owner = _SignalContext(group)
	unrendered = _SignalContext(group)
	shared_contexts = [owner, unrendered]
	group.shares = lambda: shared_contexts
	ids = {owner: 101, unrendered: 202}
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: owner)
	monkeypatch.setattr(volume, "_native_context_id", lambda context: ids[context])

	assert volume._track_current_gl_context()
	assert volume._gl_context_ids == {101, 202}
	volume.v_vbo = 11

	# During aboutToBeDestroyed, the dying context may still appear in shares().
	owner.aboutToBeDestroyed.emit()
	assert volume.v_vbo == 11
	assert volume._gl_context_ids == {202}
	shared_contexts.remove(owner)

	# This context never rendered the volume; its callback must still invalidate
	# the names once it is the final live context in the share group.
	unrendered.aboutToBeDestroyed.emit()
	assert volume.v_vbo is None
	assert volume._gl_context_ids == set()
	assert volume._gl_share_group is None


def test_context_cleanup_connections_do_not_accumulate_on_resource_recreation(monkeypatch):
	group = _ShareGroup()
	volume = Volumetric()
	context = _SignalContext(group)
	group.shares = lambda: [context]
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: context)
	monkeypatch.setattr(volume, "_native_context_id", lambda _context: 303)
	monkeypatch.setattr(volumetric_module, "glDeleteBuffers", lambda *_args: None)
	monkeypatch.setattr(volumetric_module, "glDeleteProgram", lambda *_args: None)
	calls = []
	original_forget = volume._forget_context_resources
	monkeypatch.setattr(volume, "_forget_context_resources",
					lambda context_id: (calls.append(context_id), original_forget(context_id)))

	for _ in range(4):
		assert volume._track_current_gl_context()
		volume.v_vbo = 11
		assert volume.release_gl_resources()
		assert volume._gl_context_ids == {303}

	context.aboutToBeDestroyed.emit()
	assert calls == [303]
	assert volume._gl_share_group is None


def test_volumetric_deep_copy_drops_gl_share_group():
	volume = Volumetric()
	volume._gl_share_group = _ShareGroup()
	volume._gl_context_ids = {101}
	volume.v_vbo = 11
	clone = volume.deep_copy()
	assert clone._gl_share_group is None
	assert clone._gl_context_ids == set()
	assert clone.v_vbo is None


def test_scene_removal_deletes_shared_volume_resources_once(monkeypatch):
	from types import SimpleNamespace

	from dpVision.globals import Globals

	group = _ShareGroup()
	current = [None]
	deleted = []
	monkeypatch.setattr(QOpenGLContext, "currentContext", lambda: current[0])
	monkeypatch.setattr(volumetric_module, "glDeleteBuffers",
						lambda *args: deleted.append(("buffers", args)))
	monkeypatch.setattr(volumetric_module, "glDeleteProgram",
						lambda *args: deleted.append(("program", args)))

	class Viewer:
		def __init__(self):
			self.context = _Context(group)

		def makeCurrent(self):
			current[0] = self.context

		def doneCurrent(self):
			current[0] = None

	volume = Volumetric()
	volume._gl_share_group = group
	volume.v_vbo = 11
	volume.splat_shader = 21
	service = Globals()
	previous_main_window = service.mainWin
	service.mainWin = SimpleNamespace(allGLViewers=lambda: [Viewer(), Viewer()])
	try:
		service._release_object_render_resources(volume)
	finally:
		service.mainWin = previous_main_window

	assert deleted == [("buffers", (1, [11])), ("program", (21,))]
	assert volume.v_vbo is None
	assert volume.splat_shader is None


def test_leaving_hq_mode_releases_large_buffer_once(monkeypatch):
	from dpVision.globals import AP

	volume = Volumetric()
	volume.m_volume = np.zeros((1, 1, 1), dtype="uint8")
	volume.shape = volume.m_volume.shape
	volume.metadata = volume._build_metadata_for_grid([0, 0, 0], np.eye(3), [1, 1, 1], volume.shape)
	volume.splat_hq_vbo = 42
	volume.m_renderSplats = False
	volume.m_splat_hq_sort = True
	volume.m_splat_transparent = False
	monkeypatch.setattr(volume, "_track_current_gl_context", lambda: True)
	deleted = []
	monkeypatch.setattr(volumetric_module, "glDeleteBuffers",
						lambda *args: deleted.append(args))
	previous_pass = AP.wboit_pass
	AP.wboit_pass = 0
	try:
		volume.renderSelf()
		volume.renderSelf()
	finally:
		AP.wboit_pass = previous_pass

	assert deleted == [(1, [42])]
	assert volume.splat_hq_vbo is None


def test_hq_buffer_is_retained_while_hq_mode_is_active(monkeypatch):
	from dpVision.globals import AP

	volume = Volumetric()
	volume.splat_hq_vbo = 42
	volume.m_renderSplats = True
	volume.m_splat_hq_sort = True
	volume.m_splat_transparent = False
	monkeypatch.setattr(volume, "_track_current_gl_context", lambda: True)
	deleted = []
	monkeypatch.setattr(volumetric_module, "glDeleteBuffers",
						lambda *args: deleted.append(args))
	previous_pass = AP.wboit_pass
	AP.wboit_pass = None
	try:
		assert volume._hq_splat_mode_active()
	finally:
		AP.wboit_pass = previous_pass
	assert volume.splat_hq_vbo == 42
	assert deleted == []
