"""Regression coverage for context-local Mesh VAOs and shared buffer uploads."""

import gc
import subprocess
import sys
import textwrap
import weakref
import numpy as np
import pytest

from dpVision.mesh import Mesh


class _Signal:
	def __init__(self):
		self.callbacks = []

	def connect(self, callback):
		self.callbacks.append(callback)

	def disconnect(self, callback):
		self.callbacks.remove(callback)

	@property
	def callback(self):
		return self.callbacks[-1]


class _Context:
	def __init__(self, group=None):
		self.aboutToBeDestroyed = _Signal()
		self.group = group

	def shareGroup(self):
		return self.group


class _Group:
	def __init__(self, *contexts):
		self.contexts = list(contexts)

	def shares(self):
		return list(self.contexts)


def _install_gl_mocks(monkeypatch, module):
	ids = iter(range(1, 100))
	uploads = []
	for name in ('glBindVertexArray', 'glBindBuffer', 'glVertexAttribPointer',
				 'glEnableVertexAttribArray', 'glDisableVertexAttribArray'):
		monkeypatch.setattr(module, name, lambda *args: None)
	monkeypatch.setattr(module, 'glGenVertexArrays', lambda count: next(ids))
	monkeypatch.setattr(module, 'glGenBuffers', lambda count: next(ids))
	monkeypatch.setattr(module, 'glBufferData', lambda *args: uploads.append(args))
	return uploads


def test_shared_buffers_get_one_upload_and_each_context_gets_its_own_vao(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	first, second = _Context(), _Context()
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	uploads = _install_gl_mocks(monkeypatch, module)

	mesh._prepare_render_buffers()
	first_vao = mesh._surface_vao()
	initial_upload_count = len(uploads)
	assert initial_upload_count >= 2

	current[0] = second
	mesh._prepare_render_buffers()
	second_vao = mesh._surface_vao()
	assert second_vao != first_vao
	assert len(uploads) == initial_upload_count

	current[0] = first
	mesh._prepare_render_buffers()
	assert mesh._surface_vao() == first_vao
	assert len(uploads) == initial_upload_count

	mesh.setVertexCoordinates(mesh.m_vertices + [0, 0, 1])
	current[0] = second
	mesh._prepare_render_buffers()
	assert len(uploads) == initial_upload_count * 2
	current[0] = first
	mesh._prepare_render_buffers()
	assert len(uploads) == initial_upload_count * 2


def test_native_context_identity_survives_python_wrapper_churn(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	group = _Group()
	first, second = _Context(group), _Context(group)
	group.contexts = [first, second]
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	monkeypatch.setattr(Mesh, '_context_native_id', staticmethod(lambda _context: 0x1234))
	uploads = _install_gl_mocks(monkeypatch, module)

	mesh._prepare_render_buffers()
	first_vao = mesh._surface_vao()
	current[0] = second
	mesh._prepare_render_buffers()
	assert mesh._surface_vao() == first_vao
	assert len(mesh._context_vaos) == 1
	assert mesh._context_vaos[0x1234]['_context'] is first
	assert len(uploads) == 3


def test_nonsharing_context_is_rejected_before_binding_foreign_resources(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	first, isolated = _Context(), _Context()
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: False))
	_install_gl_mocks(monkeypatch, module)
	mesh._prepare_render_buffers()
	mesh.shader_program = 77
	foreign_binds = []
	monkeypatch.setattr(module, 'glUseProgram', lambda handle: foreign_binds.append(handle))

	current[0] = isolated
	try:
		mesh.renderWithShaders2()
	except RuntimeError as error:
		assert 'non-sharing' in str(error)
	else:
		raise AssertionError('isolated context unexpectedly reused Mesh GPU handles')
	assert foreign_binds == []


def test_destroyed_last_context_resets_shared_handles_for_recreation(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	group = _Group()
	context = _Context(group)
	group.contexts = [context]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: context))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	_install_gl_mocks(monkeypatch, module)
	mesh._prepare_render_buffers()
	old_vbo = mesh.v_vbo

	group.contexts.clear()
	new_group = _Group()
	new_context = _Context(new_group)
	new_group.contexts = [new_context]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: new_context))
	mesh._prepare_render_buffers()
	assert mesh.v_vbo is not None and mesh.v_vbo != old_vbo
	assert mesh._share_group is new_group


def test_invalidated_qt_share_group_wrapper_does_not_reach_are_sharing():
	code = textwrap.dedent('''
		from PyQt5 import sip
		from PyQt5.QtGui import QGuiApplication, QOpenGLContext
		from dpVision.mesh import Mesh

		app = QGuiApplication([])
		qt_context = QOpenGLContext()
		if not qt_context.create():
			raise SystemExit(77)
		dead_group = qt_context.shareGroup()
		mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
		mesh._share_group = dead_group
		sip.delete(qt_context)
		try:
			dead_group.shares()
		except RuntimeError as error:
			assert 'deleted' in str(error)
		else:
			raise AssertionError('Qt group wrapper remained live after context teardown')

		class NewContext:
			def shareGroup(self):
				return None

		new_context = NewContext()
		QOpenGLContext.currentContext = staticmethod(lambda: new_context)
		QOpenGLContext.areSharing = staticmethod(lambda *args: (_ for _ in ()).throw(
			AssertionError('a deleted Qt group must not reach areSharing')))
		context, resources, has_context = mesh._current_context_resources()
		assert context is new_context and has_context
		assert resources['vao'] is None
	''')
	result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
	if result.returncode == 77:
		pytest.skip("Qt could not create an OpenGL context for wrapper invalidation")
	assert result.returncode == 0, result.stdout + result.stderr


def test_live_unrelated_qt_share_group_is_rejected_without_reset():
	code = textwrap.dedent('''
		from PyQt5 import sip
		from PyQt5.QtGui import QGuiApplication, QOpenGLContext, QSurfaceFormat
		from dpVision.mesh import Mesh

		app = QGuiApplication([])
		first, unrelated = QOpenGLContext(), QOpenGLContext()
		first.setFormat(QSurfaceFormat())
		unrelated.setFormat(QSurfaceFormat())
		if not first.create() or not unrelated.create():
			raise SystemExit(77)
		if QOpenGLContext.areSharing(first, unrelated):
			raise SystemExit(78)
		mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
		original_group = first.shareGroup()
		mesh._share_group = original_group
		QOpenGLContext.currentContext = staticmethod(lambda: unrelated)
		try:
			mesh._current_context_resources()
		except RuntimeError as error:
			assert 'non-sharing' in str(error)
		else:
			raise AssertionError('live unrelated Qt group was accepted')
		assert mesh._share_group is original_group
		assert not mesh._context_vaos
		sip.delete(first)
		sip.delete(unrelated)
	''')
	result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
	if result.returncode == 77:
		pytest.skip("Qt could not create contexts for share-group validation")
	if result.returncode == 78:
		pytest.skip("Qt configured the contexts to share globally")
	assert result.returncode == 0, result.stdout + result.stderr


def test_reused_context_wrapper_drops_vao_when_its_share_group_changes(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	old_group, new_group = _Group(), _Group()
	context = _Context(old_group)
	old_group.contexts = [context]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: context))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	_, old_resources, _ = mesh._current_context_resources()
	old_resources['vao'] = 41

	old_group.contexts.clear()
	context.group = new_group
	new_group.contexts = [context]
	_, new_resources, _ = mesh._current_context_resources()
	assert new_resources is not old_resources
	assert new_resources['vao'] is None
	assert mesh._context_vaos[mesh._context_native_id(context)] is new_resources


def test_destroyed_context_keeps_shared_buffers_when_another_view_survives(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	group = _Group()
	first, second = _Context(group), _Context(group)
	group.contexts = [first, second]
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	_install_gl_mocks(monkeypatch, module)
	mesh._prepare_render_buffers()
	current[0] = second
	mesh._prepare_render_buffers()
	shared_vbo = mesh.v_vbo

	group.contexts.remove(first)
	assert mesh.v_vbo == shared_vbo
	assert mesh._share_group is group


def test_unregistered_live_sharing_context_keeps_shared_buffers(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	group = _Group()
	first, second = _Context(group), _Context(group)
	group.contexts = [first, second]
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	uploads = _install_gl_mocks(monkeypatch, module)
	mesh._prepare_render_buffers()
	shared_vbo = mesh.v_vbo
	group.contexts.remove(first)
	assert mesh.v_vbo == shared_vbo
	assert mesh._share_group is group

	current[0] = second
	mesh._prepare_render_buffers()
	assert mesh.v_vbo == shared_vbo
	assert len(uploads) == 3


def test_context_lifecycle_registers_no_per_mesh_signal_callbacks(monkeypatch):
	import dpVision.mesh as module

	context = _Context()
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: context))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	_install_gl_mocks(monkeypatch, module)
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh._prepare_render_buffers()
	assert context.aboutToBeDestroyed.callbacks == []
	mesh_ref = weakref.ref(mesh)
	del mesh
	gc.collect()
	assert mesh_ref() is None
	assert context.aboutToBeDestroyed.callbacks == []


def test_attribute_addition_removal_reconfigures_each_context(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	first, second = _Context(), _Context()
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	uploads = _install_gl_mocks(monkeypatch, module)
	mesh._prepare_render_buffers()
	current[0] = second
	mesh._prepare_render_buffers()
	base_uploads = len(uploads)

	mesh.m_vcolors = np.full((3, 4), 127, dtype=np.uint8)
	current[0] = second
	mesh._prepare_render_buffers()
	assert mesh.c_vbo is not None
	added_uploads = len(uploads)
	assert added_uploads > base_uploads
	assert mesh._context_native_id(second) in mesh._context_vaos
	added_revision = mesh._context_vaos[mesh._context_native_id(second)]['configured_revision']
	current[0] = first
	mesh._prepare_render_buffers()
	assert mesh._context_vaos[mesh._context_native_id(first)]['configured_revision'] == added_revision
	assert len(uploads) == added_uploads

	mesh.m_vcolors = np.empty((0, 4), dtype=np.uint8)
	before_removal = len(uploads)
	current[0] = first
	mesh._prepare_render_buffers()
	assert mesh._context_vaos[mesh._context_native_id(first)]['configured_revision'] > added_revision
	assert len(uploads) > before_removal
	removed_uploads = len(uploads)
	current[0] = second
	mesh._prepare_render_buffers()
	assert mesh._context_vaos[mesh._context_native_id(second)]['configured_revision'] > added_revision
	assert len(uploads) == removed_uploads


def test_deep_copy_does_not_share_context_resource_caches(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	context = _Context()
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: context))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	_install_gl_mocks(monkeypatch, module)
	mesh._prepare_render_buffers()
	clone = mesh.deep_copy()
	assert clone._context_vaos == {}
	assert clone._edge_context_vaos == {}
	assert clone._share_group is None
	assert clone.v_vbo is None and clone.ebo is None
	assert mesh._context_vaos[mesh._context_native_id(context)]['vao'] is not None
	assert mesh.v_vbo is not None


def test_wboit_first_render_in_sharing_context_configures_its_vao(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh.materials[''].alpha = 0.5
	first, second = _Context(), _Context()
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	uploads = _install_gl_mocks(monkeypatch, module)
	mesh._ensure_current_material_texture = lambda: None
	mesh._compile_wboit_shader = lambda: setattr(mesh, 'wboit_shader', 83)
	mesh.wboit_uniform_locs = {name: index for index, name in enumerate((
		'u_wboit_pass', 'myColor', 'useVColors', 'useVNormals',
		'useFlatShading', 'texture1', 'useTexture', 'model', 'view',
		'projection', 'u_cameraPos'))}
	mesh._prepare_render_buffers()
	first_vao = mesh._surface_vao()
	initial_uploads = len(uploads)
	current[0] = second
	for name in ('glUseProgram', 'glUniform1i', 'glUniform4f', 'glUniform3f',
				 'glUniformMatrix4fv', 'glPolygonMode', 'glDrawElements', 'glBindVertexArray'):
		monkeypatch.setattr(module, name, lambda *args: None)
	def get_float(enum, target=None):
		if target is not None:
			target[:] = np.eye(4)
			return target
		return 1.0
	monkeypatch.setattr(module, 'glGetFloatv', get_float)
	mesh.render_wboit(0)
	assert mesh._surface_vao() != first_vao
	assert len(uploads) == initial_uploads


def test_polygon_edge_buffers_reupload_after_last_context_and_cpu_texture_survives(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.createFromPolygons(
		np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
		[[0, 1, 2]])
	mesh._edge_program = 91
	mesh._edge_uniforms = {name: index for index, name in enumerate(
		('model', 'view', 'projection', 'edgeColor'))}
	def compile_edges():
		mesh._edge_program = 91
		mesh._edge_uniforms = {name: index for index, name in enumerate(
			('model', 'view', 'projection', 'edgeColor'))}
	mesh._compile_edge_program = compile_edges
	material = mesh.materials['']
	class CpuImage:
		def isNull(self):
			return False

		def mirrored(self):
			return 'mirrored image'

	class CpuBackedTexture:
		def __init__(self, image):
			self.image = image

	material.dTexImage = CpuImage()
	material.dTexture = 123
	group = _Group()
	context = _Context(group)
	group.contexts = [context]
	current = [context]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	monkeypatch.setattr(module, 'QOpenGLTexture', CpuBackedTexture)
	uploads = _install_gl_mocks(monkeypatch, module)
	for name in ('glUseProgram', 'glUniformMatrix4fv', 'glUniform3f', 'glLineWidth',
				 'glPolygonMode', 'glDrawElements', 'glVertexAttribPointer'):
		monkeypatch.setattr(module, name, lambda *args: None)
	monkeypatch.setattr(module, 'glGetIntegerv', lambda enum:
		[0, 0] if enum == module.GL_POLYGON_MODE else 0)
	def get_float(enum, target=None):
		if target is not None:
			target[:] = np.eye(4)
			return target
		if enum == module.GL_ALIASED_LINE_WIDTH_RANGE:
			return np.asarray([1.0, 1.0])
		return 1.0
	monkeypatch.setattr(module, 'glGetFloatv', get_float)

	mesh._render_polygon_edges()
	assert len(uploads) == 2
	assert mesh._edge_vertex_uploaded and mesh._edge_index_uploaded
	old_edge_vbo, old_edge_ebo = mesh._edge_vbo, mesh._edge_ebo
	group.contexts.clear()

	new_group = _Group()
	new_context = _Context(new_group)
	new_group.contexts = [new_context]
	current[0] = new_context
	mesh._render_polygon_edges()
	assert len(uploads) == 4
	assert mesh._edge_vbo != old_edge_vbo and mesh._edge_ebo != old_edge_ebo
	assert mesh._edge_vertex_uploaded and mesh._edge_index_uploaded
	assert material.dTexture is None
	assert material.dTexImage is not None
	mesh._ensure_current_material_texture()
	assert isinstance(material.dTexture, CpuBackedTexture)
	assert material.dTexture.image == 'mirrored image'


def test_polygon_edges_use_context_local_vaos_and_shared_buffers(monkeypatch):
	import dpVision.mesh as module

	mesh = Mesh.createFromPolygons(
		np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
		[[0, 1, 2]])
	mesh._edge_program = 91
	mesh._edge_uniforms = {name: index for index, name in enumerate(
		('model', 'view', 'projection', 'edgeColor'))}
	first, second = _Context(), _Context()
	current = [first]
	monkeypatch.setattr(module.QOpenGLContext, 'currentContext', staticmethod(lambda: current[0]))
	monkeypatch.setattr(module.QOpenGLContext, 'areSharing', staticmethod(lambda a, b: True))
	uploads = _install_gl_mocks(monkeypatch, module)
	for name in ('glUseProgram', 'glUniformMatrix4fv', 'glUniform3f', 'glLineWidth',
				 'glPolygonMode', 'glDrawElements', 'glVertexAttribPointer'):
		monkeypatch.setattr(module, name, lambda *args: None)
	monkeypatch.setattr(module, 'glGetIntegerv', lambda enum:
		[0, 0] if enum == module.GL_POLYGON_MODE else 0)
	def get_float(enum, target=None):
		if target is not None:
			target[:] = np.eye(4)
			return target
		if enum == module.GL_ALIASED_LINE_WIDTH_RANGE:
			return np.asarray([1.0, 1.0])
		return 1.0
	monkeypatch.setattr(module, 'glGetFloatv', get_float)

	mesh._render_polygon_edges()
	first_vao = mesh._edge_context_vaos[mesh._context_native_id(first)]['vao']
	assert len(uploads) == 2
	current[0] = second
	mesh._render_polygon_edges()
	assert mesh._edge_context_vaos[mesh._context_native_id(second)]['vao'] != first_vao
	assert len(uploads) == 2
