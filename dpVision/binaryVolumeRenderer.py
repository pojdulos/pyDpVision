"""Context-owned OpenGL drawing over one shared BinaryVolume CPU cache."""

import time
import weakref
import logging

import numpy as np
from OpenGL.GL import *
from PyQt5.QtGui import QOpenGLContext
from PyQt5.QtCore import QTimer

from .binaryVolumeSurface import bounded_render_indices, sampled_surface_normals
from .binaryVolumeSurface import _MAX_AUTO_SPATIAL_REDUCTION

_MAX_VIEW_CONTEXTS = 4
_BYTES_PER_MIB = 1024 * 1024
_LOGGER = logging.getLogger(__name__)


def _schedule_property_refresh():
	"""Refresh an open properties panel after renderer quality changes."""
	from .globals import AP
	main_window = AP.mainWin
	dock = getattr(main_window, "dock", None)
	if isinstance(dock, dict) and dock.get("properties") is not None:
		QTimer.singleShot(0, AP.updateProperties)


def _forgot_skipped_context(volume_ref, context_key):
	volume = volume_ref()
	if volume is None:
		return
	state = volume._surface_preparation_state
	if state is not None and state["skipped_contexts"].pop(context_key, None) is not None:
		_schedule_property_refresh()


def _restore_context(previous, context):
	"""Return to a previously current context after a safe temporary switch."""
	try:
		context.doneCurrent()
	except RuntimeError:
		pass
	if previous is None or not previous.isValid() or previous.surface() is None:
		return
	try:
		restored = previous.makeCurrent(previous.surface())
	except RuntimeError:
		restored = False
	if not restored or QOpenGLContext.currentContext() is not previous:
		_LOGGER.warning("Could not restore the previously current OpenGL context after BinaryVolume cleanup")


def _delete_gl_entry(context, entry):
	"""Delete an entry only in its owning current context, restoring prior context."""
	if context is None or not context.isValid():
		return False
	previous = QOpenGLContext.currentContext()
	was_current = previous is context
	if not was_current:
		if context is None or not context.isValid():
			return False
		surface = context.surface()
		if surface is None:
			return False
		try:
			made_current = context.makeCurrent(surface)
		except RuntimeError:
			_restore_context(previous, context)
			return False
		if not made_current or QOpenGLContext.currentContext() is not context:
			if QOpenGLContext.currentContext() is context:
				_restore_context(previous, context)
			elif previous is not None and QOpenGLContext.currentContext() is not previous:
				_restore_context(previous, context)
			return False
	try:
		glDeleteBuffers(1, [entry["buffer"]])
		if entry.get("normal_buffer"):
			glDeleteBuffers(1, [entry["normal_buffer"]])
		glDeleteVertexArrays(1, [entry["vao"]])
		glDeleteProgram(entry["program"])
	finally:
		if not was_current:
			_restore_context(previous, context)
	return True


def _delete_context_resources(volume_ref, context_ref, context_key):
	"""Release a context's resources on its destruction signal when possible."""
	volume = volume_ref()
	context = context_ref()
	if volume is None or context is None:
		return
	resources = volume._surface_render_cache or {}
	entry = resources.get(context_key)
	if entry is None:
		volume._surface_context_watchers.discard(context_key)
		return
	# A destroying context reclaims remaining names itself if Qt will not make it
	# current. Never issue GL deletion calls against a different context.
	_delete_gl_entry(context, entry)
	resources.pop(context_key, None)
	volume._surface_context_watchers.discard(context_key)
	state = volume._surface_preparation_state
	if state is not None:
		state["uploaded_contexts"].discard(context_key)
		state["pending_budget_releases"].discard(context_key)
	if not resources:
		volume._surface_render_cache = None
		volume._surface_shared_indices = None
		volume._surface_shared_normals = None
		volume._surface_preparation_state = None
	_schedule_property_refresh()


def _prepare_shared_indices(volume):
	"""Prepare boundary indices once for this data revision and total budget."""
	state = volume._surface_preparation_state
	valid_state = (state is not None and state["data_revision"] == volume.data_revision
		and state["budget_mib"] == volume.surface_budget_mib
		and volume._surface_shared_indices is not None)
	if valid_state and state.get("lighting", False) == volume.surface_lighting_enabled:
		return state, volume._surface_shared_indices
	if valid_state and not volume.surface_lighting_enabled:
		if not state.get("lighting_reduced_indices", False):
			volume._surface_shared_normals = None
			state["lighting"] = False
			state["normal_bytes"] = 0
			state["normal_generation"] = state.get("normal_generation", 0) + 1
			_schedule_property_refresh()
			return state, volume._surface_shared_indices
	if valid_state and volume.surface_lighting_enabled:
		per_context_bytes = volume.surface_budget_mib * _BYTES_PER_MIB // _MAX_VIEW_CONTEXTS
		if volume._surface_shared_indices.nbytes * 2 <= per_context_bytes:
			started = time.perf_counter()
			volume._surface_shared_normals = sampled_surface_normals(
				volume, volume._surface_shared_indices, method="weighted")
			state["normal_bytes"] = int(volume._surface_shared_normals.nbytes)
			state["normal_generation"] = state.get("normal_generation", 0) + 1
			state["prepare_seconds"] = time.perf_counter() - started
			state["prepare_count"] += 1
			state["lighting"] = True
			_schedule_property_refresh()
			return state, volume._surface_shared_indices
	started = time.perf_counter()
	per_context_bytes = volume.surface_budget_mib * _BYTES_PER_MIB // _MAX_VIEW_CONTEXTS
	index_budget = per_context_bytes // (2 if volume.surface_lighting_enabled else 1)
	indices, total, stride = bounded_render_indices(
		volume, index_budget,
		strategy="auto")
	normals = (sampled_surface_normals(volume, indices, method="weighted")
		if volume.surface_lighting_enabled else None)
	index_capacity = index_budget // np.dtype(np.uint32).itemsize
	ordinal_reduction = ((total + index_capacity - 1) // index_capacity
		if index_capacity else 0)
	previous_generation = state["generation"] if state is not None else 0
	previous_normal_generation = state.get("normal_generation", 0) if state is not None else 0
	resources = volume._surface_render_cache or {}
	state = {
		"generation": previous_generation + 1,
		"normal_generation": previous_normal_generation + 1,
		"data_revision": volume.data_revision,
		"budget_mib": volume.surface_budget_mib,
		"lighting": volume.surface_lighting_enabled,
		"lighting_reduced_indices": bool(volume.surface_lighting_enabled
			and total > index_capacity),
		"total": total,
		"stride": stride,
		"sampling_strategy": (
			"full" if stride <= 1 else
			"spatial-grid" if ordinal_reduction <= _MAX_AUTO_SPATIAL_REDUCTION
			else "ordinal-high-reduction"),
		"index_count": int(indices.size),
		"index_bytes": int(indices.nbytes),
		"normal_bytes": int(normals.nbytes) if normals is not None else 0,
		"prepare_seconds": time.perf_counter() - started,
		"prepare_count": (state["prepare_count"] if state is not None else 0) + 1,
		"uploaded_contexts": set(),
		"skipped_contexts": ({key: ref for key, ref in state["skipped_contexts"].items()
			if ref() is not None} if state is not None else {}),
		"pending_budget_releases": {key for key, entry in resources.items()
			if entry.get("budget_pending")},
	}
	# During replacement, old and new arrays coexist for the bounded preparation
	# interval. Once assigned, exactly one persistent CPU index array is retained.
	volume._surface_shared_indices = indices
	volume._surface_shared_normals = normals
	volume._surface_preparation_state = state
	_schedule_property_refresh()
	return state, indices


def _normal_matrix_from_modelview(modelview, basis_xyz, spacing_xyz):
	"""Map grid-space gradient covectors into eye-space normals."""
	linear = (np.asarray(modelview, dtype=np.float32)[:3, :3].T
		@ np.asarray(basis_xyz, dtype=np.float32)
		@ np.diag(np.asarray(spacing_xyz, dtype=np.float32)))
	try:
		return np.linalg.inv(linear).T.astype(np.float32)
	except np.linalg.LinAlgError:
		return np.eye(3, dtype=np.float32)


def surface_quality_state(volume):
	"""Return current preparation/upload quality metadata for the properties UI."""
	state = volume._surface_preparation_state
	if state is None or state["data_revision"] != volume.data_revision:
		return None
	if (volume._surface_shared_indices is None
			and state["budget_mib"] == volume.surface_budget_mib
			and not state["pending_budget_releases"]):
		return None
	entries = volume._surface_render_cache or {}
	uploaded = sum(entry.get("uploaded_generation") == state["generation"]
		for entry in entries.values())
	return {**state, "budget_stale": state["budget_mib"] != volume.surface_budget_mib,
		"uploaded_context_count": uploaded,
		"context_count": len(entries), "context_limit": _MAX_VIEW_CONTEXTS,
		"skipped_context_count": sum(1 for ref in state["skipped_contexts"].values()
			if ref() is not None and ref().isValid())}


def _new_context_entry(volume, context, key):
	from .shaders import create_program
	program = create_program("binaryVolumeSurface.vert", fragment_shader_name="binaryVolumeSurface.frag")
	vao = int(glGenVertexArrays(1))
	buffer = int(glGenBuffers(1))
	normal_buffer = int(glGenBuffers(1))
	if not program or not vao or not buffer or not normal_buffer:
		if program:
			glDeleteProgram(program)
		if vao:
			glDeleteVertexArrays(1, [vao])
		if buffer:
			glDeleteBuffers(1, [buffer])
		if normal_buffer:
			glDeleteBuffers(1, [normal_buffer])
		raise RuntimeError("BinaryVolume surface OpenGL resource allocation failed")
	entry = {
		"program": program, "vao": vao, "buffer": buffer, "normal_buffer": normal_buffer,
		"context_ref": weakref.ref(context), "uploaded_generation": None,
		"upload_bytes": 0, "upload_call_seconds": 0.0,
		"index_upload_bytes": 0,
		"normal_upload_bytes": 0, "normal_generation": None,
		"draw_submit_seconds": 0.0, "upload_count": 0,
		"budget_pending": False,
	}
	volume._surface_render_cache[key] = entry
	if key not in volume._surface_context_watchers:
		volume_ref = weakref.ref(volume)
		context_ref = weakref.ref(context)
		context.aboutToBeDestroyed.connect(lambda vr=volume_ref, cr=context_ref, k=key:
			_delete_context_resources(vr, cr, k))
		volume._surface_context_watchers.add(key)
	return entry


def _context_resources(volume):
	context = QOpenGLContext.currentContext()
	if context is None or not context.isValid():
		return None
	key = id(context)
	if volume._surface_render_cache is None:
		volume._surface_render_cache = {}
	resources = volume._surface_render_cache
	entry = resources.get(key)
	if entry is not None and entry["budget_pending"]:
		if not _delete_gl_entry(context, entry):
			return None
		resources.pop(key, None)
		state = volume._surface_preparation_state
		if state is not None:
			state["pending_budget_releases"].discard(key)
			state["uploaded_contexts"].discard(key)
		entry = None
	if entry is None and len(resources) >= _MAX_VIEW_CONTEXTS:
		state = volume._surface_preparation_state
		if state is not None:
			volume_ref = weakref.ref(volume)
			state["skipped_contexts"][key] = weakref.ref(context,
				lambda _ref, vr=volume_ref, k=key: _forgot_skipped_context(vr, k))
			_schedule_property_refresh()
		return None
	if entry is None:
		entry = _new_context_entry(volume, context, key)
	if volume._surface_preparation_state is not None:
		volume._surface_preparation_state["skipped_contexts"].pop(key, None)
	return entry


def trim_surface_gpu_budget(volume):
	"""Release oversized per-context buffers after a total-budget reduction."""
	resources = volume._surface_render_cache or {}
	limit = volume.surface_budget_mib * _BYTES_PER_MIB // _MAX_VIEW_CONTEXTS
	state = volume._surface_preparation_state
	if (state is not None and volume._surface_shared_indices is not None
			and volume._surface_shared_indices.nbytes +
			(getattr(volume, "_surface_shared_normals", None).nbytes
			 if getattr(volume, "_surface_shared_normals", None) is not None else 0) > limit):
		volume._surface_shared_indices = None
		volume._surface_shared_normals = None
	for key, entry in list(resources.items()):
		if entry["upload_bytes"] <= limit:
			entry["budget_pending"] = False
			if state is not None:
				state["pending_budget_releases"].discard(key)
			continue
		context = entry["context_ref"]()
		if _delete_gl_entry(context, entry):
			resources.pop(key, None)
			if state is not None:
				state["uploaded_contexts"].discard(key)
		else:
			entry["budget_pending"] = True
			if state is not None:
				state["pending_budget_releases"].add(key)
	if not resources:
		volume._surface_render_cache = None
	_schedule_property_refresh()


def release_binary_volume_resources(volume):
	"""Release this object's GL resources only when their owning context is current."""
	context = QOpenGLContext.currentContext()
	if context is None or volume._surface_render_cache is None:
		return False
	key = id(context)
	entry = volume._surface_render_cache.get(key)
	if entry is None or entry["context_ref"]() is not context:
		return False
	if not _delete_gl_entry(context, entry):
		return False
	volume._surface_render_cache.pop(key, None)
	state = volume._surface_preparation_state
	if state is not None:
		state["uploaded_contexts"].discard(key)
		state["pending_budget_releases"].discard(key)
	if not volume._surface_render_cache:
		volume._surface_render_cache = None
		volume._surface_shared_indices = None
		volume._surface_shared_normals = None
		volume._surface_preparation_state = None
	_schedule_property_refresh()
	return True


def render_binary_volume(volume):
	"""Draw an opaque bounded preview using shared CPU indices and local GL data."""
	if volume.voxel_count > np.iinfo(np.uint32).max:
		return
	state, indices = _prepare_shared_indices(volume)
	entry = _context_resources(volume)
	if entry is None:
		return
	key = id(QOpenGLContext.currentContext())
	if (entry.get("normal_upload_bytes", 0)
			and (not volume.surface_lighting_enabled
				or entry.get("normal_generation") != state.get("normal_generation"))):
		previous_array_buffer = int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))
		glBindBuffer(GL_ARRAY_BUFFER, entry["normal_buffer"])
		glBufferData(GL_ARRAY_BUFFER, 0, None, GL_STATIC_DRAW)
		entry["normal_upload_bytes"] = 0
		entry["normal_generation"] = None
		entry["upload_bytes"] = entry.get("index_upload_bytes", 0)
		glBindBuffer(GL_ARRAY_BUFFER, previous_array_buffer)
	if entry["uploaded_generation"] != state["generation"]:
		previous_array_buffer = int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))
		glBindBuffer(GL_ARRAY_BUFFER, entry["buffer"])
		started = time.perf_counter()
		glBufferData(GL_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
		entry["upload_call_seconds"] = time.perf_counter() - started
		entry["upload_count"] += 1
		entry["index_upload_bytes"] = int(indices.nbytes)
		entry["upload_bytes"] = entry["index_upload_bytes"] + entry.get("normal_upload_bytes", 0)
		entry["uploaded_generation"] = state["generation"]
		state["uploaded_contexts"].add(key)
		_schedule_property_refresh()
		glBindBuffer(GL_ARRAY_BUFFER, previous_array_buffer)
	if volume.surface_lighting_enabled and volume._surface_shared_normals is not None:
		if entry.get("normal_generation") != state.get("normal_generation"):
			previous_array_buffer = int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))
			glBindBuffer(GL_ARRAY_BUFFER, entry["normal_buffer"])
			started = time.perf_counter()
			glBufferData(GL_ARRAY_BUFFER, volume._surface_shared_normals.nbytes,
				volume._surface_shared_normals, GL_STATIC_DRAW)
			entry["normal_upload_call_seconds"] = time.perf_counter() - started
			entry["normal_upload_count"] = entry.get("normal_upload_count", 0) + 1
			entry["normal_upload_bytes"] = int(volume._surface_shared_normals.nbytes)
			entry["upload_bytes"] = entry.get("index_upload_bytes", 0) + entry["normal_upload_bytes"]
			entry["normal_generation"] = state["normal_generation"]
			glBindBuffer(GL_ARRAY_BUFFER, previous_array_buffer)
	if not indices.size:
		return
	program = entry["program"]
	previous_program = int(glGetIntegerv(GL_CURRENT_PROGRAM))
	previous_vao = int(glGetIntegerv(GL_VERTEX_ARRAY_BINDING))
	previous_array_buffer = int(glGetIntegerv(GL_ARRAY_BUFFER_BINDING))
	point_size_enabled = bool(glIsEnabled(GL_PROGRAM_POINT_SIZE))
	point_sprite_enabled = bool(glIsEnabled(GL_POINT_SPRITE))
	try:
		glEnable(GL_PROGRAM_POINT_SIZE)
		glEnable(GL_POINT_SPRITE)
		glUseProgram(program)
		modelview = np.asarray(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float32)
		projection = np.asarray(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float32)
		glUniformMatrix4fv(glGetUniformLocation(program, "modelviewMatrix"), 1, GL_FALSE, modelview)
		glUniformMatrix4fv(glGetUniformLocation(program, "projectionMatrix"), 1, GL_FALSE, projection)
		z, y, x = volume.shape_zyx
		glUniform3ui(glGetUniformLocation(program, "gridSize"), x, y, z)
		glUniform3f(glGetUniformLocation(program, "origin"), *volume.origin_xyz)
		glUniform3f(glGetUniformLocation(program, "spacing"), *volume.spacing_xyz)
		glUniformMatrix3fv(glGetUniformLocation(program, "basis"), 1, GL_FALSE,
			np.asarray(volume.basis_xyz, dtype=np.float32).T.copy())
		viewport = glGetIntegerv(GL_VIEWPORT)
		glUniform2f(glGetUniformLocation(program, "viewportSize"), float(viewport[2]), float(viewport[3]))
		glUniform1f(glGetUniformLocation(program, "pointScale"), volume.surface_scale)
		glUniform3f(glGetUniformLocation(program, "color"), *volume.surface_color)
		glUniform1i(glGetUniformLocation(program, "lightingEnabled"),
			1 if volume.surface_lighting_enabled else 0)
		if volume.surface_lighting_enabled:
			normal_matrix = _normal_matrix_from_modelview(
				modelview, volume.basis_xyz, volume.spacing_xyz)
		else:
			normal_matrix = np.eye(3, dtype=np.float32)
		glUniformMatrix3fv(glGetUniformLocation(program, "normalMatrix"), 1,
			GL_FALSE, normal_matrix.T.copy())
		glBindVertexArray(entry["vao"])
		glBindBuffer(GL_ARRAY_BUFFER, entry["buffer"])
		glEnableVertexAttribArray(0)
		glVertexAttribIPointer(0, 1, GL_UNSIGNED_INT, 0, None)
		if volume.surface_lighting_enabled and volume._surface_shared_normals is not None:
			glBindBuffer(GL_ARRAY_BUFFER, entry["normal_buffer"])
			glEnableVertexAttribArray(1)
			glVertexAttribPointer(1, 2, GL_SHORT, GL_TRUE, 0, None)
		else:
			glDisableVertexAttribArray(1)
		started = time.perf_counter()
		glDrawArrays(GL_POINTS, 0, state["index_count"])
		entry["draw_submit_seconds"] = time.perf_counter() - started
	finally:
		glBindVertexArray(previous_vao)
		glBindBuffer(GL_ARRAY_BUFFER, previous_array_buffer)
		glUseProgram(previous_program)
		if not point_size_enabled:
			glDisable(GL_PROGRAM_POINT_SIZE)
		if not point_sprite_enabled:
			glDisable(GL_POINT_SPRITE)
