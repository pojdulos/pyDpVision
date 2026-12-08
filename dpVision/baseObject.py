# -*- coding: utf-8 -*-
"""
Created on Sat Nov 25 12:16:13 2023

@author: darek
"""

from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
#from OpenGL.GL import *
import OpenGL.GL as gl
import numpy as np

import weakref
import copy


class BaseObject(QObject):
	__slots__ = ("_saved_content_baselines",)
	# Selection, hierarchy, parser bookkeeping, and saved fingerprints are not
	# this node's own scientific or scene content.
	_FINGERPRINT_EXCLUSIONS = frozenset({
		"_parent", "_modified", "_checked", "_animationTimer",
		"_saved_content_baselines", "source_reference", "source_path",
	})
	# OpenGL handles and shader programs belong to a rendering context, not to
	# the logical state copied by deep_copy().
	_COPY_RUNTIME_ATTRIBUTES = {
		"shader_program", "splat_shader", "wboit_splat_shader", "wboit_shader",
		"fast_shader", "splat_hq_shader", "_wboit_shader",
		"wboit_uniform_locs", "uniform_locs", "v_vbo", "c_vbo", "n_vbo",
		"vertex_vbo", "color_vbo", "t_vbo", "ebo", "vao", "texture",
		"texture_id", "splat_vbo", "splat_hq_vbo", "_fast_vbo", "edge_vbo",
		"_vbo", "_gpu_uploaded", "model_view_loc", "projection_loc",
		"_last_is_transparent", "_shader_failed", "_frame_count", "_edge_program",
		"_edge_uniforms", "_pending_texture_release",
	}

	def __init__(self, parent=None):
		super( BaseObject, self ).__init__( parent )
		# print(self.__class__.__name__+" constructor")
		
		self.parent = parent
		self.label = self.__class__.__name__
		self.description = ""
		self.checked = False
		self.modified = True
		self._saved_content_baselines = {}
		self.locked = False

		self.m_showSelf = True
		self.m_showKids = True
		self.m_showBB = True

	def _new_deep_copy(self):
		"""Allocate a detached instance without requiring constructor arguments."""
		clone = QObject.__new__(type(self))
		QObject.__init__(clone)
		return clone

	def _after_deep_copy(self, clone):
		"""Restore resources that must be newly created for a copied object."""

	def _copy_attribute(self, name, value, memo):
		"""Copy one data attribute; Qt-backed subclasses can specialize this."""
		self._memoize_native_callables(value, memo)
		if callable(value):
			return value
		return copy.deepcopy(value, memo)

	@classmethod
	def _memoize_native_callables(cls, value, memo, seen=None):
		"""Keep native callable wrappers by identity throughout nested data copies."""
		if seen is None:
			seen = set()
		if value is None or id(value) in seen:
			return
		seen.add(id(value))
		if callable(value):
			memo[id(value)] = value
			return
		if isinstance(value, dict):
			for key, item in list(value.items()):
				cls._memoize_native_callables(key, memo, seen)
				cls._memoize_native_callables(item, memo, seen)
			return
		if isinstance(value, (list, tuple, set)):
			for item in value:
				cls._memoize_native_callables(item, memo, seen)
			return
		attributes = getattr(value, "__dict__", None)
		module_name = type(value).__module__
		if (attributes is not None and (
				module_name.startswith(("dpVision.", "plugins.", "quantum.", "virtRTG.", "tmjBoundary."))
				or module_name == "__main__")):
			for name, item in list(attributes.items()):
				if name not in ("_parent", "m_data", "m_animationTimer"):
					cls._memoize_native_callables(item, memo, seen)

	def _is_runtime_attribute(self, name):
		"""Identify GPU handles and shader state that cannot cross render contexts."""
		return (name in self._COPY_RUNTIME_ATTRIBUTES
			or name.endswith(("_vbo", "_vao", "_shader")))

	@staticmethod
	def _runtime_reset_value(name):
		"""Return a fresh safe default for one context-bound runtime field."""
		if name in ("uniform_locs", "wboit_uniform_locs", "_edge_uniforms"):
			return {}
		if name == "_pending_texture_release":
			return []
		if name == "_frame_count":
			return 0
		if name == "_shader_failed":
			return False
		return None

	@classmethod
	def _reset_nested_runtime_state(cls, value, seen=None):
		"""Reset GPU state in copied helper objects nested inside scene data."""
		if seen is None:
			seen = set()
		if value is None or callable(value) or id(value) in seen:
			return
		seen.add(id(value))
		if isinstance(value, dict):
			for key, item in list(value.items()):
				cls._reset_nested_runtime_state(key, seen)
				cls._reset_nested_runtime_state(item, seen)
			return
		if isinstance(value, (list, tuple, set)):
			for item in value:
				cls._reset_nested_runtime_state(item, seen)
			return
		attributes = getattr(value, "__dict__", None)
		if not isinstance(attributes, dict):
			return
		module_name = type(value).__module__
		if not (module_name.startswith((
				"dpVision.", "plugins.", "quantum.", "virtRTG.", "tmjBoundary."))
				or module_name == "__main__"):
			return
		has_gpu_state = any(
			name in cls._COPY_RUNTIME_ATTRIBUTES or name.endswith(("_vbo", "_vao", "_shader"))
			for name in attributes
		)
		for name, item in list(attributes.items()):
			if (name in cls._COPY_RUNTIME_ATTRIBUTES
					or name.endswith(("_vbo", "_vao", "_shader"))):
				setattr(value, name, cls._runtime_reset_value(name))
			elif name == "initialized" and has_gpu_state:
				setattr(value, name, False)
			else:
				cls._reset_nested_runtime_state(item, seen)

	def deep_copy(self, memo=None):
		"""Return a detached copy of this object's data, excluding parent and children.

		Subclasses may override _new_deep_copy or _after_deep_copy for Qt base
		classes and runtime resources. OpenGL handles are intentionally reset.
		"""
		memo = {} if memo is None else memo
		if id(self) in memo:
			return memo[id(self)]
		clone = self._new_deep_copy()
		memo[id(self)] = clone
		for name, value in self.__dict__.items():
			if name in ("_parent", "m_data", "m_animationTimer"):
				continue
			if self._is_runtime_attribute(name):
				setattr(clone, name, self._runtime_reset_value(name))
				continue
			if name == "initialized" and any(
				self._is_runtime_attribute(attr) for attr in self.__dict__
			):
				setattr(clone, name, False)
				continue
			try:
				setattr(clone, name, self._copy_attribute(name, value, memo))
			except Exception as error:
				raise TypeError(
					f"Could not deep-copy {type(self).__name__}.{name} "
					f"({type(value).__name__}): {error}"
				) from error
		clone._saved_content_baselines = copy.deepcopy(
			self._saved_content_baselines, memo)
		if hasattr(self, "m_data"):
			clone.m_data = []
		clone._parent = None
		self._reset_nested_runtime_state(clone)
		self._after_deep_copy(clone)
		return clone

	def __deepcopy__(self, memo):
		"""Integrate scene objects with Python's recursive deepcopy protocol."""
		return self.deep_copy(memo)

	def content_fingerprint(self):
		"""Return a deterministic fingerprint of this node's own content.

		The scene parent and children are omitted. Unsupported values are
		reported explicitly; this method never marks the object clean.
		"""
		from .fingerprint import content_fingerprint
		return content_fingerprint(self)

	def projected_content_fingerprint(self, fields, *, object_type):
		"""Fingerprint an explicit payload projection for this exact concrete type.

		A projection is a content view only; it does not establish export fidelity.
		"""
		from .fingerprint import projected_fingerprint
		return projected_fingerprint(
			self, object_type=object_type, fields=fields)

	def external_content_fingerprint(self):
		"""Return content represented by this object's external asset.

		By default this is the full object fingerprint. A class may declare
		``_EXTERNAL_FINGERPRINT_EXCLUSIONS`` for derived or scene-only fields.
		"""
		from .fingerprint import external_content_fingerprint
		return external_content_fingerprint(self)

	def record_saved_content_fingerprint(self, result, *, kind="scene", paths=None):
		"""Record a caller-verified saved representation baseline.

		Scene baselines use full-object fingerprints; external baselines use the
		class-declared external content view. External records capture file evidence.
		"""
		from .fingerprint import record_saved_content
		return record_saved_content(self, result, kind=kind, paths=paths)

	def saved_content_state(self, *, kind="scene"):
		"""Return CLEAN, MODIFIED, NEW, or UNKNOWN for one representation kind."""
		from .fingerprint import saved_content_state
		return saved_content_state(self, kind=kind)

	def clear_saved_content_fingerprint(self, *, kind=None):
		"""Forget a saved baseline without changing parser source references."""
		from .fingerprint import clear_saved_content
		return clear_saved_content(self, kind=kind)

	def deep_copy_subtree(self):
		"""Return a detached deep copy including all scene descendants."""
		clone = self.deep_copy()
		if hasattr(self, "m_data") and hasattr(clone, "addChild"):
			for child in self.m_data:
				clone.addChild(child.deep_copy_subtree())
		return clone
				
	def __del__(self):
		self._parent = None
		# print(self.__class__.__name__+" destructor")

	@property
	def parent(self):
		return self._parent() if self._parent is not None else None
	
	@parent.setter
	def parent(self, parent):
		if parent is None:
			self._parent = None
		elif issubclass(type(parent), BaseObject) and type(parent) is not BaseObject: # BaseObject can not have children
			self._parent = weakref.ref(parent)
		else:
			raise TypeError("Parent must be a derived class of BaseObject")

	@property
	def label(self):
		return self._label
	
	@label.setter
	def label(self, _lbl):
		self._label = _lbl

	@property
	def description(self):
		return self._descr
	
	@description.setter
	def description(self, _dsc):
		self._descr = _dsc

	@property
	def checked(self):
		return self._checked
	
	@checked.setter
	def checked(self, b):
		self._checked = b

	@property
	def locked(self):
		return self._locked
	
	@locked.setter 
	def locked(self, b:bool):
		self._locked = b

	@property
	def visible(self):
		return self.m_showSelf

	@visible.setter
	def visible(self, b:bool):
		self.m_showSelf = b

	@property
	def hidden(self):
		return not self.m_showSelf

	@hidden.setter
	def hidden(self, b:bool):
		self.m_showSelf = not b


	@property
	def modified(self):
		return self._modified
	
	@modified.setter
	def modified(self, b):
		self._modified = b
	
	def move_to(self, target=None, in_place=False):
		newParent = target
		oldParent = self.parent

		if oldParent:
			oldParent.removeChild(self)
		if newParent:
			newParent.addChild(self)

		# if in_place:
		# 	_m0 = oldParent.getGlobalTransformation() if oldParent else np.eye(4, dtype=np.float64)
		# 	_m1 = newParent.getGlobalTransformation() if newParent else np.eye(4, dtype=np.float64)
		# 	newModel = Transform()
		# 	newModel.matrix = Transform.fromTo(m0 = _m0, m1 = _m1)
		# 	newParent.addChild(newModel)
		# AP.addObject(child=self.m_obj, parent=newModel)
		# AP.removeObject(child=self.m_obj, parent=oldParent)
		# AP.updateAllViews()

	def setSelfVisibility(self, b):
		self.visible = b

	def getSelfVisibility(self):
		return self.visible

	def setKidsVisibility(self, b):
		self.m_showKids = b

	def getKidsVisibility(self):
		return self.m_showKids

	def hasCategory(self, object_category):
		'''Check if object is instance of subclass of object_category
		'object_category' must be given as type'''

		if not isinstance(object_category, type):
			raise TypeError("Argument 'object_category' must be a class type")
		return issubclass(type(self), object_category)

	def hasType(self, object_type):
		'''Check if object is instance of object_type
		'object_type' could be given as string or type'''

		if isinstance(object_type, str):
			return self.__class__.__name__ == object_type
		elif isinstance(object_type, type):
			return type(self) is object_type
		else:
			raise TypeError("Argument 'object_type' must be a class type or string")
	
	def on_mouse_move(self, x, y):
		pass

	def pick(self, context):
		"""Return this object's hits for a :class:`dpVision.picking.PickingContext`.

		Implementations return an iterable of :class:`dpVision.picking.PickHit`
		instances in scene/world millimeters. The context supplies a Qt logical
		screen position, finite near-to-far world segment and ray, and a logical-
		pixel tolerance. Object types choose their own hit geometry and may return
		zero, one, or multiple hits. Screen-proximity hits need not lie on the ray;
		those hits should omit ``ray_parameter``. This default keeps existing object
		and plugin subclasses optional and does not participate in mouse handling.
		"""
		return ()

	def on_mouse_press(self, viewer, event):
		"""Handle a mouse press offered by the active GLViewer.

		Return True to own this button gesture. The viewer sends its matching
		release to this object even if the active scene object later changes.
		Selection-area left-button input has priority over this handler.
		"""
		return False

	def on_mouse_drag(self, viewer, event):
		"""Handle movement after this object claims a mouse press.

		``viewer`` is the originating :class:`GLViewer`; ``event.pos()`` gives
		coordinates local to that viewer and ``event.globalPos()`` gives Qt's
		global screen coordinates. The initial press is delivered only to
		:meth:`on_mouse_press`; subsequent move events are delivered here while
		the claimed button remains pressed. A matching release is delivered to
		:meth:`on_mouse_release`; cancellation also uses that handler with a
		cancellation event instead of a drag event. The original press owner
		continues receiving drags if the active scene object changes. Return
		values are ignored; object-specific coordinate constraints, picking,
		and geometry changes belong to the object implementation.
		"""
		return False

	def on_mouse_release(self, viewer, event):
		"""Handle release or cancellation of a gesture claimed on press.

		Cancellation events include mouse ungrab, deactivation, closure, or an
		unexpected button/interaction state change. The event may therefore be a
		Qt event other than ``QMouseEvent``.
		"""
		return False

	def children(self):
		return []
	
	def renderSelf(self):
		# Podczas WBOIT pass (0 lub 1) pomijamy inne obiekty niż Mesh i Transform.
		# Przy AP.wboit_pass = -1 (opaque-only pass) lub None (normalny render) działamy normalnie.
		# (Mesh nadpisuje tę metodę; Transform nadpisuje żeby zawsze aplikować macierz)
		from .globals import AP
		if AP.wboit_pass is not None and AP.wboit_pass >= 0:
			return

	@property
	def is_transparent(self):
		"""Zwraca True jeśli obiekt rysuje się z przezroczystością (wymaga pass 2)."""
		return False

	def renderKids(self):
		pass
	
	def getLocalBB(self):
		return None

	def getHierarchyBB(self):
		return self.getLocalBB()

	def getHierarchyBBInParentSpace(self):
		return self.getHierarchyBB()

	def getBB(self):
		# return self.getHierarchyBB()
		return self.getLocalBB()
	
	def invalidate_bb(self):
		"""Unieważnia cache BB tego węzła i wszystkich przodków."""
		# BaseObject nie ma _dirty/_cached_bb — implementacja pełna jest w Object.
		# Tutaj tylko propagujemy w górę.
		p = self.parent
		if p is not None:
			p.invalidate_bb()
	def drawBBwireframe(self, _min, _max, _color=(1.0, 1.0, 0.0)):
		gl.glPushMatrix()
		# BB jest w mm; viewer już zastosował gl.glScalef(mm→viewer) przed workspace.render().
		# Tutaj żadnego dodatkowego skalowania.
		gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)

		gl.glDisable(gl.GL_TEXTURE_2D)
		gl.glEnable(gl.GL_COLOR_MATERIAL)
		gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_AMBIENT_AND_DIFFUSE)
		
		gl.glColor3fv(_color)
		gl.glBegin(gl.GL_LINES)
		# Bottom face
		gl.glVertex3f(_min[0], _min[1], _min[2])
		gl.glVertex3f(_max[0], _min[1], _min[2])

		gl.glVertex3f(_max[0], _min[1], _min[2])
		gl.glVertex3f(_max[0], _max[1], _min[2])

		gl.glVertex3f(_min[0], _max[1], _min[2])
		gl.glVertex3f(_max[0], _max[1], _min[2])

		gl.glVertex3f(_min[0], _max[1], _min[2])
		gl.glVertex3f(_min[0], _min[1], _min[2])

		# Top face
		gl.glVertex3f(_min[0], _min[1], _max[2])
		gl.glVertex3f(_max[0], _min[1], _max[2])

		gl.glVertex3f(_max[0], _min[1], _max[2])
		gl.glVertex3f(_max[0], _max[1], _max[2])

		gl.glVertex3f(_max[0], _max[1], _max[2])
		gl.glVertex3f(_min[0], _max[1], _max[2])

		gl.glVertex3f(_min[0], _max[1], _max[2])
		gl.glVertex3f(_min[0], _min[1], _max[2])

		# Vertical edges
		gl.glVertex3f(_min[0], _min[1], _min[2])
		gl.glVertex3f(_min[0], _min[1], _max[2])

		gl.glVertex3f(_max[0], _min[1], _min[2])
		gl.glVertex3f(_max[0], _min[1], _max[2])

		gl.glVertex3f(_max[0], _max[1], _min[2])
		gl.glVertex3f(_max[0], _max[1], _max[2])

		gl.glVertex3f(_min[0], _max[1], _min[2])
		gl.glVertex3f(_min[0], _max[1], _max[2])
		gl.glEnd()

		gl.glPopAttrib()
		gl.glPopMatrix()

	def renderBB(self):
		bb = self.getBB()
		if bb is not None:
			_b, _min, _max = bb
			if _b and _min is not None and _max is not None:
				self.drawBBwireframe(_min, _max, _color=(0.0, 1.0, 0.0))

	def render(self):
		gl.glPushMatrix()
		if self.visible:
			self.renderSelf()
		if (self.m_showKids):
			self.renderKids()
#		if self.m_showSelf and self.m_showBB:
#			self.renderBB()
		gl.glPopMatrix()

	def getGlobalTransformation(self):
		if self._parent is not None:
			parent = self._parent()
			if parent is not None:
				return parent.getGlobalTransformation()
		return np.eye(4, dtype=np.float64)

	def info(self):
		return f"BaseObject: Info() should be implemented in derived class"
