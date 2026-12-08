# -*- coding: utf-8 -*-
"""
Created on Sat Nov 25 12:31:41 2023

@author: darek
"""

from PyQt5.QtCore import QObject
import OpenGL.GL as gl
import numpy as np


def move_sibling(moved, anchor=None, *, after=False, workspace=None):
	"""Move one scene node within its existing sibling list.

	Pass ``anchor=None`` to insert at the beginning, or at the end when
	``after=True``. Top-level moves require their owning ``Workspace``. Invalid
	membership or parent state raises ``ValueError``; a valid no-op returns False.
	This operation only changes the scene list. Scripted callers with an existing
	workspace tree must synchronize it separately, for example by calling
	``DockWidgetWorkspace.rebuildTree()``; ``refreshAll()`` updates item content
	but does not synchronize sibling order.
	"""
	from .baseObject import BaseObject

	if not isinstance(moved, BaseObject):
		raise ValueError("moved must be a scene object")

	parent = moved.parent
	if parent is None:
		if workspace is None or not isinstance(workspace, Workspace):
			raise ValueError("top-level moves require their Workspace")
		siblings = workspace.m_data
	else:
		if not isinstance(parent, BaseObject):
			raise ValueError("scene object has an invalid parent")
		siblings = parent.children()

	if not isinstance(siblings, list):
		raise ValueError("sibling storage must be a list")
	if sum(item is moved for item in siblings) != 1:
		raise ValueError("moved object must occur exactly once in its sibling list")
	if len({id(item) for item in siblings}) != len(siblings):
		raise ValueError("sibling list contains duplicate object identities")
	if any(not isinstance(item, BaseObject) or item.parent is not parent for item in siblings):
		raise ValueError("sibling list and parent references are inconsistent")

	if anchor is moved:
		return False
	if anchor is not None:
		if not isinstance(anchor, BaseObject):
			raise ValueError("anchor must be a scene object or None")
		if anchor.parent is not parent or sum(item is anchor for item in siblings) != 1:
			raise ValueError("anchor must be a sibling of the moved object")

	remaining = [item for item in siblings if item is not moved]
	if anchor is None:
		new_index = len(remaining) if after else 0
	else:
		anchor_index = next(i for i, item in enumerate(remaining) if item is anchor)
		new_index = anchor_index + int(after)

	remaining.insert(new_index, moved)
	if all(current is proposed for current, proposed in zip(siblings, remaining)):
		return False
	siblings[:] = remaining
	return True

class Workspace(QObject):
	def __init__(self):
		super( Workspace, self ).__init__()
		self.m_data = []
		self.m_checked = []
		self.m_currentObject = None

	def _get_all_objects_recursive(self):
		"""Zbiera wszystkie obiekty z hierarchii workspace rekurencyjnie (włącznie z children)."""
		def collect(obj, result):
			result.append(obj)
			for child in obj.children():
				collect(child, result)
		
		all_objects = []
		for obj in self.m_data:
			if obj is not None:
				collect(obj, all_objects)
		return all_objects

	def has_transparent(self):
		"""Sprawdza czy w hierarchii są jakiekolwiek przezroczyste obiekty (rekurencyjnie)."""
		all_objects = self._get_all_objects_recursive()
		result = any(obj.is_transparent for obj in all_objects)
		return result
		
	def render(self, opaque_only=False, camera_pos=None, view_dir=None):
		"""Two-pass render:
		Pass 1 – obiekty nieprzezroczyste (depth write ON),
		Pass 2 – obiekty przezroczyste posortowane back-to-front (depth write OFF).
		Gdy opaque_only=True renderuje tylko nieprzezroczyste (WBOIT przebiegi obsługuje gLViewer).
		"""
		from .globals import AP

		if opaque_only:
			# Ustawiamy flagę -1: każdy Mesh sam pominie siebie jeśli jest transparent.
			# Nie musimy tu nic dzielić - meshe w głębi hierarchii (np. wewnątrz Transform)
			# same sprawdzają AP.wboit_pass i decydują czy się renderować.
			AP.wboit_pass = -1
			try:
				for obj in self.m_data:
					if obj is None:
						continue
					gl.glPushMatrix()
					obj.render()
					gl.glPopMatrix()
			finally:
				AP.wboit_pass = None
			return

		# Normalny render (bez WBOIT): two-pass z sortowaniem przezroczystych
		opaque = []
		transparent = []
		for obj in self.m_data:
			if obj is None:
				continue
			if obj.is_transparent:
				transparent.append(obj)
			else:
				opaque.append(obj)

		for obj in opaque:
			gl.glPushMatrix()
			obj.render()
			gl.glPopMatrix()

		if not transparent:
			return

		# Sortowanie back-to-front względem osi widoku
		if camera_pos is not None and view_dir is not None:
			cp = np.array(camera_pos, dtype=np.float64)
			vd = np.array(view_dir, dtype=np.float64)
			vd_norm = vd / (np.linalg.norm(vd) + 1e-9)
			def _depth(obj):
				try:
					mp = np.array(obj.getMidpoint(), dtype=np.float64)
					return float(np.dot(mp - cp, vd_norm))
				except Exception:
					return 0.0
			transparent.sort(key=_depth, reverse=True)

		gl.glDepthMask(gl.GL_FALSE)
		for obj in transparent:
			gl.glPushMatrix()
			obj.render()
			gl.glPopMatrix()
		gl.glDepthMask(gl.GL_TRUE)

	def render_transparent_wboit(self, pass_idx, camera_pos=None, view_dir=None):
		"""Renderuje całą scenę w trybie WBOIT (również obiekty opaque)."""
		from .globals import AP
		AP.wboit_pass = pass_idx
		try:
			for obj in self.m_data:
				gl.glPushMatrix()
				obj.render()
				gl.glPopMatrix()
		finally:
			AP.wboit_pass = None
