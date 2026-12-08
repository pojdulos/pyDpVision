"""Read-only transform relation between two scene objects."""

import weakref

import numpy as np

from .baseObject import BaseObject


class VirtualTransform(BaseObject):
	"""Expose the current transform of one object relative to another.

	The endpoints are references only. This object does not reparent either
	endpoint or affect scene rendering. It may itself be inserted into the scene
	tree as a virtual entry.
	"""

	def __init__(self, parent, child):
		if not isinstance(parent, BaseObject):
			raise TypeError("parent must be a BaseObject")
		if not isinstance(child, BaseObject):
			raise TypeError("child must be a BaseObject")

		super().__init__()
		self._source_parent = weakref.ref(parent)
		self._virtual_child = weakref.ref(child)
		self.label = f"{parent.label} -> {child.label}"

	@property
	def source_parent(self):
		"""Return the referenced parent, or None if it has been deleted."""
		return self._source_parent()

	@property
	def virtual_child(self):
		"""Return the referenced child, or None if it has been deleted."""
		return self._virtual_child()

	def getRelativeTransformation(self):
		"""Calculate the child transform in the referenced parent's frame.

		Raises ValueError if an endpoint no longer exists or the parent transform
		is singular.
		"""
		parent = self.source_parent
		child = self.virtual_child
		if parent is None or child is None:
			raise ValueError("VirtualTransform endpoint no longer exists")

		parent_global = np.asarray(parent.getGlobalTransformation(), dtype=np.float64)
		child_global = np.asarray(child.getGlobalTransformation(), dtype=np.float64)
		try:
			return np.linalg.solve(parent_global, child_global)
		except np.linalg.LinAlgError as exc:
			raise ValueError("Parent global transformation is singular") from exc

	def getTransformation(self):
		"""Return the current relative transformation matrix."""
		return self.getRelativeTransformation()

	def getInverseTransformation(self):
		"""Return the current transformation from child frame to parent frame."""
		try:
			return np.linalg.inv(self.getRelativeTransformation())
		except np.linalg.LinAlgError as exc:
			raise ValueError("Relative transformation is singular") from exc

	def toNumPy(self):
		"""Return the current relative transformation as a 4x4 matrix."""
		return self.getRelativeTransformation()

	def renderSelf(self):
		pass

	def renderKids(self):
		pass

	def getLocalBB(self):
		return False, None, None
