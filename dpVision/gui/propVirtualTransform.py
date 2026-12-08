"""Read-only property panel for virtual transform relations."""

import weakref

from PyQt5.QtWidgets import QGroupBox, QVBoxLayout, QSizePolicy

from .matrixWidget import MatrixWidget
from .propWidget import PropWidget


class PropVirtualTransform(PropWidget):
	"""Display both directions of a virtual transform as copyable matrices."""

	def __init__(self, obj, parent=None):
		super().__init__(parent)
		self.obj_ref = weakref.ref(obj)

		layout = QVBoxLayout(self)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setSpacing(6)

		self.forward_group = self._create_matrix_group("Parent to child")
		self.inverse_group = self._create_matrix_group("Child to parent")
		layout.addWidget(self.forward_group)
		layout.addWidget(self.inverse_group)
		layout.addStretch(1)
		self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

	@staticmethod
	def _create_matrix_group(title):
		group = QGroupBox(title)
		layout = QVBoxLayout(group)
		layout.setContentsMargins(5, 5, 5, 5)
		matrix = MatrixWidget(group)
		matrix.setReadOnly()
		layout.addWidget(matrix)
		group.matrix = matrix
		return group

	@staticmethod
	def create(obj, parent=None):
		return PropVirtualTransform(obj, parent)

	def updateProperties(self):
		obj = self.obj_ref()
		if obj is None:
			return
		try:
			self.forward_group.matrix.setValue(obj.getRelativeTransformation())
			self.inverse_group.matrix.setValue(obj.getInverseTransformation())
		except ValueError:
			self.setEnabled(False)
		else:
			self.setEnabled(True)
