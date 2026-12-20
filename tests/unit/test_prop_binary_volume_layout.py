"""Narrow-dock layout regression checks for the BinaryVolume property panel."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QFormLayout

from dpVision import BinaryVolume
from dpVision.gui.dockWidgetProperties import DockWidgetProperties
from dpVision.gui.propBinaryVolume import PropBinaryVolume


def test_binary_volume_property_values_and_controls_fit_narrow_docks():
	app = QApplication.instance() or QApplication([])
	volume = BinaryVolume((496, 512, 512), fill=True,
		origin_xyz=(-78.184997, -74.303721, -77.464231),
		spacing_xyz=(0.288, 0.288, 0.288))
	volume.label = "Synthetic mask with a long descriptive label"
	volume.description = "Synthetic layout fixture with a long description for wrapping. " * 4
	from PyQt5.QtWidgets import QMainWindow
	window = QMainWindow()
	dock = DockWidgetProperties(window)
	window.addDockWidget(Qt.RightDockWidgetArea, dock)
	dock.selectionChanged(volume)
	panel = dock.m_scroll.widget()
	properties = panel.findChild(PropBinaryVolume)
	assert properties is not None
	properties.quality.setText(
		"Budget reduction pending in 2 hidden/unavailable views; uploaded in 2/4 views; "
		"context limit 4; extra views skipped")

	for width in (250, 300, 400):
		dock.setFixedWidth(width)
		window.resize(900, 1500)
		window.show()
		app.processEvents()
		assert dock.width() == width
		assert dock.m_scroll.horizontalScrollBar().maximum() == 0
		assert panel.width() <= dock.m_scroll.viewport().width()
		assert panel.minimumSizeHint().width() <= dock.m_scroll.viewport().width()
		layout = properties.layout()
		assert layout.rowWrapPolicy() == QFormLayout.WrapLongRows
		for value in properties._values.values():
			label = layout.labelForField(value)
			assert label is not None and label.wordWrap()
			assert label.width() > 0 and value.width() > 0
			assert label.geometry().right() < properties.width()
			assert value.geometry().right() < properties.width()
		assert properties.quality.wordWrap()
		assert properties.quality.width() > 0
		assert properties.quality.geometry().right() < properties.width()
		assert properties.quality.hasHeightForWidth()
		for value in properties._values.values():
			assert value.hasHeightForWidth()
		assert properties.preview_button.width() >= properties.preview_button.minimumSizeHint().width()
		assert properties.preview_button.geometry().right() < properties.width()
		for control in (properties.surface_enabled, properties.surface_lighting,
				properties.color_button, properties.surface_scale, properties.surface_budget,
				properties.preview_button):
			assert control.isEnabled()
			assert control.width() > 0
			assert control.geometry().right() < properties.width()
		app.processEvents()

	dock.close()
	window.close()
