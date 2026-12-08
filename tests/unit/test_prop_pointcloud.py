"""Point-cloud property panel behavior using Qt's offscreen platform."""

import gc
import weakref

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFontMetrics
from PyQt5.QtWidgets import QApplication, QFormLayout, QVBoxLayout, QWidget

from dpVision.gui.propBaseObject import PropBaseObject
from dpVision.gui.propPointCloud import PropPointCloud
from dpVision.pointCloud import PointCloud, RenderMode


@pytest.fixture(scope="module")
def app():
	return QApplication.instance() or QApplication([])


def _cloud():
	cloud = PointCloud()
	cloud.m_vertices = np.asarray([
		[-1.0, 2.0, 0.0], [3.0, 2.0, 1.0], [1.0, -2.0, 2.0],
	], dtype=np.float32)
	return cloud


def test_create_places_base_object_properties_first(app):
	cloud = _cloud()
	panel = PropPointCloud.create(cloud)
	assert isinstance(panel.layout().itemAt(0).widget(), PropBaseObject)
	assert isinstance(panel.layout().itemAt(1).widget(), PropPointCloud)


def test_empty_cloud_summary_and_existing_spacing(app):
	cloud = PointCloud()
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.info_labels["points"].text() == "0"
	assert panel.info_labels["bounds"].text() == "empty"
	assert panel.info_labels["spacing"].text() == "N/A"
	assert panel.info_labels["colors"].text() == "absent"
	assert panel.info_labels["normals"].text() == "absent"
	assert panel.color_source.text() == "No points"
	assert not panel.uniform_color_button.isEnabled()


def test_singleton_cloud_spacing_is_not_presented_as_an_estimate(app):
	cloud = PointCloud()
	cloud.m_vertices = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.info_labels["points"].text() == "1"
	assert panel.info_labels["spacing"].text() == "N/A"


def test_populated_cloud_local_extents_and_spacing(app):
	cloud = _cloud()
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.info_labels["points"].text() == "3"
	assert panel.info_labels["bounds"].text() == "X: 4\nY: 4\nZ: 2"
	assert panel.info_labels["spacing"].text() == f"{cloud._estimate_point_spacing():.4f}"


def test_compact_geometry_labels_tooltips_and_wrapping(app):
	cloud = _cloud()
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	bounds = panel.info_labels["bounds"]
	spacing = panel.info_labels["spacing"]
	assert panel.geometry_form.labelForField(bounds).text() == "Local extents"
	assert panel.geometry_form.labelForField(spacing).text() == "Est. spacing"
	assert "local coordinates" in bounds.toolTip()
	assert "not an exact nearest-neighbor distance" in spacing.toolTip()
	assert panel.geometry_form.rowWrapPolicy() == QFormLayout.WrapLongRows
	assert panel.appearance_form.rowWrapPolicy() == QFormLayout.WrapLongRows
	assert not bounds.wordWrap()
	assert bounds.textInteractionFlags() & Qt.TextSelectableByMouse


def test_local_extents_remain_visible_while_panel_resizes(app):
	cloud = _cloud()
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	container = QWidget()
	layout = QVBoxLayout(container)
	layout.addWidget(panel)
	container.show()
	label = panel.info_labels["bounds"]
	expected_lines = ("X: 4", "Y: 4", "Z: 2")
	font_metrics = QFontMetrics(label.font())

	for width in (440, 340, 260, 340, 440):
		container.resize(width, 900)
		app.processEvents()
		assert tuple(label.text().splitlines()) == expected_lines
		assert label.height() >= label.sizeHint().height()
		assert label.height() >= 3 * font_metrics.lineSpacing()
		assert all(font_metrics.horizontalAdvance(line) <= label.width()
			for line in expected_lines)

	container.close()


def test_color_and_normal_attribute_summaries(app):
	cloud = _cloud()
	cloud.m_vcolors = np.ones((3, 4), dtype=np.uint8)
	cloud.m_vnormals = np.ones((2, 3), dtype=np.float32)
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.info_labels["colors"].text() == "available (3)"
	assert panel.info_labels["normals"].text() == "incomplete (2 / 3)"
	cloud.m_vcolors = np.ones((3, 3), dtype=np.uint8)
	cloud.m_vnormals = np.ones((3, 3), dtype=np.float32)
	panel.updateProperties()
	assert panel.info_labels["colors"].text() == "inconsistent shape (3, 3)"
	assert panel.info_labels["normals"].text() == "available (3)"


def test_render_mode_controls_and_editing_request_redraw(app, monkeypatch):
	cloud = _cloud()
	updates = []
	monkeypatch.setattr("dpVision.gui.propPointCloud.AP.updateAllViews", lambda: updates.append(True))
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.point_size.isEnabled()
	assert not panel.splat_scale.isEnabled()
	panel.mode_combo.setCurrentIndex(1)
	assert cloud.render_mode == RenderMode.SPLAT
	assert not panel.point_size.isEnabled()
	assert panel.splat_scale.isEnabled()
	panel.splat_scale.setValue(2.5)
	panel.mode_combo.setCurrentIndex(0)
	panel.point_size.setValue(5.0)
	assert cloud.splat_scale == pytest.approx(2.5)
	assert cloud.point_size == pytest.approx(5.0)
	assert len(updates) == 4


def test_uniform_color_edit_preserves_alpha_and_requests_redraw(app, monkeypatch):
	cloud = _cloud()
	cloud.uniform_color = [0.1, 0.2, 0.3, 0.42]
	updates = []
	monkeypatch.setattr("dpVision.gui.propPointCloud.AP.updateAllViews", lambda: updates.append(True))
	monkeypatch.setattr("dpVision.gui.propPointCloud.QColorDialog.getColor",
		lambda *args, **kwargs: QColor(40, 80, 120))
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.uniform_color_button.isEnabled()
	panel._on_uniform_color()
	assert cloud.uniform_color[:3] == pytest.approx([40 / 255, 80 / 255, 120 / 255])
	assert cloud.uniform_color[3] == pytest.approx(0.42)
	assert len(updates) == 1


def test_color_dialog_cancellation_keeps_uniform_color(app, monkeypatch):
	cloud = _cloud()
	before = list(cloud.uniform_color)
	updates = []
	monkeypatch.setattr("dpVision.gui.propPointCloud.AP.updateAllViews", lambda: updates.append(True))
	monkeypatch.setattr("dpVision.gui.propPointCloud.QColorDialog.getColor", lambda *args, **kwargs: QColor())
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	panel._on_uniform_color()
	assert cloud.uniform_color == before
	assert updates == []


@pytest.mark.parametrize("colors,enabled,source", [
	(np.ones((3, 4), dtype=np.uint8), False, "Per-point colors"),
	(np.ones((1, 4), dtype=np.uint8), True, "Uniform color"),
	(np.empty((0, 4), dtype=np.uint8), True, "Uniform color"),
])
def test_uniform_color_control_matches_renderer_color_source(app, colors, enabled, source):
	cloud = _cloud()
	cloud.m_vcolors = colors
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	assert panel.uniform_color_button.isEnabled() is enabled
	assert panel.color_source.text() == source
	if not enabled:
		assert "per-point colors" in panel.uniform_color_button.toolTip()


def test_refresh_restores_signal_states_even_when_refresh_fails(app, monkeypatch):
	cloud = _cloud()
	panel = PropPointCloud(cloud)
	panel.point_size.blockSignals(True)
	monkeypatch.setattr(cloud, "_estimate_point_spacing", lambda: (_ for _ in ()).throw(RuntimeError("failure")))
	with pytest.raises(RuntimeError, match="failure"):
		panel.updateProperties()
	assert panel.point_size.signalsBlocked()
	assert not panel.mode_combo.signalsBlocked()
	assert not panel.splat_scale.signalsBlocked()


def test_refresh_does_not_mutate_geometry_or_attributes(app, monkeypatch):
	cloud = _cloud()
	cloud.m_vcolors = np.arange(12, dtype=np.uint8).reshape((3, 4))
	cloud.m_vnormals = np.arange(9, dtype=np.float32).reshape((3, 3))
	vertices, colors, normals = (array.copy() for array in
		(cloud.m_vertices, cloud.m_vcolors, cloud.m_vnormals))
	updates = []
	monkeypatch.setattr("dpVision.gui.propPointCloud.AP.updateAllViews", lambda: updates.append(True))
	panel = PropPointCloud(cloud)
	panel.updateProperties()
	panel.updateProperties()
	assert np.array_equal(cloud.m_vertices, vertices)
	assert np.array_equal(cloud.m_vcolors, colors)
	assert np.array_equal(cloud.m_vnormals, normals)
	assert updates == []


def test_expired_point_cloud_reference_disables_panel(app):
	cloud = _cloud()
	panel = PropPointCloud.create(cloud)
	ref = weakref.ref(cloud)
	del cloud
	gc.collect()
	assert ref() is None
	panel.updateProperties()
	assert all(not child.isEnabled() for child in panel.findChildren(PropPointCloud))
