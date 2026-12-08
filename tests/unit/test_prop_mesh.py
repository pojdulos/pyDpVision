"""Mesh property panel behavior using Qt's offscreen platform."""

import gc
import weakref

import numpy as np
import pytest
from PyQt5.QtGui import QImage, QColor
from PyQt5.QtWidgets import QApplication

from dpVision.gui.propMesh import PropMesh
from dpVision.gui.propBaseObject import PropBaseObject
from dpVision.mesh import Mesh


@pytest.fixture(scope="module")
def app():
	return QApplication.instance() or QApplication([])


def _mesh(topology="legacy"):
	vertices = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
	if topology == "legacy":
		mesh = Mesh.create(vertices, [[0, 1, 2], [0, 2, 3]])
	elif topology == "triangles":
		mesh = Mesh.createFromPolygons(vertices, [[0, 1, 2], [0, 2, 3]])
	elif topology == "quads":
		mesh = Mesh.createFromPolygons(vertices, [[0, 1, 2, 3]])
	else:
		mesh = Mesh.createFromPolygons(vertices, [[0, 1, 2], [0, 1, 2, 3]])
	return mesh


@pytest.mark.parametrize("topology,expected", [
	("legacy", "legacy triangles"),
	("triangles", "authoritative triangles"),
	("quads", "quads"),
	("mixed", "mixed polygons"),
])
def test_mesh_type_and_source_vs_render_counts(app, topology, expected):
	mesh = _mesh(topology)
	panel = PropMesh(mesh)
	panel.updateProperties()
	assert panel.info_labels["type"].text() == expected
	if topology == "quads":
		assert panel.info_labels["triangles"].text() == "0"
		assert panel.info_labels["quads"].text() == "1"
		assert panel.info_labels["render_triangles"].text() == "2"
	if topology == "mixed":
		assert panel.info_labels["triangles"].text() == "1"
		assert panel.info_labels["quads"].text() == "1"
		assert panel.info_labels["render_triangles"].text() == "3"


def test_empty_geometry_and_local_bounds(app):
	mesh = Mesh()
	panel = PropMesh(mesh)
	panel.updateProperties()
	assert panel.info_labels["vertices"].text() == "0"
	assert panel.info_labels["bounds"].text() == "empty"
	assert panel.info_labels["render_triangles"].text() == "0"

	mesh = _mesh()
	panel = PropMesh(mesh)
	panel.updateProperties()
	assert panel.info_labels["bounds"].text() == "1 x 1 x 0"


def test_attribute_availability_and_incomplete_counts(app):
	mesh = _mesh()
	mesh.m_vcolors = np.ones((2, 4), dtype=np.uint8)
	mesh.m_vnormals = np.ones((4, 2), dtype=np.float32)
	mesh.m_fcolors = np.ones((2, 4), dtype=np.uint8)
	mesh.m_fnormals = np.empty((0, 3), dtype=np.float32)
	mesh.m_tcoords = np.ones((3, 2), dtype=np.float32)
	mesh.m_tindices = np.ones((1, 3), dtype=np.uint32)
	panel = PropMesh(mesh)
	panel.updateProperties()
	assert panel.info_labels["vertex_colors"].text() == "incomplete (2 / 4)"
	assert panel.info_labels["vertex_normals"].text() == "inconsistent shape (4, 2)"
	assert panel.info_labels["face_colors"].text() == "available (2)"
	assert panel.info_labels["face_normals"].text() == "absent"
	assert panel.info_labels["texcoords"].text() == "available (3)"
	assert panel.info_labels["texindices"].text() == "incomplete (1 / 2)"


def test_signal_blocking_prevents_refresh_mutations(app, monkeypatch):
	mesh = _mesh()
	updates = []
	monkeypatch.setattr("dpVision.gui.propMesh.AP.updateAllViews", lambda: updates.append(True))
	panel = PropMesh(mesh)
	panel.updateProperties()
	panel.updateProperties()
	assert updates == []
	assert mesh.gl_renderAs == 4  # GL_TRIANGLES
	assert mesh.b_renderSmooth is True


def test_render_controls_update_object_and_request_redraw(app, monkeypatch):
	mesh = _mesh()
	updates = []
	monkeypatch.setattr("dpVision.gui.propMesh.AP.updateAllViews", lambda: updates.append(True))
	panel = PropMesh(mesh)
	panel.updateProperties()
	panel.render_mode.setCurrentIndex(1)
	assert mesh.edge_display_mode == "edges"
	assert mesh.gl_renderAs == 4  # legacy API state is unchanged
	panel.smooth.setChecked(False)
	assert mesh.b_renderSmooth is False
	mesh.m_tcoords = np.ones((4, 2), dtype=np.float32)
	mesh.m_tindices = mesh.m_faces.copy()
	mesh.materials[""].dTexImage = QImage(2, 2, QImage.Format_RGBA8888)
	panel.updateProperties()
	panel.texture_visible.setChecked(False)
	assert mesh.b_renderTexture is False
	assert len(updates) == 3
	assert [panel.render_mode.itemText(i) for i in range(panel.render_mode.count())] == [
		"Faces", "Polygon edges", "Faces + polygon edges", "Triangle edges", "Vertices"]
	panel.render_mode.setCurrentIndex(0)
	assert not panel.edge_color_button.isEnabled()
	panel.render_mode.setCurrentIndex(2)
	assert mesh.edge_display_mode == "faces_edges"
	assert panel.edge_color_button.isEnabled()
	assert panel.edge_note.isVisible() is False  # Parent panel is not shown in this test.


def test_material_selection_color_alpha_and_opacity_sync(app, monkeypatch):
	mesh = _mesh()
	mesh.materials["blue"] = Mesh.Material()
	mesh.materials["blue"].diffuse = [0.0, 0.0, 1.0]
	mesh.currentMaterial = ""
	updates = []
	monkeypatch.setattr("dpVision.gui.propMesh.AP.updateAllViews", lambda: updates.append(True))
	panel = PropMesh(mesh)
	panel.updateProperties()
	panel.material_combo.setCurrentIndex(1)
	assert mesh.currentMaterial == "blue"
	panel.opacity.setValue(42.5)
	assert mesh.materials["blue"].alpha == pytest.approx(0.425)
	assert panel.color_button.text().lower() == QColor.fromRgbF(0, 0, 1, 0.425).name(QColor.HexArgb).lower()
	assert len(updates) == 2


def test_material_color_dialog_updates_opacity_control(app, monkeypatch):
	mesh = _mesh()
	panel = PropMesh(mesh)
	panel.updateProperties()
	monkeypatch.setattr("dpVision.gui.propMesh.AP.updateAllViews", lambda: None)
	monkeypatch.setattr("dpVision.gui.propMesh.QColorDialog.getColor",
		lambda *args, **kwargs: QColor(40, 80, 120, 96))
	panel._on_color()
	assert mesh.materials[""].diffuse == pytest.approx([40 / 255, 80 / 255, 120 / 255])
	assert mesh.materials[""].alpha == pytest.approx(96 / 255)
	assert panel.opacity.value() == pytest.approx(96 / 255 * 100, abs=0.05)


def test_base_object_refresh_restores_prior_signal_blocking(app):
	mesh = _mesh()
	panel = PropBaseObject(mesh)
	panel.labelEdit.blockSignals(True)
	mesh.label = "Updated externally"
	panel.updateProperties()
	assert panel.labelEdit.text() == "Updated externally"
	assert panel.labelEdit.signalsBlocked()
	panel.labelEdit.blockSignals(False)


def test_texture_cpu_replacement_and_removal_defer_gpu_destruction(app):
	mesh = _mesh()
	image = QImage(8, 4, QImage.Format_RGBA8888)
	image.fill(0xFF0080FF)
	class FakeTexture:
		def __init__(self):
			self.destroyed = 0
		def destroy(self):
			self.destroyed += 1
	old_texture = FakeTexture()
	mesh.materials[""].dTexture = old_texture
	mesh.setMaterialTextureImage("", image, "preview.png")
	assert mesh.materials[""].dTexture is None
	assert mesh.materials[""].dTexImage.size() == image.size()
	assert mesh.materials[""].dTexFileName == "preview.png"
	assert old_texture.destroyed == 0
	assert mesh._pending_texture_release == [old_texture]
	mesh.removeMaterialTexture("")
	assert mesh.materials[""].dTexImage is None
	assert mesh._pending_texture_release == [old_texture]
	mesh._release_pending_material_textures()
	assert old_texture.destroyed == 1


def test_texture_ui_preview_and_missing_uv_state(app):
	mesh = _mesh()
	image = QImage(8, 4, QImage.Format_RGBA8888)
	image.fill(0xFF0000FF)
	mesh.materials[""].dTexImage = image
	mesh.materials[""].dTexFileName = "brick.png"
	panel = PropMesh(mesh)
	panel.updateProperties()
	assert "brick.png" in panel.texture_status.text()
	assert "8 × 4 px" in panel.texture_status.text()
	assert not panel.texture_visible.isEnabled()
	assert "UV" in panel.texture_visible.toolTip()


def test_expired_mesh_reference_disables_panel(app):
	mesh = _mesh()
	panel = PropMesh.create(mesh)
	ref = weakref.ref(mesh)
	del mesh
	gc.collect()
	assert ref() is None
	panel.updateProperties()
	assert all(not child.isEnabled() for child in panel.findChildren(PropMesh))
