import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QWidget
from PyQt5.QtCore import QCoreApplication
from PyQt5 import sip

from dpVision import AP, Volumetric, Transform
from dpVision.volumeGeometry import SliceStackGeometry
from dpVision.gui.propVolumetric import PropVolumetric
from dpVision.gui.dialogVolumetricPreview import DialogVolumetricPreview, SliceViewLabel


def make_volume(shape=(5, 7, 120)):
	volume = Volumetric()
	volume.m_volume = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
	volume.shape = shape
	basis = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
	volume.metadata = volume._build_metadata_for_grid([10, 20, 30], basis, [0.5, 0.8, 2], shape)
	volume.adjustMinMax()
	return volume


@pytest.fixture
def app(monkeypatch):
	monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
	application = QApplication.instance() or QApplication([])
	monkeypatch.setattr(AP, 'updateAllViews', lambda: None)
	return application


@pytest.mark.parametrize('list_backed', [False, True])
def test_extract_preserves_values_geometry_and_independence(list_backed):
	volume = make_volume()
	if list_backed:
		volume.m_volume = list(volume.m_volume)
	# Preserve an irregular per-slice position as well as orientation and spacing.
	geometry = volume.volume_geometry
	origins = np.stack([geometry.slice_geometry(i).origin_xyz for i in range(volume.shape[0])])
	origins[3, 2] += 0.25
	volume.replace_geometry(SliceStackGeometry(
		volume.shape, origins, geometry.matrix_xyz[:, 0], geometry.matrix_xyz[:, 1],
		geometry.acquisition_slice_thickness_mm))
	volume.set_voi_bounds(((2, 105), (1, 4), (2, 3)))
	crop = volume.extract_voi()
	assert crop.shape == (2, 4, 104)
	assert crop.m_volume.dtype == np.int16
	np.testing.assert_array_equal(crop.m_volume, np.asarray(volume.m_volume)[2:4, 1:5, 2:106])
	for index, meta in enumerate(crop.metadata):
		np.testing.assert_allclose(meta.image_position_patient,
			np.array(volume.metadata[index + 2].image_position_patient) + [-0.8, 1, 0])
	assert crop.get_voi_bounds() == ((0, 103), (0, 3), (0, 1))
	assert crop.requires_derived_dicom_export()
	crop.m_volume[0, 0, 0] = -1
	with pytest.raises(TypeError):
		crop.metadata[0].axis_x[0] = 99
	assert volume.m_volume[2][1, 2] != -1
	assert volume.metadata[2].axis_x[0] == 0


def test_single_voxel_zero_and_invalid_bounds():
	volume = make_volume()
	volume.adjustMinMax(winMin=0, winMax=0, max_column=0, max_row=0, max_slice=0)
	assert volume.extract_voi().shape == (1, 1, 1)
	assert volume.m_maxDisplWin == 0
	before = volume.get_voi_bounds()
	for bounds in [((-1, 2), (0, 1), (0, 1)), ((2, 1), (0, 1), (0, 1)),
		((0, 120), (0, 1), (0, 1)), ((0.5, 2), (0, 1), (0, 1))]:
		with pytest.raises(ValueError):
			volume.set_voi_bounds(bounds)
		assert volume.get_voi_bounds() == before
	volume.reset_voi()
	assert volume.get_voi_bounds() == ((0, 119), (0, 6), (0, 4))


def test_fast_splat_sampling_stays_inside_voi():
	volume = make_volume()
	volume.set_voi_bounds(((3, 14), (2, 5), (1, 4)))
	points = volume._build_hq_splat_points(4, np.eye(4))
	expected = volume.m_volume[1:5:4, 2:6:4, 3:15:4].ravel()
	np.testing.assert_array_equal(np.sort(points[:, 3]), np.sort(expected))


def test_properties_and_preview_share_bounds_and_copy_parent(app, monkeypatch):
	volume = make_volume()
	before_properties = volume.content_fingerprint()
	parent = Transform()
	parent.addChild(volume)
	panel = PropVolumetric(volume)
	panel.updateProperties()
	assert volume.content_fingerprint().digest == before_properties.digest
	preview = DialogVolumetricPreview(volume)
	assert panel.voi_controls.bounds_spins[0][0].maximum() == 119
	panel.voi_controls.bounds_spins[0][0].setValue(101)
	assert preview.voi_controls.bounds_spins[0][0].value() == 101
	preview.on_voi_selected('XY', 2, 1, 110, 4)
	preview.on_voi_selected('YZ', 1, 2, 3, 5)
	assert volume.get_voi_bounds() == ((2, 110), (2, 5), (1, 3))
	preview.on_voi_selected('ZX', 3, 0, 104, 2)
	assert volume.get_voi_bounds() == ((3, 104), (2, 5), (0, 2))
	assert panel.voi_controls.bounds_spins[0][1].value() == 104
	added = []
	monkeypatch.setattr(AP, 'addObject', lambda child, parent=None: added.append((child, parent)))
	panel.voi_controls.copy_voi()
	assert added[0][1] is parent
	assert added[0][0].shape == (3, 4, 102)
	volume.reset_voi()
	assert panel.voi_controls.bounds_spins[0][0].maximum() == 119
	preview.close()
	panel.close()


def test_expensive_property_burst_coalesces_and_applies_final_values(app, monkeypatch):
	from types import SimpleNamespace

	volume = make_volume(shape=(3, 5, 8))
	volume.m_min = 0
	volume.m_max = 100
	volume.m_minDisplWin = 0
	volume.m_maxDisplWin = 100
	panel = PropVolumetric(volume)
	view_updates = []
	views = [SimpleNamespace(invalidate_scene_bounds=lambda: None,
		update=lambda: view_updates.append("first")),
		SimpleNamespace(invalidate_scene_bounds=lambda: None,
		update=lambda: view_updates.append("second"))]
	monkeypatch.setattr(AP, "mainWin", SimpleNamespace(
		workspace=SimpleNamespace(m_data=[volume]), allGLViewers=lambda: views))
	monkeypatch.setattr(AP, "updateAllViews", lambda: [view.update() for view in views])

	panel.winMinValueChanged(10)
	panel.winMinValueChanged(20)
	panel.change_filter_min(0, 25)
	panel.voi_controls.bounds_spins[0][0].setValue(1)
	assert volume.m_minDisplWin == 20
	assert volume.m_filters[0][1] == 25
	assert volume.get_voi_bounds()[0][0] == 1
	assert view_updates == []
	QTest.qWait(350)
	assert view_updates == ["first", "second"]
	panel.close()


def test_pending_property_update_is_discarded_after_workspace_replacement(app, monkeypatch):
	from types import SimpleNamespace

	volume = make_volume(shape=(3, 5, 8))
	panel = PropVolumetric(volume)
	calls = []
	workspace = SimpleNamespace(m_data=[volume])
	monkeypatch.setattr(AP, "mainWin", SimpleNamespace(workspace=workspace))
	monkeypatch.setattr(AP, "updateAllViews", lambda: calls.append("update"))
	panel._schedule_debounced_update()
	workspace.m_data = []
	panel._expensive_update_timer.stop()
	panel._apply_debounced_update()
	assert calls == []
	panel.close()


def test_pending_property_update_is_discarded_if_object_is_removed_in_place(app, monkeypatch):
	from types import SimpleNamespace

	volume = make_volume(shape=(3, 5, 8))
	panel = PropVolumetric(volume)
	calls = []
	workspace = SimpleNamespace(m_data=[volume])
	monkeypatch.setattr(AP, "mainWin", SimpleNamespace(workspace=workspace))
	monkeypatch.setattr(AP, "updateAllViews", lambda: calls.append("update"))
	panel._schedule_debounced_update()
	workspace.m_data.remove(volume)
	panel._expensive_update_timer.stop()
	panel._apply_debounced_update()
	assert calls == []
	panel.close()


def test_preview_overlay_registration_cleanup_and_explicit_seed_mode(app):
	volume = make_volume(shape=(3, 4, 5))
	preview = DialogVolumetricPreview(volume)
	seen = []
	provider = lambda plane, coords, width, height: seen.append((plane, coords, width, height)) or None
	preview.add_overlay_provider('XY', provider)
	assert seen and seen[-1][0] == 'XY'
	assert preview.get_slice_coordinates('XY')['plane'] == 'XY'
	monkeypatch = pytest.MonkeyPatch()
	monkeypatch.setattr(volume, 'get_preview_qimage', lambda **kwargs: pytest.fail('scalar preview rebuilt'))
	preview.refresh_overlay('XY')
	monkeypatch.undo()
	call_count = len(seen)
	preview.slab_samples_spin.setValue(2)
	assert len(seen) == call_count
	preview.slab_samples_spin.setValue(1)
	preview.show()
	app.processEvents()
	clicked = []
	preview.imageClicked.connect(lambda *args: clicked.append(args))
	label = SliceViewLabel('XY')
	label.seed_selection_enabled = True
	label.voi_selection_enabled = True
	label.imageClicked.connect(preview.imageClicked.emit)
	label.show()
	label.resize(5, 4)
	label.setPixmap(QPixmap(5, 4))
	label.set_source_size(5, 4)
	app.processEvents()
	QTest.mouseClick(label, Qt.LeftButton, pos=QPoint(2, 1))
	assert clicked == [('XY', 2, 1)]
	assert label._drag_start is None
	preview.remove_overlay_provider('XY', provider)
	assert 'XY' not in preview._overlay_providers
	preview.set_seed_selection_enabled(True)
	assert all(w['label'].seed_selection_enabled for p, w in preview._view_widgets.items() if p != 'OBLIQUE')
	preview.close()


def test_preview_extension_widget_attach_detach_and_close_ownership(app):
	volume = make_volume(shape=(3, 4, 5))
	preview = DialogVolumetricPreview(volume)
	panel = QWidget()
	assert preview.extension_container.isHidden()
	preview.add_extension_widget(panel)
	assert panel.parent() is preview.extension_container
	assert not panel.isHidden()
	assert not preview.extension_container.isHidden()
	assert preview.extension_layout.indexOf(panel) == 0
	assert preview.remove_extension_widget(panel)
	assert panel.parent() is None
	assert preview.extension_container.isHidden()
	preview.add_extension_widget(panel)
	preview.close()
	QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
	app.processEvents()
	assert sip.isdeleted(panel)


def test_preview_controls_scroll_hide_restore_and_full_view_layout(app):
	volume = make_volume(shape=(3, 4, 5))
	preview = DialogVolumetricPreview(volume)
	preview.resize(1366, 768)
	preview.show()
	app.processEvents()
	assert preview.controls_scroll_area.widget() is preview.controls_panel
	assert preview.controls_scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded
	assert preview.main_splitter.sizes()[1] > preview.main_splitter.sizes()[0]
	assert preview._axis_controls['X']['slider'].isVisible()
	assert preview.voi_controls.isVisible()
	assert preview.controls_scroll_area.isVisible()
	preview.zoom_spin.setValue(1.7)
	preview.set_controls_panel_visible(False)
	app.processEvents()
	assert not preview.controls_scroll_area.isVisible()
	assert preview.controls_toggle_button.text() == 'Show controls'
	preview.set_controls_panel_visible(True)
	app.processEvents()
	assert preview.controls_scroll_area.isVisible()
	assert preview.zoom_spin.value() == 1.7
	preview._view_widgets['XY']['full_checkbox'].setChecked(True)
	app.processEvents()
	assert preview.views_layout.itemAt(0).widget() is preview._view_widgets['XY']['group']
	assert preview.views_layout.getItemPosition(0) == (0, 0, 2, 2)
	assert preview._view_widgets['XY']['group'].width() == preview.views_panel.width()
	preview.close()


def test_drag_mapping_margins_reverse_and_clamping(app):
	label = SliceViewLabel('XY')
	label.resize(200, 200)
	label.setPixmap(QPixmap(100, 100))
	label.set_source_size(10, 10)
	label.voi_selection_enabled = True
	selected, clicked = [], []
	label.voiSelected.connect(lambda *args: selected.append(args))
	label.planeClicked.connect(lambda *args: clicked.append(args))
	label.show()
	QTest.mouseClick(label, Qt.LeftButton, pos=QPoint(10, 10))
	assert not selected and not clicked
	QTest.mousePress(label, Qt.LeftButton, pos=QPoint(145, 145))
	QTest.mouseRelease(label, Qt.LeftButton, pos=QPoint(1, 1))
	assert selected == [('XY', 0, 0, 9, 9)]
	label.voi_selection_enabled = False
	QTest.mouseClick(label, Qt.LeftButton, pos=QPoint(75, 85))
	assert clicked == [('XY', 2, 3)]
	label.close()
