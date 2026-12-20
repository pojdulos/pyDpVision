from dpVision.gui.dialogVolumetricMetadata import DialogVolumetricMetadata
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QMessageBox
from dpVision import Volumetric
from dpVision.volumeGeometry import GeometryKind, RegularGridGeometry


@pytest.fixture
def qapp(monkeypatch):
	monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
	return QApplication.instance() or QApplication([])


def _volume(matrix=None, origin=(123456.123456789, 2.0, 3.0)):
	volume = Volumetric()
	volume.m_volume = np.zeros((3, 4, 5), dtype=np.int16)
	volume.shape = volume.m_volume.shape
	volume.replace_geometry(RegularGridGeometry(volume.shape, origin,
		np.eye(3) if matrix is None else matrix))
	return volume


def test_dialog_volumetric_metadata_normalizes_dicom_dates():
	"""Accepted user date formats should normalize to DICOM DA."""
	assert DialogVolumetricMetadata._normalize_dicom_date("20240617") == "20240617"
	assert DialogVolumetricMetadata._normalize_dicom_date("2024-06-17") == "20240617"
	assert DialogVolumetricMetadata._normalize_dicom_date("17.06.2024") == "20240617"
	assert DialogVolumetricMetadata._normalize_dicom_date("17/06/2024") == "20240617"


def test_dialog_volumetric_metadata_rejects_invalid_dicom_dates():
	"""Invalid dates should raise instead of passing malformed DICOM metadata through."""
	try:
		DialogVolumetricMetadata._normalize_dicom_date("2024/17/06")
	except ValueError:
		pass
	else:
		raise AssertionError("Expected invalid DICOM date to raise ValueError.")


def test_dialog_volumetric_metadata_normalizes_patient_sex_aliases():
	"""Common aliases should normalize into the DICOM CS domain."""
	assert DialogVolumetricMetadata._normalize_patient_sex("M") == "M"
	assert DialogVolumetricMetadata._normalize_patient_sex("male") == "M"
	assert DialogVolumetricMetadata._normalize_patient_sex("kobieta") == "F"
	assert DialogVolumetricMetadata._normalize_patient_sex("other") == "O"
	assert DialogVolumetricMetadata._normalize_patient_sex("", allow_empty=True) == ""


def test_dialog_volumetric_metadata_rejects_invalid_patient_sex():
	"""Invalid sex values should be rejected before reaching the DICOM export layer."""
	try:
		DialogVolumetricMetadata._normalize_patient_sex("male-ish")
	except ValueError:
		pass
	else:
		raise AssertionError("Expected invalid PatientSex value to raise ValueError.")


def test_actual_dialog_descriptive_edit_preserves_high_precision_geometry(qapp):
	volume = _volume()
	geometry = volume.volume_geometry
	dialog = DialogVolumetricMetadata(volume)
	dialog.dicom_text_inputs["PatientName"].setText("Test^Subject")
	dialog.on_ok_button()
	assert volume.volume_geometry is geometry
	assert volume.volume_geometry.origin_xyz[0] == pytest.approx(123456.123456789, abs=1e-10)
	assert volume.get_dicom_metadata_value("PatientName") == "Test^Subject"
	dialog.close()


def test_actual_dialog_g2_edit_and_invalid_fields_are_atomic(qapp, monkeypatch):
	volume = _volume(np.array([[1.0, 0.25, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]))
	dialog = DialogVolumetricMetadata(volume)
	original = volume.volume_geometry
	storage = volume.m_volume
	warnings = []
	monkeypatch.setattr(QMessageBox, "warning", lambda *_args: warnings.append(True))
	dialog.spacing_z.setValue(3.0)
	dialog.dicom_text_inputs["StudyDate"].setText("not-a-date")
	dialog.on_ok_button()
	assert warnings
	assert volume.volume_geometry is original
	assert volume.geometry_status is GeometryKind.G2
	assert volume.m_volume is storage
	dialog.dicom_text_inputs["StudyDate"].setText("2024-06-17")
	dialog.on_ok_button()
	assert volume.geometry_status is GeometryKind.G2
	assert np.linalg.norm(volume.volume_geometry.matrix_xyz[:, 2]) == pytest.approx(3.0)
	assert volume.volume_geometry.frame_of_reference == original.frame_of_reference
	dialog.close()


def test_actual_dialog_allows_descriptive_edit_without_geometry_metadata(qapp):
	volume = Volumetric()
	volume.m_volume = np.zeros((2, 3, 4), dtype=np.int16)
	volume.shape = volume.m_volume.shape
	dialog = DialogVolumetricMetadata(volume)
	assert "voxels" in dialog.layout().itemAt(0).widget().text()
	assert "mm" not in dialog.layout().itemAt(0).widget().text()
	dialog.dicom_text_inputs["PatientID"].setText("subject-2")
	dialog.on_ok_button()
	assert volume.volume_geometry is None
	assert volume.get_dicom_metadata_value("PatientID") == "subject-2"
	dialog.close()


def test_dialog_geometry_control_changes_preserve_unedited_affine_fields(qapp):
	volume = _volume(np.diag([0.7, 1.3, 2.4]))
	before = volume.volume_geometry
	dialog = DialogVolumetricMetadata(volume)
	dialog.origin_x.setValue(dialog.origin_x.value() + 10.0)
	dialog.on_ok_button()
	after = volume.volume_geometry
	assert after.origin_xyz[0] == pytest.approx(before.origin_xyz[0] + 10.0)
	assert after.origin_xyz[1:] == pytest.approx(before.origin_xyz[1:])
	assert after.matrix_xyz == pytest.approx(before.matrix_xyz)
	dialog.close()
