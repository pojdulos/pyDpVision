from dpVision.gui.dialogVolumetricMetadata import DialogVolumetricMetadata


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
