from PyQt5.QtCore import *
from PyQt5.QtWidgets import *


class DialogVolumetricMetadata(QDialog):
	DICOM_TEXT_FIELDS = [
		("PatientName", "Patient name"),
		("PatientID", "Patient ID"),
		("PatientBirthDate", "Birth date"),
		("PatientSex", "Sex"),
		("StudyDate", "Study date"),
		("StudyDescription", "Study description"),
		("SeriesDescription", "Series description"),
		("AccessionNumber", "Accession number"),
		("StudyID", "Study ID"),
	]
	DATE_FIELDS = {"PatientBirthDate", "StudyDate"}
	SEX_FIELD = "PatientSex"

	def __init__(self, volum, parent=None):
		super( DialogVolumetricMetadata, self ).__init__( parent )

		self.volum = volum
		self.setWindowTitle("Volumetric Metadata")

		origin = self.volum.metadata[0].image_position_patient
		vsizeX, vsizeY, vsizeZ = self._current_voxel_spacing()

		geometry_group = self.create_geometry_group(origin, vsizeX, vsizeY, vsizeZ)
		study_group = self.create_dicom_metadata_group()

		okButton = QPushButton("OK", self)
		cancelButton = QPushButton("Cancel", self)
		okButton.clicked.connect(self.on_ok_button)
		cancelButton.clicked.connect(self.reject)

		button_layout = QHBoxLayout()
		button_layout.addStretch(1)
		button_layout.addWidget(okButton)
		button_layout.addWidget(cancelButton)

		shape = self.volum.m_shape
		crl = (
			f"Volume size: {shape[2]} x {shape[1]} x {shape[0]} "
			f"({vsizeX * shape[2]}mm x {vsizeY * shape[1]}mm x {vsizeZ * shape[0]}mm)"
		)

		layout = QVBoxLayout()
		layout.addWidget(QLabel(crl))
		layout.addWidget(geometry_group)
		layout.addWidget(study_group)
		layout.addLayout(button_layout)
		self.setLayout(layout)

	def _current_voxel_spacing(self):
		"""Return one representative voxel spacing triple for the current volume."""
		if len(self.volum.metadata) > 1:
			return (
				self.volum.metadata[1].pixel_spacing[0],
				self.volum.metadata[1].pixel_spacing[1],
				self.volum.metadata[1].slice_distance,
			)
		if self.volum.metadata:
			meta = self.volum.metadata[0]
			return meta.pixel_spacing[0], meta.pixel_spacing[1], meta.slice_distance
		return 1.0, 1.0, 1.0

	def create_geometry_group(self, origin, vsizeX, vsizeY, vsizeZ):
		self.origin_x = QDoubleSpinBox(self)
		self.origin_y = QDoubleSpinBox(self)
		self.origin_z = QDoubleSpinBox(self)
		for widget, value in zip((self.origin_x, self.origin_y, self.origin_z), origin):
			widget.setRange(-1e6, 1e6)
			widget.setDecimals(6)
			widget.setValue(value)

		self.spacing_x = QDoubleSpinBox(self)
		self.spacing_y = QDoubleSpinBox(self)
		self.spacing_z = QDoubleSpinBox(self)
		for widget, value in zip((self.spacing_x, self.spacing_y, self.spacing_z), (vsizeX, vsizeY, vsizeZ)):
			widget.setRange(0.0, 1e6)
			widget.setDecimals(6)
			widget.setValue(value)

		form = QFormLayout()
		form.addRow("Origin x:", self.origin_x)
		form.addRow("Origin y:", self.origin_y)
		form.addRow("Origin z:", self.origin_z)
		form.addRow("Voxel x:", self.spacing_x)
		form.addRow("Voxel y:", self.spacing_y)
		form.addRow("Voxel z:", self.spacing_z)

		group = QGroupBox("Geometry", self)
		group.setToolTip("ImagePositionPatient, PixelSpacing, SliceThickness and SliceLocation.")
		group.setLayout(form)
		return group

	def create_dicom_metadata_group(self):
		self.dicom_text_inputs = {}
		form = QFormLayout()
		for tag_name, label in self.DICOM_TEXT_FIELDS:
			current_value = self.volum.get_dicom_metadata_value(tag_name, "")
			if tag_name == self.SEX_FIELD:
				sex_box = QComboBox(self)
				sex_box.addItem("", "")
				sex_box.addItem("Male (M)", "M")
				sex_box.addItem("Female (F)", "F")
				sex_box.addItem("Other (O)", "O")
				current_sex = self._normalize_patient_sex(current_value, allow_empty=True)
				index = max(0, sex_box.findData(current_sex))
				sex_box.setCurrentIndex(index)
				sex_box.setToolTip("DICOM CS value: M, F or O.")
				form.addRow(f"{label}:", sex_box)
				self.dicom_text_inputs[tag_name] = sex_box
				continue

			line_edit = QLineEdit(self)
			line_edit.setText("" if current_value is None else str(current_value))
			if tag_name in self.DATE_FIELDS:
				line_edit.setPlaceholderText("YYYYMMDD")
				line_edit.setToolTip("Accepted formats: YYYYMMDD, YYYY-MM-DD, DD.MM.YYYY, DD/MM/YYYY.")
			form.addRow(f"{label}:", line_edit)
			self.dicom_text_inputs[tag_name] = line_edit

		group = QGroupBox("Study and patient data", self)
		group.setToolTip("Edited fields override the corresponding DICOM tags during export.")
		group.setLayout(form)
		return group

	@staticmethod
	def _normalize_dicom_date(value):
		"""Normalize a user-entered date into DICOM DA format YYYYMMDD."""
		text = "" if value is None else str(value).strip()
		if text == "":
			return ""
		for fmt in ("yyyyMMdd", "yyyy-MM-dd", "dd.MM.yyyy", "dd/MM/yyyy", "dd-MM-yyyy"):
			date_value = QDate.fromString(text, fmt)
			if date_value.isValid():
				return date_value.toString("yyyyMMdd")
		raise ValueError(f"Invalid DICOM date: {text}")

	@staticmethod
	def _normalize_patient_sex(value, allow_empty=False):
		"""Normalize a user-entered sex value into the DICOM CS domain."""
		text = "" if value is None else str(value).strip()
		if text == "":
			return "" if allow_empty else ""

		normalized = text.lower()
		aliases = {
			"m": "M",
			"male": "M",
			"man": "M",
			"masculine": "M",
			"mężczyzna": "M",
			"mezczyzna": "M",
			"f": "F",
			"female": "F",
			"woman": "F",
			"feminine": "F",
			"kobieta": "F",
			"o": "O",
			"other": "O",
			"inny": "O",
			"unknown": "O",
		}
		if normalized in aliases:
			return aliases[normalized]
		raise ValueError(f"Invalid DICOM sex value: {text}")

	@classmethod
	def _normalize_dicom_field_value(cls, tag_name, value):
		"""Normalize one user-entered metadata field into a DICOM-compatible value."""
		if tag_name in cls.DATE_FIELDS:
			return cls._normalize_dicom_date(value)
		if tag_name == cls.SEX_FIELD:
			return cls._normalize_patient_sex(value, allow_empty=True)
		return "" if value is None else str(value).strip()

	def on_ok_button(self):
		"""Apply edited geometry and selected DICOM metadata overrides to the volume."""
		posX = self.origin_x.value()
		posY = self.origin_y.value()
		posZ = self.origin_z.value()
		vsizeX = self.spacing_x.value()
		vsizeY = self.spacing_y.value()
		vsizeZ = self.spacing_z.value()
		geometry_changed = False

		for i in range(len(self.volum.metadata)):
			metadata = self.volum.metadata[i]
			old_values = (
				float(metadata.image_position_patient[0]),
				float(metadata.image_position_patient[1]),
				float(metadata.image_position_patient[2]),
				float(metadata.pixel_spacing[0]),
				float(metadata.pixel_spacing[1]),
				float(metadata.slice_distance),
				float(metadata.slice_thickness),
			)
			self.volum.metadata[i].image_position_patient[0] = posX
			self.volum.metadata[i].image_position_patient[1] = posY
			self.volum.metadata[i].image_position_patient[2] = posZ + vsizeZ * i
			self.volum.metadata[i].slice_location = self.volum.metadata[i].image_position_patient[2]
			self.volum.metadata[i].pixel_spacing[0] = vsizeX
			self.volum.metadata[i].pixel_spacing[1] = vsizeY
			self.volum.metadata[i].voxel_spacing = [vsizeX, vsizeY, vsizeZ]
			self.volum.metadata[i].slice_distance = vsizeZ
			self.volum.metadata[i].slice_thickness = vsizeZ
			new_values = (
				float(self.volum.metadata[i].image_position_patient[0]),
				float(self.volum.metadata[i].image_position_patient[1]),
				float(self.volum.metadata[i].image_position_patient[2]),
				float(self.volum.metadata[i].pixel_spacing[0]),
				float(self.volum.metadata[i].pixel_spacing[1]),
				float(self.volum.metadata[i].slice_distance),
				float(self.volum.metadata[i].slice_thickness),
			)
			if new_values != old_values:
				geometry_changed = True

		try:
			overrides = {}
			for tag_name, widget in self.dicom_text_inputs.items():
				if isinstance(widget, QComboBox):
					raw_value = widget.currentData()
				else:
					raw_value = widget.text()
				overrides[tag_name] = self._normalize_dicom_field_value(tag_name, raw_value)
		except ValueError as exc:
			QMessageBox.warning(self, "Invalid DICOM metadata", str(exc))
			return

		if geometry_changed:
			self.volum.mark_dicom_geometry_modified()
		self.volum.set_dicom_metadata_overrides(overrides)
		self.accept()
