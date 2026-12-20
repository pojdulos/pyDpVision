from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
import numpy as np
from ..volumeGeometry import GeometryError, GeometryKind, RegularGridGeometry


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

		geometry = self.volum.volume_geometry
		if isinstance(geometry, RegularGridGeometry):
			origin = geometry.origin_xyz
		else:
			origin = (geometry.origins_xyz[0] if geometry is not None and geometry.shape_zyx[0]
				else (0.0, 0.0, 0.0))
		vsizeX, vsizeY, vsizeZ = self._current_voxel_spacing()

		geometry_group = self.create_geometry_group(origin, vsizeX, vsizeY, vsizeZ)
		self._geometry_editable = (isinstance(geometry, RegularGridGeometry)
			and geometry.kind in (GeometryKind.G1, GeometryKind.G2))
		self.geometry_notice = None
		if not isinstance(geometry, RegularGridGeometry):
			geometry_group.hide()
			self.geometry_notice = QLabel(
				"Per-slice physical geometry; scalar grid fields are unavailable."
				if geometry is not None else "Physical geometry is unknown or incomplete.", self)
			self.geometry_notice.setWordWrap(True)
		for widget in (self.origin_x, self.origin_y, self.origin_z,
				self.spacing_x, self.spacing_y, self.spacing_z):
			widget.setEnabled(self._geometry_editable)
			if not self._geometry_editable:
				widget.setToolTip("Geometry editing is unavailable for this volume geometry; descriptive metadata can still be edited.")
		self._geometry_initial_controls = self._geometry_control_values()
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
		crl = f"Volume size: {shape[2]} x {shape[1]} x {shape[0]} voxels"
		if isinstance(geometry, RegularGridGeometry):
			physical = (geometry.step_lengths * np.maximum(np.asarray(shape[::-1]) - 1, 0)).tolist()
			crl += f" ({physical[0]:g}mm x {physical[1]:g}mm x {physical[2]:g}mm between outer voxel centers)"

		layout = QVBoxLayout()
		layout.addWidget(QLabel(crl))
		layout.addWidget(geometry_group)
		if self.geometry_notice is not None:
			layout.addWidget(self.geometry_notice)
		layout.addWidget(study_group)
		layout.addLayout(button_layout)
		self.setLayout(layout)

	def _current_voxel_spacing(self):
		"""Return one representative voxel spacing triple for the current volume."""
		geometry = self.volum.volume_geometry
		if isinstance(geometry, RegularGridGeometry):
			return tuple(float(value) for value in geometry.step_lengths)
		if geometry is not None and geometry.shape_zyx[0]:
			slice_geometry = geometry.slice_geometry(0)
			return (float(np.linalg.norm(slice_geometry.step_x_xyz)),
				float(np.linalg.norm(slice_geometry.step_y_xyz)), 1.0)
		return 1.0, 1.0, 1.0

	def _geometry_control_values(self):
		return tuple(widget.value() for widget in (
			self.origin_x, self.origin_y, self.origin_z,
			self.spacing_x, self.spacing_y, self.spacing_z))

	def create_geometry_group(self, origin, vsizeX, vsizeY, vsizeZ):
		self.origin_x = QDoubleSpinBox(self)
		self.origin_y = QDoubleSpinBox(self)
		self.origin_z = QDoubleSpinBox(self)
		for widget, value in zip((self.origin_x, self.origin_y, self.origin_z), origin):
			widget.setRange(-1e12, 1e12)
			widget.setDecimals(10)
			widget.setValue(value)

		self.spacing_x = QDoubleSpinBox(self)
		self.spacing_y = QDoubleSpinBox(self)
		self.spacing_z = QDoubleSpinBox(self)
		for widget, value in zip((self.spacing_x, self.spacing_y, self.spacing_z), (vsizeX, vsizeY, vsizeZ)):
			widget.setRange(0.0, 1e9)
			widget.setDecimals(10)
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

		candidate = None
		if self._geometry_editable and self._geometry_control_values() != self._geometry_initial_controls:
			geometry = self.volum.volume_geometry
			try:
				values = self._geometry_control_values()
				initial = self._geometry_initial_controls
				origin = geometry.origin_xyz.copy()
				for axis in range(3):
					if values[axis] != initial[axis]:
						origin[axis] = values[axis]
				spacing = geometry.step_lengths.copy()
				for axis in range(3):
					if values[axis + 3] != initial[axis + 3]:
						spacing[axis] = values[axis + 3]
				if not np.isfinite(origin).all() or not np.isfinite(spacing).all() or np.any(spacing <= 0.0):
					raise GeometryError("Origin and voxel center-step lengths must be finite; spacings must be positive.")
				old_spacing = geometry.step_lengths
				matrix = geometry.matrix_xyz * (spacing / old_spacing)[None, :]
				candidate = RegularGridGeometry(geometry.shape_zyx, origin, matrix,
					geometry.acquisition_slice_thickness_mm, geometry.frame_of_reference,
					geometry.coordinate_convention, geometry.provenance)
			except (ValueError, TypeError) as exc:
				QMessageBox.warning(self, "Invalid volume geometry", str(exc))
				return

		if candidate is not None:
			self.volum.replace_geometry(candidate)
		self.volum.set_dicom_metadata_overrides(overrides)
		self.accept()
