"""Regression coverage for locale-independent production volumetric startup."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "tests" / "fixtures" / "volumetric_locale_r01" / "original_virtrtg.nrrd"
ORIGINAL_SCALAR_SHA256 = "2f31f6906c35f481f436deefa345f978fb62510579339255c5efbd1233636f8f"


def _write_nrrd(path, data, matrix, origin):
	"""Write a raw NRRD independently of SimpleITK and the importer under test."""
	vectors = ["(" + ",".join(format(float(v), ".17g") for v in matrix[:, i]) + ")"
		for i in range(3)]
	header = ("NRRD0005\ntype: unsigned short\ndimension: 3\nspace: left-posterior-superior\n"
		"encoding: raw\nendian: little\n"
		f"sizes: {data.shape[2]} {data.shape[1]} {data.shape[0]}\n"
		f"space directions: {' '.join(vectors)}\n"
		"kinds: domain domain domain\nspace origin: ("
		+ ",".join(format(float(v), ".17g") for v in origin) + ")\n\n")
	path.write_bytes(header.encode("ascii") + data.astype("<u2", copy=False).tobytes())


def _write_cases(directory):
	directory.mkdir(parents=True, exist_ok=True)
	shape = (5, 6, 7)
	data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * 13 + 7
	rotation = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
	cases = {
		"below_one": (np.diag([.4, .7, .9]), [3.25, -4.5, 7.125]),
		"above_one": (np.diag([1.3, 1.7, 2.1]), [-3.25, 4.5, -7.125]),
		"integer_control": (np.diag([1., 2., 3.]), [3., -4., 7.]),
		"oblique_g1": (rotation @ np.diag([1.25, 2.5, 3.75]), [3.25, -4.5, 7.125]),
	}
	result = {}
	for name, (matrix, origin) in cases.items():
		path = directory / f"{name}.nrrd"
		_write_nrrd(path, data, matrix, origin)
		result[name] = (path, data, matrix, np.asarray(origin, dtype=float))
	return result


def _worker_source():
	return r'''
import hashlib, json, locale, os, sys
import gzip, struct
from pathlib import Path
mode, root, cases_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
try:
    requested = "C" if mode == "c" else "Polish_Poland.1250"
    locale.setlocale(locale.LC_NUMERIC, requested)
except locale.Error as exc:
    if mode == "comma":
        print(json.dumps({"unavailable": str(exc)}))
        raise SystemExit(0)
    raise
initial = locale.setlocale(locale.LC_NUMERIC)
assert locale.localeconv()["decimal_point"] == ("," if mode == "comma" else ".")
other_categories={category:locale.setlocale(category) for category in
    (locale.LC_CTYPE,locale.LC_TIME,locale.LC_COLLATE,locale.LC_MONETARY)}
import main
main.configure_numeric_locale()
assert locale.setlocale(locale.LC_NUMERIC) == "C"
assert all(locale.setlocale(category)==value for category,value in other_categories.items())
import numpy as np
from PyQt5.QtCore import QLocale, QSettings, QTimer
from PyQt5.QtGui import QValidator
from PyQt5.QtWidgets import QApplication, QDoubleSpinBox
QLocale.setDefault(QLocale("pl_PL"))
from dpVision import AP, MainApplication
from dpVision.gui import MainWindow
app = MainApplication(["locale-r01-test"])
AP.mainApp = app
AP.settings = QSettings(QSettings.IniFormat, QSettings.UserScope, "CodexTests", "LocaleR01")
window = MainWindow()
AP.mainWin = window
plugin_root=cases_dir/"plugins"; package=plugin_root/"locale_probe"; package.mkdir(parents=True,exist_ok=True)
(package/"__init__.py").write_text("",encoding="utf-8")
(package/"pluginMain.py").write_text("from dpVision.pluginInterface import PluginInterface\nclass LocaleProbe(PluginInterface):\n def on_load(self): pass\n def on_unload(self): pass\n def perform_action(self): pass\n",encoding="utf-8")
app.load_plugins(str(plugin_root))
assert locale.setlocale(locale.LC_NUMERIC) == "C"
spin = QDoubleSpinBox()
spin.setDecimals(4)
spin.setValue(1.25)
assert spin.text().find(",") >= 0
assert spin.validate("1,25", 4)[0] == QValidator.Acceptable
assert spin.validate("1.25", 4)[0] != QValidator.Acceptable
shape = (5, 6, 7)
data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * 13 + 7
specs = {
 "below_one": (np.diag([.4,.7,.9]), [3.25,-4.5,7.125]),
 "above_one": (np.diag([1.3,1.7,2.1]), [-3.25,4.5,-7.125]),
 "integer_control": (np.diag([1.,2.,3.]), [3.,-4.,7.]),
 "oblique_g1": (np.array([[.8,-.6,0.],[.6,.8,0.],[0.,0.,1.]]) @ np.diag([1.25,2.5,3.75]), [3.25,-4.5,7.125]),
}
for name,(matrix,origin) in specs.items():
    specs[name]=(cases_dir/(name+".nrrd"),matrix,np.asarray(origin),data)
from dpVision.parsers.parserNRRD import ParserNRRD
for name,(path,matrix,origin,expected) in specs.items():
    volume=ParserNRRD.load(str(path)); geometry=volume.volume_geometry
    assert volume.m_volume.shape == expected.shape and volume.m_volume.dtype == expected.dtype
    assert np.array_equal(volume.m_volume,expected), name
    assert str(volume.geometry_status).endswith("G1"), (name,volume.geometry_status)
    affine=np.eye(4); affine[:3,:3]=matrix; affine[:3,3]=origin
    np.testing.assert_allclose(geometry.affine_4x4,affine,rtol=0,atol=1e-12,err_msg=name)
    z,y,x=np.indices(expected.shape)
    xyz=np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    centers=xyz@matrix.T+origin
    np.testing.assert_allclose((xyz@geometry.affine_4x4[:3,:3].T+geometry.affine_4x4[:3,3]),centers,rtol=0,atol=1e-12,err_msg=name)
    corner=np.array([[x,y,z] for x in (-.5,shape[2]-.5) for y in (-.5,shape[1]-.5) for z in (-.5,shape[0]-.5)])
    expected_corners=corner@matrix.T+origin
    actual=np.asarray(geometry.cell_corners)
    distances=np.linalg.norm(expected_corners[:,None,:]-actual[None,:,:],axis=2)
    assert float(distances.min(axis=1).max()) <= 1e-12, name
    assert np.max(np.abs(geometry.affine_4x4-affine)) <= 1e-12, name
    if name in ("above_one","oblique_g1"):
        assert np.allclose(geometry.affine_4x4,affine,rtol=0,atol=1e-12), "silent corruption regression"
    if name == "oblique_g1":
        assert geometry.kind.value == "G1"

# Verify C-locale SimpleITK output plus scalar/geometry controls for active-qform NIfTI.
import SimpleITK as sitk
control_data=data.astype(np.int16)*3-41
image=sitk.GetImageFromArray(control_data)
image.SetOrigin((3.25,-4.5,7.125)); image.SetSpacing((1.25,2.5,3.75))
direction=np.array([[.8,-.6,0.],[.6,.8,0.],[0.,0.,1.]])
image.SetDirection(tuple(direction.ravel()))
nrrd_writer=cases_dir/"writer_c.nrrd"; sitk.WriteImage(image,str(nrrd_writer))
writer_header=nrrd_writer.read_bytes().split(b"\n\n",1)[0].decode("ascii")
assert "space directions: (1,0.75,0) (-1.5,2,0) (0,0,3.75)" in writer_header
assert "space origin: (3.25,-4.5,7.125)" in writer_header
nifti_path=cases_dir/"active_qform.nii.gz"; sitk.WriteImage(image,str(nifti_path))
blob=bytearray(gzip.decompress(nifti_path.read_bytes()))
endian="<" if struct.unpack_from("<i",blob,0)[0] == 348 else ">"
struct.pack_into(endian+"h",blob,254,0)
nifti_path.write_bytes(gzip.compress(blob))
assert ParserNRRD._nifti_form_codes(nifti_path)[0] > 0 and ParserNRRD._nifti_form_codes(nifti_path)[1] == 0
nifti=ParserNRRD.load(str(nifti_path)); nii_reference=sitk.ReadImage(str(nifti_path))
nii_values=sitk.GetArrayFromImage(nii_reference)
assert nifti.m_volume.dtype == nii_values.dtype and np.array_equal(nifti.m_volume,nii_values)
for index in ((0,0,0),(6,5,4),(2,3,1)):
    expected_point=np.asarray(nii_reference.TransformIndexToPhysicalPoint(index))
    actual_point=(nifti.volume_geometry.affine_4x4 @ np.r_[index,1.])[:3]
    np.testing.assert_allclose(actual_point,expected_point,rtol=0,atol=1e-10)

# Geometry-aware two-slice DICOM control checks rescaled scalar semantics and dtype.
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
dicom_dir=cases_dir/"dicom"; dicom_dir.mkdir(exist_ok=True)
series_uid,study_uid,frame_uid=(pydicom.uid.generate_uid() for _ in range(3))
raw_slices=[]
for index in range(2):
    raw=np.arange(12,dtype=np.uint16).reshape(3,4)+1000+index; raw_slices.append(raw)
    meta=FileMetaDataset(); meta.MediaStorageSOPClassUID=pydicom.uid.CTImageStorage
    meta.MediaStorageSOPInstanceUID=pydicom.uid.generate_uid(); meta.TransferSyntaxUID=pydicom.uid.ImplicitVRLittleEndian
    meta.ImplementationClassUID=pydicom.uid.PYDICOM_IMPLEMENTATION_UID
    ds=FileDataset(str(dicom_dir/f"slice_{index:03d}.dcm"),{},file_meta=meta,preamble=b"\0"*128)
    ds.SOPClassUID=meta.MediaStorageSOPClassUID; ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID=study_uid; ds.FrameOfReferenceUID=frame_uid; ds.SeriesInstanceUID=series_uid
    ds.PatientName="Test^Locale"; ds.PatientID="R01"; ds.Modality="CT"
    ds.Rows=3; ds.Columns=4; ds.SamplesPerPixel=1; ds.PhotometricInterpretation="MONOCHROME2"
    ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=0
    ds.RescaleIntercept=-1024.0; ds.RescaleSlope=1.0; ds.PixelSpacing=[.7,.8]
    ds.SliceThickness=1.5; ds.SpacingBetweenSlices=1.5
    ds.ImageOrientationPatient=[1.,0.,0.,0.,1.,0.]
    ds.ImagePositionPatient=[10.,20.,30.+1.5*index]; ds.InstanceNumber=index+1
    ds.PixelData=raw.tobytes(); ds.save_as(str(dicom_dir/f"slice_{index:03d}.dcm"),enforce_file_format=True)
from dpVision.parsers.parserDICOM import ParserDICOM
dicom=ParserDICOM.load(str(dicom_dir/"slice_000.dcm"))
expected_dicom=np.stack(raw_slices).astype(np.int32)-1024
assert dicom.m_volume.dtype == np.dtype(np.int16) and np.array_equal(dicom.m_volume,expected_dicom)
dicom_affine=np.eye(4); dicom_affine[:3,:3]=np.diag([.8,.7,1.5]); dicom_affine[:3,3]=[10.,20.,30.]
np.testing.assert_allclose(dicom.volume_geometry.affine_4x4,dicom_affine,rtol=0,atol=1e-10)

# Exercise the exact original payload through the production MainWindow worker.
original = root / "tests" / "fixtures" / "volumetric_locale_r01" / "original_virtrtg.nrrd"
from PyQt5.QtCore import QEventLoop
result={}
window.load_file(str(original), on_success=lambda obj: (result.update(obj=obj), app.quit()), on_error=lambda error=None: (result.update(error=repr(error)), app.quit()))
timer=QTimer(); timer.setSingleShot(True); timer.timeout.connect(app.quit); timer.start(20000)
app.exec_(); timer.stop()
assert "obj" in result, result
obj=result["obj"]
assert hashlib.sha256(obj.m_volume.tobytes()).hexdigest() == "2f31f6906c35f481f436deefa345f978fb62510579339255c5efbd1233636f8f"
assert obj.m_volume.shape == (5,6,7) and obj.m_volume.dtype == np.dtype(np.int16)
original_matrix=np.array([[0.,-1.3,0.],[.8,0.,0.],[0.,0.,1.7]])
original_origin=np.array([3.25,-4.5,7.])
original_affine=np.eye(4); original_affine[:3,:3]=original_matrix; original_affine[:3,3]=original_origin
np.testing.assert_allclose(obj.volume_geometry.affine_4x4,original_affine,rtol=0,atol=1e-12)
assert str(obj.geometry_status).endswith("G1")
oz,oy,ox=np.indices(obj.m_volume.shape); original_xyz=np.column_stack((ox.ravel(),oy.ravel(),oz.ravel()))
original_centers=original_xyz@original_matrix.T+original_origin
np.testing.assert_allclose(original_xyz@obj.volume_geometry.affine_4x4[:3,:3].T+obj.volume_geometry.affine_4x4[:3,3],original_centers,rtol=0,atol=1e-12)
original_corner=np.array([[x,y,z] for x in (-.5,6.5) for y in (-.5,5.5) for z in (-.5,4.5)])
expected_original_corners=original_corner@original_matrix.T+original_origin
original_distances=np.linalg.norm(expected_original_corners[:,None,:]-np.asarray(obj.volume_geometry.cell_corners)[None,:,:],axis=2)
assert float(original_distances.min(axis=1).max()) <= 1e-12
assert locale.setlocale(locale.LC_NUMERIC) == "C"
print(json.dumps({"initial":initial,"after_qt_plugins_worker":locale.setlocale(locale.LC_NUMERIC),"plugin_count":len(app.plugins),"original_shape":list(obj.m_volume.shape),"original_dtype":str(obj.m_volume.dtype),"qt_text":spin.text()}))
window.close(); app.processEvents()
'''


@pytest.mark.parametrize("mode", ["c", "comma"])
def test_production_locale_policy_and_nrrd_regressions_in_isolated_startup(mode, tmp_path):
	"""Check startup, Qt, plugin, parser worker, and five independent NRRD grids."""
	fixtures = _write_cases(tmp_path / "fixtures")
	# Fixture authoring above is also checked in-process to keep oracle setup explicit.
	assert len(fixtures) == 4
	proc = subprocess.run(
		[sys.executable, "-c", _worker_source(), mode, str(ROOT), str(tmp_path / "fixtures")],
		cwd=ROOT,
		env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
		capture_output=True, text=True, timeout=180)
	assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
	result = json.loads(proc.stdout.splitlines()[-1])
	if "unavailable" in result:
		pytest.skip(f"active comma-decimal locale unavailable: {result['unavailable']}")
	assert result["after_qt_plugins_worker"] == "C"
	assert result["plugin_count"] > 0
	assert result["original_dtype"] == "int16"


def test_geometry_notice_tracks_legacy_surface_and_splat_modes(monkeypatch):
	"""Keep the orientation notice aligned with the selected 3D rendering path."""
	monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
	from PyQt5.QtWidgets import QApplication
	from dpVision import AP, Volumetric
	from dpVision.volumeGeometry import RegularGridGeometry
	from dpVision.gui.propVolumetric import PropVolumetric
	app = QApplication.instance() or QApplication([])
	monkeypatch.setattr(AP, "updateAllViews", lambda: None)
	volume = Volumetric()
	volume.m_volume = np.ones((3, 4, 5), dtype=np.uint16)
	volume.shape = volume.m_volume.shape
	volume.adjustMinMax()
	rotated = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0., 0., 0.], rotated))
	panel = PropVolumetric(volume)
	panel.updateProperties()
	assert not panel.geometryRenderNotice.isHidden()
	assert "Surface Splats" in panel.geometryRenderNotice.text()
	assert "voxel-index preview" in panel.geometryRenderNotice.text()
	panel.renderBoxesCheckBox.setChecked(True)
	assert not panel.geometryRenderNotice.isHidden()
	panel.renderBoxesCheckBox.setChecked(False)
	assert not panel.geometryRenderNotice.isHidden()
	panel.surfaceSplatCheckBox.setChecked(True)
	assert panel.geometryRenderNotice.isHidden()
	panel.surfaceSplatCheckBox.setChecked(False)
	assert not panel.geometryRenderNotice.isHidden()
	panel.renderSplatsCheckBox.setChecked(True)
	assert not panel.geometryRenderNotice.isHidden()
	panel.renderSplatsCheckBox.setChecked(False)
	assert not panel.geometryRenderNotice.isHidden()
	panel.close()

	axis_aligned = Volumetric()
	axis_aligned.m_volume = np.ones((3, 4, 5), dtype=np.uint16)
	axis_aligned.shape = axis_aligned.m_volume.shape
	axis_aligned.adjustMinMax()
	axis_aligned.replace_geometry(RegularGridGeometry(
		axis_aligned.shape, [0., 0., 0.], np.diag([1., 1., 1.])))
	axis_panel = PropVolumetric(axis_aligned)
	axis_panel.updateProperties()
	assert axis_panel.geometryRenderNotice.isHidden()
	axis_panel.renderBoxesCheckBox.setChecked(True)
	assert axis_panel.geometryRenderNotice.isHidden()
	axis_panel.renderSplatsCheckBox.setChecked(True)
	assert axis_panel.geometryRenderNotice.isHidden()
	axis_panel.renderSplatsCheckBox.setChecked(False)
	axis_panel.surfaceSplatCheckBox.setChecked(True)
	assert axis_panel.geometryRenderNotice.isHidden()
	axis_panel.close()
	app.processEvents()
