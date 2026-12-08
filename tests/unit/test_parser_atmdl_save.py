"""Testy jednostkowe mechanizmu zapisu formatu ATMDL (WriterATMDL)."""

import io
import os
import re
from pathlib import Path

import numpy as np
import pytest

from dpVision import (
	AnnotationPath,
	AnnotationPlane,
	AnnotationPoint,
	AnnotationSphere,
	AnnotationTriangle,
	Motion,
	Object,
	PointCloud,
	Transform,
	Volumetric,
)
from dpVision.parser import Parser
from dpVision.parsers.parserATMDL import (
	ParserATMDL,
	WriterATMDL,
	_atmdl_escape_string,
	_default_shell_resolver,
)


# ---------------------------------------------------------------------------
# Pomocnicze
# ---------------------------------------------------------------------------

def _read(path):
	return Path(path).read_text(encoding='utf-8')


def _make_transform(label='root', descr=''):
	t = Transform()
	t.label = label
	t.description = descr
	return t


def _make_pointcloud(label='cloud', source_path=None):
	pc = PointCloud()
	pc.label = label
	pc.m_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
	if source_path is not None:
		Parser.mark_loaded_from_path(pc, source_path)
	return pc


def _make_volumetric(label='vol', dicom_files=None):
	v = Volumetric()
	v.label = label
	if dicom_files is not None:
		v.m_dicom_files = list(dicom_files)
	return v


def _load_atmdl(path):
	return ParserATMDL.load(str(path))


# ---------------------------------------------------------------------------
# Testy _atmdl_escape_string
# ---------------------------------------------------------------------------

def test_escape_string_no_quotes():
	assert _atmdl_escape_string('hello world') == 'hello world'


def test_escape_string_double_quotes_replaced():
	assert _atmdl_escape_string('say "hi"') == "say 'hi'"


# ---------------------------------------------------------------------------
# Testy WriterATMDL._write_common_props
# ---------------------------------------------------------------------------

def test_write_common_props_label_and_descr():
	buf = io.StringIO()
	t = _make_transform('MyScene', 'opis sceny')
	WriterATMDL._write_common_props(buf, t, 0)
	text = buf.getvalue()
	assert 'label "MyScene"' in text
	assert 'descr "opis sceny"' in text


def test_write_common_props_empty_descr_omitted():
	buf = io.StringIO()
	t = _make_transform('Root', '')
	WriterATMDL._write_common_props(buf, t, 0)
	assert 'descr' not in buf.getvalue()


def test_utf8_strings_roundtrip_on_file_load(tmp_path):
	root = _make_transform('Zażółć gęślą jaźń', 'Pchnąć w tę łódź jeża lub ośm skrzyń fig')

	scene_path = tmp_path / 'unicode.atmdl'
	assert WriterATMDL.save(root, str(scene_path)) is True

	loaded = _load_atmdl(scene_path)
	assert loaded is not None
	assert loaded.label == 'Zażółć gęślą jaźń'
	assert loaded.description == 'Pchnąć w tę łódź jeża lub ośm skrzyń fig'


# ---------------------------------------------------------------------------
# Testy _atmdl_write_transform
# ---------------------------------------------------------------------------

def test_transform_block_structure(tmp_path):
	t = _make_transform('Scena')
	result = WriterATMDL.save(t, str(tmp_path / 'scene.atmdl'))
	assert result is True

	text = _read(tmp_path / 'scene.atmdl')
	assert 'transformation {' in text
	assert 'label "Scena"' in text
	assert 'matrix [' in text
	assert text.rstrip().endswith('}')


def test_transform_identity_matrix_written(tmp_path):
	t = _make_transform('ID')
	WriterATMDL.save(t, str(tmp_path / 'id.atmdl'))

	text = _read(tmp_path / 'id.atmdl')
	match = re.search(r'matrix \[([^\]]+)\]', text)
	assert match is not None
	values = [float(v) for v in match.group(1).split(',')]
	assert len(values) == 16
	np.testing.assert_allclose(values, np.eye(4).flatten(), atol=1e-12)


def test_transform_custom_matrix_written(tmp_path):
	t = _make_transform('TX')
	t.translate(3.0, 0.0, 0.0)
	WriterATMDL.save(t, str(tmp_path / 'tx.atmdl'))

	text = _read(tmp_path / 'tx.atmdl')
	match = re.search(r'matrix \[([^\]]+)\]', text)
	values = [float(v) for v in match.group(1).split(',')]
	assert abs(values[3] - 3.0) < 1e-12


def test_transform_nested_transform(tmp_path):
	parent = _make_transform('Rodzic')
	child = _make_transform('Dziecko')
	parent.addChild(child)

	WriterATMDL.save(parent, str(tmp_path / 'nested.atmdl'))
	text = _read(tmp_path / 'nested.atmdl')

	assert text.count('transformation {') == 2
	assert text.index('Rodzic') < text.index('Dziecko')


# ---------------------------------------------------------------------------
# Testy _atmdl_write_shell - sciezka ze zrodla
# ---------------------------------------------------------------------------

def test_pointcloud_with_source_path_creates_shell(tmp_path):
	"""Obiekt z informacja o zrodle powinien byc zapisany jako blok shell."""
	src = tmp_path / 'data' / 'cloud.ply'
	src.parent.mkdir()
	src.touch()

	pc = _make_pointcloud('chmura', source_path=str(src))
	result = WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'))
	assert result is True

	text = _read(tmp_path / 'scene.atmdl')
	assert 'shell {' in text
	assert 'label "chmura"' in text
	assert 'file "' in text
	assert 'cloud.ply' in text


def test_shell_path_is_relative_by_default(tmp_path):
	"""Domyslnie sciezka w bloku shell jest relatywna wzgledem pliku ATMDL."""
	src = tmp_path / 'meshes' / 'model.obj'
	src.parent.mkdir()
	src.touch()

	pc = _make_pointcloud('m', source_path=str(src))
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'))

	text = _read(tmp_path / 'scene.atmdl')
	match = re.search(r'file\s+"([^"]+)"', text)
	assert match is not None
	ref = match.group(1)
	assert not os.path.isabs(ref.replace('/', os.sep))
	assert 'model.obj' in ref


def test_shell_path_absolute_when_requested(tmp_path):
	src = tmp_path / 'meshes' / 'model.obj'
	src.parent.mkdir()
	src.touch()

	pc = _make_pointcloud('m', source_path=str(src))
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'), use_relative_paths=False)

	text = _read(tmp_path / 'scene.atmdl')
	match = re.search(r'file\s+"([^"]+)"', text)
	assert match is not None
	ref = match.group(1).replace('/', os.sep)
	assert os.path.isabs(ref)


def test_pointcloud_without_source_path_omits_shell(tmp_path):
	"""Obiekt bez informacji o zrodle nie tworzy bloku shell."""
	pc = _make_pointcloud('orphan')
	result = WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'))
	assert result is True
	assert 'shell' not in _read(tmp_path / 'scene.atmdl')


def test_shell_no_obj_file_exported(tmp_path):
	"""WriterATMDL nie eksportuje geometrii - tylko referuje do istniejacych plikow."""
	src = tmp_path / 'cloud.ply'
	src.touch()

	pc = _make_pointcloud('c', source_path=str(src))
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'))

	obj_files = list(tmp_path.glob('*.obj'))
	assert len(obj_files) == 0


def test_transform_with_shell_child(tmp_path):
	"""Blok shell jako potomek transformacji - hierarchia zachowana."""
	src = tmp_path / 'model.obj'
	src.touch()

	t = _make_transform('Frame')
	pc = _make_pointcloud('points', source_path=str(src))
	t.addChild(pc)

	WriterATMDL.save(t, str(tmp_path / 'scene.atmdl'))
	text = _read(tmp_path / 'scene.atmdl')

	assert 'transformation {' in text
	assert 'shell {' in text
	assert text.index('transformation {') < text.index('shell {')


def test_loading_atmdl_scene_preserves_child_shell_source_reference(tmp_path):
	"""Ladowanie sceny ATMDL nie moze nadpisywac zrodel dzieci plikiem sceny."""
	src = tmp_path / 'meshes' / 'model.obj'
	src.parent.mkdir()
	src.write_text("o model\n", encoding='utf-8')

	pc = _make_pointcloud('points', source_path=str(src))
	root = _make_transform('SceneRoot')
	root.addChild(pc)

	scene_path = tmp_path / 'workspace.atmdl'
	assert WriterATMDL.save(root, str(scene_path)) is True

	loaded = Parser.load(str(scene_path))
	assert loaded is not None
	assert Parser.get_source_reference(loaded)["path"] == str(scene_path.resolve())

	child_refs = [
		Parser.get_source_reference(node)
		for node in Parser._iter_source_tracked_objects(loaded)
		if node is not loaded and Parser.get_source_reference(node) is not None
	]
	assert any(
		ref["kind"] == "file" and Path(ref["path"]) == src.resolve()
		for ref in child_refs
	)


def test_plain_object_saved_as_shell_container(tmp_path):
	root = Object()
	root.label = 'Folder'
	root.description = 'kontener'
	root.addChild(_make_transform('Child'))

	WriterATMDL.save(root, str(tmp_path / 'object.atmdl'))
	text = _read(tmp_path / 'object.atmdl')

	assert 'shell {' in text
	assert 'label "Folder"' in text
	assert 'file "' not in text

	loaded = _load_atmdl(tmp_path / 'object.atmdl')
	assert loaded is not None
	assert any(child.label == 'Folder' for child in loaded.children())


# ---------------------------------------------------------------------------
# Testy _default_shell_resolver - DICOM
# ---------------------------------------------------------------------------

def test_volumetric_with_dicom_series_gets_first_file_path(tmp_path):
	"""Volumetric z seria DICOM: w bloku shell pojawia sie sciezka do pierwszego pliku DCM."""
	dicom_dir = tmp_path / 'dicom'
	dicom_dir.mkdir()
	fake_file = dicom_dir / 'slice_0001.dcm'
	fake_file.touch()

	v = _make_volumetric('CT', dicom_files=[str(fake_file)])
	WriterATMDL.save(v, str(tmp_path / 'scene.atmdl'))

	text = _read(tmp_path / 'scene.atmdl')
	assert 'shell {' in text
	assert 'slice_0001.dcm' in text


def test_volumetric_without_dicom_files_omits_shell(tmp_path):
	v = _make_volumetric('empty_vol')
	result = WriterATMDL.save(v, str(tmp_path / 'scene.atmdl'))
	assert result is True
	assert 'shell' not in _read(tmp_path / 'scene.atmdl')


def test_volumetric_dicom_path_is_relative(tmp_path):
	dicom_dir = tmp_path / 'data' / 'series1'
	dicom_dir.mkdir(parents=True)
	fake_file = dicom_dir / 'slice_0001.dcm'
	fake_file.touch()

	v = _make_volumetric('vol', dicom_files=[str(fake_file)])
	WriterATMDL.save(v, str(tmp_path / 'scene.atmdl'))

	text = _read(tmp_path / 'scene.atmdl')
	match = re.search(r'file\s+"([^"]+)"', text)
	assert match is not None
	ref_path = match.group(1).replace('/', os.sep)
	assert not os.path.isabs(ref_path)


# ---------------------------------------------------------------------------
# Testy wlasnego shell_path_resolver
# ---------------------------------------------------------------------------

def test_custom_resolver_receives_obj_and_context(tmp_path):
	"""Wlasny resolver dostaje obiekt i context i moze zwrocic dowolna sciezke."""
	received = {}

	def my_resolver(obj, context):
		received['obj'] = obj
		received['context'] = context
		return 'custom/path/model.stl'

	pc = _make_pointcloud('c')
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'), shell_path_resolver=my_resolver)

	assert 'obj' in received
	assert 'context' in received
	text = _read(tmp_path / 'scene.atmdl')
	assert 'custom/path/model.stl' in text


def test_custom_resolver_returning_none_skips_shell(tmp_path):
	"""Resolver zwracajacy None: blok shell jest pomijany."""
	pc = _make_pointcloud('c')
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'),
					 shell_path_resolver=lambda obj, ctx: None)

	assert 'shell' not in _read(tmp_path / 'scene.atmdl')


def test_resolver_can_trigger_export_and_return_new_path(tmp_path):
	"""Symulacja resolvera GUI: eksportuje obiekt i zwraca nowa sciezke."""
	exported = []

	def gui_resolver(obj, context):
		# Symulacja: 'uzytkownik wybral zapis w nowym miejscu'
		new_path = str(tmp_path / 'exported' / 'model.ply')
		os.makedirs(os.path.dirname(new_path), exist_ok=True)
		open(new_path, 'w').close()
		exported.append(new_path)
		return new_path

	pc = _make_pointcloud('c')
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'), shell_path_resolver=gui_resolver)

	assert exported
	text = _read(tmp_path / 'scene.atmdl')
	assert 'model.ply' in text


# ---------------------------------------------------------------------------
# Testy zapisu adnotacji i motion
# ---------------------------------------------------------------------------

def test_annotation_point_written_and_loaded_roundtrip(tmp_path):
	point = AnnotationPoint(point=[1.0, 2.0, 3.0], vector=[0.0, 1.0, 0.0])
	point.label = 'P1'
	point.description = 'opis'
	point.setColor(name='#112233')

	WriterATMDL.save(point, str(tmp_path / 'point.atmdl'))
	text = _read(tmp_path / 'point.atmdl')

	assert 'point {' in text
	assert 'coords [1,2,3]' in text
	assert 'vector [0,1,0]' in text
	assert 'color #112233' in text.lower()

	loaded = _load_atmdl(tmp_path / 'point.atmdl')
	assert loaded is not None
	children = loaded.children()
	assert len(children) == 1
	loaded_point = children[0]
	assert loaded_point.hasType('AnnotationPoint')
	assert loaded_point.label == 'P1'
	assert loaded_point.getPoint() == [1.0, 2.0, 3.0]
	assert loaded_point.getVector() == [0.0, 1.0, 0.0]


def test_annotation_path_written_and_loaded_roundtrip(tmp_path):
	path_obj = AnnotationPath(points=[[0, 0, 0], [1, 2, 3], [2, 4, 6]])
	path_obj.label = 'Path'
	path_obj.m_width = 2.5
	path_obj.setColor(name='#445566')

	WriterATMDL.save(path_obj, str(tmp_path / 'path.atmdl'))
	text = _read(tmp_path / 'path.atmdl')

	assert 'path {' in text
	assert text.count('point [') == 3
	assert 'width 2.5' in text

	loaded = _load_atmdl(tmp_path / 'path.atmdl')
	loaded_path = loaded.children()[0]
	assert loaded_path.hasType('AnnotationPath')
	assert loaded_path.m_width == pytest.approx(2.5)
	assert loaded_path.m_points == [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]


def test_annotation_plane_written_and_loaded_roundtrip(tmp_path):
	plane = AnnotationPlane(pC=[1.0, 2.0, 3.0], pN=[0.0, 0.0, 1.0], size=[5.0, 7.0])
	plane.label = 'Plane'
	plane.setColor(name='#778899')

	WriterATMDL.save(plane, str(tmp_path / 'plane.atmdl'))
	text = _read(tmp_path / 'plane.atmdl')

	assert 'plane {' in text
	assert 'center [1,2,3]' in text
	assert 'normal [0,0,1]' in text
	assert 'size [5,7]' in text

	loaded = _load_atmdl(tmp_path / 'plane.atmdl')
	loaded_plane = loaded.children()[0]
	assert loaded_plane.hasType('AnnotationPlane')
	assert list(loaded_plane.m_center) == [1.0, 2.0, 3.0]
	assert list(loaded_plane.normal_vector) == [0.0, 0.0, 1.0]
	assert list(loaded_plane.m_size) == [5.0, 7.0]


def test_annotation_triangle_written_and_loaded_roundtrip(tmp_path):
	triangle = AnnotationTriangle(pA=[0, 0, 0], pB=[1, 0, 0], pC=[0, 1, 0])
	triangle.label = 'Tri'
	triangle.setColor(name='#abcdef')

	WriterATMDL.save(triangle, str(tmp_path / 'triangle.atmdl'))
	text = _read(tmp_path / 'triangle.atmdl')

	assert 'triangle {' in text
	assert 'coordsA [0,0,0]' in text
	assert 'coordsB [1,0,0]' in text
	assert 'coordsC [0,1,0]' in text

	loaded = _load_atmdl(tmp_path / 'triangle.atmdl')
	loaded_triangle = loaded.children()[0]
	assert loaded_triangle.hasType('AnnotationTriangle')
	assert loaded_triangle.m_pA == [0.0, 0.0, 0.0]
	assert loaded_triangle.m_pB == [1.0, 0.0, 0.0]
	assert loaded_triangle.m_pC == [0.0, 1.0, 0.0]


def test_annotation_sphere_can_be_saved_directly(tmp_path):
	sphere = AnnotationSphere(position=[3.0, 4.0, 5.0], radius=6.0)
	sphere.label = 'Sphere'

	assert ParserATMDL.canSaveObject(sphere) is True
	WriterATMDL.save(sphere, str(tmp_path / 'sphere.atmdl'))
	text = _read(tmp_path / 'sphere.atmdl')

	assert 'sphere {' in text
	assert 'coords [3,4,5]' in text
	assert 'radius 6' in text


def test_motion_written_and_loaded_roundtrip(tmp_path):
	frame_a = Motion.FrameVal(250, Transform())
	frame_a.transform.translate(1.0, 0.0, 0.0)
	frame_b = Motion.FrameVal(500, Transform())
	frame_b.transform.translate(2.0, 3.0, 4.0)

	motion = Motion([frame_a, frame_b])
	motion.label = 'Anim'

	WriterATMDL.save(motion, str(tmp_path / 'motion.atmdl'))
	text = _read(tmp_path / 'motion.atmdl')

	assert 'animation {' in text
	assert 'sequence {' in text
	assert text.count('frame {') == 2
	assert 'time 0.25' in text
	assert 'time 0.5' in text

	loaded = _load_atmdl(tmp_path / 'motion.atmdl')
	loaded_motion = loaded.children()[0]
	assert loaded_motion.hasType('Motion')
	assert loaded_motion.size() == 2
	assert loaded_motion.frame(0).msec == 250
	assert loaded_motion.frame(1).msec == 500
	np.testing.assert_allclose(loaded_motion.frame(1).transform.matrix[:3, 3], [2.0, 3.0, 4.0], atol=1e-12)


# ---------------------------------------------------------------------------
# Testy rejestracji wlasnego zapisywacza typow
# ---------------------------------------------------------------------------

class _CustomObj:
	"""Stub niestandardowego typu obiektu."""
	def __init__(self):
		self.label = 'custom'
		self.description = ''

	def children(self):
		return []


def test_register_custom_writer(tmp_path):
	written = []

	def my_check(obj):
		return isinstance(obj, _CustomObj)

	def my_writer(writer_cls, stream, obj, indent, context):
		stream.write('custom_block {}\n')
		written.append(True)
		return True

	WriterATMDL.register_writer(my_check, my_writer)
	try:
		result = WriterATMDL.save(_CustomObj(), str(tmp_path / 'custom.atmdl'))
		assert result is True
		assert 'custom_block' in _read(tmp_path / 'custom.atmdl')
		assert written
	finally:
		WriterATMDL._type_writers[:] = [
			(c, w) for (c, w) in WriterATMDL._type_writers if w is not my_writer
		]


def test_custom_writer_priority_over_base_type(tmp_path):
	"""Ostatnio zarejestrowany writer ma wyzszy priorytet."""
	calls = []

	def override_check(obj):
		return isinstance(obj, Transform)

	def override_writer(writer_cls, stream, obj, indent, context):
		stream.write('overridden {}\n')
		calls.append('override')
		return True

	WriterATMDL.register_writer(override_check, override_writer)
	try:
		WriterATMDL.save(_make_transform('T'), str(tmp_path / 'o.atmdl'))
		assert 'override' in calls
		text = _read(tmp_path / 'o.atmdl')
		assert 'overridden' in text
		assert 'transformation' not in text
	finally:
		WriterATMDL._type_writers[:] = [
			(c, w) for (c, w) in WriterATMDL._type_writers if w is not override_writer
		]


# ---------------------------------------------------------------------------
# Testy ParserATMDL integracja
# ---------------------------------------------------------------------------

def test_parser_atmdl_save_exts_registered():
	from dpVision.parsers.parserATMDL import ParserATMDL
	assert '.atmdl' in ParserATMDL.save_exts


def test_parser_atmdl_save_delegates_to_writer(tmp_path):
	from dpVision.parsers.parserATMDL import ParserATMDL
	t = _make_transform('via_parser')
	result = ParserATMDL.save(t, str(tmp_path / 'via.atmdl'))
	assert result is True
	assert (tmp_path / 'via.atmdl').exists()
