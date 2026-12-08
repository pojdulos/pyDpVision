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
	DHJoint,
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


def test_pointcloud_without_source_path_fails_without_emitting_shell(tmp_path):
	"""A required geometry reference cannot be silently omitted."""
	pc = _make_pointcloud('orphan')
	target = tmp_path / 'scene.atmdl'
	result = WriterATMDL.save(pc, str(target))
	assert result is False
	assert not target.exists()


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
	target = tmp_path / 'scene.atmdl'
	result = WriterATMDL.save(v, str(target))
	assert result is False
	assert not target.exists()


def test_dicom_source_series_with_missing_member_fails(tmp_path):
	existing = tmp_path / 'slice-0.dcm'
	existing.touch()
	volume = _make_volumetric('partial-series', [str(existing), str(tmp_path / 'missing.dcm')])
	target = tmp_path / 'series.atmdl'
	assert not WriterATMDL.save(volume, str(target))
	assert not target.exists()
	assert any('missing files' in warning for warning in Parser.consume_save_warnings(volume))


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
		asset = Path(context['base_dir']) / 'custom' / 'path' / 'model.stl'
		asset.parent.mkdir(parents=True)
		asset.touch()
		return 'custom/path/model.stl'

	pc = _make_pointcloud('c')
	WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'), shell_path_resolver=my_resolver)

	assert 'obj' in received
	assert 'context' in received
	text = _read(tmp_path / 'scene.atmdl')
	assert 'custom/path/model.stl' in text


def test_custom_resolver_returning_none_skips_shell(tmp_path):
	"""Resolver cancellation is a failed scene save, not an omission success."""
	pc = _make_pointcloud('c')
	assert not WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'),
							 shell_path_resolver=lambda obj, ctx: None)

	assert not (tmp_path / 'scene.atmdl').exists()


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
	assert WriterATMDL.save(pc, str(tmp_path / 'scene.atmdl'), shell_path_resolver=gui_resolver)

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
	assert '.dpw' in ParserATMDL.save_exts


def test_parser_atmdl_save_delegates_to_writer(tmp_path):
	from dpVision.parsers.parserATMDL import ParserATMDL
	t = _make_transform('via_parser')
	result = ParserATMDL.save(t, str(tmp_path / 'via.atmdl'))
	assert result is True
	assert (tmp_path / 'via.atmdl').exists()


def test_unsupported_root_and_nested_objects_fail(tmp_path):
	class Unsupported(Object):
		pass
	obj = Unsupported()
	path = tmp_path / 'unsupported.atmdl'
	assert not WriterATMDL.save(obj, str(path))
	assert any('Unsupported' in msg for msg in Parser.consume_save_warnings(obj))

	root = _make_transform()
	root.addChild(Unsupported())
	assert not WriterATMDL.save(root, str(tmp_path / 'nested.atmdl'))


def test_mixed_roots_fail_instead_of_reporting_partial_success(tmp_path):
	class Unsupported(Object):
		pass

	target = tmp_path / 'mixed.atmdl'
	assert not WriterATMDL.save([_make_transform(), Unsupported()], str(target))
	assert not target.exists()


def test_registered_writer_false_and_exception_fail(tmp_path):
	class Custom(Object):
		pass

	def check(obj):
		return isinstance(obj, Custom)

	def fail(writer_cls, stream, obj, indent, context):
		return False

	WriterATMDL.register_writer(check, fail)
	try:
		assert not WriterATMDL.save(Custom(), str(tmp_path / 'false.atmdl'))
	finally:
		WriterATMDL.unregister_writer(fail)

	def explode(writer_cls, stream, obj, indent, context):
		raise RuntimeError('boom')

	WriterATMDL.register_writer(check, explode)
	try:
		assert not WriterATMDL.save(Custom(), str(tmp_path / 'exception.atmdl'))
	finally:
		WriterATMDL.unregister_writer(explode)


def test_dhjoint_not_saved_as_generic_transform_but_specialized_writer_wins(tmp_path):
	joint = DHJoint()
	assert not ParserATMDL.canSaveObject(joint)
	assert not WriterATMDL.save(joint, str(tmp_path / 'joint.atmdl'))

	calls = []
	def check(obj):
		return isinstance(obj, DHJoint)
	def specialized(writer_cls, stream, obj, indent, context):
		calls.append(True)
		stream.write('specialized {}\n')
		return True
	WriterATMDL.register_writer(check, specialized)
	try:
		assert WriterATMDL.save(joint, str(tmp_path / 'specialized.atmdl'))
		assert calls
	finally:
		WriterATMDL.unregister_writer(specialized)


def test_mesh_pointcloud_inheritance_remains_supported(tmp_path):
	from dpVision import Mesh
	assert WriterATMDL.can_write_node(PointCloud())
	assert WriterATMDL.can_write_node(Mesh())


def test_invalid_external_reference_fails_and_generic_object_remains_valid(tmp_path):
	pc = _make_pointcloud('stale', source_path=str(tmp_path / 'missing.obj'))
	assert not WriterATMDL.save(pc, str(tmp_path / 'stale.atmdl'))
	obj = Object()
	obj.addChild(_make_transform())
	assert WriterATMDL.save(obj, str(tmp_path / 'container.atmdl'))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_nonfinite_numeric_values_fail_atomically(tmp_path, value):
	target = tmp_path / 'existing.atmdl'
	target.write_text('preserve me', encoding='utf-8')
	point = AnnotationPoint(point=[value, 0, 0])
	assert not WriterATMDL.save(point, str(target))
	assert target.read_text(encoding='utf-8') == 'preserve me'


def test_nonfinite_matrix_scalar_and_animation_time_fail(tmp_path):
	target = tmp_path / 'bad.atmdl'
	transform = _make_transform()
	transform.matrix[0, 0] = float('inf')
	assert not WriterATMDL.save(transform, str(target))

	sphere = AnnotationSphere(position=[0, 0, 0], radius=float('nan'))
	assert not WriterATMDL.save(sphere, str(target))

	frame = Motion.FrameVal(float('inf'), Transform())
	assert not WriterATMDL.save(Motion([frame]), str(target))
	assert not target.exists()


def test_new_failed_save_leaves_no_partial_file_or_temp(tmp_path):
	class Unsupported(Object):
		pass
	target = tmp_path / 'new.atmdl'
	assert not WriterATMDL.save(Unsupported(), str(target))
	assert not target.exists()
	assert not list(tmp_path.glob('.atmdl-*.tmp'))


def test_replace_failure_preserves_destination_and_cleans_temp(tmp_path, monkeypatch):
	target = tmp_path / 'existing.atmdl'
	target.write_text('old', encoding='utf-8')
	def fail_replace(*args):
		raise OSError('replace denied')
	monkeypatch.setattr(os, 'replace', fail_replace)
	assert not WriterATMDL.save(_make_transform(), str(target))
	assert target.read_text(encoding='utf-8') == 'old'
	assert not list(tmp_path.glob('.atmdl-*.tmp'))


@pytest.mark.parametrize('extension', ['atmdl', 'dpw'])
def test_both_extensions_save_and_load_through_host_api(tmp_path, extension):
	target = tmp_path / f'scene.{extension}'
	original = _make_transform('roundtrip')
	original.translate(2.0, 3.0, 4.0)
	assert Parser.save(original, str(target))
	assert Parser.get_parser_class(str(target)) is ParserATMDL
	loaded = Parser.load(str(target))
	assert loaded is not None
	assert loaded.hasType('Transform')
	np.testing.assert_allclose(loaded.matrix, original.matrix)
	assert Parser.get_save_parser_class(_make_transform(), str(target)) is ParserATMDL
	assert '*.atmdl' in Parser.getSaveExts(_make_transform())
	assert '*.dpw' in Parser.getSaveExts(_make_transform())


def test_positive_exponent_writer_output_roundtrips(tmp_path):
	point = AnnotationPoint(point=[1e20, -1e-20, 3.25e-12])
	target = tmp_path / 'exponent.atmdl'
	assert WriterATMDL.save(point, str(target))
	assert 'e+' not in _read(target)
	loaded = _load_atmdl(target)
	assert loaded is not None
	children = loaded.children()
	assert len(children) == 1
	loaded_point = children[0]
	assert type(loaded_point) is AnnotationPoint
	assert loaded_point.hasType('AnnotationPoint')
	np.testing.assert_allclose(loaded_point.getPoint(), point.getPoint(), rtol=1e-15, atol=0.0)


def test_registered_writer_cannot_hide_descendant_failure(tmp_path):
	class CustomParent(Object):
		pass
	class Unsupported(Object):
		pass
	parent = CustomParent()
	parent.label = 'custom parent'
	descendant = Unsupported()
	descendant.label = 'failed descendant'
	parent.addChild(descendant)
	target = tmp_path / 'existing.atmdl'
	target.write_text('keep existing scene', encoding='utf-8')

	def handles(obj):
		return isinstance(obj, CustomParent)
	def ignores_children_result(writer_cls, stream, obj, indent, context):
		writer_cls._write_children(stream, obj, indent + 1, context)
		return True

	WriterATMDL.register_writer(handles, ignores_children_result)
	try:
		assert not WriterATMDL.save(parent, str(target))
		warnings = Parser.consume_save_warnings(parent)
		assert any('failed descendant' in item for item in warnings)
		assert target.read_text(encoding='utf-8') == 'keep existing scene'
		assert not list(tmp_path.glob('.atmdl-*.tmp'))
		new_target = tmp_path / 'new.atmdl'
		assert not WriterATMDL.save(parent, str(new_target))
		assert not new_target.exists()
		assert not list(tmp_path.glob('.atmdl-*.tmp'))
		assert WriterATMDL.save(_make_transform('independent success'), str(new_target))
	finally:
		WriterATMDL.unregister_writer(ignores_children_result)


def _write_obj(path, x):
	Path(path).write_text(
		f'v {x} 0 0\nv {x + 1} 0 0\nv {x} 1 0\nf 1 2 3\n', encoding='utf-8'
	)


def _write_shell_scene(path, reference):
	Path(path).write_text(f'shell {{\n\tfile "{reference}"\n}}\n', encoding='utf-8')


def _loaded_shell_vertices(scene):
	loaded = Parser.load(str(scene))
	assert loaded is not None
	assert loaded.children()
	asset = loaded.children()[0]
	assert hasattr(asset, 'm_vertices')
	return np.asarray(asset.m_vertices).copy()


def test_relative_shell_reference_prefers_scene_directory_over_cwd(tmp_path, monkeypatch):
	scene_dir = tmp_path / 'scene'
	cwd = tmp_path / 'cwd'
	scene_dir.mkdir()
	cwd.mkdir()
	_write_obj(scene_dir / 'same.obj', 1)
	_write_obj(cwd / 'same.obj', 90)
	scene = scene_dir / 'scene.atmdl'
	_write_shell_scene(scene, 'same.obj')
	monkeypatch.chdir(cwd)
	vertices = _loaded_shell_vertices(scene)
	assert vertices[0, 0] == 1


def test_missing_scene_relative_shell_never_falls_back_to_cwd(tmp_path, monkeypatch, capsys):
	scene_dir = tmp_path / 'scene'
	cwd = tmp_path / 'cwd'
	scene_dir.mkdir()
	cwd.mkdir()
	_write_obj(cwd / 'missing.obj', 90)
	scene = scene_dir / 'scene.atmdl'
	_write_shell_scene(scene, 'missing.obj')
	monkeypatch.chdir(cwd)
	loaded = Parser.load(str(scene))
	assert loaded is not None
	assert not hasattr(loaded.children()[0], 'm_vertices')
	assert 'external shell reference not found' in capsys.readouterr().out


def test_relative_shell_load_is_independent_of_working_directory(tmp_path, monkeypatch):
	scene_dir = tmp_path / 'scene'
	scene_dir.mkdir()
	_write_obj(scene_dir / 'model.obj', 7)
	scene = scene_dir / 'scene.atmdl'
	_write_shell_scene(scene, 'model.obj')
	first_cwd, second_cwd = tmp_path / 'a', tmp_path / 'b'
	first_cwd.mkdir()
	second_cwd.mkdir()
	monkeypatch.chdir(first_cwd)
	first = _loaded_shell_vertices(scene)
	monkeypatch.chdir(second_cwd)
	second = _loaded_shell_vertices(scene)
	np.testing.assert_array_equal(first, second)


def test_absolute_shell_reference_loads_directly(tmp_path):
	asset = tmp_path / 'absolute.obj'
	_write_obj(asset, 12)
	scene = tmp_path / 'scene.atmdl'
	_write_shell_scene(scene, str(asset))
	assert _loaded_shell_vertices(scene)[0, 0] == 12


def test_nested_documents_resolve_assets_relative_to_each_document(tmp_path):
	outer_dir = tmp_path / 'outer'
	inner_dir = outer_dir / 'nested'
	outer_dir.mkdir()
	inner_dir.mkdir()
	_write_obj(outer_dir / 'model.obj', 2)
	_write_obj(inner_dir / 'model.obj', 42)
	_write_shell_scene(inner_dir / 'child.atmdl', 'model.obj')
	_write_shell_scene(outer_dir / 'scene.atmdl', 'nested/child.atmdl')
	loaded = Parser.load(str(outer_dir / 'scene.atmdl'))
	assert loaded is not None
	asset = loaded.children()[0]
	assert hasattr(asset, 'm_vertices')
	assert np.asarray(asset.m_vertices)[0, 0] == 42


def test_relative_shell_reference_accepts_parent_directory_components(tmp_path):
	asset_dir = tmp_path / 'geometry'
	scene_dir = tmp_path / 'scenes'
	asset_dir.mkdir()
	scene_dir.mkdir()
	_write_obj(asset_dir / 'model.obj', 23)
	scene = scene_dir / 'scene.atmdl'
	_write_shell_scene(scene, '../geometry/model.obj')
	assert _loaded_shell_vertices(scene)[0, 0] == 23


def test_writer_rejects_existing_destination_as_its_own_asset(tmp_path):
	target = tmp_path / 'scene.atmdl'
	target.write_text('old scene', encoding='utf-8')
	pc = _make_pointcloud('self reference', source_path=str(tmp_path / '.' / 'scene.atmdl'))
	assert not WriterATMDL.save(pc, str(target))
	assert target.read_text(encoding='utf-8') == 'old scene'
	assert any('cannot reference itself' in item for item in Parser.consume_save_warnings(pc))
	assert not list(tmp_path.glob('.atmdl-*.tmp'))


@pytest.mark.parametrize('extension', ['atmdl', 'dpw'])
def test_public_save_preserves_geometry_source_reference(tmp_path, extension):
	asset = tmp_path / 'geometry.obj'
	_write_obj(asset, 3)
	cloud = _make_pointcloud(source_path=str(asset))
	before = Parser.get_source_reference(cloud)
	assert Parser.save(cloud, str(tmp_path / f'scene.{extension}'))
	assert Parser.get_source_reference(cloud) == before


# Parsing context regressions for ATMDL/DPW document-local definitions.
def _write_transform_scene(path, body):
    Path(path).write_text(body, encoding='utf-8')


def _scene_labels(root):
    labels = []
    pending = [root]
    while pending:
        item = pending.pop()
        labels.append(getattr(item, 'label', ''))
        pending.extend(item.children())
    return labels


def test_atmdl_definitions_are_sequential_and_top_level_isolated(tmp_path):
    first = tmp_path / 'first.atmdl'
    second = tmp_path / 'second.atmdl'
    _write_transform_scene(first, 'define NAME "one"\ndefine COPY "NAME-two"\nreplace NAME "three"\ntransform { label "NAME/COPY" }\n')
    _write_transform_scene(second, 'transform { label "NAME" }\n')
    parsed = ParserATMDL().loadATMDL(str(first))
    assert 'three/one-two' in _scene_labels(parsed)
    assert 'NAME' in _scene_labels(ParserATMDL().loadATMDL(str(second)))


def test_atmdl_nested_definitions_inherit_and_isolate_siblings(tmp_path):
    parent = tmp_path / 'parent.atmdl'
    left = tmp_path / 'left.atmdl'
    right = tmp_path / 'right.atmdl'
    grandchild = tmp_path / 'grandchild.atmdl'
    _write_transform_scene(grandchild, 'transform { label "VALUE" }\n')
    _write_transform_scene(left, 'replace VALUE "child"\nshell { file "grandchild.atmdl" label "child" }\ntransform { label "VALUE" }\n')
    _write_transform_scene(right, 'transform { label "VALUE" }\n')
    _write_transform_scene(parent, 'define VALUE "parent"\nshell { file "left.atmdl" label "left" }\nshell { file "right.atmdl" label "right" }\ntransform { label "VALUE" }\n')
    labels = _scene_labels(Parser.load(str(parent)))
    assert 'child' in labels
    assert labels.count('parent') >= 1
    assert 'right' in labels


def test_atmdl_child_overrides_are_sequential_and_parent_value_is_preserved(tmp_path):
    parent = tmp_path / 'parent.atmdl'
    child = tmp_path / 'child.atmdl'
    grandchild = tmp_path / 'grandchild.atmdl'
    sibling = tmp_path / 'sibling.atmdl'
    _write_transform_scene(grandchild, 'transform { transform { label "VALUE" } }\n')
    _write_transform_scene(child, 'replace VALUE "first-child"\nreplace VALUE "last-child"\nshell { file "grandchild.atmdl" }\ntransform { transform { label "VALUE" } }\n')
    _write_transform_scene(sibling, 'shell { file "grandchild.atmdl" }\ntransform { transform { label "VALUE" } }\n')
    _write_transform_scene(parent, 'define VALUE "parent-value"\nshell { file "child.atmdl" }\nshell { file "sibling.atmdl" }\ntransform { transform { label "VALUE" } }\n')
    labels = _scene_labels(Parser.load(str(parent)))
    assert labels.count('last-child') == 2
    assert labels.count('parent-value') == 3
    assert 'first-child' not in labels


def test_atmdl_child_only_definition_flows_down_but_never_out(tmp_path):
    parent = tmp_path / 'parent.atmdl'
    child = tmp_path / 'child.atmdl'
    grandchild = tmp_path / 'grandchild.atmdl'
    sibling = tmp_path / 'sibling.atmdl'
    _write_transform_scene(grandchild, 'transform { transform { label "CHILD_ONLY" } }\n')
    _write_transform_scene(child, 'define CHILD_ONLY "child-value"\nshell { file "grandchild.atmdl" }\n')
    _write_transform_scene(sibling, 'shell { file "grandchild.atmdl" }\n')
    _write_transform_scene(parent, 'shell { file "child.atmdl" }\nshell { file "sibling.atmdl" }\ntransform { transform { label "CHILD_ONLY" } }\n')
    labels = _scene_labels(Parser.load(str(parent)))
    assert labels.count('child-value') == 1
    assert labels.count('CHILD_ONLY') == 2
    assert 'CHILD_ONLY' in _scene_labels(ParserATMDL().loadATMDL(str(grandchild)))


def test_atmdl_substitution_applies_to_relative_asset_references(tmp_path):
    scene_dir = tmp_path / 'scene'
    scene_dir.mkdir()
    _write_obj(scene_dir / 'mesh.obj', 37)
    scene = scene_dir / 'scene.atmdl'
    _write_transform_scene(scene, 'define ASSET "mesh.obj"\nshell { file "ASSET" label "loaded" }\n')
    loaded = Parser.load(str(scene))
    asset = loaded.children()[0]
    assert hasattr(asset, 'm_vertices')
    assert np.asarray(asset.m_vertices)[0, 0] == 37


@pytest.mark.parametrize('entry', [
    lambda path: Parser.load(str(path)),
    lambda path: ParserATMDL.load(str(path)),
    lambda path: ParserATMDL().loadATMDL(path),
])
def test_atmdl_direct_cycle_fails_all_entry_points_and_does_not_poison_next_load(tmp_path, capsys, entry):
    recursive = tmp_path / 'self.atmdl'
    _write_transform_scene(recursive, 'shell { file "./self.atmdl" }\n')
    assert entry(recursive) is None
    assert 'recursive inclusion' in capsys.readouterr().out
    valid = tmp_path / 'valid.atmdl'
    _write_transform_scene(valid, 'transform { label "valid" }\n')
    assert 'valid' in _scene_labels(ParserATMDL().loadATMDL(valid))


def test_atmdl_indirect_mixed_extension_cycle_fails(tmp_path, capsys):
    a = tmp_path / 'a.atmdl'
    b = tmp_path / 'b.dpw'
    c = tmp_path / 'c.atmdl'
    _write_transform_scene(a, 'shell { file "b.dpw" }\n')
    _write_transform_scene(b, 'shell { file "c.atmdl" }\n')
    _write_transform_scene(c, 'shell { file "a.atmdl" }\n')
    assert Parser.load(str(a)) is None
    diagnostic = capsys.readouterr().out
    assert 'recursive inclusion' in diagnostic
    assert str(a.resolve()) in diagnostic and str(c.resolve()) in diagnostic


def test_atmdl_repeated_nested_inclusion_is_valid(tmp_path):
    child = tmp_path / 'child.atmdl'
    parent = tmp_path / 'parent.atmdl'
    _write_transform_scene(child, 'transform { label "child" }\n')
    _write_transform_scene(parent, 'shell { file "child.atmdl" label "first" }\nshell { file "./child.atmdl" label "second" }\n')
    labels = _scene_labels(Parser.load(str(parent)))
    assert labels.count('first') == 1
    assert labels.count('second') == 1


def test_atmdl_concurrent_top_level_loads_have_separate_definitions(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)

    left = tmp_path / 'left.atmdl'
    right = tmp_path / 'right.atmdl'
    _write_transform_scene(left, 'define TOKEN "left"\ntransform { label "container" transform { label "TOKEN" } }\n')
    _write_transform_scene(right, 'define TOKEN "right"\ntransform { label "container" transform { label "TOKEN" } }\n')

    original_replace = ParserATMDL.replaceKeysWithValues

    def synchronized_replace(parser, text):
        barrier.wait(timeout=5)
        return original_replace(parser, text)

    ParserATMDL.replaceKeysWithValues = synchronized_replace
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda path: Parser.load(str(path)), (left, right)))
    finally:
        ParserATMDL.replaceKeysWithValues = original_replace
    assert ['left' in _scene_labels(result) for result in results] == [True, False]
    assert ['right' in _scene_labels(result) for result in results] == [False, True]



def test_atmdl_child_override_propagates_to_grandchild_and_sibling_isolated(tmp_path):
    asset = tmp_path / 'asset.obj'
    _write_obj(asset, 61)
    grandchild = tmp_path / 'grandchild.atmdl'
    child = tmp_path / 'child.atmdl'
    sibling = tmp_path / 'sibling.atmdl'
    parent = tmp_path / 'parent.atmdl'
    _write_transform_scene(grandchild, 'shell { file "asset.obj" label "VALUE" }\n')
    _write_transform_scene(child, 'replace VALUE "child"\nshell { file "grandchild.atmdl" }\n')
    _write_transform_scene(sibling, 'shell { file "grandchild.atmdl" }\n')
    _write_transform_scene(parent, 'define VALUE "parent"\nshell { file "child.atmdl" }\nshell { file "sibling.atmdl" }\n')
    labels = _scene_labels(Parser.load(str(parent)))
    assert labels.count('child') == 1
    assert labels.count('parent') == 1


def test_atmdl_nested_definition_paths_and_per_document_directories(tmp_path):
    parent_dir = tmp_path / 'parent'
    child_dir = parent_dir / 'child'
    grandchild_dir = child_dir / 'deep'
    for directory in (parent_dir, child_dir, grandchild_dir):
        directory.mkdir(parents=True, exist_ok=True)
    _write_obj(parent_dir / 'same.obj', 11)
    _write_obj(child_dir / 'same.obj', 22)
    _write_obj(grandchild_dir / 'same.obj', 33)
    _write_transform_scene(grandchild_dir / 'grandchild.dpw', 'shell { file "same.obj" label "VALUE" }\n')
    _write_transform_scene(child_dir / 'child.atmdl', 'replace VALUE "child"\nshell { file "deep/grandchild.dpw" }\nshell { file "same.obj" label "VALUE" }\n')
    _write_transform_scene(parent_dir / 'parent.atmdl', 'define VALUE "parent"\nshell { file "child/child.atmdl" }\nshell { file "same.obj" label "VALUE" }\n')
    root = Parser.load(str(parent_dir / 'parent.atmdl'))
    objects = []
    pending = [root]
    while pending:
        current = pending.pop()
        objects.append(current)
        pending.extend(current.children())
    coords = sorted(float(item.m_vertices[0, 0]) for item in objects if hasattr(item, 'm_vertices'))
    assert coords == [11.0, 22.0, 33.0]
    labels = _scene_labels(root)
    assert 'child' in labels and 'parent' in labels


def test_atmdl_repeated_inclusion_uses_each_active_definition_context(tmp_path):
    _write_obj(tmp_path / 'asset.obj', 5)
    child = tmp_path / 'child.atmdl'
    parent = tmp_path / 'parent.atmdl'
    _write_transform_scene(child, 'shell { file "asset.obj" label "VALUE" }\n')
    _write_transform_scene(parent, 'define VALUE "first-context"\nshell { file "child.atmdl" label "one" }\nreplace VALUE "second-context"\nshell { file "child.atmdl" label "two" }\n')
    labels = _scene_labels(Parser.load(str(parent)))
    assert 'first-context' in labels
    assert 'second-context' in labels


def test_atmdl_failed_child_after_definition_does_not_contaminate_following_load(tmp_path, monkeypatch):
    broken = tmp_path / 'broken.atmdl'
    parent = tmp_path / 'parent.atmdl'
    _write_transform_scene(broken, 'replace LOCAL "child-value"\ntransform { label "LOCAL" }\n')
    _write_transform_scene(parent, 'define PARENT "good"\nshell { file "broken.atmdl" }\n')
    original_parse_object = ParserATMDL.parseObject

    def fail_after_definition(parser, stream, token):
        if parser.atmdlFile == str(broken.resolve()):
            assert parser.defs['LOCAL'] == 'child-value'
            raise RuntimeError('injected child parse failure')
        return original_parse_object(parser, stream, token)

    monkeypatch.setattr(ParserATMDL, 'parseObject', fail_after_definition)
    with pytest.raises(RuntimeError, match='injected child parse failure'):
        Parser.load(str(parent))
    valid = tmp_path / 'valid.atmdl'
    _write_transform_scene(valid, 'transform { label "LOCAL" }\n')
    assert 'LOCAL' in _scene_labels(ParserATMDL.load(str(valid)))


def test_atmdl_context_is_clean_after_path_and_open_failures(tmp_path):
    from dpVision.parsers.parserATMDL import _active_atmdl_document

    class InvalidPath:
        def __fspath__(self):
            raise TypeError('injected path conversion failure')

    parser = ParserATMDL()
    with pytest.raises(TypeError, match='path conversion failure'):
        parser.loadATMDL(InvalidPath())
    assert _active_atmdl_document.get() is None
    with pytest.raises(FileNotFoundError):
        parser.loadATMDL(tmp_path / 'missing.atmdl')
    assert _active_atmdl_document.get() is None
    valid = tmp_path / 'valid.atmdl'
    _write_transform_scene(valid, 'transform { label "after-error" }\n')
    assert 'after-error' in _scene_labels(ParserATMDL().loadATMDL(valid))


def test_atmdl_direct_nested_callback_load_participates_in_cycle_chain(tmp_path, capsys):
    first = tmp_path / 'first.atmdl'
    second = tmp_path / 'second.atmdl'
    _write_transform_scene(first, 'include_direct "second.atmdl"\n')
    _write_transform_scene(second, 'include_direct "first.atmdl"\n')

    def include_direct(parser, stream, token):
        target = parser.parseType_string(stream)
        target_path = tmp_path / target
        return ParserATMDL().loadATMDL(target_path)

    ParserATMDL.register_object_reader('include_direct', include_direct)
    try:
        assert ParserATMDL().loadATMDL(first) is None
    finally:
        ParserATMDL.unregister_object_reader(include_direct)
    diagnostic = capsys.readouterr().out
    assert 'recursive inclusion' in diagnostic
    assert str(first.resolve()) in diagnostic


def test_atmdl_normalized_active_path_alias_is_cycle(tmp_path, capsys):
    scene = tmp_path / 'scene.atmdl'
    _write_transform_scene(scene, 'shell { file "sub/../scene.atmdl" }\n')
    assert Parser.load(str(scene)) is None
    assert 'recursive inclusion' in capsys.readouterr().out


def test_atmdl_two_document_cycle_fails_top_level_direct_reader(tmp_path, capsys):
    first = tmp_path / 'first.atmdl'
    second = tmp_path / 'second.atmdl'
    _write_transform_scene(first, 'shell { file "second.atmdl" }\n')
    _write_transform_scene(second, 'shell { file "first.atmdl" }\n')
    assert ParserATMDL().loadATMDL(first) is None
    diagnostic = capsys.readouterr().out
    assert 'recursive inclusion' in diagnostic
    assert str(first.resolve()) in diagnostic


@pytest.mark.parametrize(('literal', 'expected'), [
    ('"quoted value"', 'quoted value'),
    ('{braced value}', 'braced value'),
    ('unquoted', 'unquoted'),
])
def test_atmdl_supported_definition_value_forms(tmp_path, literal, expected):
    scene = tmp_path / 'value.atmdl'
    _write_transform_scene(scene, f'define VALUE {literal}\ntransform {{ label "VALUE" }}\n')
    assert expected in _scene_labels(ParserATMDL.load(str(scene)))


def test_atmdl_shared_descendant_in_two_branches_is_valid(tmp_path):
    shared = tmp_path / 'shared.atmdl'
    left = tmp_path / 'left.atmdl'
    right = tmp_path / 'right.atmdl'
    parent = tmp_path / 'parent.atmdl'
    _write_obj(tmp_path / 'asset.obj', 73)
    _write_transform_scene(shared, 'shell { file "asset.obj" label "shared" }\n')
    _write_transform_scene(left, 'shell { file "shared.atmdl" label "shared-left" }\n')
    _write_transform_scene(right, 'shell { file "shared.atmdl" label "shared-right" }\n')
    _write_transform_scene(parent, 'shell { file "left.atmdl" label "left" }\nshell { file "right.atmdl" label "right" }\n')
    root = Parser.load(str(parent))
    nodes = []
    pending = [root]
    while pending:
        current = pending.pop()
        nodes.append(current)
        pending.extend(current.children())
    assert [float(item.m_vertices[0, 0]) for item in nodes if hasattr(item, 'm_vertices')] == [73.0, 73.0]



def test_atmdl_parent_and_local_definitions_resolve_in_each_document_directory(tmp_path):
    parent_dir = tmp_path / 'parent'
    child_dir = parent_dir / 'child'
    child_dir.mkdir(parents=True)
    _write_obj(parent_dir / 'model.obj', 91)
    _write_obj(child_dir / 'model.obj', 21)
    _write_obj(child_dir / 'override.obj', 22)
    _write_transform_scene(child_dir / 'child.atmdl', 'shell { file "ASSET" label "inherited" }\nreplace ASSET "override.obj"\nshell { file "ASSET" label "overridden" }\n')
    _write_transform_scene(parent_dir / 'parent.atmdl', 'define ASSET "model.obj"\nshell { file "child/child.atmdl" }\nshell { file "ASSET" label "parent-after-child" }\n')
    root = Parser.load(str(parent_dir / 'parent.atmdl'))
    nodes = []
    pending = [root]
    while pending:
        current = pending.pop()
        nodes.append(current)
        pending.extend(current.children())
    coords = sorted(float(item.m_vertices[0, 0]) for item in nodes if hasattr(item, 'm_vertices'))
    assert coords == [21.0, 22.0, 91.0]


def test_atmdl_substitution_preserves_overlapping_name_order(tmp_path):
    scene = tmp_path / 'overlap.atmdl'
    _write_transform_scene(scene, 'define A "short"\ndefine AB "long"\ntransform { label "AB/A" }\n')
    assert 'shortB/short' in _scene_labels(ParserATMDL.load(str(scene)))
