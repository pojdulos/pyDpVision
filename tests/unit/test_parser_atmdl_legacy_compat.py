"""Hand-authored historical ATMDL syntax and semantic regression fixtures."""

import io

import numpy as np
import pytest

from dpVision import (
	AnnotationElipsoide, AnnotationPath, AnnotationPlane, AnnotationPoint,
	AnnotationSphere, AnnotationTriangle, Motion, Parser, Transform,
)
from dpVision.parsers.parserATMDL import (
	_ATMDLParseError, ParserATMDL, WriterATMDL,
)


def _matrix_text(matrix):
	return "[" + ",".join(str(value) for value in np.asarray(matrix).reshape(-1)) + "]"


def _load(tmp_path, text, extension=".atmdl"):
	path = tmp_path / ("legacy" + extension)
	path.write_text(text, encoding="utf-8")
	return Parser.load(str(path))


def _apply_points(matrix, points):
	"""Apply the parser-reconstructed affine matrix to independent points."""
	matrix = np.asarray(matrix, dtype=np.float64)
	points = np.asarray(points, dtype=np.float64)
	return (matrix[:3, :3] @ points.T).T + matrix[:3, 3]


def test_numeric_list_grammar_and_unbracketed_boundary():
	parser = ParserATMDL()
	values = (
		"1,0,0,10,0,1,0,20,0,0,1,30,0,0,0,1 label after"
	)
	stream = io.StringIO(values)
	assert parser.parseType_matrix(stream) == "1,0,0,10,0,1,0,20,0,0,1,30,0,0,0,1"
	assert parser.readWord(stream)[0] == "label"
	unspaced_close = io.StringIO("1,2,3} next")
	assert parser.parseType_matrix(unspaced_close) == "1,2,3"
	assert parser.readWord(unspaced_close)[0] == "}"

	cases = [
		("[1,0,0,10,0,1,0,20,0,0,1,30,0,0,0,1]", 16),
		("[1,0,0,10;0,1,0,20;0,0,1,30;0,0,0,1]", 16),
		("[1 0 0 10\n0 1 0 20\n0 0 1 30\n0 0 0 1]", 16),
		("[+3.0, .125; 1. -1.25e-3 2.5E+2]", 5),
		("[1,\t2;\n3 4]", 4),
	]
	for source, count in cases:
		parsed = parser.parseType_matrix(io.StringIO(source))
		assert len(parsed.split(",")) == count
	bracketed = io.StringIO("[1,2,3] label next")
	assert parser.parseType_matrix(bracketed) == "1,2,3"
	assert parser.readWord(bracketed)[0] == "label"

	for source in ("[1,2e]", "[nan]", "[inf]", "[1e999]", "[1,2"):
		with pytest.raises(_ATMDLParseError):
			parser.parseType_matrix(io.StringIO(source))
	with pytest.raises(_ATMDLParseError):
		parser.parseType_matrix(io.StringIO("[]"))


def test_nonsymmetric_nested_matrices_and_explicit_precedence(tmp_path):
	parent = np.array([
		[0.0, -2.0, 0.5, 10.0],
		[3.0, 0.0, 0.0, 20.0],
		[0.25, 0.0, 1.0, 30.0],
		[0.0, 0.0, 0.0, 1.0],
	])
	child = np.array([
		[1.0, 0.5, 0.0, 1.0],
		[0.0, 1.0, 0.0, 2.0],
		[0.0, 0.0, 2.0, 3.0],
		[0.0, 0.0, 0.0, 1.0],
	])
	scene = _load(tmp_path, f"""
transformation {{
 matrix {_matrix_text(parent)}
 transformation {{ matrix {_matrix_text(child)} }}
}}
""")
	assert isinstance(scene, Transform)
	child_node = scene.children()[0]
	assert np.allclose(scene.matrix, parent)
	assert np.allclose(child_node.matrix, child)
	expected_nested = np.array([
		[0.0, -2.0, 1.0, 7.5],
		[3.0, 1.5, 0.0, 23.0],
		[0.25, 0.125, 2.0, 33.25],
		[0.0, 0.0, 0.0, 1.0],
	])
	assert np.allclose(child_node.getGlobalTransformation(), expected_nested)
	points = np.array([[2.0, -1.0, 4.0], [-2.0, 3.0, 1.0], [0.0, 0.0, 0.0]])
	expected_points = np.array([[13.5, 27.5, 41.625], [2.5, 21.5, 35.125], [7.5, 23.0, 33.25]])
	actual_points = _apply_points(child_node.getGlobalTransformation(), points)
	assert np.allclose(actual_points, expected_points)

	precedence = _load(tmp_path, f"""
transformation {{
 matrix {_matrix_text(parent)}
 translation [100,200,300]
 rotation {{ axis [0,0,1] angle 90 }}
}}
""", extension=".dpw")
	assert np.allclose(precedence.matrix, parent)
	precedence_points = np.array([[2, 1, -1], [3, -2, 0], [1, 0, 4]])
	assert np.allclose(_apply_points(precedence.matrix, precedence_points),
	                   [[7.5, 26, 29.5], [14, 29, 30.75], [12, 23, 34.25]])


def test_historical_transform_composition_and_euler_order(tmp_path):
	rotated = _load(tmp_path, """
transformation {
 rotation { axis [0,0,1] angle +90 origin [1,2,0] }
}
""")
	expected_rotation = np.array([
		[0.0, -1.0, 0.0, 3.0],
		[1.0, 0.0, 0.0, 1.0],
		[0.0, 0.0, 1.0, 0.0],
		[0.0, 0.0, 0.0, 1.0],
	])
	assert np.allclose(rotated.matrix, expected_rotation, atol=1e-12)
	rotation_points = np.array([[2, 2, 0], [1, 2, 1], [3, 4, -2]])
	assert np.allclose(_apply_points(rotated.matrix, rotation_points),
	                   [[1, 3, 0], [1, 2, 1], [-1, 4, -2]], atol=1e-12)

	composed = _load(tmp_path, """
transformation {
 translation 1,2,3
 rotation { axis 0,0,1 angle 90 }
}
""")
	expected_composed = np.array([
		[0.0, -1.0, 0.0, 1.0],
		[1.0, 0.0, 0.0, 2.0],
		[0.0, 0.0, 1.0, 3.0],
		[0.0, 0.0, 0.0, 1.0],
	])
	assert np.allclose(composed.matrix, expected_composed, atol=1e-12)
	composed_points = np.array([[1, 0, 0], [0, 1, 0], [2, -1, 4]])
	assert np.allclose(_apply_points(composed.matrix, composed_points),
	                   [[1, 3, 3], [0, 2, 3], [2, 4, 7]], atol=1e-12)

	euler = _load(tmp_path, """
trans { eulerangles [90,0,90] }
""")
	expected_euler = np.array([
		[0.0, -1.0, 0.0, 0.0],
		[0.0, 0.0, -1.0, 0.0],
		[1.0, 0.0, 0.0, 0.0],
		[0.0, 0.0, 0.0, 1.0],
	])
	assert np.allclose(euler.matrix, expected_euler, atol=1e-12)
	euler_points = np.array([[1, 0, 0], [0, 1, 0], [1, 2, 3]])
	assert np.allclose(_apply_points(euler.matrix, euler_points),
	                   [[0, 0, 1], [-1, 0, 0], [-2, -3, 1]], atol=1e-12)
	per_axis = _load(tmp_path, """
trans { rot_x +90 rot_z 90 }
""")
	assert np.allclose(per_axis.matrix[:3, :3], euler.matrix[:3, :3], atol=1e-12)


def test_annotation_vectors_and_legacy_aliases_have_strict_dimensions(tmp_path):
	scene = _load(tmp_path, """
point { coords [+1, .5, -2e1] normal [0 0 1] }
plane { center [1 2 3] normal [0 1 0] size 4 keywords "slice;planning" }
sphere { coords 5,6,7 radius +2 }
triangle { coordsA [0 0 0] coordsB [1 0 0] coordsC [0 1 0] }
polyline { point [1 2 3] point [4 5 6] width 2 }
ellipsoid { center [3,2,1] radii [4 5 6]
 axis_x [1 0 0] axis_y [0 1 0] axis_z [0 0 1] }
""")
	nodes = scene.children()
	assert isinstance(nodes[0], AnnotationPoint)
	assert np.allclose(nodes[0].getPoint(), [1, 0.5, -20])
	assert np.allclose(nodes[0].getVector(), [0, 0, 1])
	assert isinstance(nodes[1], AnnotationPlane)
	assert np.allclose(nodes[1].m_size, [4, 4])
	assert nodes[1].keywords == {"slice", "planning"}
	plane_file = tmp_path / "plane-keywords.atmdl"
	assert WriterATMDL.save(nodes[1], str(plane_file))
	assert ParserATMDL.load(str(plane_file)).children()[0].keywords == {"slice", "planning"}
	assert isinstance(nodes[2], AnnotationSphere)
	assert np.allclose(nodes[2].position, [5, 6, 7]) and nodes[2].radius == 2
	assert isinstance(nodes[3], AnnotationTriangle)
	assert np.allclose(nodes[3].m_pC, [0, 1, 0])
	assert isinstance(nodes[4], AnnotationPath)
	assert np.allclose(nodes[4].m_points, [[1, 2, 3], [4, 5, 6]])
	assert isinstance(nodes[5], AnnotationElipsoide)
	assert np.allclose(nodes[5].position, [3, 2, 1])
	assert np.allclose(nodes[5].getRadii(), [4, 5, 6])
	assert _load(tmp_path, "point { coords [1,2] }", ".dpw") is None
	assert _load(tmp_path, "plane { center [0,0,0] normal [0,0,1] size [1,2,3] }") is None
	assert _load(tmp_path, "transformation { matrix [1,0,0] }") is None


def test_keywords_animation_aliases_and_time_units_roundtrip(tmp_path):
	scene = _load(tmp_path, """
shell { label "metadata" keywords "research;mesh;research" }
shell { label "braced" keywords {alpha beta "gamma delta"} }
movement { sequence {
 frame { delay 0.25 matrix [1,0,0,1; 0,1,0,2; 0,0,1,3; 0,0,0,1] }
 frame { time .5 translation [2,0,0] }
 frameset { count 2 delay 0.125 translation [0,0,1] }
} }
motion { sequention { frame { delay 0
 matrix [1,0,0,4,0,1,0,5,0,0,1,6,0,0,0,1]
 translation [9,9,9]
} } }
animation { sequence { frame { time 0 matrix [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1] } } }
""")
	metadata, braced, motion, motion_alias, animation_alias = scene.children()
	assert metadata.keywords == {"research", "mesh"}
	assert braced.keywords == {"alpha", "beta", "gamma delta"}
	assert isinstance(motion, Motion)
	assert isinstance(motion_alias, Motion) and isinstance(animation_alias, Motion)
	assert np.allclose(motion_alias.m_seqlist[0].transform.matrix[:3, 3], [4, 5, 6])
	assert [frame.msec for frame in motion.m_seqlist] == [250, 500, 125, 125]
	assert np.allclose(motion.m_seqlist[0].transform.matrix[:3, 3], [1, 2, 3])
	assert np.allclose(motion.m_seqlist[1].transform.matrix[:3, 3], [2, 0, 0])
	assert np.allclose(motion.m_seqlist[3].transform.matrix[:3, 3], [0, 0, 1])
	assert np.allclose(_apply_points(motion.m_seqlist[0].transform.matrix, [[1, 1, 1]]), [[2, 3, 4]])
	assert np.allclose(_apply_points(motion.m_seqlist[1].transform.matrix, [[1, 1, 1]]), [[3, 1, 1]])
	assert np.allclose(_apply_points(motion.m_seqlist[3].transform.matrix, [[1, 1, 1]]), [[1, 1, 2]])

	target = tmp_path / "keywords.atmdl"
	assert WriterATMDL.save(scene, str(target))
	reloaded = ParserATMDL.load(str(target))
	assert reloaded.children()[0].keywords == {"mesh", "research"}
	assert Parser.get_parser_class(str(tmp_path / "x.atmdl")) is ParserATMDL
	assert Parser.get_parser_class(str(tmp_path / "x.dpw")) is ParserATMDL


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e999", "1e+", "--2"])
def test_invalid_numeric_scalar_is_rejected(tmp_path, number):
	assert _load(tmp_path, f"sphere {{ radius {number} }}") is None


def test_motion_time_scaling_overflow_is_rejected(tmp_path):
	assert _load(tmp_path, """
animation { sequence {
 frame { time 1e308 matrix [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1] }
} }
""") is None


def test_plane_python_defaults_and_explicit_historical_properties(tmp_path):
	default_plane = _load(tmp_path, "plane { }").children()[0]
	assert np.allclose(default_plane.m_center, [0, 0, 0])
	assert np.allclose(default_plane.m_normal, [0, 0, 1])
	explicit = _load(tmp_path, "plane { center [1,2,3] normal [0,1,0] size 4 }").children()[0]
	assert np.allclose(explicit.m_center, [1, 2, 3])
	assert np.allclose(explicit.m_normal, [0, 1, 0])
	assert np.allclose(explicit.m_size, [4, 4])


def test_sphere_center_alias_strict_values_and_precedence(tmp_path):
	sphere = _load(tmp_path, "sphere { center [1,2,3] radius 2 }").children()[0]
	assert isinstance(sphere, AnnotationSphere)
	assert np.allclose(sphere.position, [1, 2, 3]) and sphere.radius == 2
	both = _load(tmp_path, "sphere { coords [4,5,6] center [7,8,9] }").children()[0]
	assert np.allclose(both.position, [7, 8, 9])
	assert np.allclose(_load(tmp_path, "sphere { }").children()[0].position, [0, 0, 0])
	for source in ("sphere { center [1,2] }", "sphere { coords [1,2,3] center [NaN,0,0] }"):
		assert _load(tmp_path, source) is None
	assert _load(tmp_path, "point { coords [1,2] coords [1,2,3] }") is None
	assert _load(tmp_path, "plane { size [1,2,3] size 4 }") is None
	assert _load(tmp_path, "triangle { coordsA [1,2] coordsA [0,0,0] coordsB [1,0,0] coordsC [0,1,0] }") is None


@pytest.mark.parametrize("source", [
	"transformation { translation [1e308,0,0] translation [1e308,0,0] }",
	"transformation { matrix [1,0,0,1e308,0,1,0,0,0,0,1,0,0,0,0,1] transformation { matrix [1,0,0,1e308,0,1,0,0,0,0,1,0,0,0,0,1] } }",
	"transformation { rotation { angle NaN } }",
	"transformation { rotation { axis [0,0,1] angle malformed } }",
	"transformation { rotation axis [0,0,1] angle 90 }",
	"transformation { rotation { axis [0,0,1] angle 90 origin [1e308,1e308,0] } }",
	"animation { sequence { frame { time NaN } } }",
	"animation { sequence { frameset { count NaN } } }",
	"animation { sequence { frameset { time Infinity } } }",
	"animation { sequence { frameset { count 3 translation [1e308,0,0] } } }",
	"animation { sequence { frameset { count 10001 translation [1,0,0] } } }",
	"animation { sequence { frameset { count -1 } } }",
	"animation { sequence { frameset { count 1.5 } } }",
])
def test_invalid_or_overflowed_computed_state_is_rejected(tmp_path, source):
	assert _load(tmp_path, source) is None


def test_frameset_sequence_semantics_and_numeric_normalization(tmp_path):
	zero = _load(tmp_path, "animation { sequence { frameset { count 0 translation [1,0,0] } } }").children()[0]
	one = _load(tmp_path, "animation { sequence { frameset { count 1 translation [1,0,0] } } }").children()[0]
	several = _load(tmp_path, "animation { sequence { frameset { count 3 rotation { axis [0,0,1] angle 90 } translation [1,0,0] } } }").children()[0]
	finite_edge = _load(tmp_path, "animation { sequence { frameset { count 2 translation [1e308,0,0] } } }").children()[0]
	separate = _load(tmp_path, "animation { sequence { frameset { count 2 translation [1,0,0] } frameset { count 2 translation [0,2,0] } } }").children()[0]
	assert zero.size() == 0 and one.size() == 1 and several.size() == 3
	assert finite_edge.size() == 2
	assert finite_edge.m_seqlist[1].transform.matrix[0, 3] == 1e308
	assert separate.size() == 4
	assert np.allclose(_apply_points(one.m_seqlist[0].transform.matrix, [[0, 0, 0]]), [[0, 0, 0]])
	assert np.allclose(_apply_points(several.m_seqlist[0].transform.matrix, [[1, 0, 0]]), [[1, 0, 0]])
	assert np.allclose(_apply_points(several.m_seqlist[1].transform.matrix, [[1, 0, 0]]), [[1, 1, 0]])
	assert np.allclose(_apply_points(separate.m_seqlist[2].transform.matrix, [[0, 0, 0]]), [[0, 0, 0]])
	assert not np.shares_memory(several.m_seqlist[0].transform.matrix, several.m_seqlist[1].transform.matrix)
	assert len(ParserATMDL().parseType_matrix(io.StringIO("[1,,; 2,,,3]" )).split(',')) == 3


def test_keyword_writer_preserves_supported_braced_values_and_rejects_closing_brace(tmp_path):
	obj = _load(tmp_path, "shell { keywords {alpha} }").children()[0]
	obj.keywords = {"semi;colon", 'double"quote', "single'quote", "space value"}
	target = tmp_path / "keyword-values.atmdl"
	assert WriterATMDL.save(obj, str(target))
	assert ParserATMDL.load(str(target)).children()[0].keywords == obj.keywords
	obj.keywords.add("not}representable")
	target.write_text("preserve", encoding="utf-8")
	assert not WriterATMDL.save(obj, str(target))
	assert target.read_text(encoding="utf-8") == "preserve"
