import numpy as np
import pytest
from PyQt5.QtGui import QColor, QImage

from dpVision.mesh import Mesh
from dpVision.meshops import (
	analyze_topology, apply_boundary_patch, concatenate_meshes,
	propose_boundary_bridge, validate_boundary_patch,
)


def _triangle(offset=0):
	return Mesh.createFromPolygons(
		[[0 + offset, 0, 0], [1 + offset, 0, 0], [0 + offset, 1, 0]],
		[[0, 1, 2]],
	)


def test_concatenates_polygons_in_input_order_and_keeps_coincident_vertices():
	a = Mesh.createFromPolygons([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
	b = _triangle()
	c = Mesh.createFromPolygons([[2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]], [[0, 1, 2], [0, 2, 3]])
	vertices_before = [mesh.m_vertices.copy() for mesh in (a, b, c)]
	polygons_before = [[row.copy() for row in mesh.getPolygons()] for mesh in (a, b, c)]
	result = concatenate_meshes((a, b, c))
	assert [len(face) for face in result.mesh.getPolygons()] == [4, 3, 3, 3]
	assert result.mesh.getPolygons()[1].tolist() == [4, 5, 6]
	assert result.vertex_old_to_new == ((0, 1, 2, 3), (4, 5, 6), (7, 8, 9, 10))
	assert result.polygon_old_to_new == ((0,), (1,), (2, 3))
	assert result.vertex_provenance[4] == (1, 0)
	assert result.polygon_provenance[3] == (2, 1)
	assert np.array_equal(result.mesh.m_vertices[0], result.mesh.m_vertices[4])
	assert result.mesh.m_vertices[0] is not a.m_vertices[0]
	assert result.mesh.parent is None and not result.mesh.m_data
	assert not np.shares_memory(result.mesh.m_vertices, a.m_vertices)
	assert result.report.attribute_policy == "strict"
	for mesh, vertices, polygons in zip((a, b, c), vertices_before, polygons_before):
		assert np.array_equal(mesh.m_vertices, vertices)
		assert all(np.array_equal(actual, old) for actual, old in zip(mesh.getPolygons(), polygons))


def test_empty_sources_and_isolated_vertices_are_preserved():
	empty = Mesh.createFromPolygons(np.empty((0, 3), np.float32), [])
	source = Mesh.createFromPolygons([[0, 0, 0], [1, 0, 0], [0, 1, 0], [8, 8, 8]], [[0, 1, 2]])
	result = concatenate_meshes((empty, source, empty))
	assert result.mesh.m_vertices.shape == (4, 3)
	assert result.mesh.polygonCount() == 1
	assert result.vertex_old_to_new == ((), (0, 1, 2, 3), ())
	assert result.polygon_old_to_new == ((), (0,), ())


def test_empty_meshes_are_neutral_for_populated_attributes_and_textures():
	empty = Mesh.createFromPolygons(np.empty((0, 3), np.float32), [])
	empty.materials[""].diffuse = [1., 0., 0.]
	a, b = _triangle(), _triangle(2)
	for mesh, color in ((a, 10), (b, 20)):
		mesh.m_vcolors = np.full((3, 4), color, dtype=np.uint8)
		mesh.m_fcolors = np.full((1, 4), color, dtype=np.uint8)
		mesh.m_tcoords = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
		mesh.m_tindices = np.array([[0, 1, 2]], dtype=np.uint32)
	result = concatenate_meshes((empty, a, empty, b))
	assert result.vertex_old_to_new == ((), (0, 1, 2), (), (3, 4, 5))
	assert result.mesh.m_vcolors[:, 0].tolist() == [10] * 3 + [20] * 3
	assert result.mesh.m_fcolors[:, 0].tolist() == [10, 20]
	assert result.mesh.m_tindices.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_compatible_attributes_and_uv_indices_use_independent_offsets():
	meshes = [_triangle(), _triangle(2)]
	for mesh, shift in zip(meshes, (0, 1)):
		mesh.m_vcolors = np.full((3, 4), 10 + shift, dtype=np.uint8)
		mesh.m_vnormals = np.tile([0., 0., 1.], (3, 1)).astype(np.float32)
		mesh.m_fcolors = np.full((1, 4), 20 + shift, dtype=np.uint8)
		mesh.m_fnormals = np.array([[0., 0., 1.]], dtype=np.float32)
		mesh.m_tcoords = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
		mesh.m_tindices = np.array([[0, 1, 2]], dtype=np.uint32)
	result = concatenate_meshes(meshes)
	assert result.mesh.m_vcolors[:, 0].tolist() == [10] * 3 + [11] * 3
	assert result.mesh.m_fcolors[:, 0].tolist() == [20, 21]
	assert result.mesh.m_tindices.tolist() == [[0, 1, 2], [3, 4, 5]]
	assert result.mesh.m_tcoords.shape == (6, 2)
	assert not np.shares_memory(result.mesh.m_tcoords, meshes[0].m_tcoords)


def test_partial_attributes_and_material_conflicts_are_rejected():
	a, b = _triangle(), _triangle(2)
	a.m_vcolors = np.zeros((3, 4), dtype=np.uint8)
	with pytest.raises(ValueError, match="only some"):
		concatenate_meshes((a, b))
	a, b = _triangle(), _triangle(2)
	b.materials[""].diffuse = [1., 0., 0.]
	with pytest.raises(ValueError, match="incompatible material"):
		concatenate_meshes((a, b))
	with pytest.raises(ValueError, match="incompatible material"):
		concatenate_meshes((a, b), attribute_policy="strict")


def test_matching_cpu_texture_images_are_copied_and_conflicts_rejected():
	a, b = _triangle(), _triangle(2)
	image = QImage(2, 2, QImage.Format_RGBA8888)
	image.fill(QColor(20, 40, 60, 255))
	a.materials[""].dTexImage = image.copy()
	b.materials[""].dTexImage = image.copy()
	result = concatenate_meshes((a, b))
	assert result.mesh.materials[""].dTexImage is not a.materials[""].dTexImage
	assert result.mesh.materials[""].dTexImage.pixelColor(0, 0) == QColor(20, 40, 60, 255)
	b.materials[""].dTexImage.fill(QColor(200, 0, 0, 255))
	with pytest.raises(ValueError, match="incompatible material"):
		concatenate_meshes((a, b))
	a, b = _triangle(), _triangle(2)
	empty = Mesh.createFromPolygons(np.empty((0, 3), np.float32), [])
	empty.m_tcoords = np.array([[0., 0.]], dtype=np.float32)
	with pytest.raises(ValueError, match="texture arrays"):
		concatenate_meshes((a, b, empty))


def test_geometry_only_discards_incompatible_attributes_materials_and_render_state():
	a, b = _triangle(), Mesh.createFromPolygons(
		[[2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]], [[0, 1, 2, 3]])
	a.m_vcolors = np.zeros((2, 4), dtype=np.uint8)  # malformed attributes are discarded
	a.m_fcolors = np.ones((1, 4), dtype=np.uint8)
	a.m_tcoords = np.array([[0., 0.]], dtype=np.float32)
	a.m_tindices = np.array([[99, 99, 99]], dtype=np.uint32)
	a.materials[""].diffuse = [1., 0., 0.]
	b.m_vnormals = np.full((4, 3), np.nan, dtype=np.float32)
	b.materials[""].diffuse = [0., 1., 0.]
	b.b_renderSmooth = False
	result = concatenate_meshes((a, b), attribute_policy="geometry_only")
	assert [len(face) for face in result.mesh.getPolygons()] == [3, 4]
	assert not result.mesh.m_vcolors.size and not result.mesh.m_vnormals.size
	assert not result.mesh.m_fcolors.size and not result.mesh.m_tcoords.size
	assert result.mesh.materials[""] .diffuse == Mesh.Material().diffuse
	assert result.mesh.b_renderSmooth is True
	assert result.report.discarded_attributes == (
		"m_vcolors", "m_vnormals", "m_fcolors", "m_tcoords", "m_tindices",
		"materials", "rendering_configuration")
	assert dict(result.report.affected_sources)["m_vcolors"] == (0,)
	assert dict(result.report.affected_sources)["materials"] == (0, 1)
	assert result.report.attribute_policy == "geometry_only"


def test_compatible_keeps_complete_colors_and_omits_incomplete_normals():
	a, b = _triangle(), _triangle(2)
	for mesh, color in ((a, 20), (b, 40)):
		mesh.m_vcolors = np.full((3, 4), color, dtype=np.uint8)
	a.m_vnormals = np.tile([0., 0., 1.], (3, 1)).astype(np.float32)
	result = concatenate_meshes((a, b), attribute_policy="compatible")
	assert result.mesh.m_vcolors[:, 0].tolist() == [20] * 3 + [40] * 3
	assert not result.mesh.m_vnormals.size
	assert "m_vcolors" in result.report.preserved_attributes
	assert "m_vnormals" in result.report.discarded_attributes
	assert dict(result.report.affected_sources)["m_vnormals"] == (0, 1)
	assert "incomplete coverage" in dict(result.report.discard_reasons)["m_vnormals"]


def test_compatible_keeps_normals_and_omits_incompatible_color_dtypes():
	a, b = _triangle(), _triangle(2)
	a.m_vcolors = np.zeros((3, 4), dtype=np.uint8)
	b.m_vcolors = np.zeros((3, 4), dtype=np.uint16)
	for mesh in (a, b):
		mesh.m_vnormals = np.tile([0., 0., 1.], (3, 1)).astype(np.float32)
	result = concatenate_meshes((a, b), attribute_policy="compatible")
	assert result.mesh.m_vnormals.shape == (6, 3)
	assert not result.mesh.m_vcolors.size
	assert "m_vnormals" in result.report.preserved_attributes
	assert "m_vcolors" in result.report.discarded_attributes


def test_compatible_discards_conflicting_textures_but_retains_other_attributes():
	a, b = _triangle(), _triangle(2)
	for mesh in (a, b):
		mesh.m_vcolors = np.full((3, 4), 75, dtype=np.uint8)
	a.m_tcoords = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
	a.m_tindices = np.array([[0, 1, 2]], dtype=np.uint32)
	b.materials[""].diffuse = [1., 0., 0.]
	result = concatenate_meshes((a, b), attribute_policy="compatible")
	assert result.mesh.m_vcolors.shape == (6, 4)
	assert not result.mesh.m_tcoords.size and not result.mesh.m_tindices.size
	assert result.mesh.b_renderTexture is False
	assert result.mesh.materials[""] .diffuse == Mesh.Material().diffuse
	assert "m_vcolors" in result.report.preserved_attributes
	assert "m_tcoords" in result.report.discarded_attributes
	assert "materials" in result.report.discarded_attributes


def test_compatible_retains_uv_layout_when_only_materials_differ():
	a, b = _triangle(), _triangle(2)
	for mesh in (a, b):
		mesh.m_tcoords = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
		mesh.m_tindices = np.array([[0, 1, 2]], dtype=np.uint32)
	b.materials[""] .diffuse = [1., 0., 0.]
	result = concatenate_meshes((a, b), attribute_policy="compatible")
	assert result.mesh.m_tindices.tolist() == [[0, 1, 2], [3, 4, 5]]
	assert result.mesh.m_tcoords.shape == (6, 2)
	assert result.mesh.b_renderTexture is False
	assert "m_tcoords" in result.report.preserved_attributes
	assert "materials" in result.report.discarded_attributes


def test_compatible_reports_unrepresentable_gpu_only_material_texture():
	a, b = _triangle(), _triangle(2)
	a.materials[""].dTexture = object()
	result = concatenate_meshes((a, b), attribute_policy="compatible")
	assert result.mesh.b_renderTexture is False
	assert "materials" in result.report.discarded_attributes
	assert "material_textures" in result.report.discarded_attributes
	assert dict(result.report.affected_sources)["material_textures"] == (0,)


def test_compatible_preserves_complete_supported_attributes():
	meshes = [_triangle(), _triangle(2)]
	for mesh, color in zip(meshes, (10, 20)):
		mesh.m_vcolors = np.full((3, 4), color, dtype=np.uint8)
		mesh.m_vnormals = np.tile([0., 0., 1.], (3, 1)).astype(np.float32)
		mesh.m_fcolors = np.full((1, 4), color, dtype=np.uint8)
		mesh.m_fnormals = np.array([[0., 0., 1.]], dtype=np.float32)
		mesh.m_tcoords = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
		mesh.m_tindices = np.array([[0, 1, 2]], dtype=np.uint32)
	result = concatenate_meshes(meshes, attribute_policy="compatible")
	assert result.mesh.m_vcolors.shape == (6, 4)
	assert result.mesh.m_vnormals.shape == (6, 3)
	assert result.mesh.m_fcolors.shape == (2, 4)
	assert result.mesh.m_fnormals.shape == (2, 3)
	assert result.mesh.m_tindices.tolist() == [[0, 1, 2], [3, 4, 5]]
	assert not result.report.discarded_attributes


@pytest.mark.parametrize("policy", ["strict", "compatible", "geometry_only"])
def test_all_policies_preserve_mixed_topology_mappings_provenance_and_transforms(policy):
	triangle = _triangle()
	quad = Mesh.createFromPolygons(
		[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
	rotation = np.eye(4)
	rotation[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
	rotation[:3, 3] = [3., 2., 1.]
	result = concatenate_meshes((triangle, quad), transforms=(np.eye(4), rotation),
		attribute_policy=policy)
	assert [len(face) for face in result.mesh.getPolygons()] == [3, 4]
	assert result.vertex_old_to_new == ((0, 1, 2), (3, 4, 5, 6))
	assert result.polygon_old_to_new == ((0,), (1,))
	assert result.vertex_provenance[3] == (1, 0)
	assert result.polygon_provenance[1] == (1, 0)
	assert np.allclose(result.mesh.m_vertices[3:], quad.m_vertices @ rotation[:3, :3].T + rotation[:3, 3])


@pytest.mark.parametrize("policy", ["strict", "compatible", "geometry_only"])
def test_all_policies_reject_invalid_geometry_and_connectivity(policy):
	valid = _triangle()
	bad = _triangle(2)
	bad.discardPolygonTopology()
	bad.m_faces[0, 0] = 99
	with pytest.raises(ValueError, match="invalid vertex ID"):
		concatenate_meshes((valid, bad), attribute_policy=policy)
	bad.m_faces[0, 0] = 0
	vertices = np.array(bad.m_vertices, copy=True)
	vertices[0, 0] = np.nan
	bad.m_vertices = vertices
	with pytest.raises(ValueError, match="finite float32"):
		concatenate_meshes((valid, bad), attribute_policy=policy)
	bad.m_vertices = np.array(valid.m_vertices, copy=True)
	invalid_transform = np.diag([2., 1., 1., 1.])
	with pytest.raises(ValueError, match="proper rigid"):
		concatenate_meshes((valid, bad), transforms=(np.eye(4), invalid_transform),
			attribute_policy=policy)


def test_unknown_attribute_policy_is_rejected():
	with pytest.raises(ValueError, match="attribute_policy"):
		concatenate_meshes((_triangle(), _triangle(2)), attribute_policy="best_effort")
	with pytest.raises(ValueError, match="attribute_policy"):
		concatenate_meshes((_triangle(), _triangle(2)), attribute_policy=np.array(["strict"]))


@pytest.mark.parametrize("policy", ["strict", "compatible", "geometry_only"])
def test_sources_remain_unchanged_under_every_attribute_policy(policy):
	a, b = _triangle(), _triangle(2)
	for mesh in (a, b):
		mesh.m_vcolors = np.full((3, 4), 40, dtype=np.uint8)
	a.materials[""].diffuse = [0.5, 0.2, 0.1]
	b.materials[""].diffuse = [0.5, 0.2, 0.1]
	vertices = [mesh.m_vertices.copy() for mesh in (a, b)]
	colors = [mesh.m_vcolors.copy() for mesh in (a, b)]
	materials = [list(mesh.materials[""].diffuse) for mesh in (a, b)]
	concatenate_meshes((a, b), attribute_policy=policy)
	for mesh, old_vertices, old_colors, old_material in zip(
			(a, b), vertices, colors, materials):
		assert np.array_equal(mesh.m_vertices, old_vertices)
		assert np.array_equal(mesh.m_vcolors, old_colors)
		assert mesh.materials[""].diffuse == old_material


def test_proper_rigid_transforms_and_transformed_normals():
	a, b = _triangle(), _triangle()
	b.m_vnormals = np.tile([1., 0., 0.], (3, 1)).astype(np.float32)
	# Attributes must have consistent source coverage.
	a.m_vnormals = np.tile([1., 0., 0.], (3, 1)).astype(np.float32)
	rotation = np.eye(4)
	rotation[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
	rotation[:3, 3] = [3, 4, 5]
	result = concatenate_meshes((a, b), transforms=(np.eye(4), rotation))
	assert np.allclose(result.mesh.m_vertices[3:], np.asarray(b.m_vertices) @ rotation[:3, :3].T + rotation[:3, 3])
	assert np.allclose(result.mesh.m_vnormals[3:], [[0, 1, 0]] * 3)
	assert result.mesh.m_vnormals.dtype == np.float32
	for invalid in (np.diag([2., 1., 1., 1.]), np.diag([-1., 1., 1., 1.])):
		with pytest.raises(ValueError, match="proper rigid"):
			concatenate_meshes((a, b), transforms=(np.eye(4), invalid))
	with pytest.raises(ValueError, match="exactly one"):
		concatenate_meshes((a, b), transforms=(np.eye(4),))


def test_invalid_source_connectivity_is_rejected_without_mutation():
	a, b = _triangle(), _triangle(2)
	a.discardPolygonTopology()
	a.m_faces[0, 0] = 99
	with pytest.raises(ValueError, match="invalid vertex ID"):
		concatenate_meshes((a, b))


def _ribbon(points, side):
	points = np.asarray(points, dtype=float)
	boundary = list(range(len(points)))
	backing = list(range(len(points), 2 * len(points)))
	vertices = np.vstack((points, points + [0, side, 0]))
	faces = []
	for i in range(len(points) - 1):
		if side < 0:
			faces.extend(((boundary[i], backing[i], backing[i + 1]), (boundary[i], backing[i + 1], boundary[i + 1])))
		else:
			faces.extend(((boundary[i + 1], backing[i + 1], backing[i]), (boundary[i + 1], backing[i], boundary[i])))
	return Mesh.createFromPolygons(vertices, faces), tuple(boundary)


def test_concatenation_maps_boundary_chains_for_validated_bridge():
	t = np.linspace(0, 1, 5)
	a, chain_a = _ribbon(np.column_stack((4 * t, np.zeros_like(t), np.zeros_like(t))), -1)
	b, chain_b = _ribbon(np.column_stack((4 * t, np.full_like(t, .3), np.zeros_like(t))), 1)
	b.materials[""].diffuse = [1., 0., 0.]
	joined = concatenate_meshes((a, b), attribute_policy="compatible")
	assert "materials" in joined.report.discarded_attributes
	mapped_a = tuple(joined.vertex_old_to_new[0][i] for i in chain_a)
	mapped_b = tuple(joined.vertex_old_to_new[1][i] for i in chain_b)
	proposal = propose_boundary_bridge(joined.mesh, mapped_a, mapped_b, allow_component_merge=True)
	validation = validate_boundary_patch(joined.mesh, proposal)
	assert validation.valid, validation.diagnostics
	combined = apply_boundary_patch(joined.mesh, proposal, validation).combined
	topology = analyze_topology(combined)
	assert len(topology.components) == 1
	incidence = dict(zip(topology.edges, topology.edge_to_polygons))
	assert all(len(incidence[tuple(sorted(edge))]) == 2
		for chain in (mapped_a, mapped_b) for edge in zip(chain, chain[1:]))
