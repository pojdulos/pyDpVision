import numpy as np
import pytest
from types import SimpleNamespace

import dpVision.meshops.mesh_cutting as cutting
from dpVision.mesh import Mesh
from dpVision.meshops import cut_mesh_by_mesh
from dpVision.meshops.mesh_cutting import MeshCutError, _constraints, _verify_chains


def _crossing_triangles():
	mesh_a = Mesh.create(
		[[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [[0, 1, 2]])
	mesh_b = Mesh.create(
		[[0, -0.5, -1], [0, -0.5, 1], [0, 1, 0]], [[0, 1, 2]])
	return mesh_a, mesh_b


def _snapshot(mesh):
	return (mesh.m_vertices.tobytes(), tuple(tuple(map(int, row)) for row in mesh.getPolygons()),
		mesh._parent, mesh.m_vcolors.tobytes(), mesh.m_fcolors.tobytes())


@pytest.mark.parametrize("targets, expected", [("a", (True, False)), ("b", (False, True)),
	("both", (True, True))])
def test_cut_targets_subdivide_only_requested_sides(targets, expected, monkeypatch):
	a, b = _crossing_triangles()
	before_a, before_b = _snapshot(a), _snapshot(b)
	original = cutting.split_mesh_faces
	calls = []
	def counted(mesh, constraints, **kwargs):
		calls.append(mesh)
		return original(mesh, constraints, **kwargs)
	monkeypatch.setattr(cutting, "split_mesh_faces", counted)
	result = cut_mesh_by_mesh(a, b, targets=targets)
	assert (result.a is not None, result.b is not None) == expected
	assert len(calls) == sum(expected)
	assert result.has_transverse_intersection
	for side in (result.a, result.b):
		if side is not None:
			assert side.split_result is not None
			assert side.segmentation.barrier_edges
	assert _snapshot(a) == before_a
	assert _snapshot(b) == before_b


def test_both_targets_compute_intersection_once(monkeypatch):
	a, b = _crossing_triangles()
	original = cutting.intersect_meshes
	calls = []
	def counted(*args, **kwargs):
		calls.append(1)
		return original(*args, **kwargs)
	monkeypatch.setattr(cutting, "intersect_meshes", counted)
	cut_mesh_by_mesh(a, b)
	assert len(calls) == 1


def test_no_intersection_returns_detached_unchanged_side_and_empty_barriers():
	a = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	b = Mesh.create([[0, 0, 2], [1, 0, 2], [0, 1, 2]], [[0, 1, 2]])
	result = cut_mesh_by_mesh(a, b, targets="a")
	assert result.status == "no_intersection"
	assert result.a.segmentation.barrier_edges == ()
	assert result.a.mesh is not a
	assert result.a.split_result is None
	assert result.a.mesh.getPolygons()[0].tolist() == [0, 1, 2]


def test_no_intersection_preserves_disconnected_components_for_extraction():
	mesh = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0],
		[3, 0, 0], [4, 0, 0], [3, 1, 0]], [[0, 1, 2], [3, 4, 5]])
	other = Mesh.create([[0, 0, 3], [1, 0, 3], [0, 1, 3]], [[0, 1, 2]])
	side = cut_mesh_by_mesh(mesh, other, targets="a").a
	assert side.region_count == 2
	assert len(side.extract_all_regions()) == 2
	assert side.extract_region(1).mesh.polygonCount() == 1
	with pytest.raises(ValueError):
		side.extract_region(-1)
	with pytest.raises(ValueError):
		side.extract_region(2)
	with pytest.raises(TypeError):
		side.extract_region(True)
	with pytest.raises(TypeError):
		side.extract_region(0.5)


def test_empty_input_has_a_valid_empty_no_intersection_result():
	empty = Mesh.create(np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32))
	other = Mesh.create([[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 1, 2]])
	side = cut_mesh_by_mesh(empty, other, targets="a").a
	assert side.region_count == 0
	assert side.extract_all_regions() == ()
	assert side.mesh.m_vertices.shape == (0, 3)


def test_explicit_transforms_reconstruct_in_source_local_coordinates():
	a, b = _crossing_triangles()
	transform_a = np.eye(4)
	transform_b = np.eye(4)
	transform_a[:3, 3] = [4, 2, -1]
	transform_b[:3, 3] = [4, 2, -1]
	result = cut_mesh_by_mesh(a, b, targets="a", transform_a=transform_a,
		transform_b=transform_b)
	assert np.allclose(result.a.mesh.m_vertices[:len(a.m_vertices)], a.m_vertices)
	assert np.array_equal(result.a.transform, transform_a)
	assert not result.a.transform.flags.writeable


def test_common_reflection_transform_preserves_source_local_output():
	a, b = _crossing_triangles()
	reflection = np.diag([-1.0, 1.0, 1.0, 1.0])
	result = cut_mesh_by_mesh(a, b, targets="a", transform_a=reflection,
		transform_b=reflection)
	assert result.has_transverse_intersection
	assert np.array_equal(result.a.mesh.m_vertices[:len(a.m_vertices)], a.m_vertices)


def test_quad_and_mixed_polygon_source_topology_are_supported():
	mesh = Mesh.createFromPolygons(
		np.asarray([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
			[3, 0, 0], [4, 0, 0], [3, 1, 0]], dtype=np.float32),
		((0, 1, 2, 3), (4, 5, 6)))
	other = Mesh.create([[0.3, -2, -1], [0.3, -2, 1], [0.3, 2, 0]], [[0, 1, 2]])
	result = cut_mesh_by_mesh(mesh, other, targets="a")
	assert result.a.split_result is not None
	assert all(len(polygon) == 3 for polygon in result.a.mesh.getPolygons())
	assert len(result.a.segmentation.regions) >= 2
	assert _snapshot(mesh)[1] == ((0, 1, 2, 3), (4, 5, 6))


def test_pair_specific_barycentric_constraints_and_chain_edge_deduplication():
	mesh = Mesh.create([[0, 0, 0], [2, 0, 0], [0, 2, 0],
		[4, 0, 0], [6, 0, 0], [4, 2, 0]], [[0, 1, 2], [3, 4, 5]])
	segment = SimpleNamespace(vertex_ids=(10, 11), pair_barycentrics=(
		((0, 7), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)),
		((1, 8), (0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0)),
	))
	constraints = _constraints(mesh, "a", SimpleNamespace(segments=(segment,)))
	assert [row.triangle_id for row in constraints] == [0, 1]
	assert constraints[0].start == (0.0, 0.0, 0.0)
	assert constraints[1].start == (6.0, 0.0, 0.0)
	assert constraints[0].start_identity == constraints[1].start_identity == 10
	chains = SimpleNamespace(constraint_edge_chains=(
		(0, constraints[0].identity, (3, 8, 9)),
		(1, constraints[1].identity, (3, 8, 9)),
	))
	assert _verify_chains(constraints, chains) == ((3, 8), (8, 9))
	with pytest.raises(ValueError, match="coverage"):
		_verify_chains(constraints, SimpleNamespace(
			constraint_edge_chains=chains.constraint_edge_chains[:1]))


def test_intersection_path_does_not_eagerly_extract_regions(monkeypatch):
	a, b = _crossing_triangles()
	def unexpected(*args, **kwargs):
		raise AssertionError("extraction must be on demand")
	monkeypatch.setattr(cutting, "extract_submesh", unexpected)
	result = cut_mesh_by_mesh(a, b, targets="a")
	assert result.status == "embedded_non_separating"
	assert result.a.segmentation.barrier_edges


@pytest.mark.parametrize("transform", [np.zeros((4, 4)),
	np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]])])
def test_invalid_or_singular_transform_fails_explicitly(transform):
	a, b = _crossing_triangles()
	with pytest.raises(MeshCutError, match="transform validation"):
		cut_mesh_by_mesh(a, b, transform_a=transform)


def test_invalid_target_rejected():
	a, b = _crossing_triangles()
	with pytest.raises(ValueError, match="targets"):
		cut_mesh_by_mesh(a, b, targets="A")


def test_unsupported_contact_preserves_intersection_on_failure():
	a, b = _crossing_triangles()
	b = Mesh.create([[0, 1, 0], [0, 1, 1], [1, 1, 1]], [[0, 1, 2]])
	with pytest.raises(MeshCutError) as caught:
		cut_mesh_by_mesh(a, b)
	assert caught.value.intersection is not None
	assert caught.value.phase == "intersection validation"


def test_coplanar_contact_is_rejected_with_intersection_evidence():
	a = Mesh.create([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]])
	b = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
	with pytest.raises(MeshCutError) as caught:
		cut_mesh_by_mesh(a, b)
	assert caught.value.intersection is not None
	assert caught.value.intersection.coplanar_contacts


def test_subdivision_tolerances_are_forwarded_per_requested_local_frame(monkeypatch):
	a, b = _crossing_triangles()
	original = cutting.split_mesh_faces
	received = []
	def capture(mesh, constraints, *, tolerance=None):
		received.append((mesh, tolerance))
		return original(mesh, constraints, tolerance=tolerance)
	monkeypatch.setattr(cutting, "split_mesh_faces", capture)
	cut_mesh_by_mesh(a, b, subdivision_tolerance_a=1e-8,
		subdivision_tolerance_b=2e-8)
	assert received == [(a, 1e-8), (b, 2e-8)]


def test_second_target_failure_does_not_return_partial_result(monkeypatch):
	a, b = _crossing_triangles()
	before_a,before_b=_snapshot(a),_snapshot(b)
	original = cutting.split_mesh_faces
	calls = []
	def fail_second(*args, **kwargs):
		calls.append(1)
		if len(calls) == 2:
			raise ValueError("synthetic second-side failure")
		return original(*args, **kwargs)
	monkeypatch.setattr(cutting, "split_mesh_faces", fail_second)
	with pytest.raises(MeshCutError, match="target 'b'") as caught:
		cut_mesh_by_mesh(a, b)
	assert caught.value.intersection is not None
	assert len(calls) == 2
	assert _snapshot(a)==before_a and _snapshot(b)==before_b


@pytest.mark.parametrize("upper_y,expected_segments,expected_barriers",[(3,2,2),(4,3,3)])
def test_desktop_reported_square_rectangle_cut_fixtures(upper_y,expected_segments,expected_barriers):
	a=Mesh.create([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],[[0,1,2],[0,2,3]])
	b=Mesh.create([[0,-3,-2],[0,upper_y,-2],[0,upper_y,2],[0,-3,2]],[[0,1,2],[0,2,3]])
	before_a,before_b=_snapshot(a),_snapshot(b)
	result=cut_mesh_by_mesh(a,b)
	assert result.status=="embedded_separating"
	assert (result.a.region_count,result.b.region_count)==(2,1)
	assert len(result.intersection.segments)==expected_segments
	assert (len(result.a.segmentation.barrier_edges),len(result.b.segmentation.barrier_edges))==(expected_barriers,expected_barriers)
	assert result.intersection.contours_complete
	assert sum(row.mesh.polygonCount() for row in result.a.extract_all_regions())==result.a.mesh.polygonCount()
	assert sum(row.mesh.polygonCount() for row in result.b.extract_all_regions())==result.b.mesh.polygonCount()
	assert _snapshot(a)==before_a and _snapshot(b)==before_b


def test_relative_translation_rotation_and_scaling_use_common_calculation_frame():
	a,b=_crossing_triangles()
	# A is translated relative to B; the known intersection line shifts in A-local
	# space and is reconstructed without changing the original source vertices.
	tb=np.eye(4);tb[:3,3]=[0.25,0,0]
	shifted=cut_mesh_by_mesh(a,b,targets="a",transform_b=tb)
	assert shifted.status=="embedded_non_separating"
	assert np.allclose(shifted.intersection.points[:,0],0.25,atol=1e-12)
	assert np.allclose(shifted.a.mesh.m_vertices[:len(a.m_vertices)],a.m_vertices)
	# A 90 degree rotation of B around X preserves its vertical plane and rotates
	# its local dimensions in the common calculation frame.
	rb=np.eye(4);rb[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
	rotated=cut_mesh_by_mesh(a,b,targets="both",transform_b=rb)
	assert rotated.has_transverse_intersection
	assert np.allclose(rotated.intersection.points[:,2],0.0,atol=1e-12)
	assert np.array_equal(rotated.a.mesh.m_vertices[:len(a.m_vertices)],a.m_vertices)
	assert np.array_equal(rotated.b.mesh.m_vertices[:len(b.m_vertices)],b.m_vertices)
	for scale in (2.0,np.diag([1.5,0.75,1.0,1.0])):
		matrix=np.diag([scale,scale,scale,1.0]) if np.isscalar(scale) else scale
		result=cut_mesh_by_mesh(a,b,targets="a",transform_a=matrix,transform_b=matrix)
		assert result.has_transverse_intersection
		assert np.allclose(result.intersection.points/np.asarray(matrix[:3,:3]).diagonal(),
			cut_mesh_by_mesh(a,b,targets="a").intersection.points,atol=1e-12)
		assert np.array_equal(result.a.mesh.m_vertices[:len(a.m_vertices)],a.m_vertices)


def test_no_implicit_scene_parent_transform_is_applied():
	a,b=_crossing_triangles()
	from dpVision.transform import Transform
	parent_matrix=np.eye(4);parent_matrix[0,3]=100
	parent=Transform(parent_matrix)
	a.parent=parent
	result=cut_mesh_by_mesh(a,b,targets="a")
	assert np.allclose(result.intersection.points[:,0],0.0,atol=1e-12)
	assert np.array_equal(result.a.mesh.m_vertices[:len(a.m_vertices)],a.m_vertices)


def test_explicit_nested_scene_transforms_are_used_as_common_frame():
	a,b=_crossing_triangles()
	from dpVision.transform import Transform
	outer_matrix=np.eye(4);outer_matrix[:3,3]=[3,-2,1]
	inner_matrix=np.eye(4);inner_matrix[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
	outer=Transform(outer_matrix);inner=Transform(inner_matrix,parent=outer)
	a.parent=inner;b.parent=inner
	global_a=a.getGlobalTransformation();global_b=b.getGlobalTransformation()
	result=cut_mesh_by_mesh(a,b,targets="both",transform_a=global_a,transform_b=global_b)
	assert result.has_transverse_intersection
	assert np.allclose(np.sort(result.intersection.points[:,0]),[2.0,3.5],atol=1e-12)
	assert np.allclose(result.intersection.points[:,1],-2.0,atol=1e-12)
	assert np.allclose(result.intersection.points[:,2],1.0,atol=1e-12)
	assert np.array_equal(result.a.mesh.m_vertices[:len(a.m_vertices)],a.m_vertices)
	assert np.array_equal(result.b.mesh.m_vertices[:len(b.m_vertices)],b.m_vertices)


def test_supported_vertex_attributes_survive_integrated_cut():
	a,b=_crossing_triangles()
	a.m_vcolors=np.asarray([[0,0,0,255],[255,0,0,255],[0,255,0,255]],dtype=np.uint8)
	a.m_vnormals=np.asarray([[0,0,1]]*3,dtype=np.float32)
	a.m_fcolors=np.asarray([[12,34,56,255]],dtype=np.uint8)
	result=cut_mesh_by_mesh(a,b,targets="a")
	out=result.a.mesh
	assert len(out.m_vcolors)==len(out.m_vertices)
	assert len(out.m_vnormals)==len(out.m_vertices)
	assert len(out.m_fcolors)==len(out.getTriangles())
	assert np.array_equal(out.m_vcolors[:3],a.m_vcolors)
	assert np.array_equal(out.m_vnormals[:3],a.m_vnormals)
	fragment=result.a.extract_region(0).mesh
	assert len(fragment.m_vcolors)==len(fragment.m_vertices)
	assert len(fragment.m_vnormals)==len(fragment.m_vertices)
	assert len(fragment.m_fcolors)==len(fragment.getTriangles())
