import numpy as np
import pytest

try:  # Import before Qt on Windows when the optional Open3D wheel is installed.
	import open3d  # noqa: F401
except ImportError:
	open3d = None

from dpVision.mesh import Mesh
from dpVision.meshops import (
	PlanarFillingDomain, UnsupportedFillingError, analyze_topology,
	fill_planar_hole,
)


def _wall_mesh(loops, *, nonplanar=False):
	vertices = []
	faces = []
	loop_ids = []
	for loop_index, ring in enumerate(loops):
		ring = np.asarray(ring, dtype=float)
		if nonplanar and loop_index == 0:
			ring[1, 2] = 0.1
		ids = list(range(len(vertices), len(vertices) + len(ring)))
		vertices.extend(ring.tolist())
		bottom_ids = list(range(len(vertices), len(vertices) + len(ring)))
		vertices.extend([[x, y, -1] for x, y, _ in ring])
		for i, a in enumerate(ids):
			j = (i + 1) % len(ids)
			b = ids[j]
			faces.append([b, a, bottom_ids[i], bottom_ids[j]])
		loop_ids.append(tuple(ids))
	return Mesh.createFromPolygons(vertices, faces), tuple(loop_ids)


def _domain(loops):
	return PlanarFillingDomain(loops[0], loops[1:])


def test_missing_cube_face_uses_source_ids_and_integrates_manifoldly():
	v = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]
	f = [[0,3,2,1],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
	mesh = Mesh.createFromPolygons(v, f)
	result = fill_planar_hole(mesh, PlanarFillingDomain((4,5,6,7)))
	assert set(i for face in result.triangles for i in face) <= {4,5,6,7}
	assert len(result.triangles) == 2
	topology = analyze_topology(result.combined)
	assert not topology.boundary_edges
	assert not topology.non_manifold_edges
	assert result.combined.triangleCount() == mesh.triangleCount() + 2
	assert len(analyze_topology(mesh).boundary_edges) == 4
	for edge in result.boundary_edges:
		index = topology.edges.index(edge)
		assert len(topology.edge_to_polygons[index]) == 2
		assert topology.edge_orientations[index][0] == -topology.edge_orientations[index][1]


@pytest.mark.parametrize("outer", [
	[(0,0,0),(4,0,0),(4,4,0),(0,4,0)],
	[(0,0,0),(5,0,0),(5,1,0),(1,1,0),(1,5,0),(0,5,0)],
	[(0,0,0),(8,0,0),(8,1,0),(1,1,0),(1,2,0),(8,2,0),(8,3,0),(0,3,0)],
	[(0,0,0),(6,0,0),(6,2,0),(3.1,2,0),(3.1,2.2,0),(6,2.2,0),(6,4,0),(0,4,0),(0,2.2,0),(2.9,2.2,0),(2.9,2,0),(0,2,0)],
])
def test_concave_and_narrow_domains_preserve_all_boundary_segments(outer):
	mesh, loops = _wall_mesh([outer])
	result = fill_planar_hole(mesh, _domain(loops))
	topology = analyze_topology(result.combined)
	assert not topology.non_manifold_edges
	assert len(result.triangles) >= len(outer) - 2
	assert set(result.boundary_edges) <= {
		tuple(sorted((a, b))) for tri in result.triangles
		for a, b in zip(tri, tri[1:] + tri[:1])}


@pytest.mark.parametrize("hole_count", [1, 2])
def test_islands_remain_excluded_as_holes(hole_count):
	outer = [(0,0,0),(10,0,0),(10,10,0),(0,10,0)]
	holes = [
		[(2,2,0),(2,4,0),(4,4,0),(4,2,0)],
		[(6,6,0),(6,8,0),(8,8,0),(8,6,0)],
	][:hole_count]
	mesh, loops = _wall_mesh([outer] + holes)
	result = fill_planar_hole(mesh, _domain(loops))
	assert len(result.boundary_edges) == 4 * (hole_count + 1)
	assert not analyze_topology(result.combined).non_manifold_edges
	# CDT triangle area must equal outer area minus preserved island areas.
	areas = []
	for tri in result.triangles:
		p = mesh.m_vertices[np.asarray(tri), :2]
		a = np.r_[p[1]-p[0], 0.0]
		b = np.r_[p[2]-p[0], 0.0]
		areas.append(np.linalg.norm(np.cross(a, b)) / 2)
	assert sum(areas) == pytest.approx(100 - 4 * hole_count)


def test_touching_intersecting_and_badly_oriented_loops_are_rejected():
	outer = [(0,0,0),(6,0,0),(6,6,0),(0,6,0)]
	inner = [(0,2,0),(0,4,0),(2,4,0),(2,2,0)]
	mesh, loops = _wall_mesh([outer, inner])
	with pytest.raises(ValueError, match="touch|intersect|nesting"):
		fill_planar_hole(mesh, _domain(loops))
	mesh, loops = _wall_mesh([outer])
	with pytest.raises(ValueError, match="orientation conflicts"):
		fill_planar_hole(mesh, PlanarFillingDomain(loops[0][::-1]))
	intersecting = [(2,-1,0),(2,3,0),(4,3,0),(4,-1,0)]
	mesh, loops = _wall_mesh([outer, intersecting])
	with pytest.raises(ValueError, match="intersect|nesting"):
		fill_planar_hole(mesh, _domain(loops))


def test_nonplanar_domain_and_nonboundary_ids_fail_explicitly():
	outer = [(0,0,0),(4,0,0),(4,4,0),(0,4,0)]
	mesh, loops = _wall_mesh([outer], nonplanar=True)
	with pytest.raises(UnsupportedFillingError, match="not sufficiently planar"):
		fill_planar_hole(mesh, _domain(loops), tolerance=1e-4)
	mesh, loops = _wall_mesh([outer])
	with pytest.raises(ValueError, match="source boundary"):
		fill_planar_hole(mesh, PlanarFillingDomain((0, 1, 3)))


def test_populated_face_attributes_are_rejected():
	outer = [(0,0,0),(4,0,0),(4,4,0),(0,4,0)]
	mesh, loops = _wall_mesh([outer])
	mesh.m_fcolors = np.zeros((mesh.triangleCount(), 4), dtype=np.uint8)
	with pytest.raises(UnsupportedFillingError, match="m_fcolors"):
		fill_planar_hole(mesh, _domain(loops))


def test_branched_selected_boundary_and_source_are_not_repaired():
	outer = [(0,0,0),(4,0,0),(4,4,0),(0,4,0)]
	mesh, loops = _wall_mesh([outer])
	mesh.discardPolygonTopology()
	mesh.m_vertices = np.vstack((mesh.m_vertices, [0,0,-2], [-1,0,-2]))
	mesh.m_faces = np.vstack((mesh.m_faces, [0, len(mesh.m_vertices)-2, len(mesh.m_vertices)-1]))
	with pytest.raises(ValueError, match="branched"):
		fill_planar_hole(mesh, _domain(loops))


def test_numerically_unresolved_passage_is_reported_as_unsupported():
	outer = [
		(0,0,0),(1,0,0),(1,0.4975,0),(2,0.4975,0),(2,0,0),(3,0,0),
		(3,1,0),(2,1,0),(2,0.5025,0),(1,0.5025,0),(1,1,0),(0,1,0),
	]
	mesh, loops = _wall_mesh([outer])
	with pytest.raises(UnsupportedFillingError, match="narrow passage"):
		fill_planar_hole(mesh, _domain(loops), tolerance=0.01)
