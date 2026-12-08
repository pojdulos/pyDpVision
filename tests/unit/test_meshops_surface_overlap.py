import open3d  # noqa: F401 - initialize the native runtime before Qt collection
import numpy as np
import pytest

from dpVision.mesh import Mesh
from dpVision.meshops import MeshSpatialIndex, analyze_surface_overlap


def _rect(x0, x1, y0=0., y1=1., z=0., reverse=False, split=1):
	vertices, faces = [], []
	for i in range(split + 1):
		for j in range(2):
			vertices.append([x0 + (x1 - x0) * i / split, y0 + (y1 - y0) * j, z])
	for i in range(split):
		a, b = 2 * i, 2 * i + 1
		c, d = 2 * (i + 1), 2 * (i + 1) + 1
		faces.extend(([a, c, d], [a, d, b]))
	if reverse:
		faces = [row[::-1] for row in faces]
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), faces)


def _run(a, b, **kwargs):
	params = dict(distance_tolerance=.01, normal_angle_tolerance_deg=5, sample_spacing=.08)
	params.update(kwargs)
	return analyze_surface_overlap(a, b, **params)


def test_identical_different_density_conserves_area_and_maps_provenance():
	a, b = _rect(0, 2, split=1), _rect(0, 2, split=8)
	r = _run(a, b)
	assert r.a_to_b.total_area == pytest.approx(2)
	assert r.b_to_a.total_area == pytest.approx(2)
	assert r.a_to_b.accepted_area == pytest.approx(2)
	assert r.b_to_a.accepted_area == pytest.approx(2)
	assert np.sum(r.a_to_b.sample_area_weights) == pytest.approx(2)
	assert r.a_to_b.sample_count != r.b_to_a.sample_count
	assert np.allclose(r.a_to_b.sample_barycentric.sum(axis=1), 1)
	assert np.array_equal(r.a_to_b.sample_polygon_ids, r.a_to_b.sample_triangle_ids)


def test_partial_overlap_converges_and_is_directional_for_containment():
	large, small = _rect(0, 2, split=2), _rect(.5, 1.5, split=1)
	for spacing in (.2, .1, .05):
		r = _run(large, small, sample_spacing=spacing)
		assert r.a_to_b.overlap_fraction == pytest.approx(.5, abs=.08)
		assert r.b_to_a.overlap_fraction == pytest.approx(1, abs=.03)


def test_offset_and_winding_modes():
	a, offset = _rect(0, 1), _rect(0, 1, z=.02)
	assert _run(a, offset).a_to_b.accepted_area == 0
	assert _run(a, _rect(0, 1, z=.005)).a_to_b.overlap_fraction == pytest.approx(1)
	assert _run(a, _rect(0, 1, reverse=True)).a_to_b.overlap_fraction == pytest.approx(1)
	assert _run(a, _rect(0, 1, reverse=True), normal_mode="oriented").a_to_b.accepted_area == 0


def test_transform_moves_surface_in_calculation_frame_and_sources_unchanged():
	a, b = _rect(0, 1), _rect(0, 1, z=3)
	before = (a.m_vertices.copy(), a.m_faces.copy(), b.m_vertices.copy())
	transform = np.eye(4); transform[2, 3] = 3
	r = analyze_surface_overlap(a, b, distance_tolerance=1e-4,
		normal_angle_tolerance_deg=1, sample_spacing=.2, transform_a=transform)
	assert r.a_to_b.overlap_fraction == pytest.approx(1)
	assert np.array_equal(a.m_vertices, before[0])
	assert np.array_equal(a.m_faces, before[1])
	assert np.array_equal(b.m_vertices, before[2])


def test_quad_area_aggregation_and_sampling_cap():
	quad = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2, 3]])
	r = _run(quad, quad)
	assert r.a_to_b.polygon_coverage.tolist() == pytest.approx([1])
	assert r.a_to_b.triangle_coverage.tolist() == pytest.approx([1, 1])
	with pytest.raises(MemoryError, match="increase sample_spacing explicitly"):
		_run(quad, quad, max_samples=2)
	first = _run(quad, quad)
	second = _run(quad, quad)
	assert np.array_equal(first.a_to_b.sample_positions, second.a_to_b.sample_positions)
	assert np.array_equal(first.a_to_b.sample_area_weights, second.a_to_b.sample_area_weights)
	mixed = Mesh.createFromPolygons(
		np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [0, 1, 0], [3, 1, 0], [2, 2, 0]], dtype=np.float32),
		[[0, 1, 4, 5], [1, 2, 3, 4], [3, 6, 7]])
	mixed_result = _run(mixed, mixed)
	assert mixed_result.a_to_b.polygon_coverage.tolist() == pytest.approx([1, 1, 1])
	assert mixed_result.a_to_b.total_area == pytest.approx(2.5)


def test_partial_analytic_area_asymmetric_polygons_and_disconnected_target_layers():
	a = _rect(0, 2, split=5)
	b = _rect(.5, 1.5, split=2)
	r = _run(a, b)
	assert r.a_to_b.accepted_area == pytest.approx(1, abs=.08)
	assert r.b_to_a.accepted_area == pytest.approx(1, abs=.04)
	assert len(r.a_to_b.participating_source_polygon_ids) > 0

	# Equidistant layers have an intentionally ambiguous nearest target ID.
	layers = Mesh.createFromPolygons(
		np.asarray([[0, 0, -.1], [1, 0, -.1], [0, 1, -.1],
			[0, 0, .1], [1, 0, .1], [0, 1, .1]], dtype=np.float32),
		[[0, 1, 2], [3, 4, 5]])
	query = Mesh.createFromPolygons(np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32), [[0, 1, 2]])
	ambiguous = _run(query, layers)
	assert ambiguous.a_to_b.target_triangle_ids.shape == ambiguous.a_to_b.sample_triangle_ids.shape
	assert ambiguous.a_to_b.accepted_area == 0


def test_curved_tessellations_transverse_normals_and_empty_surface():
	def curved(nx, ny):
		vertices = [[i / nx, j / ny, .2 * np.sin(i / nx * np.pi) * np.sin(j / ny * np.pi)]
			for i in range(nx + 1) for j in range(ny + 1)]
		polygons = []
		for i in range(nx):
			for j in range(ny):
				a = i * (ny + 1) + j
				polygons.append([a, a + ny + 1, a + ny + 2, a + 1])
		return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), polygons)
	coarse, fine = curved(2, 2), curved(6, 6)
	r = _run(coarse, fine, distance_tolerance=.1, normal_angle_tolerance_deg=45)
	assert r.a_to_b.overlap_fraction > .9
	vertical = Mesh.createFromPolygons(np.asarray([[.5, 0, -1], [.5, 1, -1], [.5, 1, 1], [.5, 0, 1]], dtype=np.float32), [[0, 1, 2, 3]])
	transverse = _run(_rect(0, 1), vertical, distance_tolerance=.03, normal_angle_tolerance_deg=5)
	assert transverse.a_to_b.distance_accepted.any()
	assert not transverse.a_to_b.accepted.any()
	assert transverse.a_to_b.distance_only_area > 0
	assert transverse.a_to_b.normal_rejected_area == pytest.approx(transverse.a_to_b.distance_only_area)
	empty = Mesh.createFromPolygons(np.empty((0, 3), dtype=np.float32), [])
	empty_result = _run(empty, _rect(0, 1))
	assert empty_result.a_to_b.sample_count == 0
	assert empty_result.a_to_b.total_area == 0
	assert empty_result.b_to_a.accepted_area == 0


@pytest.mark.parametrize("kwargs", [
	{"distance_tolerance": 0}, {"sample_spacing": float("nan")},
	{"normal_angle_tolerance_deg": 181}, {"normal_mode": "guess"},
])
def test_explicit_parameter_validation(kwargs):
	params = dict(distance_tolerance=.01, normal_angle_tolerance_deg=5, sample_spacing=.1)
	params.update(kwargs)
	with pytest.raises((TypeError, ValueError)):
		analyze_surface_overlap(_rect(0, 1), _rect(0, 1), **params)


def _one_triangle(vertices):
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), [[0, 1, 2]])


def test_complete_subdivision_quadrature_centroid_weights_and_barycentric_reconstruction():
	vertices = np.asarray([[.13, .22, .4], [1.31, -.17, .8], [-.24, 1.43, .1]])
	mesh = _one_triangle(vertices)
	result = analyze_surface_overlap(mesh, mesh, distance_tolerance=1e-4,
		normal_angle_tolerance_deg=0, sample_spacing=.5)
	direction = result.a_to_b
	stored_vertices = np.asarray(mesh.m_vertices, dtype=np.float64)
	n = int(np.ceil(np.max(np.linalg.norm(np.roll(stored_vertices, -1, axis=0) - stored_vertices, axis=1)) / .5))
	assert direction.sample_count == n * n
	assert result.effective_sample_spacings[0] <= .5
	area = result.a_to_b.total_area
	assert np.sum(direction.sample_area_weights) == pytest.approx(area)
	assert np.allclose(np.average(direction.sample_positions, axis=0,
		weights=direction.sample_area_weights), np.mean(stored_vertices, axis=0), atol=1e-12)
	assert np.allclose(direction.sample_barycentric @ stored_vertices, direction.sample_positions, atol=1e-12)


@pytest.mark.parametrize("permutation", [(1, 2, 0), (0, 2, 1)])
def test_quadrature_and_unoriented_estimate_are_vertex_permutation_invariant(permutation):
	vertices = np.asarray([[.13, .22, .4], [1.31, -.17, .8], [-.24, 1.43, .1]])
	base = _one_triangle(vertices)
	permuted = _one_triangle(vertices[list(permutation)])
	base_result = analyze_surface_overlap(base, base, distance_tolerance=1e-4,
		normal_angle_tolerance_deg=0, sample_spacing=.31)
	permuted_result = analyze_surface_overlap(base, permuted, distance_tolerance=1e-4,
		normal_angle_tolerance_deg=0, sample_spacing=.31)
	a = np.unique(np.round(base_result.a_to_b.sample_positions, 12), axis=0)
	b = np.unique(np.round(permuted_result.b_to_a.sample_positions, 12), axis=0)
	assert np.array_equal(a, b)
	assert base_result.a_to_b.overlap_fraction == pytest.approx(permuted_result.b_to_a.overlap_fraction)
	assert base_result.a_to_b.overlap_fraction == pytest.approx(1)


def test_sampling_budget_and_both_direction_targets_reject_degenerate_triangles():
	mesh = _one_triangle([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
	with pytest.raises(MemoryError, match="max_samples=8"):
		analyze_surface_overlap(mesh, mesh, distance_tolerance=.01,
			normal_angle_tolerance_deg=5, sample_spacing=.5, max_samples=8)
	accepted = analyze_surface_overlap(mesh, mesh, distance_tolerance=.01,
		normal_angle_tolerance_deg=5, sample_spacing=.5, max_samples=9)
	assert accepted.a_to_b.sample_count == 9
	degenerate = _one_triangle([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
	with pytest.raises(ValueError, match="zero-area triangles"):
		MeshSpatialIndex(degenerate)
	for first, second in ((degenerate, mesh), (mesh, degenerate)):
		with pytest.raises(ValueError, match="zero-area triangles"):
			analyze_surface_overlap(first, second, distance_tolerance=.01,
				normal_angle_tolerance_deg=5, sample_spacing=.5)


def test_zero_degree_normal_tolerance_is_stable_and_coverage_is_bounded():
	vertices = np.asarray([[.13, .22, .4], [1.31, -.17, .8], [-.24, 1.43, .1]])
	for order in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
		mesh = _one_triangle(vertices[list(order)])
		result = analyze_surface_overlap(mesh, _one_triangle(vertices), distance_tolerance=1e-4,
			normal_angle_tolerance_deg=0, sample_spacing=.3)
		assert result.a_to_b.overlap_fraction == pytest.approx(1)
		assert np.all((result.a_to_b.triangle_coverage >= 0) & (result.a_to_b.triangle_coverage <= 1))
		assert np.all((result.a_to_b.polygon_coverage >= 0) & (result.a_to_b.polygon_coverage <= 1))


def test_oblique_boundary_estimate_reports_directional_proximity_and_tessellation_sensitivity():
	target_vertices = np.asarray([[.31, .27, 0.], [2.8, .41, 0.], [.62, 2.9, 0.]], dtype=np.float32)
	target = _one_triangle(target_vertices)
	target_vertices = np.asarray(target.m_vertices, dtype=np.float64)
	area = .5 * np.linalg.norm(np.cross(target_vertices[1] - target_vertices[0], target_vertices[2] - target_vertices[0]))
	perimeter = sum(np.linalg.norm(target_vertices[(i + 1) % 3] - target_vertices[i]) for i in range(3))
	tolerance = .035
	band = perimeter * tolerance + np.pi * tolerance ** 2
	expected_ab, expected_ba = area + band, area

	def source(split=1, reverse=False):
		vertices = np.asarray([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.]])
		faces = [[0, 1, 2]]
		if split > 1:
			vertices = np.vstack((vertices, np.mean(vertices, axis=0)))
			faces = [[0, 1, 3], [1, 2, 3], [2, 0, 3]]
		if reverse:
			faces = [face[::-1] for face in faces]
		return Mesh.createFromPolygons(vertices.astype(np.float32), faces)

	measurements = []
	for spacing in (1.0, .65, .42, .28):
		variants = [analyze_surface_overlap(source(split, reverse), target,
			distance_tolerance=tolerance, normal_angle_tolerance_deg=0,
			sample_spacing=spacing, normal_mode="unoriented")
			for split, reverse in ((1, False), (3, False), (1, True))]
		measurements.append(variants[0])
		assert variants[0].b_to_a.accepted_area == pytest.approx(expected_ba, abs=.025)
		if spacing == .28:
			assert variants[0].a_to_b.accepted_area == pytest.approx(expected_ab, abs=.12)
		assert variants[2].a_to_b.accepted_area == pytest.approx(variants[0].a_to_b.accepted_area)
		assert variants[2].b_to_a.accepted_area == pytest.approx(variants[0].b_to_a.accepted_area)
		assert variants[1].a_to_b.accepted_area == pytest.approx(expected_ab, abs=.16)
		assert variants[1].b_to_a.accepted_area == pytest.approx(expected_ba, abs=.04)
	# Finer samples should improve the aggregate estimate, but individual
	# boundary quadrature values need not be monotonic at every spacing.
	assert abs(measurements[-1].a_to_b.accepted_area - expected_ab) < abs(measurements[0].a_to_b.accepted_area - expected_ab)
