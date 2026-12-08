import numpy as np

from dpVision.mesh import Mesh
from dpVision.meshops import (
	analyze_topology, apply_boundary_patch, propose_boundary_bridge,
	validate_boundary_patch,
)


def ribbon_mesh(a_points, b_points):
	"""Make two backed boundary ribbons around a gap, preserving chain IDs."""
	vertices = []
	faces = []
	chains = []
	for points, side in ((a_points, -1.0), (b_points, 1.0)):
		points = np.asarray(points, dtype=float)
		boundary = []
		backing = []
		for x, y, z in points:
			boundary.append(len(vertices))
			vertices.append((x, y, z))
		for x, y, z in points:
			backing.append(len(vertices))
			vertices.append((x, y + side, z))
		for i in range(len(points)-1):
			if side < 0:
				faces.extend(((boundary[i], backing[i], backing[i+1]),
					(boundary[i], backing[i+1], boundary[i+1])))
			else:
				faces.extend(((boundary[i+1], backing[i+1], backing[i]),
					(boundary[i+1], backing[i], boundary[i])))
		chains.append(tuple(boundary))
	return Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), faces), tuple(chains)


def curves(a_count=5, b_count=5):
	a_t = np.linspace(0, 1, a_count)
	b_t = np.linspace(0, 1, b_count)
	a = np.column_stack((4*a_t, 0.16*np.sin(2*np.pi*a_t), 0.22*np.sin(np.pi*a_t)))
	b = np.column_stack((4*b_t, 0.25 + 0.17*np.sin(2*np.pi*b_t+0.4),
		0.3 + 0.18*np.sin(np.pi*b_t+0.3)))
	return a, b


def connected_slot_mesh():
	"""Build one connected sheet with a long open slot and two inner edges."""
	x_values = np.arange(13, dtype=float)
	y_values = np.arange(-3, 4, dtype=float)
	vertices = [(x, y, 0.0) for y in y_values for x in x_values]
	vertex_id = lambda x, y: (y + 3) * len(x_values) + x
	quads = []
	for y in range(len(y_values)-1):
		for x in range(len(x_values)-1):
			if x < 10 and y in (2, 3):
				continue
			quads.append((vertex_id(x, y-3), vertex_id(x+1, y-3),
				vertex_id(x+1, y-2), vertex_id(x, y-2)))
	mesh = Mesh.createFromPolygons(np.asarray(vertices, dtype=np.float32), quads)
	chain_a = tuple(vertex_id(x, -1) for x in range(2, 9))
	chain_b = tuple(vertex_id(x, 1) for x in range(2, 9))
	full_a = tuple(vertex_id(x, -1) for x in range(0, 11))
	full_b = tuple(vertex_id(x, 1) for x in range(0, 11))
	return mesh, chain_a, chain_b, full_a, full_b


def test_equal_count_bridge_is_oriented_and_applies_without_mutation():
	x = np.linspace(0, 4, 5)
	a = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
	b = np.column_stack((x, np.full_like(x, 0.4), np.zeros_like(x)))
	mesh, (chain_a, chain_b) = ribbon_mesh(a, b)
	original = np.array(mesh.getPolygons(), copy=True)
	proposal = propose_boundary_bridge(mesh, chain_a[::-1], chain_b,
		allow_component_merge=True)
	validation = validate_boundary_patch(mesh, proposal)
	assert validation.valid, validation.diagnostics
	assert len(proposal.triangles) == len(chain_a) + len(chain_b) - 2
	result = apply_boundary_patch(mesh, proposal)
	after = analyze_topology(result.combined)
	incidence = {edge: len(polygons) for edge, polygons in zip(after.edges, after.edge_to_polygons)}
	assert all(incidence[tuple(sorted(edge))] == 2 for edge in zip(chain_a, chain_a[1:]))
	assert all(incidence[tuple(sorted(edge))] == 2 for edge in zip(chain_b, chain_b[1:]))
	assert after.boundary_edges
	assert np.array_equal(mesh.getPolygons(), original)
	quality = dict(validation.quality)
	assert quality["bridge_triangle_count"] == len(proposal.triangles)
	assert quality["cross_chain_connections"] and quality["bridge_area"] > 0


def test_unequal_irregular_and_nonplanar_chains():
	a_t = np.array([0.0, 0.08, 0.52, 0.91, 1.0])
	b_t = np.linspace(0, 1, 12) ** 1.35
	a = np.column_stack((4*a_t, 0.3*np.sin(5*a_t), 0.4*np.sin(2*np.pi*a_t)))
	b = np.column_stack((4*b_t, 0.4 + 0.2*np.cos(4*b_t), 0.3*np.cos(3*np.pi*b_t)))
	mesh, chains = ribbon_mesh(a, b)
	proposal = propose_boundary_bridge(mesh, *chains, allow_component_merge=True)
	validation = validate_boundary_patch(mesh, proposal)
	assert validation.valid, validation.diagnostics
	assert len(proposal.triangles) == len(chains[0]) + len(chains[1]) - 2
	assert dict(validation.quality)["minimum_angle_degrees"] > 0


def test_convex_and_concave_chain_perturbations_are_supported():
	for displacement in (0.55, -0.55):
		a, b = curves(7, 9)
		a[3, 1] += displacement
		mesh, chains = ribbon_mesh(a, b)
		proposal = propose_boundary_bridge(mesh, *chains, allow_component_merge=True)
		validation = validate_boundary_patch(mesh, proposal)
		assert validation.valid, validation.diagnostics


def test_invalid_chain_selections_are_diagnostic():
	a, b = curves()
	mesh, (chain_a, chain_b) = ribbon_mesh(a, b)
	proposal = propose_boundary_bridge(mesh,
		(chain_a[0], chain_b[0], chain_b[1]), chain_b)
	assert "INVALID_BOUNDARY" in {d.code for d in proposal.diagnostics}
	proposal = propose_boundary_bridge(mesh, (chain_a[0], chain_a[1], chain_a[0]), chain_b)
	assert "INVALID_CHAIN" in {d.code for d in proposal.diagnostics}
	proposal = propose_boundary_bridge(mesh, (chain_a[0], chain_a[2]), chain_b)
	assert "INVALID_BOUNDARY" in {d.code for d in proposal.diagnostics}


def test_component_merge_requires_explicit_authorization():
	a, b = curves(3, 4)
	mesh, chains = ribbon_mesh(a, b)
	proposal = propose_boundary_bridge(mesh, *chains)
	assert "UNINTENDED_COMPONENT_MERGE" in {
		d.code for d in validate_boundary_patch(mesh, proposal).diagnostics}
	proposal = propose_boundary_bridge(mesh, *chains, allow_component_merge=True)
	assert validate_boundary_patch(mesh, proposal).valid


def test_partial_bridge_on_one_connected_component_preserves_open_boundary_sections():
	mesh, chain_a, chain_b, full_a, full_b = connected_slot_mesh()
	before = analyze_topology(mesh)
	assert len(before.components) == 1
	proposal = propose_boundary_bridge(mesh, chain_a, chain_b)
	assert proposal.allow_component_merge is False
	validation = validate_boundary_patch(mesh, proposal)
	assert validation.valid, validation.diagnostics
	assert "SELF_INTERSECTION" not in {d.code for d in validation.diagnostics}
	assert "INVALID_VERTEX_LINK" not in {d.code for d in validation.diagnostics}
	result = apply_boundary_patch(mesh, proposal, validation)
	after = analyze_topology(result.combined)
	incidence = {edge: len(polygons) for edge, polygons in zip(after.edges, after.edge_to_polygons)}
	for chain in (chain_a, chain_b):
		assert all(incidence[tuple(sorted(edge))] == 2 for edge in zip(chain, chain[1:]))
	selected_edges = {tuple(sorted(edge)) for chain in (chain_a, chain_b)
		for edge in zip(chain, chain[1:])}
	for chain in (full_a, full_b):
		unselected_edges = {tuple(sorted(edge)) for edge in zip(chain, chain[1:])} - selected_edges
		assert unselected_edges
		assert all(incidence[edge] == 1 for edge in unselected_edges)
	assert after.boundary_edges
	assert not after.non_manifold_edges
	assert len(after.components) == 1
	assert len(before.boundary_chains()[0]) == 1
	assert len(after.boundary_chains()[0]) == 2


def test_sequential_bridges_apply_to_the_previous_combined_mesh():
	a, b = curves(4, 5)
	c, d = curves(6, 3)
	c[:, 0] += 7
	d[:, 0] += 7
	left, first_chains = ribbon_mesh(a, b)
	right, second_chains = ribbon_mesh(c, d)
	vertices = np.vstack((left.m_vertices, right.m_vertices))
	faces = [list(row) for row in left.getPolygons()]
	offset = len(left.m_vertices)
	faces.extend((np.asarray(row, dtype=int) + offset).tolist() for row in right.getPolygons())
	mesh = Mesh.createFromPolygons(vertices, faces)
	chains = first_chains + tuple(tuple(v + offset for v in chain) for chain in second_chains)
	for chain_a, chain_b in (chains[:2], chains[2:]):
		proposal = propose_boundary_bridge(mesh, chain_a, chain_b,
			allow_component_merge=True)
		validation = validate_boundary_patch(mesh, proposal)
		assert validation.valid, validation.diagnostics
		mesh = apply_boundary_patch(mesh, proposal, validation).combined
	assert analyze_topology(mesh).boundary_edges


def test_bridge_collision_with_source_surface_is_rejected():
	a, b = curves(5, 7)
	mesh, chains = ribbon_mesh(a, b)
	seed = propose_boundary_bridge(mesh, *chains, allow_component_merge=True)
	duplicate = np.array(mesh.m_vertices[list(seed.triangles[0])], copy=True)
	vertices = np.vstack((mesh.m_vertices, duplicate))
	faces = [list(row) for row in mesh.getPolygons()]
	base = len(mesh.m_vertices)
	faces.append((base, base+1, base+2))
	colliding = Mesh.createFromPolygons(vertices, faces)
	proposal = propose_boundary_bridge(colliding, *chains, allow_component_merge=True)
	validation = validate_boundary_patch(colliding, proposal)
	assert not validation.valid
	assert "SELF_INTERSECTION" in {d.code for d in validation.diagnostics}


def test_bridge_that_would_make_an_existing_edge_nonmanifold_is_rejected():
	a, b = curves(5, 6)
	mesh, (chain_a, chain_b) = ribbon_mesh(a, b)
	a_id, b_id = chain_a[0], chain_b[0]
	vertices = np.vstack((mesh.m_vertices,
		mesh.m_vertices[a_id] + [0, -1.5, 1.0],
		mesh.m_vertices[a_id] + [0, 1.5, -1.0]))
	faces = [list(row) for row in mesh.getPolygons()]
	base = len(mesh.m_vertices)
	faces.extend(((a_id, b_id, base), (b_id, a_id, base+1)))
	with_existing_edge = Mesh.createFromPolygons(vertices, faces)
	proposal = propose_boundary_bridge(with_existing_edge, chain_a, chain_b,
		allow_component_merge=True)
	validation = validate_boundary_patch(with_existing_edge, proposal)
	assert not validation.valid
	assert "NON_MANIFOLD_EDGE" in {d.code for d in validation.diagnostics}
