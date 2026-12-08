"""Regression coverage for material, mesh-color, and texture alpha composition."""

from pathlib import Path
import re

import numpy as np
import pytest

from dpVision.mesh import Mesh


SHADER_DIR = Path(__file__).resolve().parents[2] / "dpVision" / "shaders"


def _active_shader_code(shader_name):
	"""Read shader statements without comments for source-contract assertions."""
	path = SHADER_DIR / shader_name
	return "\n".join(line.split("//", 1)[0] for line in path.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize("shader_name", ("mesh.frag", "wboit_mesh.frag"))
def test_mesh_shaders_multiply_material_alpha_only_for_mesh_colors(shader_name):
	code = _active_shader_code(shader_name)
	assert re.search(r"uniform\s+vec4\s+myColor\s*;", code)
	assert re.search(r"uniform\s+bool\s+useVColors\s*;", code)
	assert re.search(r"float\s+alpha\s*=\s*vertexColor\.a\s*;", code)
	assert re.search(
		r"if\s*\(\s*useVColors\s*\)\s*\{\s*alpha\s*(?:\*=\s*myColor\.a|=\s*alpha\s*\*\s*myColor\.a)\s*;\s*\}",
		code,
	)
	if shader_name == "mesh.frag":
		assert re.search(r"vec4\s*\(\s*result\s*,\s*alpha\s*\)\s*\*\s*texColor", code)
		assert re.search(r"FragColor\s*=\s*vec4\s*\(\s*result\s*,\s*alpha\s*\)", code)
	else:
		assert re.search(r"alpha\s*\*=\s*texColor\.a\s*;", code)
		assert re.search(r"vec4\s+accum_output\s*=\s*vec4\s*\(\s*result\s*\*\s*alpha\s*,\s*alpha\s*\)", code)
		assert re.search(r"out0\s*=\s*vec4\s*\(\s*alpha\s*,\s*0\.0", code)


@pytest.mark.parametrize(
	"material_alpha,color_alpha,texture_alpha,use_colors,use_texture,expected",
	(
		(1.0, 1.0, 1.0, False, False, 1.0),       # Material only, fully opaque.
		(0.35, 1.0, 1.0, False, False, 0.35),     # Material only, partial opacity once.
		(1.0, 0.6, 1.0, True, False, 0.6),        # Vertex or face color alpha.
		(0.35, 0.6, 1.0, True, False, 0.21),      # Material and mesh color alpha.
		(0.35, 1.0, 1.0, False, True, 0.35),      # Opaque texture preserves material alpha.
		(0.35, 1.0, 0.5, False, True, 0.175),    # Material and texture alpha.
		(0.35, 0.6, 0.5, True, True, 0.105),     # Material, mesh color, and texture.
		(1.0, 1.0, 0.0, True, True, 0.0),        # Transparent texture texel.
	),
)
@pytest.mark.parametrize("topology", ("triangle", "polygon"))
def test_mesh_alpha_composition_cases_for_both_topology_modes(
		material_alpha, color_alpha, texture_alpha, use_colors, use_texture, expected, topology):
	"""Document the shader alpha product for triangle and polygon mesh inputs."""
	# With no mesh colors, mesh.vert supplies myColor as vertexColor, so its
	# alpha already contains material opacity. With mesh colors, the fragment
	# shader multiplies by material alpha once, then applies texture alpha.
	vertex_alpha = color_alpha if use_colors else material_alpha
	actual = vertex_alpha * (material_alpha if use_colors else 1.0)
	if use_texture:
		actual *= texture_alpha
	assert actual == pytest.approx(expected)

	vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
	mesh = (Mesh.create(vertices[:3], [[0, 1, 2]]) if topology == "triangle"
		else Mesh.createFromPolygons(vertices, [[0, 1, 2, 3]]))
	mesh.materials[""].alpha = material_alpha
	if use_colors:
		if topology == "triangle":
			mesh.m_vcolors = np.tile(np.array([[200, 150, 100, int(color_alpha * 255)]], dtype=np.uint8), (3, 1))
		else:
			mesh.m_fcolors = np.tile(np.array([[200, 150, 100, int(color_alpha * 255)]], dtype=np.uint8),
				(mesh.triangleCount(), 1))
	if use_texture:
		mesh.m_tcoords = np.zeros((len(mesh.m_vertices), 2), dtype=np.float32)
		mesh.m_tindices = mesh.m_faces.copy()
		mesh.materials[""].dTexture = object()
	layout = mesh._refresh_render_layout()
	assert layout["drawC"] is use_colors
	assert layout["drawT"] is use_texture
