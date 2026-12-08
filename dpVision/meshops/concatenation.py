"""Detached, topology-preserving concatenation of Mesh objects."""

from dataclasses import dataclass
import copy

import numpy as np
from PyQt5.QtGui import QImage

from dpVision.mesh import Mesh
from .operations import (
	_validate_custom_mesh_attributes, _validate_input_geometry, _validate_input_mesh,
)


@dataclass(frozen=True)
class MeshConcatenationReport:
	"""Immutable counts and information-preservation decisions."""

	operation: str
	input_vertex_counts: tuple
	input_polygon_counts: tuple
	output_vertex_count: int
	output_polygon_count: int
	warnings: tuple = ()
	attribute_policy: str = "strict"
	preserved_attributes: tuple = ()
	discarded_attributes: tuple = ()
	affected_sources: tuple = ()
	discard_reasons: tuple = ()
	material_decision: str = "preserved"
	texture_decision: str = "preserved"


@dataclass(frozen=True)
class MeshConcatenationResult:
	"""Detached concatenated mesh with immutable per-source mappings.

	Mapping tuples are indexed by source ID and contain global output IDs.
	Provenance tuple rows are ``(source_ordinal, source_element_id)`` in output
	order. The Mesh itself remains a normal mutable scene object.
	"""

	mesh: Mesh
	vertex_old_to_new: tuple
	polygon_old_to_new: tuple
	vertex_provenance: tuple
	polygon_provenance: tuple
	report: MeshConcatenationReport


def concatenate_meshes(meshes, *, transforms=None, attribute_policy="strict"):
	"""Concatenate meshes with strict, compatible, or geometry-only attributes.

	Optional proper rigid 4x4 transforms map each source's local coordinates
	into the common output frame. Parent scene transformations are not inspected.
	``strict`` is the default and rejects information loss. ``compatible`` keeps
	each complete, safely representable attribute category and reports omissions.
	``geometry_only`` discards source attributes and rendering state into a fresh
	standard Mesh. All policies preserve polygon connectivity and source IDs.
	"""
	if not isinstance(attribute_policy, str) or attribute_policy not in ("strict", "compatible", "geometry_only"):
		raise ValueError("attribute_policy must be 'strict', 'compatible', or 'geometry_only'")
	meshes = tuple(meshes)
	if len(meshes) < 2:
		raise ValueError("at least two source meshes are required")
	for mesh in meshes:
		_validate_custom_mesh_attributes(mesh)
	if transforms is None:
		matrices = tuple(np.eye(4, dtype=np.float64) for _ in meshes)
	else:
		matrices = tuple(_rigid_matrix(value, i) for i, value in enumerate(transforms))
		if len(matrices) != len(meshes):
			raise ValueError("transforms must contain exactly one matrix per source mesh")

	if attribute_policy == "strict":
		prepared = [_validate_input_mesh(mesh) for mesh in meshes]
	else:
		prepared = [_validate_input_geometry(mesh) for mesh in meshes]
	vertex_offsets, polygon_offsets = [], []
	v_total = p_total = 0
	for vertices, polygons in prepared:
		vertex_offsets.append(v_total)
		polygon_offsets.append(p_total)
		if v_total + len(vertices) > np.iinfo(np.uint32).max:
			raise OverflowError("concatenated vertex indices exceed Mesh uint32 capacity")
		v_total += len(vertices)
		p_total += len(polygons)
	if p_total > np.iinfo(np.uint32).max:
		raise OverflowError("concatenated polygon count exceeds Mesh uint32 capacity")

	vertices_out, polygons_out = [], []
	vertex_provenance, polygon_provenance = [], []
	for source_id, ((vertices, polygons), matrix, vertex_offset) in enumerate(
			zip(prepared, matrices, vertex_offsets)):
		points = np.asarray(vertices, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
		if not np.all(np.isfinite(points)) or np.any(np.abs(points) > np.finfo(np.float32).max):
			raise ValueError(f"source mesh {source_id} transforms outside finite float32 coordinates")
		vertices_out.append(points.astype(np.float32))
		polygons_out.extend(np.asarray(row, dtype=np.uint64) + vertex_offset for row in polygons)
		vertex_provenance.extend((source_id, i) for i in range(len(vertices)))
		polygon_provenance.extend((source_id, i) for i in range(len(polygons)))

	decisions = _AttributeDecisions()
	if attribute_policy == "geometry_only":
		arrays = {}
		decisions.record_geometry_only(meshes)
		material_source = None
		material_decision = "source materials and rendering state discarded; fresh defaults used"
		texture_decision = "source texture arrays and image resources discarded"
	elif attribute_policy == "strict":
		arrays = _strict_attributes(meshes, matrices, transforms is not None)
		material_source, material_mismatch, material_sources = _compatible_material_source(meshes)
		if material_mismatch:
			raise ValueError("source meshes have incompatible material/texture configurations")
		material_decision = "identical source material configurations preserved"
		texture_reason, _ = _texture_compatibility_reason(meshes)
		if texture_reason:
			raise ValueError(texture_reason)
		texture_decision = "compatible per-source UV tables and triangle indices preserved"
		decisions.preserve("materials")
		for name in ("m_vcolors", "m_vnormals", "m_fcolors", "m_fnormals"):
			if any(np.asarray(getattr(mesh, name)).size for mesh in meshes):
				decisions.preserve(name)
		if arrays["m_tcoords"].size:
			decisions.preserve("m_tcoords")
		if arrays["m_tindices"].size:
			decisions.preserve("m_tindices")
		if any(_has_material_texture(mesh) for mesh in meshes):
			decisions.preserve("material_textures")
			decisions.warnings.append("Context-bound GPU textures are not copied; CPU images remain available for lazy upload.")
	else:
		arrays = _compatible_attributes(meshes, matrices, transforms is not None, decisions)
		material_source, material_fallback, material_sources = _compatible_material_source(meshes)
		texture_reason, texture_sources = _texture_compatibility_reason(meshes)
		if texture_reason:
			material_fallback = True
			for name in ("m_tcoords", "m_tindices"):
				if any(np.asarray(getattr(mesh, name)).size for mesh in meshes):
					decisions.discard(name, texture_reason, texture_sources)
					arrays[name] = _empty_attribute(name, meshes[0])
			if _material_texture_sources(meshes):
				decisions.discard("material_textures", texture_reason,
					_material_texture_sources(meshes))
		if material_fallback:
			affected = material_sources or tuple(range(len(meshes)))
			reason = "material/texture configuration differs or is not safely representable"
			decisions.discard("materials", reason, affected)
			if any(_has_material_texture(meshes[i]) for i in material_sources):
				decisions.discard("material_textures", reason, _material_texture_sources(meshes))
			material_source = None
			material_decision = "incompatible source materials replaced by the standard default material"
			texture_decision = ("incompatible texture layout discarded; texture rendering disabled"
				if texture_reason else "source materials discarded; compatible UV indexing retained but texture rendering disabled")
		else:
			material_decision = "compatible source material configuration preserved"
			texture_decision = "compatible per-source UV tables and triangle indices preserved"
			decisions.preserve("materials")
			if any(_has_material_texture(mesh) for mesh in meshes):
				decisions.preserve("material_textures")
				decisions.warnings.append("Context-bound GPU textures are not copied; CPU images remain available for lazy upload.")

	output = Mesh.createFromPolygons(np.concatenate(vertices_out, axis=0), polygons_out)
	for name, value in arrays.items():
		setattr(output, name, np.array(value, copy=True))
	if attribute_policy != "geometry_only":
		if material_source is not None:
			_copy_render_state(meshes[material_source], output)
			output.materials = _copy_materials(meshes[material_source].materials)
			output.currentMaterial = meshes[material_source].currentMaterial
		else:
			output.b_renderTexture = False
	output._invalidate_render_cache()

	vertex_maps = tuple(tuple(range(offset, offset + len(data[0])))
		for offset, data in zip(vertex_offsets, prepared))
	polygon_maps = tuple(tuple(range(offset, offset + len(data[1])))
		for offset, data in zip(polygon_offsets, prepared))
	return MeshConcatenationResult(
		mesh=output, vertex_old_to_new=vertex_maps,
		polygon_old_to_new=polygon_maps,
		vertex_provenance=tuple(vertex_provenance),
		polygon_provenance=tuple(polygon_provenance),
		report=MeshConcatenationReport(
			operation="concatenate_meshes",
			input_vertex_counts=tuple(len(v) for v, _ in prepared),
			input_polygon_counts=tuple(len(p) for _, p in prepared),
			output_vertex_count=len(output.m_vertices),
			output_polygon_count=output.polygonCount(),
			warnings=tuple(decisions.warnings),
			attribute_policy=attribute_policy,
			preserved_attributes=tuple(decisions.preserved),
			discarded_attributes=tuple(decisions.discarded),
			affected_sources=tuple((key, tuple(value)) for key, value in decisions.affected.items()),
			discard_reasons=tuple(decisions.reasons.items()),
			material_decision=material_decision,
			texture_decision=texture_decision,
		),
	)


class _AttributeDecisions:
	"""Build deterministic immutable report fields during the operation."""

	def __init__(self):
		self.preserved = []
		self.discarded = []
		self.affected = {}
		self.reasons = {}
		self.warnings = []

	def preserve(self, category):
		if category not in self.preserved:
			self.preserved.append(category)

	def discard(self, category, reason, sources):
		if category not in self.discarded:
			self.discarded.append(category)
		self.affected[category] = tuple(sorted(set(sources)))
		self.reasons[category] = reason
		self.warnings.append(f"Discarded {category}: {reason}; affected source meshes {self.affected[category]}.")

	def record_geometry_only(self, meshes):
		arrays = ("m_vcolors", "m_vnormals", "m_fcolors", "m_fnormals",
			"m_tcoords", "m_tindices")
		for name in arrays:
			sources = tuple(i for i, mesh in enumerate(meshes)
				if np.asarray(getattr(mesh, name)).size)
			if sources:
				self.discard(name, "discarded by geometry_only policy", sources)
		all_sources = tuple(range(len(meshes)))
		self.discard("materials", "discarded by geometry_only policy; standard default material used", all_sources)
		self.discard("rendering_configuration", "discarded by geometry_only policy; Mesh defaults used", all_sources)
		texture_sources = _material_texture_sources(meshes)
		if texture_sources:
			self.discard("material_textures", "CPU and GPU texture state discarded by geometry_only policy", texture_sources)


def _compatible_attributes(meshes, matrices, transform_normals, decisions):
	arrays = {}
	for name, width in (("m_vcolors", 4), ("m_vnormals", 3),
			("m_fcolors", 4), ("m_fnormals", 3)):
		counts = ([len(mesh.m_vertices) for mesh in meshes]
			if name.startswith("m_v") else [len(mesh.getTriangles()) for mesh in meshes])
		values = [np.asarray(getattr(mesh, name)) for mesh in meshes]
		active = [i for i, count in enumerate(counts) if count]
		present = [i for i in active if values[i].size]
		if not present:
			arrays[name] = _empty_attribute(name, meshes[0])
			continue
		bad = [i for i in present if values[i].shape != (counts[i], width)]
		dtypes = {values[i].dtype.str for i in present}
		missing = [i for i in active if i not in present]
		reason = None
		if bad:
			reason = f"invalid row layout on source meshes {tuple(bad)}"
		elif missing:
			reason = f"incomplete coverage; missing on source meshes {tuple(missing)}"
		elif len(dtypes) != 1:
			reason = "source dtypes differ; no conversion was attempted"
		elif name.endswith("normals") and any(
			values[i].dtype.kind not in "fiu" or not np.all(np.isfinite(values[i])) for i in present):
			reason = "normal arrays must contain finite numeric values"
		elif name.endswith("normals") and transform_normals and values[present[0]].dtype.kind != "f":
			reason = "transformed normals must use a floating-point dtype"
		elif name.endswith("colors") and any(values[i].dtype.kind not in "iu" for i in present):
			reason = "color arrays must use integer channel values"
		if reason:
			decisions.discard(name, reason, active)
			arrays[name] = _empty_attribute(name, meshes[0])
			continue
		exemplar = values[present[0]]
		chunks = [values[i] if i in present else np.empty((0, width), dtype=exemplar.dtype)
			for i in range(len(meshes))]
		joined = np.concatenate(chunks, axis=0)
		if name.endswith("normals") and transform_normals:
			joined = _transform_normals(joined, matrices, counts).astype(exemplar.dtype)
		arrays[name] = joined
		decisions.preserve(name)

	texture_reason, texture_sources = _texture_compatibility_reason(meshes)
	if texture_reason:
		for name in ("m_tcoords", "m_tindices"):
			if any(np.asarray(getattr(mesh, name)).size for mesh in meshes):
				decisions.discard(name, texture_reason, texture_sources)
			arrays[name] = _empty_attribute(name, meshes[0])
	else:
		arrays["m_tcoords"], arrays["m_tindices"] = _concat_compatible_textures(meshes)
		for name in ("m_tcoords", "m_tindices"):
			if arrays[name].size:
				decisions.preserve(name)
	return arrays


def _texture_compatibility_reason(meshes):
	sources = tuple(i for i, mesh in enumerate(meshes) if len(mesh.getTriangles()))
	active = [i for i in sources if np.asarray(meshes[i].m_tcoords).size
		or np.asarray(meshes[i].m_tindices).size]
	if active and len(active) != len(sources):
		return "texture coverage differs across polygon-bearing sources", tuple(sorted(set(active) | set(sources)))
	if not active:
		unreferenced = tuple(i for i, mesh in enumerate(meshes)
			if np.asarray(mesh.m_tcoords).size or np.asarray(mesh.m_tindices).size)
		if unreferenced:
			return "texture arrays have no polygon UV-index mapping", unreferenced
		return None, ()
	for i in active:
		uv, ti = np.asarray(meshes[i].m_tcoords), np.asarray(meshes[i].m_tindices)
		if uv.ndim != 2 or uv.shape[1:] != (2,) or uv.dtype.kind not in "fiu" or not np.all(np.isfinite(uv)):
			return f"invalid texture coordinate representation on source mesh {i}", active
		if ti.shape != (len(meshes[i].getTriangles()), 3) or ti.dtype.kind not in "iu":
			return f"invalid texture index representation on source mesh {i}", active
		if ti.size and (np.any(ti < 0) or np.any(ti >= len(uv))):
			return f"texture indices are out of range on source mesh {i}", active
	if len({np.asarray(meshes[i].m_tcoords).dtype.str for i in active}) != 1:
		return "texture coordinate dtypes differ; no conversion was attempted", active
	if len({np.asarray(meshes[i].m_tindices).dtype.str for i in active}) != 1:
		return "texture index dtypes differ; no conversion was attempted", active
	return None, ()


def _concat_compatible_textures(meshes):
	uv_out, ti_out, uv_offset = [], [], 0
	active = [i for i, mesh in enumerate(meshes) if len(mesh.getTriangles())]
	if not active:
		return (_empty_attribute("m_tcoords", meshes[0]),
			_empty_attribute("m_tindices", meshes[0]))
	uv_dtype = np.asarray(meshes[active[0]].m_tcoords).dtype
	ti_dtype = np.asarray(meshes[active[0]].m_tindices).dtype
	for i, mesh in enumerate(meshes):
		if i not in active:
			uv, ti = np.empty((0, 2), dtype=uv_dtype), np.empty((0, 3), dtype=ti_dtype)
		else:
			uv, ti = np.asarray(mesh.m_tcoords), np.asarray(mesh.m_tindices)
		if ti.size and int(ti.max()) + uv_offset > np.iinfo(ti_dtype).max:
			raise OverflowError("concatenated texture coordinate indices exceed their dtype capacity")
		uv_out.append(np.array(uv, copy=True))
		ti_out.append(ti + uv_offset)
		uv_offset += len(uv)
	return np.concatenate(uv_out, axis=0), np.concatenate(ti_out, axis=0)


def _compatible_material_source(meshes):
	sources = tuple(i for i, mesh in enumerate(meshes) if len(mesh.getTriangles()))
	if not sources:
		sources = tuple(i for i, mesh in enumerate(meshes) if len(mesh.m_vertices)) or (0,)
	signatures = []
	try:
		for i in sources:
			signatures.append(_material_signature(meshes[i]))
	except (AttributeError, TypeError, ValueError, RuntimeError):
		return None, True, sources
	compatible = all(signature == signatures[0] for signature in signatures[1:])
	return (sources[0] if compatible else None), not compatible, sources


def _strict_attributes(meshes, matrices, transform_normals):
	arrays = {}
	for name in ("m_vcolors", "m_vnormals", "m_fcolors", "m_fnormals"):
		values = [np.asarray(getattr(mesh, name)) for mesh in meshes]
		counts = ([len(mesh.m_vertices) for mesh in meshes]
			if name.startswith("m_v") else [len(mesh.getTriangles()) for mesh in meshes])
		active = [i for i, count in enumerate(counts) if count]
		present = [i for i in active if values[i].size]
		if present and len(present) != len(active):
			raise ValueError(f"{name} is populated on only some source meshes; concatenate requires consistent attribute coverage")
		if present:
			if len({values[i].dtype.str for i in present}) != 1:
				raise ValueError(f"{name} dtypes differ across source meshes")
			exemplar = values[present[0]]
			chunks = [value if value.size else np.empty((0, exemplar.shape[1]), dtype=exemplar.dtype)
				for value in values]
			joined = np.concatenate(chunks, axis=0)
			if name in ("m_vnormals", "m_fnormals") and transform_normals:
				if exemplar.dtype.kind != "f":
					raise TypeError(f"transformed {name} must use a floating-point dtype")
				joined = _transform_normals(joined, matrices, counts).astype(exemplar.dtype)
			arrays[name] = joined
		else:
			arrays[name] = _empty_attribute(name, meshes[0])

	uv_values = [np.asarray(mesh.m_tcoords) for mesh in meshes]
	indices = [np.asarray(mesh.m_tindices) for mesh in meshes]
	textured_sources = [i for i, mesh in enumerate(meshes) if len(mesh.getTriangles())]
	active = [bool(uv_values[i].size or indices[i].size) for i in textured_sources]
	if any(active) and not all(active):
		raise ValueError("texture coordinates/indices are populated on only some source meshes")
	if textured_sources and any(active):
		if any(not uv_values[i].size or not indices[i].size for i in textured_sources):
			raise ValueError("each textured source must provide both m_tcoords and m_tindices")
		if len({uv_values[i].dtype.str for i in textured_sources}) != 1 or len({indices[i].dtype.str for i in textured_sources}) != 1:
			raise ValueError("texture coordinate or index dtypes differ across source meshes")
		uv_out, ti_out, uv_offset = [], [], 0
		for i, (uv, ti) in enumerate(zip(uv_values, indices)):
			if i not in textured_sources:
				if uv.size or ti.size:
					raise ValueError(f"source mesh {i} has unreferenced texture arrays")
				uv, ti = np.empty((0, 2), dtype=uv_values[textured_sources[0]].dtype), np.empty(
					(0, 3), dtype=indices[textured_sources[0]].dtype)
			if ti.size and int(ti.max()) + uv_offset > np.iinfo(ti.dtype).max:
				raise OverflowError("concatenated texture coordinate indices exceed their dtype capacity")
			uv_out.append(np.array(uv, copy=True))
			ti_out.append(ti + uv_offset)
			uv_offset += len(uv)
		arrays["m_tcoords"] = np.concatenate(uv_out, axis=0)
		arrays["m_tindices"] = np.concatenate(ti_out, axis=0)
	else:
		arrays["m_tcoords"] = _empty_attribute("m_tcoords", meshes[0])
		arrays["m_tindices"] = _empty_attribute("m_tindices", meshes[0])
	return arrays


def _texture_arrays_present(mesh):
	return bool(np.asarray(mesh.m_tcoords).size or np.asarray(mesh.m_tindices).size)


def _has_material_texture(mesh):
	return any(getattr(material, "dTexImage", None) is not None
		or getattr(material, "dTexture", None) is not None
		for material in getattr(mesh, "materials", {}).values())


def _material_texture_sources(meshes):
	return tuple(i for i, mesh in enumerate(meshes) if _has_material_texture(mesh))


def _empty_attribute(name, mesh):
	value = np.asarray(getattr(mesh, name))
	width = 2 if name == "m_tcoords" else 3 if name in ("m_vnormals", "m_fnormals", "m_tindices") else 4
	return np.empty((0, width), dtype=value.dtype)


def _rigid_matrix(value, source_id):
	matrix = np.asarray(value, dtype=np.float64)
	if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
		raise ValueError(f"transform {source_id} must be a finite 4x4 matrix")
	if not np.allclose(matrix[3], (0, 0, 0, 1), rtol=0, atol=1e-12):
		raise ValueError(f"transform {source_id} must be affine")
	linear = matrix[:3, :3]
	if not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=1e-10) or not np.isclose(np.linalg.det(linear), 1., rtol=0, atol=1e-10):
		raise ValueError(f"transform {source_id} must be a proper rigid transform (rotation and translation only)")
	return matrix.copy()


def _transform_normals(normals, matrices, row_counts):
	rows = np.asarray(normals, dtype=np.float64).copy()
	offset = 0
	for matrix, count in zip(matrices, row_counts):
		block = rows[offset:offset + count]
		if not np.all(np.isfinite(block)):
			raise ValueError("populated normals must contain finite numeric values")
		block = block @ matrix[:3, :3].T
		lengths = np.linalg.norm(block, axis=1)
		nonzero = lengths > 0
		block[nonzero] /= lengths[nonzero, None]
		rows[offset:offset + count] = block
		offset += count
	return rows


def _material_signature(mesh):
	if mesh.currentMaterial not in mesh.materials:
		raise ValueError("currentMaterial must name an entry in materials")
	result = [mesh.currentMaterial]
	allowed_fields = {"ambient", "diffuse", "specular", "alpha", "shinines",
		"dTexFileName", "dTexImage", "dTexture"}
	for name in sorted(mesh.materials):
		material = mesh.materials[name]
		if type(material) is not Mesh.Material:
			raise TypeError(f"material {name!r} is not a standard Mesh.Material")
		unknown_fields = set(vars(material)) - allowed_fields
		if unknown_fields:
			raise ValueError(f"material {name!r} has unsupported fields {tuple(sorted(unknown_fields))}")
		image = material.dTexImage
		if material.dTexture is not None and (image is None or image.isNull()):
			raise ValueError(f"material {name!r} has GPU texture state without a copyable CPU image")
		if image is None:
			image_data = None
		elif not isinstance(image, QImage):
			raise TypeError(f"material {name!r} texture image is not a QImage")
		elif image.isNull():
			image_data = (image.width(), image.height(), "null")
		else:
			rgba = image.convertToFormat(QImage.Format_RGBA8888)
			image_data = (rgba.width(), rgba.height(), rgba.bytesPerLine(), bytes(rgba.bits().asstring(rgba.byteCount())))
		result.append((name, tuple(material.ambient), tuple(material.diffuse), tuple(material.specular),
			material.alpha, material.shinines, material.dTexFileName, image_data))
	return tuple(result)


def _copy_materials(materials):
	output = {}
	for name, source in materials.items():
		material = Mesh.Material()
		for field in ("ambient", "diffuse", "specular", "alpha", "shinines", "dTexFileName"):
			setattr(material, field, list(getattr(source, field)) if field in ("ambient", "diffuse", "specular") else getattr(source, field))
		image = source.dTexImage
		material.dTexImage = image.copy() if isinstance(image, QImage) and not image.isNull() else None
		material.dTexture = None
		output[name] = material
	return output


def _copy_render_state(source, output):
	for name in ("b_renderTexture", "b_renderSmooth", "gl_renderAs", "edge_color", "edge_width",
			"_edge_display_mode", "_edge_mode_gl_render_as", "uniform_color", "render_mode",
			"point_size", "splat_scale", "m_showBB", "m_showKids", "m_showSelf"):
		if hasattr(source, name) and hasattr(output, name):
			setattr(output, name, copy.deepcopy(getattr(source, name)))
