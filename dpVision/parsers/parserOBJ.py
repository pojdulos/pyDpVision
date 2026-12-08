# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 12:58:12 2023

@author: pojdulos
"""

from .. import ThreadedParser, PointCloud, Mesh

import numpy as np
import os
import shutil
import shlex
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QImage


class _OBJLoadCancelled(Exception):
	pass


def _ensure_running(is_running):
	if is_running is not None and not is_running():
		raise _OBJLoadCancelled()


def _expand_obj_polygons(polygons):
	"""Fan-triangulate only faces with more than four corners."""
	result = []
	for polygon in polygons:
		if len(polygon) <= 4:
			result.append(list(polygon))
		else:
			triangles = [polygon[:1] + polygon[i:i + 2] for i in range(1, len(polygon) - 1)]
			result.extend(triangles)
	return result


def _make_obj_mesh(vertices, vertex_colors, normals, texcoords, face_records,
				   materials, object_name, preserve_vertex_order=False):
	"""Build one Mesh for an OBJ object/material partition with local indices."""
	any_uv = any(index is not None for record in face_records for index in record[1])
	if any_uv and any(index is None for record in face_records for index in record[1]):
		raise ValueError("OBJ partial texture indices are unsupported; specify UVs for every face corner or none")
	any_normals = any(index is not None for record in face_records for index in record[2])
	if any_normals and any(index is None for record in face_records for index in record[2]):
		raise ValueError("OBJ partial normal indices are unsupported; specify normals for every face corner or none")

	# Vertex normals have vertex indexing in Mesh. Duplicate source vertices when
	# independent OBJ normal indices require distinct per-corner values.
	vertex_map = {}
	vertex_sources = []
	normal_sources = []
	local_source_faces = []
	local_uv_faces = []
	uv_map = {}
	local_uvs = []
	identity_normal_table = (not any_normals or (
		len(normals) == len(vertices) and all(
		normal_index == vertex_index
		for polygon, _uv, normal_row, _material in face_records
		for vertex_index, normal_index in zip(polygon, normal_row))))
	if preserve_vertex_order and identity_normal_table:
		vertex_sources.extend(range(len(vertices)))
		normal_sources.extend(range(len(vertices)) if any_normals else ())
		for vertex_index in range(len(vertices)):
			vertex_map[(vertex_index, vertex_index if any_normals else None)] = vertex_index
	for polygon, uv_row, normal_row, _material in face_records:
		local_face = []
		local_uv_face = []
		for corner, source_vertex in enumerate(polygon):
			normal_index = normal_row[corner] if any_normals else None
			key = (source_vertex, normal_index)
			if key not in vertex_map:
				vertex_map[key] = len(vertex_sources)
				vertex_sources.append(source_vertex)
				normal_sources.append(normal_index)
			local_face.append(vertex_map[key])
			if any_uv:
				source_uv = uv_row[corner]
				if source_uv not in uv_map:
					uv_map[source_uv] = len(local_uvs)
					local_uvs.append(texcoords[source_uv])
				local_uv_face.append(uv_map[source_uv])
		local_source_faces.append(local_face)
		if any_uv:
			local_uv_faces.append(local_uv_face)

	mesh = Mesh()
	mesh.m_vertices = np.asarray(vertices, dtype=np.float32)[vertex_sources]
	expanded_local_faces = _expand_obj_polygons(local_source_faces)
	if any(len(face) == 4 for face in expanded_local_faces):
		mesh.setPolygons(expanded_local_faces)
	else:
		mesh.m_faces = np.asarray(expanded_local_faces, dtype=np.uint32).reshape(-1, 3)
	if vertex_colors and all(color is not None for color in vertex_colors):
		mesh.m_vcolors = np.asarray(vertex_colors, dtype=np.uint8)[vertex_sources]
	if any_normals:
		mesh.m_vnormals = np.asarray(normals, dtype=np.float32)[normal_sources]
	else:
		mesh.calcVN()
	if any_uv:
		mesh.m_tcoords = np.asarray(local_uvs, dtype=np.float32).reshape(-1, 2)
		triangle_uvs = []
		for face_uv in local_uv_faces:
			triangle_uvs.extend(mesh.triangulate(face_uv))
		mesh.m_tindices = np.asarray(triangle_uvs, dtype=np.uint32).reshape(-1, 3)
	material_names = {record[3] for record in face_records}
	material_name = next(iter(material_names)) if material_names else ''
	material = materials.get(material_name)
	if material is not None:
		copy = Mesh.Material()
		copy.ambient = list(material.ambient)
		copy.diffuse = list(material.diffuse)
		copy.specular = list(material.specular)
		copy.alpha = float(material.alpha)
		copy.shinines = float(material.shinines)
		copy.dTexFileName = material.dTexFileName
		copy.dTexImage = material.dTexImage.copy() if material.dTexImage is not None else None
		mesh.materials = {material_name: copy}
		mesh.currentMaterial = material_name
	else:
		mesh.materials = {'': Mesh.Material()}
		mesh.currentMaterial = ''
	mesh.label = object_name
	return mesh


def _load_obj_data(path, progress_cb=None, status_cb=None, is_running=None):
	def resolve_index(token, length, field):
		index = int(token)
		if index == 0:
			raise ValueError(f"OBJ {field} index 0 is invalid")
		index = index - 1 if index > 0 else length + index
		if index < 0 or index >= length:
			raise ValueError(f"OBJ {field} index {token} is out of range")
		return index

	if status_cb is not None:
		status_cb("Wczytywanie pliku .obj")

	total_lines = max(ParserOBJ.count_lines(path), 1)
	step = max(float(total_lines) / 100.0, 1.0)

	with open(path, 'r', encoding='utf-8', errors='replace') as objFile:
		mesh = Mesh()

		vces = []
		vnorms = []
		vcols = []
		tcrds = []
		face_records = []
		object_name = os.path.basename(path)

		count = 0
		nxtcnt = step
		last_pct = -1
		for line in objFile:
			if is_running is not None and not is_running():
				return None

			count += 1
			if count >= nxtcnt:
				pct = min(int(count / total_lines * 100), 100)
				if progress_cb is not None and pct != last_pct:
					last_pct = pct
					progress_cb(pct)
				nxtcnt += step

			split = line.partition('#')[0].split()

			if not len(split):
				continue
			elif split[0][0] == '#':
				continue
			elif split[0] == "v":
				if len(split) < 4:
					raise ValueError("OBJ vertex requires three coordinates")
				if len(split) >= 4:
					x, y, z = map(float, split[1:4])
					vces.append([x, y, z])
					if len(split) >= 7:
						channels = list(map(float, split[4:8] if len(split) >= 8 else split[4:7]))
						if not np.isfinite(channels).all():
							raise ValueError("OBJ contains non-finite vertex colors")
						if max(channels) <= 1.0:
							channels = [value * 255.0 for value in channels]
						if len(channels) == 3:
							channels.append(255.0)
						vcols.append([int(np.clip(round(value), 0, 255)) for value in channels])
					else:
						vcols.append(None)
			elif split[0] == "vt":
				if len(split) < 3:
					raise ValueError("OBJ texture coordinate requires at least two values")
				s, t = map(float, split[1:3])
				if not np.isfinite((s, t)).all():
					raise ValueError("OBJ contains non-finite texture coordinates")
				tcrds.append([s, t])
			elif split[0] == "vn":
				if len(split) < 4:
					raise ValueError("OBJ normal requires three values")
				x, y, z = map(float, split[1:4])
				if not np.isfinite((x, y, z)).all():
					raise ValueError("OBJ contains non-finite normals")
				vnorms.append([x, y, z])
			elif split[0] == "f":
				if len(split) < 4:
					raise ValueError("OBJ face must contain at least three corners")

				vertex_row, tex_row, normal_row = [], [], []
				for part in split[1:]:
					fields = part.split('/')
					if len(fields) > 3 or not fields[0]:
						raise ValueError(f"Malformed OBJ face token: {part}")
					vertex_row.append(resolve_index(fields[0], len(vces), 'vertex'))
					tex_row.append(resolve_index(fields[1], len(tcrds), 'texture') if len(fields) > 1 and fields[1] else None)
					if len(fields) > 2 and fields[2]:
						normal_row.append(resolve_index(fields[2], len(vnorms), 'normal'))
					else:
						normal_row.append(None)
				face_records.append((vertex_row, tex_row, normal_row, mesh.currentMaterial, object_name))
			elif split[0] == 'mtllib':
				_ensure_running(is_running)
				for material_file in shlex.split(line.partition('#')[0])[1:]:
					if not ParserOBJ.parseMtlFile(mesh, material_file, os.path.dirname(path)):
						raise ValueError(f"OBJ material library not found: {material_file}")
			elif split[0] == 'usemtl':
				_ensure_running(is_running)
				material_name = ' '.join(split[1:])
				if material_name not in mesh.materials:
					raise ValueError(f"OBJ references unknown material: {material_name}")
				mesh.currentMaterial = material_name
				mesh.materials[mesh.currentMaterial].dTexture = None
			elif split[0] in ('o', 'g'):
				object_name = ' '.join(split[1:]) or os.path.basename(path)
			elif split[0] in ('s', 'p', 'l'):
				continue
			else:
				print(split)
				continue

	print("dodaje wierzcholki " + str(len(vces)))
	_ensure_running(is_running)
	vertices = np.array(vces, dtype=np.float32)
	if not np.isfinite(vertices).all():
		raise ValueError("OBJ contains non-finite vertex coordinates")
	mesh.m_vertices = vertices

	if any(color is not None for color in vcols) and any(color is None for color in vcols):
		raise ValueError("OBJ vertex colors are only supported when specified for every vertex")
	if not face_records:
		pc = PointCloud()
		pc.label = os.path.basename(path)
		pc.m_vertices = vertices
		if vcols and all(color is not None for color in vcols):
			pc.m_vcolors = np.array(vcols, dtype=np.ubyte)
		if len(vnorms) == len(vces):
			pc.m_vnormals = np.asarray(vnorms, dtype=np.float32)
		if progress_cb is not None:
			progress_cb(100)
		return pc

	groups = {}
	for record in face_records:
		groups.setdefault((record[4], record[3]), []).append(record[:4])
	result_meshes = []
	for (obj_name, _material_name), records in groups.items():
		_ensure_running(is_running)
		result_meshes.append(_make_obj_mesh(
			vertices, vcols, vnorms, tcrds, records, mesh.materials, obj_name,
			preserve_vertex_order=len(groups) == 1))
	if len(result_meshes) == 1:
		result = result_meshes[0]
		result.label = os.path.basename(path)
	else:
		from .. import Transform
		result = Transform()
		result.label = os.path.basename(path)
		for child in result_meshes:
			result.addChild(child)

	if progress_cb is not None:
		progress_cb(100)
	return result


class OBJLoaderWorker(QObject):
	progressChanged = pyqtSignal(int)
	statusChanged = pyqtSignal(str)
	loadingFinished = pyqtSignal(object)
	errorOccurred = pyqtSignal(str)

	def __init__(self, path):
		super().__init__()
		self.path = path
		self._is_running = True

	def stop(self):
		self._is_running = False

	def load_obj(self):
		try:
			obj = _load_obj_data(
				self.path,
				progress_cb=self.progressChanged.emit,
				status_cb=self.statusChanged.emit,
				is_running=lambda: self._is_running,
			)
			if obj is not None and self._is_running:
				obj.label = os.path.basename(self.path)
				self.loadingFinished.emit(obj)
			elif not self._is_running:
				self.errorOccurred.emit("Przerwano")
		except _OBJLoadCancelled:
			self.errorOccurred.emit("Przerwano")
		except Exception as e:
			import traceback
			traceback.print_exc()
			self.errorOccurred.emit(str(e))


class ParserOBJ(ThreadedParser):
	descr = 'OBJ files'
	load_exts = ['.obj']
	save_exts = ['.obj']

	def __init__(self, path):
		super().__init__(path, OBJLoaderWorker(path), 'load_obj', "Wczytywanie pliku OBJ")

	@classmethod
	def is_not_static(cls):
		return True

	@staticmethod
	def _iter_exportable_nodes(node):
		if node is None:
			return
		if isinstance(node, Mesh):
			yield node
		elif isinstance(node, PointCloud):
			yield node
		for child in node.children():
			yield from ParserOBJ._iter_exportable_nodes(child)

	@staticmethod
	def _transform_vertices(vertices, matrix):
		if len(vertices) == 0:
			return np.empty((0, 3), dtype=np.float32)
		verts = np.asarray(vertices, dtype=np.float64)
		verts_h = np.hstack([verts, np.ones((len(verts), 1), dtype=np.float64)])
		transformed = (verts_h @ np.asarray(matrix, dtype=np.float64).T)[:, :3]
		if not np.isfinite(transformed).all():
			raise ValueError("OBJ world transformation produced non-finite vertices")
		return transformed.astype(np.float32)

	@staticmethod
	def _transform_normals(normals, matrix):
		if len(normals) == 0:
			return np.empty((0, 3), dtype=np.float32)
		linear = np.asarray(matrix, dtype=np.float64)[:3, :3]
		try:
			normals_t = np.asarray(normals, dtype=np.float64) @ np.linalg.inv(linear)
		except np.linalg.LinAlgError:
			normals_t = np.asarray(normals, dtype=np.float64)
		norms = np.linalg.norm(normals_t, axis=1, keepdims=True)
		norms[norms == 0] = 1.0
		return (normals_t / norms).astype(np.float32)

	@staticmethod
	def _sanitize_name(text, fallback):
		value = str(text).replace('\n', ' ').strip()
		value = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in value)
		return value or fallback

	@staticmethod
	def _texture_export_plan(material, export_name, used_texture_names):
		texture_image = getattr(material, 'dTexImage', None)
		texture_path = getattr(material, 'dTexFileName', '')
		image_is_valid = texture_image is not None and not texture_image.isNull()
		if image_is_valid:
			base_name = os.path.basename(texture_path) if texture_path else f"{export_name}.png"
		elif texture_path and os.path.isfile(os.path.normpath(texture_path)):
			base_name = os.path.basename(os.path.normpath(texture_path))
		else:
			return None, None, False
		base_name = os.path.basename(base_name) or 'texture.png'
		name, ext = os.path.splitext(base_name)
		if not ext:
			ext = '.png'
		candidate = f"{name}{ext}"
		counter = 1
		while candidate.lower() in used_texture_names:
			candidate = f"{name}_{counter}{ext}"
			counter += 1
		used_texture_names.add(candidate.lower())
		return candidate, texture_path, image_is_valid

	@staticmethod
	def _material_export_plan(node, used_texture_names):
		if not isinstance(node, Mesh):
			return None

		material_name = getattr(node, 'currentMaterial', '') or ''
		material = node.materials.get(material_name)
		if material is None:
			return None

		export_name = ParserOBJ._sanitize_name(
			f"{getattr(node, 'label', 'mesh')}_{material_name or 'material'}",
			"material"
		)
		return {
			'node': node,
			'name': export_name,
			'ambient': list(material.ambient),
			'diffuse': list(material.diffuse),
			'specular': list(material.specular),
			'alpha': float(material.alpha),
			'shininess': float(material.shinines),
			'texture': None,
			'texture_path': getattr(material, 'dTexFileName', ''),
			'texture_image': getattr(material, 'dTexImage', None),
			'texture_name': ParserOBJ._texture_export_plan(
				material, export_name, used_texture_names)[0],
			'texture_generated': bool(
				getattr(material, 'dTexImage', None) is not None
				and not material.dTexImage.isNull()),
		}

	@classmethod
	def _material_export_plans(cls, nodes):
		used_texture_names = set()
		materials = []
		for node in nodes:
			plan = cls._material_export_plan(node, used_texture_names)
			if plan is None:
				continue
			base_name = plan['name']
			unique_name = base_name
			counter = 1
			existing_names = {material['name'] for material in materials}
			while unique_name in existing_names:
				unique_name = f"{base_name}_{counter}"
				counter += 1
			plan['name'] = unique_name
			materials.append(plan)
		return materials

	@classmethod
	def get_output_paths(cls, obj, path):
		nodes = list(cls._iter_exportable_nodes(obj))
		if not nodes:
			return None
		obj_path = os.path.abspath(os.fspath(path))
		obj_dir = os.path.dirname(obj_path)
		obj_base_name = os.path.splitext(os.path.basename(obj_path))[0]
		mtl_path = os.path.join(obj_dir, obj_base_name + '.mtl')
		materials = cls._material_export_plans(nodes)
		outputs = [obj_path]
		if materials:
			outputs.append(mtl_path)
		for material in materials:
			texture_name = material['texture_name']
			if not texture_name:
				continue
			texture_path = os.path.join(obj_dir, texture_name)
			source_path = material['texture_path']
			is_in_place_copy = (not material['texture_generated'] and source_path
				and os.path.normcase(os.path.abspath(os.path.normpath(source_path)))
				== os.path.normcase(os.path.abspath(texture_path)))
			if not is_in_place_copy:
				outputs.append(texture_path)
		if len({os.path.normcase(os.path.abspath(target)) for target in outputs}) != len(outputs):
			return None
		return tuple(outputs)

	@classmethod
	def get_representation_paths(cls, obj, path):
		return cls._inspect_representation_paths(obj, path)[0]

	@classmethod
	def is_representation_complete(cls, obj, path):
		"""Report whether the OBJ loader's referenced dependencies are readable."""
		return cls._inspect_representation_paths(obj, path)[1]

	@classmethod
	def _inspect_representation_paths(cls, obj, path):
		from PyQt5.QtGui import QImage

		obj_path = os.path.abspath(os.fspath(path))
		paths = [obj_path]
		textures = []
		if not os.path.isfile(obj_path):
			return tuple(paths), False
		try:
			with open(obj_path, 'r', encoding='utf-8', errors='replace') as source:
				mtl_files = []
				for line in source:
					# Large OBJ files mostly contain vertex and face records. Avoid
					# shell-tokenizing every line when only material references matter.
					candidate = line.lstrip()
					if (candidate.startswith('mtllib') and len(candidate) > 6
							and candidate[6].isspace()):
						directive = shlex.split(candidate.partition('#')[0])
						mtl_files.extend(directive[1:])
		except (OSError, ValueError, TypeError):
			return tuple(paths), False
		complete = True
		for mtl_file in mtl_files:
			mtl_path = os.path.abspath(os.path.join(os.path.dirname(obj_path), mtl_file))
			paths.append(mtl_path)
			try:
				with open(mtl_path, 'r', encoding='utf-8', errors='replace') as mtl:
					for line in mtl:
						split = line.partition('#')[0].split()
						if split and split[0] == 'map_Kd':
							texture = ' '.join(split[1:])
							texture_path = os.path.abspath(os.path.join(os.path.dirname(mtl_path), texture))
							paths.append(texture_path)
							textures.append(texture_path)
			except (OSError, ValueError, TypeError):
				complete = False
		for dependency in paths[1:]:
			if not os.path.isfile(dependency):
				complete = False
		for texture in textures:
			if QImage(texture).isNull():
				complete = False
		return tuple(dict.fromkeys(paths)), complete

	@staticmethod
	def _write_mtl_file(mtl_path, materials):
		with open(mtl_path, 'w', encoding='utf-8', newline='\n') as mtl_file:
			mtl_file.write("# .mtl file created with pyDpVision\n\n")
			for material in materials:
				mtl_file.write(f"newmtl {material['name']}\n")
				mtl_file.write(f"Ka {material['ambient'][0]:.6f} {material['ambient'][1]:.6f} {material['ambient'][2]:.6f}\n")
				mtl_file.write(f"Kd {material['diffuse'][0]:.6f} {material['diffuse'][1]:.6f} {material['diffuse'][2]:.6f}\n")
				mtl_file.write(f"Ks {material['specular'][0]:.6f} {material['specular'][1]:.6f} {material['specular'][2]:.6f}\n")
				mtl_file.write(f"d {material['alpha']:.6f}\n")
				mtl_file.write("illum 2\n")
				mtl_file.write(f"Ns {material['shininess']:.6f}\n")
				if material['texture']:
					mtl_file.write(f"map_Kd {material['texture']}\n")
				mtl_file.write("\n")

	@classmethod
	def canSaveObject(cls, obj):
		return any(True for _ in cls._iter_exportable_nodes(obj))

	@classmethod
	def supports_save_progress(cls):
		return True
	
	@staticmethod	
	def parseMtlFile(mesh, path, dirname=""):
		if not os.path.isabs(path):
			path = os.path.join(dirname, path)
		if not os.path.isfile(path):
			print('Plik MTL nie istnieje')
			return False
		
		mtlFile = open(path, 'r', encoding='utf-8', errors='replace')
		
		if not mtlFile.closed:
			currentmtl  = ''
			for line in mtlFile:
				split = line.partition('#')[0].split()
				
				#if blank line, skip
				if not len(split):
					continue
				elif split[0][0] == '#':
					continue
				elif split[0] == "newmtl":
					currentmtl = ' '.join(split[1:])
					mesh.materials[currentmtl] = Mesh.Material()
				elif split[0] == "Ka":
					r, g, b = map(float, split[1:4])
					mesh.materials[currentmtl].ambient = [r, g, b]
				elif split[0] == "Kd":
					r, g, b = map(float, split[1:4])
					mesh.materials[currentmtl].diffuse = [r, g, b]
				elif split[0] == "Ks":
					r, g, b = map(float, split[1:4])
					mesh.materials[currentmtl].specular = [r, g, b]
				elif split[0] == "d":
					mesh.materials[currentmtl].alpha = float(split[1])
				elif split[0] == "Tr":
					mesh.materials[currentmtl].alpha = 1 - float(split[1])
				elif split[0] == "illum":
					# Preserve legacy pyDpVision files that wrote shininess in this field.
					mesh.materials[currentmtl].shinines = float(split[1])
				elif split[0] == "Ns":
					mesh.materials[currentmtl].shinines = float(split[1])
				elif split[0] == "map_Ka":
					pass
				elif split[0] == "map_Kd":
					texture_path = ' '.join(split[1:])
					full_texture_path = texture_path if os.path.isabs(texture_path) else os.path.join(os.path.dirname(path), texture_path)
					mesh.materials[currentmtl].dTexFileName = full_texture_path
					image = QImage(full_texture_path) if os.path.isfile(full_texture_path) else None
					mesh.materials[currentmtl].dTexImage = image if image is not None and not image.isNull() else None
				elif split[0] == "map_Ks":
					pass
				else:
					print(split)
					continue

			mtlFile.close()
			return True

	@staticmethod	
	def count_lines(path):
		with open(path, 'r', encoding='utf-8', errors='replace') as file:
			return sum(1 for _ in file)

	def _error_prefix(self):
		return "Blad wczytywania OBJ"

	@staticmethod	
	def load( path ):
		try:
			obj = _load_obj_data(path)
			if obj is not None:
				obj.label = os.path.basename(path)
			return obj
		except Exception as e:
			print(f"Blad wczytywania OBJ: {e}")
			return None
	
	@staticmethod	
	def save( obj, path, progress_cb=None, status_cb=None ):
		nodes = list(ParserOBJ._iter_exportable_nodes(obj))
		for node in nodes:
			vertices = np.asarray(node.m_vertices)
			if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
				raise ValueError("OBJ export requires finite (N,3) vertex coordinates")
			if isinstance(node, Mesh):
				if len(node.m_faces) and node.currentMaterial not in node.materials:
					raise ValueError("OBJ mesh active material is missing")
				faces = np.asarray(node.m_faces)
				if faces.ndim != 2 or faces.shape[1] != 3 or (faces.size and (int(faces.min()) < 0 or int(faces.max()) >= len(vertices))):
					raise ValueError("OBJ mesh triangle indices are invalid")
				if node.m_tindices.size and (node.m_tindices.shape != faces.shape or int(node.m_tindices.min()) < 0 or int(node.m_tindices.max()) >= len(node.m_tcoords)):
					raise ValueError("OBJ texture index array is invalid")
				if node.m_tcoords.size and node.m_tindices.shape != faces.shape:
					raise ValueError("OBJ texture coordinates have no complete corner-index mapping")
				if node.m_vcolors.size and (node.m_vcolors.ndim != 2 or node.m_vcolors.shape[1] not in (3, 4) or len(node.m_vcolors) != len(vertices)):
					raise ValueError("OBJ vertex color array is invalid")
				if node.m_vnormals.size and (node.m_vnormals.shape != vertices.shape or not np.isfinite(node.m_vnormals).all()):
					raise ValueError("OBJ vertex normals are invalid")
				if node.m_tcoords.size and (node.m_tcoords.ndim != 2 or node.m_tcoords.shape[1] != 2 or not np.isfinite(node.m_tcoords).all()):
					raise ValueError("OBJ texture coordinates are invalid")
		if not nodes:
			print("ParserOBJ.save: brak siatek lub chmur punktow do zapisu")
			return False

		try:
			if status_cb:
				status_cb("PrzygotowujÄ™ materiaĹ‚y OBJ...")
			if progress_cb:
				progress_cb(5)
			obj_dir = os.path.dirname(os.path.abspath(path)) or os.getcwd()
			obj_base_name = os.path.splitext(os.path.basename(path))[0]
			mtl_name = obj_base_name + '.mtl'
			mtl_path = os.path.join(obj_dir, mtl_name)
			materials = ParserOBJ._material_export_plans(nodes)
			node_material_names = {}

			total_nodes = max(len(nodes), 1)
			for node_idx, node in enumerate(nodes, start=1):
				material_export = None
				if isinstance(node, Mesh):
					material_export = next((item for item in materials if item['node'] is node), None)
				if material_export is not None:
					texture_name = material_export['texture_name']
					texture_path = material_export['texture_path']
					texture_image = material_export['texture_image']
					if texture_name:
						destination = os.path.join(obj_dir, texture_name)
						if material_export['texture_generated']:
							if not texture_image.save(destination):
								raise OSError(f"Failed to write required OBJ texture: {destination}")
							material_export['texture'] = texture_name
						else:
							source = os.path.normpath(texture_path)
							if (os.path.normcase(os.path.abspath(source))
										== os.path.normcase(os.path.abspath(destination))):
								material_export['texture'] = texture_name
							else:
								shutil.copy2(source, destination)
								material_export['texture'] = texture_name
					node_material_names[id(node)] = material_export['name']
				if progress_cb:
					progress_cb(5 + int(node_idx / total_nodes * 15))

			with open(path, 'w', encoding='utf-8', newline='\n') as obj_file:
				if status_cb:
					status_cb("ZapisujÄ™ geometriÄ™ OBJ...")
				obj_file.write("# .obj file created with pyDpVision\n\n")
				if len(materials):
					obj_file.write(f"mtllib {mtl_name}\n\n")

				vertex_offset = 1
				texcoord_offset = 1
				normal_offset = 1

				for idx, node in enumerate(nodes, start=1):
					matrix = np.asarray(node.getGlobalTransformation(), dtype=np.float64)
					vertices = ParserOBJ._transform_vertices(node.m_vertices, matrix)
					if len(vertices) == 0:
						if progress_cb:
							progress_cb(20 + int(idx / total_nodes * 70))
						continue

					label = getattr(node, 'label', f'object_{idx}')
					safe_label = ParserOBJ._sanitize_name(label, f'object_{idx}')
					obj_file.write(f"o {safe_label}\n")

					has_colors = getattr(node, 'm_vcolors', np.empty((0, 4))).shape[0] == len(vertices)
					if has_colors:
						colors = np.asarray(node.m_vcolors, dtype=np.float32)
						if colors.shape[1] == 3:
							colors = np.column_stack((colors, np.full(len(colors), 255.0)))
						colors /= 255.0
					for i, pt in enumerate(vertices):
						if has_colors:
							r, g, b, a = colors[i]
							obj_file.write(f"v {pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} {r:.6f} {g:.6f} {b:.6f} {a:.6f}\n")
						else:
							obj_file.write(f"v {pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")

					has_normals = getattr(node, 'm_vnormals', np.empty((0, 3))).shape[0] == len(vertices)
					if has_normals:
						normals = ParserOBJ._transform_normals(node.m_vnormals, matrix)
						for vn in normals:
							obj_file.write(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")

					has_texcoords = (
						isinstance(node, Mesh)
						and getattr(node, 'm_tcoords', np.empty((0, 2))).shape[0] > 0
						and getattr(node, 'm_tindices', np.empty((0, 3))).shape == getattr(node, 'm_faces', np.empty((0, 3))).shape
					)
					if has_texcoords:
						texcoords = np.asarray(node.m_tcoords, dtype=np.float32)
						for vt in texcoords:
							obj_file.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")

					if isinstance(node, Mesh) and len(node.m_faces):
						if len(node.m_fcolors):
							raise ValueError("OBJ cannot represent Mesh per-triangle face colors")
						material_name = node_material_names.get(id(node))
						if material_name:
							obj_file.write(f"usemtl {material_name}\n")
						source_faces = node.getPolygons() if node.hasPolygonTopology() else tuple(node.m_faces)
						texture_faces = None
						if has_texcoords:
							if node.hasPolygonTopology():
								texture_faces = []
								cursor = 0
								for poly in source_faces:
									count = len(poly) - 2
									tri_uv = np.asarray(node.m_tindices[cursor:cursor + count], dtype=np.int64)
									if count == 2 and (tri_uv[0, 0] != tri_uv[1, 0] or tri_uv[0, 2] != tri_uv[1, 1]):
										raise ValueError("OBJ quad UV corners conflict with the fixed 0-2 fan")
									texture_faces.append([tri_uv[0, 0], tri_uv[0, 1], tri_uv[0, 2]] + ([tri_uv[1, 2]] if count == 2 else []))
									cursor += count
							else:
								texture_faces = np.asarray(node.m_tindices, dtype=np.int64)
						for i, poly in enumerate(source_faces):
							face = np.asarray(poly, dtype=np.int64) + vertex_offset
							tface = (np.asarray(texture_faces[i], dtype=np.int64) + texcoord_offset) if texture_faces is not None else None
							corners = []
							for j, vertex_index in enumerate(face):
								normal_index = int(vertex_index - vertex_offset + normal_offset) if has_normals else None
								tex_index = int(tface[j]) if tface is not None else None
								if tex_index is not None and normal_index is not None:
									corners.append(f"{vertex_index}/{tex_index}/{normal_index}")
								elif tex_index is not None:
									corners.append(f"{vertex_index}/{tex_index}")
								elif normal_index is not None:
									corners.append(f"{vertex_index}//{normal_index}")
								else:
									corners.append(str(int(vertex_index)))
							obj_file.write("f " + " ".join(corners) + "\n")
					else:
						for point_idx in range(vertex_offset, vertex_offset + len(vertices)):
							obj_file.write(f"p {point_idx}\n")

					obj_file.write("\n")
					vertex_offset += len(vertices)
					if has_texcoords:
						texcoord_offset += len(node.m_tcoords)
					if has_normals:
						normal_offset += len(vertices)
					if progress_cb:
						progress_cb(20 + int(idx / total_nodes * 70))

			if len(materials):
				if status_cb:
					status_cb("ZapisujÄ™ plik MTL...")
				ParserOBJ._write_mtl_file(mtl_path, materials)

			if progress_cb:
				progress_cb(100)
			return True
		except Exception as e:
			print(f"ParserOBJ.save: blad zapisu OBJ: {e}")
			return False
	
	@staticmethod	
	def inPlugin():
		return False

ParserOBJ.regParser()
