# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 12:58:12 2023

@author: pojdulos
"""
from .. import (
    Parser,
    AnnotationElipsoide, AnnotationPath, AnnotationPlane, AnnotationPoint, AnnotationSphere, AnnotationTriangle,
    BaseObject, DHJoint, Image, Object, Transform, Motion,
    BinaryVolume, Mesh, PointCloud, Volumetric,
)

import os
import math
import tempfile
import contextvars
import shlex
from contextlib import contextmanager
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
import re
import numpy as np
from pathlib import Path


_ATMDL_NUMBER = re.compile(
	r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?\Z"
)
_ATMDL_SEPARATORS = re.compile(r"[,;\s]+")
_ATMDL_MAX_FRAMESET_COUNT = 10000


class _ATMDLParseError(ValueError):
	"""Raised when an ATMDL value is lexically or semantically invalid."""


def _atmdl_numbers(text, expected_count=None):
	"""Parse a separator-delimited numeric list and enforce finite values."""
	if text is None:
		raise _ATMDLParseError("missing numeric value")
	text = text.strip()
	if not text:
		values = []
	else:
		if text[0] in ",;" or text[-1] in ",;":
			raise _ATMDLParseError("numeric list has a leading or trailing separator")
		tokens = _ATMDL_SEPARATORS.split(text)
		values = []
		for token in tokens:
			if not _ATMDL_NUMBER.fullmatch(token):
				raise _ATMDLParseError(f"invalid numeric token: {token!r}")
			value = float(token)
			if not math.isfinite(value):
				raise _ATMDLParseError(f"non-finite numeric value: {token!r}")
			values.append(value)
	if expected_count is not None and len(values) != expected_count:
		raise _ATMDLParseError(
			f"expected {expected_count} numeric values, got {len(values)}"
		)
	return values


def _atmdl_scalar(text):
	"""Parse one finite scalar with the ATMDL numeric grammar."""
	values = _atmdl_numbers(text, expected_count=1)
	return values[0]


def _atmdl_set_matrix(transform, text):
	"""Set a row-major affine matrix after strict finite/count validation."""
	values = _atmdl_numbers(text, expected_count=16)
	transform.fromNumPy(np.asarray(values, dtype=np.float64).reshape((4, 4)))
	_atmdl_check_matrix(transform.matrix, "transformation matrix")


def _atmdl_check_matrix(matrix, description="transformation"):
	"""Reject overflowed intermediate transformation state."""
	if not np.isfinite(np.asarray(matrix, dtype=np.float64)).all():
		raise _ATMDLParseError(f"{description} contains non-finite values")


def _atmdl_compose(left, right, description="transformation"):
	"""Multiply transformation matrices and validate the computed result."""
	with np.errstate(over="ignore", invalid="ignore"):
		result = np.asarray(left, dtype=np.float64) @ np.asarray(right, dtype=np.float64)
	_atmdl_check_matrix(result, description)
	return result


class ATMDLInclusionCycleError(Exception):
	"""Raised when an ATMDL/DPW document is already active in this load."""


class _ATMDLDocumentContext:
	"""Mutable definitions and immutable path history for one document parse."""

	def __init__(self, path, identity, chain, paths, definitions):
		self.path = path
		self.identity = identity
		self.chain = chain
		self.paths = paths
		self.definitions = definitions


_active_atmdl_document = contextvars.ContextVar("active_atmdl_document", default=None)
_strict_atmdl_load = contextvars.ContextVar("strict_atmdl_load", default=False)


@contextmanager
def _atmdl_document(path):
	"""Enter one document scope with inherited definitions and cycle checks."""
	# Normalize before changing ContextVar state so conversion failures cannot
	# leave a partially initialized document context behind.
	document_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
	identity = os.path.normcase(os.path.realpath(document_path))
	parent = _active_atmdl_document.get()
	parent_chain = parent.chain if parent is not None else ()
	if identity in parent_chain:
		start = parent_chain.index(identity)
		cycle_paths = parent.paths[start:] + (document_path,)
		diagnostic = "ATMDL/DPW recursive inclusion: " + " -> ".join(cycle_paths)
		raise ATMDLInclusionCycleError(diagnostic)
	context = _ATMDLDocumentContext(
		document_path,
		identity,
		parent_chain + (identity,),
		(parent.paths if parent is not None else ()) + (document_path,),
		dict(parent.definitions) if parent is not None else {},
	)
	token = _active_atmdl_document.set(context)
	try:
		yield context
	finally:
		_active_atmdl_document.reset(token)

class ParserATMDL(Parser):
	is_scene_document_parser = True

	descr = 'ATMDL files'
	load_exts = ['.atmdl','.dpw']
	save_exts = ['.atmdl', '.dpw']
	# Retained as an import compatibility placeholder; parses use instance-local defs.
	defs = {}
	_object_readers = []

	@staticmethod
	def _open_text_stream(path):
		"""Otwiera plik ATMDL jawnie w UTF-8."""
		return open(path, 'r', encoding='utf-8', newline='')
	
	@staticmethod	
	def count_lines(path):
		with ParserATMDL._open_text_stream(path) as file:
			return sum(1 for _ in file)

	@staticmethod	
	def load( path ):
		return ParserATMDL().loadATMDL(path)

	@staticmethod
	def load_document(path, *, strict=False):
		"""Load authored document roots without introducing an import wrapper."""
		return ParserATMDL().load_document_roots(path, strict=strict)
	
	@staticmethod
	def save(obj, path, **kwargs):
		return WriterATMDL.save(obj, path, **kwargs)

	@classmethod
	def manages_saved_source_reference(cls):
		# The scene file references assets; it is not their geometry source.
		return True

	@classmethod
	def register_object_reader(cls, tokens, parse_fn):
		"""Rejestruje pluginowy parser obiektow dla zadanych slow kluczowych.

		Parameters
		----------
		tokens:
		    Pojedyncze slowo kluczowe lub iterowalna kolekcja aliasow.
		parse_fn:
		    Callable(parser_instance, stream, token) -> BaseObject | None.
		    Funkcja odpowiada za pelne sparsowanie swojego bloku, lacznie z
		    odczytem potomkow, jezeli dany typ ich wymaga.
		"""
		if isinstance(tokens, str):
			tokens = [tokens]
		normalized_tokens = tuple(str(token) for token in tokens if str(token).strip())
		if not normalized_tokens:
			raise ValueError("tokens cannot be empty")
		cls._object_readers.insert(0, (normalized_tokens, parse_fn))

	@classmethod
	def unregister_object_reader(cls, parse_fn):
		"""Usuwa wczesniej zarejestrowany pluginowy parser obiektow."""
		cls._object_readers[:] = [
			(tokens, fn) for tokens, fn in cls._object_readers if fn is not parse_fn
		]

	@classmethod
	def canSaveObject(cls, obj):
		return cls._can_save_tree(obj)

	@classmethod
	def _can_save_tree(cls, obj):
		if obj is None:
			return False
		if isinstance(obj, (list, tuple)):
			return bool(obj) and all(cls._can_save_tree(item) for item in obj)
		if not isinstance(obj, BaseObject):
			return False
		if not WriterATMDL.can_write_node(obj):
			return False
		return all(cls._can_save_tree(child) for child in obj.children())

	@staticmethod	
	def inPlugin():
		return False
	
	def __init__(self):
		self.atmdlFile = ''
		self.defs = {}

	def readChar(self, stream):
		return stream.read(1) or None
	
	def readWord(self, stream):
		znak = self.readChar(stream)
		while znak and znak.isspace():
			znak = self.readChar(stream)

		if znak is None:
			return None, None
			
		# jestem pewien, że znak nie jest None ani nie jest spacją
		# dlatego pętla wykona sie co najmniej raz
		slowo = '' 
		while znak and not znak.isspace():
			slowo = slowo + znak
			znak = self.readChar(stream)
			
		return slowo, znak
	
	def readLine(self, stream):
		return stream.readline() or None
	
	def skip_comments(self, stream):
		slowo, znak = self.readWord(stream)

		if slowo is None:
			return None
		
		while slowo.startswith('#'):
			komentarz = 'Komentarz: ' + slowo
			if znak:
				if znak not in ['\n','\r']:
					reszta_linii = self.readLine(stream) or ''
					komentarz += znak + reszta_linii
				else:
					komentarz += znak
				slowo, znak = self.readWord(stream)
				if slowo is None:
					return None
				print(komentarz)
			else:
				print(komentarz)
				return None
		return slowo
	
	def replaceKeysWithValues(self, txt):
		separator = "$#%#$" # Unikalny separator
		counter = 0
		tempMap = {}
		
		for key in self.defs.keys():
			tempKey = separator + str(counter) + separator
			counter = counter + 1
			txt = txt.replace(key, tempKey)
			tempMap[tempKey] = self.defs[key]
		
		for tempKey in tempMap.keys():
			txt = txt.replace(tempKey, tempMap[tempKey])
		
		return txt


	def parseType_string(self, stream):
		def readQuotedString(stream, slowo, znak):
			if slowo.endswith('"'):
				return slowo[1:-1]
			
			while znak:
				if znak in ['\n', '\r']:
					print("UWAGA: Napotkano koniec linii bez zamknięcia cudzysłowu")
					return slowo[1:]

				if znak == '"':
					print("Poprawnie domknięto cudzysłów")
					return slowo[1:]

				slowo = slowo + znak
				znak = self.readChar(stream) # None gdy koniec pliku

			if znak is None:
				print("Osiągnięto koniec pliku podczas parsowania ciągu")
				return slowo[1:]

		def readBracedString(stream, slowo, znak):
			if slowo.endswith('}'):
				return slowo[1:-1]
			
			while znak:
				if znak == '}':
					print("Poprawnie domknięto klamry")
					return slowo[1:]

				slowo = slowo + znak
				znak = self.readChar(stream) # None gdy koniec pliku

			if znak is None:
				print("Osiągnięto koniec pliku podczas parsowania ciągu")
				return slowo[1:]


		# slowo lub znak mogą przyjąć wartość None gdy koniec pliku
		slowo, znak = self.readWord(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania ciągu")
			return None

		if znak is None:
			print("Osiągnięto koniec pliku podczas parsowania ciągu")
			return self.replaceKeysWithValues(slowo)
		
		if slowo.startswith('"'):
			slowo = readQuotedString(stream, slowo, znak)
		elif slowo.startswith('{'):
			slowo = readBracedString(stream, slowo, znak)

		slowo = self.replaceKeysWithValues(slowo)
		return slowo

	def parseType_keywords(self, stream):
		"""Read historical semicolon strings and LibATMDL braced string sets."""
		start = stream.tell()
		char = self.readChar(stream)
		while char and char.isspace():
			char = self.readChar(stream)
		stream.seek(start)
		value = self.parseType_string(stream)
		if value is None:
			raise _ATMDLParseError("missing keywords value")
		if char == '{':
			try:
				return set(shlex.split(value))
			except ValueError as error:
				raise _ATMDLParseError(f"invalid braced keyword set: {error}") from error
		return {item for item in value.split(';') if item}
	
	def parseType_matrix(self, stream):
		"""Read a numeric list while leaving the next property token untouched.

		Bracketed lists accept mixed comma, semicolon and whitespace separators.
		Unbracketed lists are a single token, matching the historical C++ reader;
		whitespace therefore ends the list instead of ambiguously joining values.
		"""
		while True:
			char = self.readChar(stream)
			if not char or not char.isspace():
				break
		if not char:
			raise _ATMDLParseError("missing numeric list")

		if char == '[':
			characters = []
			while True:
				char = self.readChar(stream)
				if char is None:
					raise _ATMDLParseError("unterminated bracketed numeric list")
				if char == ']':
					break
				characters.append(char)
			text = ''.join(characters)
		else:
			characters = [char]
			while True:
				position = stream.tell()
				char = self.readChar(stream)
				if char is None:
					break
				if char.isspace():
					break
				if char == '}':
					stream.seek(position)
					break
				characters.append(char)
			text = ''.join(characters)

		values = _atmdl_numbers(text)
		if not values:
			raise _ATMDLParseError("numeric list cannot be empty for this property")
		return ','.join(format(value, '.17g') for value in values)

	def loadShellFile(self, filepath, mainFile, cleanIt=False):
		myPath = os.path.expanduser(os.fspath(filepath))
		if not os.path.isabs(myPath):
			myPath = os.path.join(os.path.dirname(os.path.abspath(mainFile)), myPath)
		myPath = os.path.normpath(myPath)
		if not os.path.exists(myPath):
			print(
				f"ATMDL: external shell reference not found relative to "
				f"'{os.path.abspath(mainFile)}': '{filepath}' (resolved to '{myPath}')"
			)
			if _strict_atmdl_load.get():
				raise _ATMDLParseError(f"required external geometry source is missing: {myPath}")
			return None

		result = Parser.load(myPath)
		return result #cleanIt?clean_model(result):result;

	def parseObject_shell(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'shell'")
			return None

		print("Rozpoczeto parsowanie obiektu 'shell'")

		if not slowo == '{':
			print("BŁĄD. Oczekiwano znaku { odczytano: "+ slowo)
			return None

		opis = {}
		kids = []

		while not slowo == '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'shell'")
				return None

			elif slowo == 'keywords':
				opis[slowo] = self.parseType_keywords(stream)
			elif slowo in [ 'label', 'descr', 'file' ]:
				result = self.parseType_string(stream)
				if result or (slowo == 'file' and _strict_atmdl_load.get()):
					opis[slowo] = result
			elif slowo == "}":
				print("Znaleziono klamre zamykajacą obiekt 'shell'")
			else:
				tmp = self.parseObject(stream, slowo)
				if not tmp is None:
					kids.append(tmp)
				else:
					print("BLAD. W czasie parsowania obiektu 'shell' znaleziono nierozpoznany symbol: "+ slowo)
					return None

		if _strict_atmdl_load.get() and 'file' in opis and not str(opis['file'] or '').strip():
			raise _ATMDLParseError("required external geometry source path is empty")

		obj = self.loadShellFile(opis["file"], self.atmdlFile) if 'file' in opis else None

		if obj is None:
			if _strict_atmdl_load.get() and 'file' in opis:
				raise _ATMDLParseError(f"failed to load required external geometry source: {opis['file']}")
			print("Creating generic object")
			obj = Object()

		if 'label' in opis:
			obj.label = opis["label"]
		if 'descr' in opis:
			obj.description = opis["descr"]
		if 'keywords' in opis:
			obj.keywords = opis['keywords']

		for kid in kids:
			self.add_kid(obj, kid)
			
		print(f"Zakonczono parsowanie obiektu 'shell'")
		return obj
	
	def parseObject_transformation(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'transformation'")
			return None

		elif slowo != "{":
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return None

		opis = {}
		kids = []

		frameTransformation = Transform()
		isTransformDefined = False
		rotationTransformation = Transform()
		translationTransformation = Transform()
		rot_xyz = [0.0, 0.0, 0.0]
		has_rotation = False
		has_translation = False
		has_euler = False

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'transformation'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykająca obiekt 'transformation'")
			elif slowo == 'keywords':
				opis[slowo] = self.parseType_keywords(stream)
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "matrix":
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=16)
				if tekst:
					opis["matrix"] = tekst
			elif slowo == "rotation":
				tR = self.parseProperty_rotation(stream)
				rotationTransformation.matrix = _atmdl_compose(
					tR.matrix, rotationTransformation.matrix, "composed rotation"
				)
				has_rotation = True
				isTransformDefined = True
			elif slowo == "translation":
				tT = self.parseProperty_translation(stream)
				translationTransformation.matrix = _atmdl_compose(
					tT.matrix, translationTransformation.matrix, "composed translation"
				)
				has_translation = True
				isTransformDefined = True
			elif slowo == "eulerangles":
				rot_xyz = _atmdl_numbers(self.parseType_matrix(stream), expected_count=3)
				has_euler = True
				isTransformDefined = True
			elif slowo in {"rot_x", "rot_y", "rot_z"}:
				axis_index = {"rot_x": 0, "rot_y": 1, "rot_z": 2}[slowo]
				rot_xyz[axis_index] = _atmdl_scalar(self.parseType_string(stream))
				has_euler = True
				isTransformDefined = True
			else:
				tmp = self.parseObject(stream, slowo)
				if tmp:
					kids.append(tmp)
				else:
					print(f"BŁĄD podczas przetwarzania słowa {slowo}")
					if _strict_atmdl_load.get():
						raise _ATMDLParseError(f"failed to parse transformation child: {slowo}")
					#return None


		obj = Transform()
		if obj is not None:
			if 'label' in opis:
				obj.label = opis["label"]
			
			if 'descr' in opis:
				obj.description = opis["descr"]
			if 'keywords' in opis:
				obj.keywords = opis['keywords']

			if 'matrix' in opis:
				_atmdl_set_matrix(frameTransformation, opis["matrix"])
				isTransformDefined = True
			else:
				if has_rotation:
					frameTransformation = rotationTransformation
				elif has_euler:
					# C++ rotateDeg multiplies X, then Y, then Z quaternions.
					for axis_index in (2, 1, 0):
						axis = [0.0, 0.0, 0.0]
						axis[axis_index] = 1.0
						frameTransformation.rotate(rot_xyz[axis_index], axis)
						_atmdl_check_matrix(frameTransformation.matrix, "Euler rotation")
				if has_translation:
					frameTransformation.matrix = _atmdl_compose(
						translationTransformation.matrix, frameTransformation.matrix
					)

			if isTransformDefined:
				obj.matrix = frameTransformation.matrix

			for kid in kids:
				self.add_kid(obj, kid)
			pending = [obj]
			while pending:
				node = pending.pop()
				if isinstance(node, Transform):
					with np.errstate(over="ignore", invalid="ignore"):
						global_matrix = node.getGlobalTransformation()
					_atmdl_check_matrix(global_matrix, "nested transformation")
				pending.extend(node.children())
		return obj

	def parseObject_point(self, stream):
		slowo = self.skip_comments(stream)
		if slowo != '{':
			return None
		opis = {}
		while True:
			slowo = self.skip_comments(stream)
			if slowo is None:
				return None
			if slowo == '}':
				break
			if slowo in {'label', 'descr'}:
				value = self.parseType_string(stream)
				if value:
					opis[slowo] = value
			elif slowo == 'coords':
				opis['coords'] = self.parseType_matrix(stream)
				_atmdl_numbers(opis['coords'], expected_count=3)
			elif slowo in {'vector', 'normal'}:
				opis['normal'] = self.parseType_matrix(stream)
				_atmdl_numbers(opis['normal'], expected_count=3)
			elif slowo == 'color':
				value, _ = self.readWord(stream)
				if value:
					opis['color'] = value if value.startswith('#') else '#' + value
			else:
				return None
		if 'coords' not in opis:
			raise _ATMDLParseError('point requires coords')
		coords = _atmdl_numbers(opis['coords'], expected_count=3)
		obj = AnnotationPoint()
		obj.setPoint(coords)
		if 'normal' in opis:
			obj.setVector(_atmdl_numbers(opis['normal'], expected_count=3))
		if 'color' in opis:
			obj.setColor(name=opis['color'])
		if 'label' in opis:
			obj.label = opis['label']
		if 'descr' in opis:
			obj.description = opis['descr']
		return obj
	def parseObject_sphere(self, stream):
		slowo = self.skip_comments(stream)
		if slowo != '{':
			return None
		opis = {}
		while True:
			slowo = self.skip_comments(stream)
			if slowo is None:
				return None
			if slowo == '}':
				break
			if slowo in {'label', 'descr'}:
				value = self.parseType_string(stream)
				if value:
					opis[slowo] = value
			elif slowo in {'coords', 'center'}:
				value = self.parseType_matrix(stream)
				_atmdl_numbers(value, expected_count=3)
				opis[slowo] = value
			elif slowo == 'radius':
				opis['radius'] = _atmdl_scalar(self.parseType_string(stream))
			elif slowo == 'color':
				value, _ = self.readWord(stream)
				if value:
					opis['color'] = value if value.startswith('#') else '#' + value
			else:
				return None
		coords_text = opis.get('center', opis.get('coords', '0,0,0'))
		coords = _atmdl_numbers(coords_text, expected_count=3)
		obj = AnnotationSphere()
		obj.position = coords
		obj.radius = opis.get('radius', 1.0)
		obj.m_lats = 32
		obj.m_longs = 32
		if 'color' in opis:
			obj.setColor(name=opis['color'])
		if 'label' in opis:
			obj.label = opis['label']
		if 'descr' in opis:
			obj.description = opis['descr']
		return obj
	def parseObject_elipsoide(self, stream):
		"""Parsuje adnotacje elipsoidy wraz z orientacja zadaną przez wektory osi."""
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'elipsoide'")
			return None

		if not slowo == '{':
			print("BŁĄD. Oczekiwano znaku { odczytano: " + slowo)
			return None

		opis = {}

		while not slowo == '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'elipsoide'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykającą obiekt 'elipsoide'")
			elif slowo in ['label', 'descr']:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo in {'coords', 'center', 'origin'}:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis['coords'] = tekst
			elif slowo in {'radii', 'radius', 'size'}:
				tekst = self.parseType_matrix(stream)
				values = _atmdl_numbers(tekst)
				if len(values) not in {1, 3}:
					raise _ATMDLParseError("ellipsoid radii require one or three values")
				if tekst:
					opis['radii'] = tekst
			elif slowo in {'axisX', 'axis_x', 'dirX', 'dir_x'}:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis['axis_x'] = tekst
			elif slowo in {'axisY', 'axis_y', 'dirY', 'dir_y'}:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis['axis_y'] = tekst
			elif slowo in {'axisZ', 'axis_z', 'dirZ', 'dir_z'}:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis['axis_z'] = tekst
			elif slowo == "radiusX":
				opis['radius_x'] = _atmdl_scalar(self.parseType_string(stream))
			elif slowo == "radiusY":
				opis['radius_y'] = _atmdl_scalar(self.parseType_string(stream))
			elif slowo == "radiusZ":
				opis['radius_z'] = _atmdl_scalar(self.parseType_string(stream))
			elif slowo == "color":
				value, _ = self.readWord(stream)
				if value:
					if value[0] != '#':
						value = '#' + value
					opis["color"] = value
			else:
				print("BLAD1. Nierozpoznany symbol " + slowo)
				return None

		coords = [0.0, 0.0, 0.0]
		if 'coords' in opis:
			coords = _atmdl_numbers(opis["coords"], expected_count=3)

		radii = [1.0, 1.0, 1.0]
		if 'radii' in opis:
			qRadii = _atmdl_numbers(opis['radii'])
			if len(qRadii) == 1:
				value = qRadii[0]
				radii = [value, value, value]
			elif len(qRadii) == 3:
				radii = qRadii
			else:
				raise _ATMDLParseError("ellipsoid radii require one or three values")

		if 'radius_x' in opis:
			radii[0] = _atmdl_scalar(opis['radius_x'])
		if 'radius_y' in opis:
			radii[1] = _atmdl_scalar(opis['radius_y'])
		if 'radius_z' in opis:
			radii[2] = _atmdl_scalar(opis['radius_z'])

		axis_x = [1.0, 0.0, 0.0]
		axis_y = [0.0, 1.0, 0.0]
		axis_z = [0.0, 0.0, 1.0]

		if 'axis_x' in opis:
			axis_x = _atmdl_numbers(opis['axis_x'], expected_count=3)
		if 'axis_y' in opis:
			axis_y = _atmdl_numbers(opis['axis_y'], expected_count=3)
		if 'axis_z' in opis:
			axis_z = _atmdl_numbers(opis['axis_z'], expected_count=3)

		obj = AnnotationElipsoide(position=coords, radii=radii, axis_x=axis_x, axis_y=axis_y, axis_z=axis_z)

		if obj:
			if 'color' in opis:
				obj.setColor(name=opis["color"])
			if 'label' in opis:
				obj.label = opis["label"]
			if 'descr' in opis:
				obj.description = opis["descr"]
			return obj
		return None
		
	def parseObject_triangle(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'triangle'")
			return None

		if not slowo == '{':
			print("BŁĄD. Oczekiwano znaku { odczytano: "+ slowo)
			return None

		opis = {}
		kids = []

		while not slowo == '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'triangle'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykającą obiekt 'triangle'")
			elif slowo in [ 'label', 'descr' ]:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo in {'coordsA', 'coordsB', 'coordsC' }:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "color":
				slowo, _ = self.readWord(stream)
				if slowo:
					if slowo[0] != '#':
						slowo = '#'+slowo
					opis["color"] = slowo
			else:
				print("BLAD1. Nierozpoznany symbol "+ slowo)
				return None

		if 'coordsA' in opis and 'coordsB' in opis and 'coordsC' in opis:
			vA = _atmdl_numbers(opis["coordsA"], expected_count=3)
			vB = _atmdl_numbers(opis["coordsB"], expected_count=3)
			vC = _atmdl_numbers(opis["coordsC"], expected_count=3)
		else:
			raise _ATMDLParseError("triangle requires coordsA, coordsB and coordsC")

		obj = AnnotationTriangle(pA=vA, pB=vB, pC=vC)
		if obj:
			if 'color' in opis:
				obj.setColor(name=opis["color"])
			if 'label' in opis:
				obj.label = opis["label"]
			if 'descr' in opis:
				obj.description = opis["descr"]
			return obj
		return None

	def parseObject_path(self, stream):
		"""Parsuje adnotacje sciezki zapisane jako sekwencja punktow."""
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiagnieto koniec pliku podczas parsowania obiektu 'path'")
			return None

		if slowo != '{':
			print("BLAD. Oczekiwano znaku { odczytano: " + slowo)
			return None

		opis = {}
		points = []

		while slowo != '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiagnieto koniec pliku podczas parsowania obiektu 'path'")
				return None
			elif slowo == "}":
				print("Znaleziono klamre zamykajaca obiekt 'path'")
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "point":
				tekst = self.parseType_matrix(stream)
				if tekst:
					points.append(_atmdl_numbers(tekst, expected_count=3))
			elif slowo == "width":
				value, _ = self.readWord(stream)
				if value:
					opis["width"] = value
			elif slowo == "color":
				value, _ = self.readWord(stream)
				if value:
					if value[0] != '#':
						value = '#' + value
					opis["color"] = value
			else:
				print("BLAD1. Nierozpoznany symbol " + slowo)
				return None

		obj = AnnotationPath(points=points)
		if obj:
			if 'width' in opis:
				obj.m_width = _atmdl_scalar(opis['width'])
			if 'color' in opis:
				obj.setColor(name=opis["color"])
			if 'label' in opis:
				obj.label = opis["label"]
			if 'descr' in opis:
				obj.description = opis["descr"]
			return obj
		return None

	def parseObject_plane(self, stream):
		"""Parsuje adnotacje plaszczyzny z centrum, normalna i rozmiarem."""
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiagnieto koniec pliku podczas parsowania obiektu 'plane'")
			return None

		if slowo != '{':
			print("BLAD. Oczekiwano znaku { odczytano: " + slowo)
			return None

		opis = {}

		while slowo != '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiagnieto koniec pliku podczas parsowania obiektu 'plane'")
				return None
			elif slowo == "}":
				print("Znaleziono klamre zamykajaca obiekt 'plane'")
			elif slowo == 'keywords':
				opis[slowo] = self.parseType_keywords(stream)
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo in {'center', 'coords', 'origin'}:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis['center'] = tekst
			elif slowo in {'normal', 'vector'}:
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=3)
				if tekst:
					opis['normal'] = tekst
			elif slowo == 'size':
				tekst = self.parseType_matrix(stream)
				if len(_atmdl_numbers(tekst)) not in {1, 2}:
					raise _ATMDLParseError("plane size requires one or two values")
				if tekst:
					opis['size'] = tekst
			elif slowo == "color":
				value, _ = self.readWord(stream)
				if value:
					if value[0] != '#':
						value = '#' + value
					opis["color"] = value
			else:
				print("BLAD1. Nierozpoznany symbol " + slowo)
				return None

		center = _atmdl_numbers(opis.get('center', '0,0,0'), expected_count=3)

		normal = [0.0, 0.0, 1.0]
		if 'normal' in opis:
			normal = _atmdl_numbers(opis['normal'], expected_count=3)

		size = [10.0, 10.0]
		if 'size' in opis:
			qSize = _atmdl_numbers(opis['size'])
			if len(qSize) == 1:
				size = [qSize[0], qSize[0]]
			elif len(qSize) == 2:
				size = qSize
			else:
				raise _ATMDLParseError("plane size requires one or two values")

		obj = AnnotationPlane(pC=center, pN=normal, size=size)
		if obj:
			if 'keywords' in opis:
				obj.keywords = opis['keywords']
			if 'color' in opis:
				obj.setColor(name=opis["color"])
			if 'label' in opis:
				obj.label = opis["label"]
			if 'descr' in opis:
				obj.description = opis["descr"]
			return obj
		return None
	
	def parseProperty_frame(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			if _strict_atmdl_load.get():
				raise _ATMDLParseError("missing frame block")
			print("Osiągnięto koniec pliku podczas parsowania właściwości 'frame'")
			return Motion.FrameVal()

		elif slowo != "{":
			if _strict_atmdl_load.get():
				raise _ATMDLParseError("expected '{' after frame")
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return Motion.FrameVal()

		opis = {}

		frameTransformation = Transform()
		isTransformDefined = False

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				if _strict_atmdl_load.get():
					raise _ATMDLParseError("unterminated frame block")
				print("Osiągnięto koniec pliku podczas parsowania włąściwości 'frame'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykająca właściwość 'frame'")
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "matrix":
				tekst = self.parseType_matrix(stream)
				_atmdl_numbers(tekst, expected_count=16)
				if tekst:
					opis["matrix"] = tekst
			elif slowo == "rotation":
				tR = self.parseProperty_rotation(stream)
				frameTransformation.matrix = _atmdl_compose(tR.matrix, frameTransformation.matrix, "frame transform")
				isTransformDefined = True
			elif slowo == "translation":
				tT = self.parseProperty_translation(stream)
				frameTransformation.matrix = _atmdl_compose(tT.matrix, frameTransformation.matrix, "frame transform")
				isTransformDefined = True
			elif slowo == "order":
				slowo, _ = self.readWord(stream)
				if slowo:
					opis["order"] = slowo
			elif slowo in { "delay",  "time" }:
				opis["time"] = _atmdl_scalar(self.parseType_string(stream))
				if not math.isfinite(opis["time"] * 1000.0):
					raise _ATMDLParseError("frame timing overflows milliseconds")
			else:
				if _strict_atmdl_load.get():
					raise _ATMDLParseError(f"unsupported frame property: {slowo}")
				print("BŁĄD. Nierozpoznany symbol "+ slowo)

		if 'matrix' in opis:
			_atmdl_set_matrix(frameTransformation, opis["matrix"])
			isTransformDefined = True

		if isTransformDefined:
			timeS = opis["time"] if 'time' in opis else 1.0
			msec_value = timeS * 1000.0
			if not math.isfinite(msec_value):
				raise _ATMDLParseError("frame timing overflows milliseconds")
			msec = int(msec_value)

			return Motion.FrameVal(msec, frameTransformation)

		return Motion.FrameVal()

	def parseProperty_sequence(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			if _strict_atmdl_load.get():
				raise _ATMDLParseError("missing sequence block")
			print("Osiągnięto koniec pliku podczas parsowania właściwości 'sequence'")
			return []

		elif slowo != "{":
			if _strict_atmdl_load.get():
				raise _ATMDLParseError("expected '{' after sequence")
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return []

		seq = []
		count = 0

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				if _strict_atmdl_load.get():
					raise _ATMDLParseError("unterminated sequence block")
				print("Osiągnięto koniec pliku podczas parsowania włąściwości 'sequence'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykająca właściwość 'sequence'")
			elif slowo == "frame":
				frame = self.parseProperty_frame(stream)
				if frame is None and _strict_atmdl_load.get():
					raise _ATMDLParseError("failed to parse sequence frame")
				seq.append( frame )
			elif slowo == "frameset":
				seq.extend(self.parseProperty_frameset(stream))
			else:
				if _strict_atmdl_load.get():
					raise _ATMDLParseError(f"unsupported sequence property: {slowo}")
				print("BŁĄD. Nierozpoznany symbol "+ slowo)

		return seq

	def parseProperty_frameset(self, stream):
		"""Expand the historical repeated-frame shorthand into independent frames."""
		slowo = self.skip_comments(stream)
		if slowo != "{":
			raise _ATMDLParseError("expected '{' after frameset")
		descr = {}
		transform = Transform()
		transform_defined = False
		while True:
			slowo = self.skip_comments(stream)
			if slowo is None:
				raise _ATMDLParseError("unterminated frameset")
			if slowo == "}":
				break
			if slowo in {"label", "descr"}:
				descr[slowo] = self.parseType_string(stream)
			elif slowo == "matrix":
				descr["matrix"] = self.parseType_matrix(stream)
				_atmdl_numbers(descr["matrix"], expected_count=16)
			elif slowo in {"rotation", "translation"}:
				part = (self.parseProperty_rotation(stream) if slowo == "rotation"
					else self.parseProperty_translation(stream))
				transform.matrix = _atmdl_compose(part.matrix, transform.matrix, "frameset transform")
				transform_defined = True
			elif slowo == "count":
				count = _atmdl_scalar(self.parseType_string(stream))
				if not count.is_integer() or count < 0:
					raise _ATMDLParseError("frameset count must be a nonnegative integer")
				if count > _ATMDL_MAX_FRAMESET_COUNT:
					raise _ATMDLParseError(f"frameset count exceeds safety limit {_ATMDL_MAX_FRAMESET_COUNT}")
				descr["count"] = count
			elif slowo in {"delay", "time"}:
				descr["time"] = _atmdl_scalar(self.parseType_string(stream))
				if not math.isfinite(descr["time"] * 1000.0):
					raise _ATMDLParseError("frameset timing overflows milliseconds")
			else:
				raise _ATMDLParseError(f"unsupported frameset property: {slowo}")

		if "matrix" in descr:
			_atmdl_set_matrix(transform, descr["matrix"])
			transform_defined = True
		count_value = descr.get("count", 1.0)
		if count_value > _ATMDL_MAX_FRAMESET_COUNT:
			raise _ATMDLParseError(f"frameset count exceeds safety limit {_ATMDL_MAX_FRAMESET_COUNT}")
		seconds = descr.get("time", 1.0)
		msec_value = seconds * 1000.0
		if not math.isfinite(msec_value):
			raise _ATMDLParseError("frameset timing overflows milliseconds")
		msec = int(msec_value)
		if not transform_defined:
			return []
		accumulated = np.eye(4, dtype=np.float64)
		frames = []
		for _ in range(int(count_value)):
			frames.append(Motion.FrameVal(msec, Transform(matrix=accumulated.copy())))
			if len(frames) < int(count_value):
				accumulated = _atmdl_compose(transform.matrix, accumulated, "frameset accumulation")
		return frames

	def parseObject_animation(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			if _strict_atmdl_load.get():
				raise _ATMDLParseError("missing animation block")
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'animation'")
			return None

		elif slowo != "{":
			if _strict_atmdl_load.get():
				raise _ATMDLParseError("expected '{' after animation")
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return None

		opis = {}
		kids = []

		seq = []

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				if _strict_atmdl_load.get():
					raise _ATMDLParseError("unterminated animation block")
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'transformation'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykająca obiekt 'transformation'")
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo in { "sequence", "sequention"}:
				seq = self.parseProperty_sequence(stream)
				if seq is None and _strict_atmdl_load.get():
					raise _ATMDLParseError("failed to parse animation sequence")
			else:
				tmp = self.parseObject(stream, slowo)
				if tmp:
					kids.append(tmp)
				else:
					if _strict_atmdl_load.get():
						raise _ATMDLParseError(f"failed to parse animation child: {slowo}")
					print("BŁĄD. Nierozpoznany symbol "+ slowo)

		obj = Motion(seq)
		if obj:
			if 'label' in opis:
				obj.label = opis["label"]
			if 'descr' in opis:
				obj.description = opis["descr"]
			for kid in kids:
				self.add_kid(obj, kid)
		return obj

	def parseProperty_rotation(self, stream):
		slowo = self.skip_comments(stream)
		if slowo != '{':
			raise _ATMDLParseError('expected opening brace after rotation')
		opis = {}
		while True:
			slowo = self.skip_comments(stream)
			if slowo is None:
				raise _ATMDLParseError('unterminated rotation')
			if slowo == '}':
				break
			if slowo in {'axis', 'origin'}:
				opis[slowo] = _atmdl_numbers(self.parseType_matrix(stream), expected_count=3)
			elif slowo == 'angle':
				opis['angle'] = _atmdl_scalar(self.parseType_string(stream))
			else:
				raise _ATMDLParseError(f'unsupported rotation property: {slowo}')
		t = Transform()
		angle = opis.get('angle', 0.0)
		if 'axis' in opis:
			axis = np.asarray(opis['axis'], dtype=np.float64)
			axis_scale = float(np.max(np.abs(axis)))
			if axis_scale == 0.0:
				raise _ATMDLParseError('rotation axis must be nonzero')
			axis = axis / axis_scale
			with np.errstate(over='ignore', invalid='ignore'):
				t.rotate(angle, axis, opis.get('origin'))
			_atmdl_check_matrix(t.matrix, 'rotation')
		return t
	def parseProperty_translation(self, stream):
		slowo =	self.parseType_matrix(stream)

		t = Transform()

		if slowo:
			axis = _atmdl_numbers(slowo, expected_count=3)
			with np.errstate(over="ignore", invalid="ignore"):
				t.translate(axis)
			_atmdl_check_matrix(t.matrix, "translation")

		return t
	
	def parseObject(self, stream, slowo):
		for tokens, parse_fn in self._object_readers:
			if slowo in tokens:
				return parse_fn(self, stream, slowo)
		if slowo in ['shell', 'mesh', 'model']:
			return self.parseObject_shell(stream)
		elif slowo in ['transformation', 'transform', 'trans']:
			return self.parseObject_transformation(stream)
		elif slowo == "point":
			return self.parseObject_point(stream)
		elif slowo == "sphere":
			return self.parseObject_sphere(stream)
		elif slowo in {"elipsoide", "ellipsoide", "ellipsoid", "ellipsoid3d"}:
			return self.parseObject_elipsoide(stream)
		elif slowo == "triangle":
			return self.parseObject_triangle(stream)
		elif slowo in {"path", "polyline"}:
			return self.parseObject_path(stream)
		elif slowo in {"plane", "slice_plane"}:
			return self.parseObject_plane(stream)
		elif slowo in ['animation', 'motion', 'movement']:
			return self.parseObject_animation(stream)
		return None

	def add_kid(self, obj, kid):
		obj.addChild(kid)
		# if kid.hasCategory('Object'):
		# 	obj.addChild(kid)
		# elif kid.hasCategory('Annotation'):
		# 	obj.addAnnotation(kid)

	def load_document_roots(self, path, *, strict=False):
		"""Load authored top-level objects, preserving order and hierarchy."""
		strict = bool(strict or _strict_atmdl_load.get())
		strict_token = _strict_atmdl_load.set(True) if strict and not _strict_atmdl_load.get() else None
		try:
			with _atmdl_document(path) as document:
				self.atmdlFile = document.path
				self.defs = document.definitions
				with self._open_text_stream(document.path) as stream:
					print("\n\nParsuję plik: "+document.path)
					kids = []
					while True:
						slowo = self.skip_comments(stream)
						if slowo in {'define', 'replace'}:
							slowo, _ = self.readWord(stream)
							self.defs[slowo] = self.parseType_string(stream)
							print("\033[33mDEFINICJA: "+ slowo +" : "+ self.defs[slowo]+ "\033[0m")
						elif slowo:
							tmp = self.parseObject(stream, slowo)
							if tmp:
								kids.append(tmp)
							else:
								if strict:
									raise _ATMDLParseError(f"failed to parse document object: {slowo}")
								print("\033[33mNierozpoznany symbol: " + slowo + "\033[0m" )
						else:
							print("\033[31mKONIEC PLIKU\033[0m")
							break

					# Shell properties are applied after Parser.load() returns, so this
					# completed document boundary is the correct external baseline.
					from ..externalPersistence import record_loaded_external_baseline
					def record_shells(node):
						if WriterATMDL.requires_external_representation(node):
							record_loaded_external_baseline(node)
						for child in node.children():
							record_shells(child)
					for root in kids:
						record_shells(root)
					return kids
		except (ATMDLInclusionCycleError, _ATMDLParseError) as error:
			if _active_atmdl_document.get() is None:
				print(str(error))
				if strict:
					raise
				return None
			raise
		finally:
			if strict_token is not None:
				_strict_atmdl_load.reset(strict_token)

	def loadATMDL(self, path):
		"""Load using the historical single-root / synthetic-wrapper contract."""
		roots = self.load_document_roots(path)
		if roots is None:
			return None
		if len(roots) == 1 and roots[0].hasType("Transform"):
			return roots[0]
		root = Transform()
		for obj in roots:
			self.add_kid(root, obj)
		return root


ParserATMDL.regParser()


# ---------------------------------------------------------------------------
# Mechanizm zapisu do formatu ATMDL
# ---------------------------------------------------------------------------

def _atmdl_escape_string(s):
	"""Zamienia cudzyslow na apostrof, dzieki czemu lancuch jest bezpieczny
	w literale ATMDL otoczonym cudzysłowami.
	"""
	return str(s).replace('"', "'")


def _atmdl_format_numbers(values):
	"""Formatuje skończone liczby w składni obsługiwanej przez bieżący parser."""
	return ','.join(_atmdl_format_number(v) for v in values)


def _atmdl_format_number(value):
	"""Formatuje jedną skończoną liczbę; usuwa plus wykładnika nieczytany przez parser."""
	number = float(value)
	if not math.isfinite(number):
		raise ValueError(f"ATMDL cannot serialize non-finite number: {number!r}")
	return f'{number:.16g}'.replace('e+', 'e').replace('E+', 'E')


def _atmdl_format_color(color):
	"""Serializuje QColor do postaci akceptowanej przez parser ATMDL."""
	if color.alpha() < 255:
		return color.name(QColor.HexArgb)
	return color.name(QColor.HexRgb)


def _default_shell_resolver(obj, context):
	"""Domyslny resolver sciezki dla bloku shell.

	Odczytuje informacje o zrodle obiektu przez Parser.get_source_reference()
	i zwraca sciezke do zapisu w polu 'file'.  Gdy context['use_relative_paths']
	jest True (domyslnie), sciezka jest relatywna wzgledem katalogu pliku ATMDL.

	Zwraca None, jesli obiekt nie pamięta skad zostal wczytany - blok shell
	zostanie pominiêty z komunikatem ostrzezenia.

	Mozna podac wlasny resolver przez context['shell_path_resolver'].
	Resolver GUI moze w tym miejscu pokazac dialog z pytaniem:
	  - zachowaj oryginalną sciezke
	  - zapisz obiekt w nowym miejscu (wywolaj odpowiedni parser) i uzyj
	    nowej sciezki
	  - wybierz format sciezki: wzgledna / bezwzgledna
	"""
	from .. import Parser

	ref = Parser.get_source_reference(obj)
	if ref is None:
		Parser.add_save_warning(
			obj,
			f"Obiekt '{getattr(obj, 'label', type(obj).__name__)}' nie ma informacji o zrodle i nie zostal zapisany jako shell."
		)
		print(
			f"WriterATMDL: '{getattr(obj, 'label', type(obj).__name__)}' "
			f"nie ma informacji o zrodle - pomijam blok shell"
		)
		return None

	if ref['kind'] == 'file':
		path = ref['path']
	elif ref['kind'] == 'dicom_series':
		files = ref.get('files', [])
		if not files:
			return None
		missing_files = [
			os.path.abspath(os.path.expanduser(os.fspath(item)))
			for item in files
			if not os.path.isfile(os.path.abspath(os.path.expanduser(os.fspath(item))))
		]
		if missing_files:
			Parser.add_save_warning(
				obj,
				f"{type(obj).__name__} '{getattr(obj, 'label', '?')}': "
				f"DICOM source series contains missing files: {', '.join(missing_files)}"
			)
			return None
		path = files[0]
	else:
		return None
	path = os.path.abspath(os.path.expanduser(os.fspath(path)))
	if not os.path.isfile(path):
		Parser.add_save_warning(
			obj,
			f"{type(obj).__name__} '{getattr(obj, 'label', '?')}': external asset does not exist: {path}"
		)
		return None

	if context.get('use_relative_paths', True):
		base_dir = context.get('base_dir', '')
		try:
			path = os.path.relpath(path, base_dir)
		except ValueError:
			pass  # rozne dyski na Windows - pozostaw sciezke bezwzgledna

	return path.replace('\\', '/')


class WriterATMDL:
	"""Serializator drzewa obiektow do formatu ATMDL.

	ATMDL jest plikiem opisu sceny - przechowuje hierarchie transformacji
	i referencje do zewnetrznych plikow z geometria (bloki 'shell').
	WriterATMDL nie eksportuje samodzielnie geometrii; zamiast tego pyta
	o sciezke przez resolver.

	Obsluga nowych typow obiektow nie wymaga modyfikacji tej klasy.
	Wystarczy zarejestrowac nowy zapisywacz:

	    WriterATMDL.register_writer(check_fn, write_fn)

	gdzie:
	    check_fn(obj) -> bool
	        Zwraca True jesli writer potrafi zapisac dany obiekt.
	    write_fn(writer_cls, stream, obj, indent, context) -> bool
	        Zapisuje obiekt i jego potomkow; zwraca True po sukcesie.

	Ostatnio zarejestrowana funkcja ma najwyzszy priorytet
	(jest sprawdzana jako pierwsza).

	Dostosowanie zachowania przez context
	--------------------------------------
	Klucze przekazywane przez context do WriterATMDL.save():

	use_relative_paths : bool (domyslnie True)
	    Czy sciezki w blokach shell maja byc relatywne wzgledem pliku ATMDL.

	shell_path_resolver : callable(obj, context) -> str | None
	    Wywolywalny obiekt zwracajacy sciezke do wpisania w polu 'file'
	    bloku shell. Sciezka wzgledna jest rozwiazywana wzgledem katalogu
	    pliku sceny i musi wskazywac istniejacy plik. None oznacza anulowanie
	    lub blad rozwiazywania, wiec zapis sceny konczy sie niepowodzeniem.
	    Domyslnie uzywana jest funkcja _default_shell_resolver.
	"""

	_type_writers: list = []

	@classmethod
	def register_writer(cls, check_fn, write_fn):
		"""Rejestruje nowy zapisywacz.

		Ostatnio zarejestrowany ma najwyzszy priorytet.
		"""
		cls._type_writers.insert(0, (check_fn, write_fn))

	@classmethod
	def unregister_writer(cls, write_fn):
		"""Usuwa wczesniej zarejestrowany zapisywacz po tozsamosci funkcji."""
		cls._type_writers[:] = [
			(check_fn, current_write_fn)
			for check_fn, current_write_fn in cls._type_writers
			if current_write_fn is not write_fn
		]

	@classmethod
	def can_write_node(cls, obj):
		"""Sprawdza, czy istnieje writer zdolny zapisac pojedynczy wezel."""
		return any(check_fn(obj) for check_fn, _write_fn in cls._type_writers)

	@classmethod
	def requires_external_representation(cls, obj):
		"""Return whether the selected writer serializes this node as a shell."""
		for check_fn, write_fn in cls._type_writers:
			if check_fn(obj):
				return write_fn is _atmdl_write_shell
		return False

	@classmethod
	def _diagnose(cls, obj, message):
		from .. import Parser
		full = f"{type(obj).__name__} '{getattr(obj, 'label', '?')}': {message}"
		Parser.add_save_warning(obj, full)
		print(f"WriterATMDL: {full}")

	@classmethod
	def save(cls, obj, path, shell_path_resolver=None, use_relative_paths=True, **extra_context):
		"""Zapisuje drzewo obiektow (lub liste korzeni) do pliku ATMDL.

		Parameters
		----------
		obj:
		    Korzen drzewa sceny lub lista korzeni (np. zawartosc workspace).
		path:
		    Sciezka docelowego pliku .atmdl.
		shell_path_resolver:
		    Opcjonalny callable(obj, context) -> str | None.  Gdy podany,
		    zastepuje _default_shell_resolver dla wszystkich blokow shell.
		    Moze np. pokazac dialog pytajacy uzytkownika o lokalizacje zapisu.
		use_relative_paths:
		    Gdy True (domyslnie), sciezki w blokach shell sa relatywne
		    wzgledem katalogu pliku ATMDL.
		"""
		from .. import Parser
		Parser.clear_save_warnings(obj)
		final_path = os.path.abspath(os.fspath(path))
		base_dir = os.path.dirname(final_path)
		context = {
			'base_dir': base_dir,
			'path': final_path,
			'use_relative_paths': use_relative_paths,
			'_save_failed': False,
		}
		context.update(extra_context)
		context['_save_failed'] = False
		if shell_path_resolver is not None:
			context['shell_path_resolver'] = shell_path_resolver
		robjects = list(obj) if isinstance(obj, (list, tuple)) else [obj]
		temp_path = None
		try:
			os.makedirs(base_dir, exist_ok=True)
			fd, temp_path = tempfile.mkstemp(prefix='.atmdl-', suffix='.tmp', dir=base_dir)
			with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
				f.write('# ATMDL scene file\n\n')
				for root in robjects:
					if not cls._write_node(f, root, 0, context):
						raise ValueError('One or more scene nodes could not be serialized')
				if context['_save_failed']:
					raise ValueError('One or more scene nodes encountered a serialization failure')
				f.flush()
			os.replace(temp_path, final_path)
			return True
		except Exception as e:
			cls._diagnose(robjects[0] if robjects else obj, f"save failed: {e}")
			return False
		finally:
			if temp_path and os.path.exists(temp_path):
				try:
					os.unlink(temp_path)
				except OSError:
					pass

	@classmethod
	def _write_node(cls, stream, obj, indent, context):
		"""Deleguje zapis pojedynczego wezla do odpowiedniego zapisywacza."""
		try:
			for check_fn, write_fn in cls._type_writers:
				if check_fn(obj):
					if write_fn(cls, stream, obj, indent, context):
						if context.get('_save_failed'):
							return False
						return True
					context['_save_failed'] = True
					cls._diagnose(obj, 'registered writer returned failure')
					return False
		except Exception as exc:
			context['_save_failed'] = True
			cls._diagnose(obj, f"writer raised {type(exc).__name__}: {exc}")
			return False
		context['_save_failed'] = True
		cls._diagnose(obj, 'no registered writer')
		return False

	@classmethod
	def _write_children(cls, stream, obj, indent, context):
		"""Zapisuje potomkow; zwraca False, gdy dowolny potomek zawiedzie."""
		for child in obj.children():
			if not cls._write_node(stream, child, indent, context):
				context['_save_failed'] = True
				return False
		return True

	@staticmethod
	def _ind(n):
		return '\t' * n

	@classmethod
	def _write_common_props(cls, stream, obj, indent, include_keywords=False):
		"""Write labels, descriptions and preserved historical keywords."""
		ind = cls._ind(indent)
		label = getattr(obj, 'label', '') or ''
		descr = getattr(obj, 'description', '') or ''
		if label:
			stream.write(f'{ind}label "{_atmdl_escape_string(label)}"\n')
		if descr:
			stream.write(f'{ind}descr "{_atmdl_escape_string(descr)}"\n')
		keywords = getattr(obj, 'keywords', None) if include_keywords else None
		if keywords:
			values = sorted(str(item) for item in keywords)
			if any('}' in item or not item for item in values):
				raise ValueError("keywords cannot be represented safely in ATMDL braced syntax")
			value = ' '.join(shlex.quote(item) for item in values)
			stream.write(f'{ind}keywords {{{value}}}\n')


# --- Wbudowane funkcje zapisywaczy ---

def _atmdl_write_transform(writer_cls, stream, obj, indent, context):
	"""Zapisuje Transform jako blok 'transformation' z macierza i potomkami."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}transformation {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1, include_keywords=True)
	mat_str = _atmdl_format_numbers(obj.matrix.flatten())
	stream.write(f'{writer_cls._ind(indent + 1)}matrix [{mat_str}]\n')
	if not writer_cls._write_children(stream, obj, indent + 1, context):
		return False
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_shell(writer_cls, stream, obj, indent, context):
	"""Zapisuje obiekt jako blok 'shell' z referencja do zewnetrznego pliku.

	Sciezka do pliku jest ustalana przez resolver pobrany z context
	(klucz 'shell_path_resolver').  Jesli resolver nie jest podany,
	uzywana jest _default_shell_resolver oparta na Parser.get_source_reference().

	Potencjalny resolver GUI moze w tym miejscu:
	  - zapytac uzytkownika czy zachowac oryginalna sciezke,
	  - zapisac obiekt w nowym miejscu wywolujac odpowiedni parser,
	  - zwrocic sciezke wzgledna lub bezwzgledna zgodnie z wyborem uzytkownika.
	"""
	resolver = context.get('shell_path_resolver', _default_shell_resolver)
	try:
		ref_path = resolver(obj, context)
	except Exception as exc:
		writer_cls._diagnose(obj, f"external asset resolver raised {type(exc).__name__}: {exc}")
		return False

	if ref_path is None:
		writer_cls._diagnose(obj, 'external asset resolution was cancelled or returned no path')
		return False
	asset_path = os.fspath(ref_path)
	check_path = asset_path if os.path.isabs(asset_path) else os.path.join(context['base_dir'], asset_path)
	if not os.path.isfile(check_path):
		writer_cls._diagnose(obj, f"resolved external asset does not exist: {check_path}")
		return False
	if os.path.normcase(os.path.realpath(check_path)) == os.path.normcase(os.path.realpath(context['path'])):
		writer_cls._diagnose(obj, 'scene file cannot reference itself as an external geometry asset')
		return False

	ind = writer_cls._ind(indent)
	stream.write(f'{ind}shell {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1, include_keywords=True)
	stream.write(f'{writer_cls._ind(indent + 1)}file "{_atmdl_escape_string(asset_path.replace(chr(92), "/"))}"\n')
	if not writer_cls._write_children(stream, obj, indent + 1, context):
		return False
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_binary_volume(writer_cls, stream, obj, indent, context):
	"""Store packed data in a content-addressed DPV companion archive."""
	from ..fingerprint import fingerprint_value
	from .parserDPV import ParserDPV

	def companion_fingerprint(volume):
		# This explicit projection matches the state ParserDPV persists for this
		# node. Generic content fingerprints intentionally omit checked state.
		return fingerprint_value({
			"type": "BinaryVolume-companion-v1",
			"shape_zyx": volume.shape_zyx,
			"origin_xyz": volume.origin_xyz,
			"spacing_xyz": volume.spacing_xyz,
			"basis_xyz": volume.basis_xyz,
			"packed": volume._packed,
			"label": volume.label,
			"description": volume.description,
			"checked": volume.checked,
			"show_self": volume.m_showSelf,
			"show_kids": volume.m_showKids,
			"show_bounds": volume.m_showBB,
			"locked": volume.locked,
			"keywords": tuple(sorted(str(item) for item in getattr(volume, "keywords", ()))),
			"surface_display_enabled": volume.surface_display_enabled,
			"surface_lighting_enabled": volume.surface_lighting_enabled,
			"surface_color": volume.surface_color,
			"surface_scale": volume.surface_scale,
			"surface_budget_mib": volume.surface_budget_mib,
		})

	# The companion contains the BinaryVolume node, not its ATMDL descendants.
	# Name and validate it from exactly that persisted subtree projection.
	asset_object = obj.deep_copy() if obj.children() else obj
	result = companion_fingerprint(asset_object)
	if not result.supported:
		writer_cls._diagnose(obj, "content fingerprint is unavailable for companion naming")
		return False
	base_dir = Path(context['base_dir'])
	asset_dir = base_dir / (Path(context['path']).stem + ".assets")
	asset_dir.mkdir(parents=True, exist_ok=True)
	filename = f"binary-volume-{result.digest}.dpvision"
	asset_path = asset_dir / filename
	if asset_path.exists():
		existing = ParserDPV.load(asset_path)
		if (not isinstance(existing, BinaryVolume)
				or companion_fingerprint(existing).digest != result.digest):
			writer_cls._diagnose(obj, f"existing companion asset conflicts: {asset_path}")
			return False
	else:
		try:
			fd = os.open(asset_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
			os.close(fd)
			if not ParserDPV.save(asset_object, asset_path):
				asset_path.unlink(missing_ok=True)
				writer_cls._diagnose(obj, f"could not save companion archive: {asset_path}")
				return False
		except Exception as exc:
			try:
				asset_path.unlink(missing_ok=True)
			except OSError:
				pass
			writer_cls._diagnose(obj, f"could not create companion archive: {exc}")
			return False
	asset_value = os.path.relpath(asset_path, base_dir) if context.get('use_relative_paths', True) else str(asset_path)
	previous_resolver = context.get('shell_path_resolver')
	def resolve_binary_volume(target, resolver_context):
		if target is obj:
			return asset_value
		if previous_resolver is not None:
			return previous_resolver(target, resolver_context)
		return _default_shell_resolver(target, resolver_context)
	context['shell_path_resolver'] = resolve_binary_volume
	try:
		return _atmdl_write_shell(writer_cls, stream, obj, indent, context)
	finally:
		if previous_resolver is None:
			context.pop('shell_path_resolver', None)
		else:
			context['shell_path_resolver'] = previous_resolver


def _atmdl_write_object(writer_cls, stream, obj, indent, context):
	"""Zapisuje ogolny kontener sceny jako pusty shell bez referencji do pliku."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}shell {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1, include_keywords=True)
	if not writer_cls._write_children(stream, obj, indent + 1, context):
		return False
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_point(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationPoint z pozycja, wektorem i kolorem."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}point {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}coords [{_atmdl_format_numbers(obj.getPoint())}]\n')
	vector = obj.getVector()
	if vector is not None:
		stream.write(f'{writer_cls._ind(indent + 1)}vector [{_atmdl_format_numbers(vector)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_sphere(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationSphere z centrum, promieniem i kolorem."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}sphere {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}coords [{_atmdl_format_numbers(obj.position)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}radius {_atmdl_format_number(obj.radius)}\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_triangle(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationTriangle jako trzy wierzcholki i kolor."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}triangle {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}coordsA [{_atmdl_format_numbers(obj.m_pA)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}coordsB [{_atmdl_format_numbers(obj.m_pB)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}coordsC [{_atmdl_format_numbers(obj.m_pC)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_elipsoide(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationElipsoide z polozeniem, polosiami i osiami lokalnymi."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}elipsoide {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}coords [{_atmdl_format_numbers(obj.position)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}radii [{_atmdl_format_numbers(obj.getRadii())}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}axisX [{_atmdl_format_numbers(obj.axis_x)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}axisY [{_atmdl_format_numbers(obj.axis_y)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}axisZ [{_atmdl_format_numbers(obj.axis_z)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_path(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationPath jako szerokosc oraz liste punktow."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}path {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}width {_atmdl_format_number(obj.m_width)}\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	for point in getattr(obj, 'm_points', []):
		stream.write(f'{writer_cls._ind(indent + 1)}point [{_atmdl_format_numbers(point)}]\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_plane(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationPlane z centrum, normalna i rozmiarem."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}plane {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1, include_keywords=True)
	stream.write(f'{writer_cls._ind(indent + 1)}center [{_atmdl_format_numbers(obj.m_center)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}normal [{_atmdl_format_numbers(obj.normal_vector)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}size [{_atmdl_format_numbers(obj.m_size)}]\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_motion(writer_cls, stream, obj, indent, context):
	"""Zapisuje Motion jako blok animation z sekwencja klatek."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}animation {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}sequence {{\n')
	for frame in getattr(obj, 'm_seqlist', []):
		stream.write(f'{writer_cls._ind(indent + 2)}frame {{\n')
		msec = float(getattr(frame, 'msec', 0))
		_atmdl_format_number(msec)
		time_s = max(0.0, msec / 1000.0)
		stream.write(f'{writer_cls._ind(indent + 3)}time {_atmdl_format_number(time_s)}\n')
		transform = getattr(frame, 'transform', None)
		if transform is None:
			transform = Transform()
		stream.write(
			f'{writer_cls._ind(indent + 3)}matrix '
			f'[{_atmdl_format_numbers(transform.matrix.flatten())}]\n'
		)
		stream.write(f'{writer_cls._ind(indent + 2)}}}\n')
	stream.write(f'{writer_cls._ind(indent + 1)}}}\n')
	if not writer_cls._write_children(stream, obj, indent + 1, context):
		return False
	stream.write(f'{ind}}}\n')
	return True


# --- Rejestracja wbudowanych zapisywaczy ---
# Rejestracja od ogolnych do szczegolowych: ostatnio zarejestrowany
# trafia na poczatek listy i jest sprawdzany jako pierwszy.

WriterATMDL.register_writer(
	lambda obj: isinstance(obj, Transform) and not isinstance(obj, DHJoint),
	_atmdl_write_transform,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, Motion),
	_atmdl_write_motion,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, AnnotationPlane),
	_atmdl_write_annotation_plane,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, AnnotationPath),
	_atmdl_write_annotation_path,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, AnnotationElipsoide),
	_atmdl_write_annotation_elipsoide,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, AnnotationTriangle),
	_atmdl_write_annotation_triangle,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, AnnotationSphere),
	_atmdl_write_annotation_sphere,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, AnnotationPoint),
	_atmdl_write_annotation_point,
)
# PointCloud obejmuje rowniez Mesh (dziedziczenie), Volumetric jest osobnym typem.
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, (PointCloud, Volumetric, Image)),
	_atmdl_write_shell,
)
WriterATMDL.register_writer(
	lambda obj: isinstance(obj, BinaryVolume),
	_atmdl_write_binary_volume,
)
WriterATMDL.register_writer(
	lambda obj: type(obj) is Object,
	_atmdl_write_object,
)
