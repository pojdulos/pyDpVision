# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 12:58:12 2023

@author: pojdulos
"""
from .. import (
    Parser,
    AnnotationElipsoide, AnnotationPath, AnnotationPlane, AnnotationPoint, AnnotationSphere, AnnotationTriangle,
    BaseObject, Image, Object, Transform, Motion,
    Mesh, PointCloud, Volumetric,
)

import os
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
import re

class ParserATMDL(Parser):
	descr = 'ATMDL files'
	load_exts = ['.atmdl','.dpw']
	save_exts = ['.atmdl']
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
	def save(obj, path, **kwargs):
		return WriterATMDL.save(obj, path, **kwargs)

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
		self.back_defs = {}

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
		
		for key in ParserATMDL.defs.keys():
			tempKey = separator + str(counter) + separator
			counter = counter + 1
			txt = txt.replace(key, tempKey)
			tempMap[tempKey] = ParserATMDL.defs[key]
		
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
	
	def parseType_matrix(self, stream):
		print("po słowie kluczowym 'matrix' spodziewam się macierzy !!!")
		
		znak = self.readChar(stream)
		while znak and znak.isspace():
			znak = self.readChar(stream)

		if znak is None:
			print("Osiągnięto koniec pliku podczas parsowania macierzy")
			return None
		
		znaki = []
		if znak == '[':
			print("wykryto znak '[': spodziewana macierz w nawiasach prostokątnych")
			while znak:
				znak = self.readChar(stream)

				while znak and znak.isspace():
					znak = self.readChar(stream)

				if znak is None:
					print(f"Osiągnięto koniec pliku podczas parsowania macierzy, odczytane znaki: {znaki}")
					return None

				if znak == ']':
					print("wykryto znak ']': kończe odczyt macierzy")
					break
				elif znak.isdigit() or znak in {'.', ',', ';', 'e', 'E', '-'}:
					znaki.append(znak)
				else:
					print(f"Nieoczekiwany znak {znak} podczas parsowania macierzy, dotychczas odczytane znaki: {znaki}")
					return None
		else:
			print("nie wykryto znaku '[': spodziewana macierz w formie jednego łańcucha liczb rozdzielonych przecinkami, biały znak kończy odczyt")
			
			while znak and not znak.isspace():
				if znak.isdigit() or znak in {'.', ',', 'e', 'E', '-'}:
					znaki.append(znak)
				else:
					print(f"Nieoczekiwany znak {znak} podczas parsowania macierzy, dotychczas odczytane znaki: {znaki}")
					return None
				znak = self.readChar(stream)
				if znak is None:
					print(f"Osiągnięto koniec pliku podczas parsowania macierzy, odczytane znaki: {znaki}")
					return None
				elif znak.isspace():
					print("wykryto biały znak: kończe odczyt macierzy")

		tekst = ''.join(znaki)

		tekst = re.sub(r"[\s,;]+", ",", tekst).strip(',')

		print("Odczytano macierz: [" + tekst +"]")
		return tekst

	def loadShellFile(self, filepath, mainFile, cleanIt=False):
		myPath = filepath

		if not os.path.exists(myPath):
			myPath = os.path.dirname(mainFile)+'/'+myPath
			if not os.path.exists(myPath):
				print('Plik nie istnieje: '+filepath)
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

			elif slowo in [ 'label', 'descr', 'file' ]:
				result = self.parseType_string(stream)
				if result:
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

		obj = self.loadShellFile(opis["file"], self.atmdlFile) if 'file' in opis else None

		if obj is None:
			print("Creating generic object")
			obj = Object()

		if 'label' in opis:
			obj.label = opis["label"]
		if 'descr' in opis:
			obj.description = opis["descr"]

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

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'transformation'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykająca obiekt 'transformation'")
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "matrix":
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis["matrix"] = tekst
			elif slowo == "rotation":
				tR = self.parseProperty_rotation(stream)
				frameTransformation.matrix = tR.matrix * frameTransformation.matrix
				isTransformDefined = True
			elif slowo == "translation":
				tT = self.parseProperty_translation(stream)
				frameTransformation.matrix = tT.matrix * frameTransformation.matrix
				isTransformDefined = True
			else:
				tmp = self.parseObject(stream, slowo)
				if tmp:
					kids.append(tmp)
				else:
					print(f"BŁĄD podczas przetwarzania słowa {slowo}")
					#return None


		obj = Transform()
		if obj is not None:
			if 'label' in opis:
				obj.label = opis["label"]
			
			if 'descr' in opis:
				obj.description = opis["descr"]

			if 'matrix' in opis:
				frameTransformation.fromRowMatrixStr(opis["matrix"], ",")
				isTransformDefined = True

			if isTransformDefined:
				obj.matrix = frameTransformation.matrix

			for kid in kids:
				self.add_kid(obj, kid)
		return obj

	def parseObject_point(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'point'")
			return None

		if not slowo == '{':
			print("BŁĄD. Oczekiwano znaku { odczytano: "+ slowo)
			return None

		opis = {}
		kids = []

		while not slowo == '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'point'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykającą obiekt 'point'")
			elif slowo in [ 'label', 'descr' ]:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "coords":
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis["coords"] = tekst
			elif slowo in {'vector', 'normal'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['normal'] = tekst
			elif slowo == "color":
				slowo, _ = self.readWord(stream)
				if slowo:
					if slowo[0] != '#':
						slowo = '#'+slowo
					opis["color"] = slowo
			else:
				print("BLAD1. Nierozpoznany symbol "+ slowo)
				return None

		if 'coords' in opis:
			qCoords = opis["coords"].split(",")
			coords = [float(qCoords[0]), float(qCoords[1]), float(qCoords[2])]

		obj = AnnotationPoint()

		if obj:
			obj.setPoint(coords)
			if 'normal' in opis:
				qNorm = opis['normal'].split(",")
				normal = [float(qNorm[0]), float(qNorm[1]), float(qNorm[2])]
				obj.setVector(normal)

			if 'color' in opis:
				obj.setColor(name=opis["color"])
			
			if 'label' in opis:
				obj.label = opis["label"]

			if 'descr' in opis:
				obj.description = opis["descr"]

			return obj
		return None

	def parseObject_sphere(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'sphere'")
			return None

		if not slowo == '{':
			print("BŁĄD. Oczekiwano znaku { odczytano: "+ slowo)
			return None

		opis = {}
		kids = []

		while not slowo == '}':
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania obiektu 'sphere'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykającą obiekt 'sphere'")
			elif slowo in [ 'label', 'descr' ]:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "coords":
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis["coords"] = tekst
			elif slowo == "radius":
				slowo, _ = self.readWord(stream)
				if slowo:
					opis["radius"] = slowo
			elif slowo == "color":
				slowo, _ = self.readWord(stream)
				if slowo:
					if slowo[0] != '#':
						slowo = '#'+slowo
					opis["color"] = slowo
			else:
				print("BLAD1. Nierozpoznany symbol "+ slowo)
				return None

		coords = [0.0, 0.0, 0.0]

		if 'coords' in opis:
			qCoords = opis["coords"].split(",")
			coords = [float(qCoords[0]), float(qCoords[1]), float(qCoords[2])]

		radius = 1.0

		if 'radius' in opis:
			radius = float(opis["radius"])

		obj = AnnotationSphere()
		obj.position = coords
		obj.radius = radius

		if not obj is None:
			obj.m_lats = 32
			obj.m_longs = 32

			if 'color' in opis:
				obj.setColor(name=opis["color"])
			
			if 'label' in opis:
				obj.label = opis["label"]

			if 'descr' in opis:
				obj.description = opis["descr"]

			return obj
		return None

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
				if tekst:
					opis['coords'] = tekst
			elif slowo in {'radii', 'radius', 'size'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['radii'] = tekst
			elif slowo in {'axisX', 'axis_x', 'dirX', 'dir_x'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['axis_x'] = tekst
			elif slowo in {'axisY', 'axis_y', 'dirY', 'dir_y'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['axis_y'] = tekst
			elif slowo in {'axisZ', 'axis_z', 'dirZ', 'dir_z'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['axis_z'] = tekst
			elif slowo == "radiusX":
				value, _ = self.readWord(stream)
				if value:
					opis['radius_x'] = value
			elif slowo == "radiusY":
				value, _ = self.readWord(stream)
				if value:
					opis['radius_y'] = value
			elif slowo == "radiusZ":
				value, _ = self.readWord(stream)
				if value:
					opis['radius_z'] = value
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
			qCoords = opis["coords"].split(",")
			coords = [float(qCoords[0]), float(qCoords[1]), float(qCoords[2])]

		radii = [1.0, 1.0, 1.0]
		if 'radii' in opis:
			qRadii = opis['radii'].split(",")
			if len(qRadii) == 1:
				value = float(qRadii[0])
				radii = [value, value, value]
			elif len(qRadii) >= 3:
				radii = [float(qRadii[0]), float(qRadii[1]), float(qRadii[2])]

		if 'radius_x' in opis:
			radii[0] = float(opis['radius_x'])
		if 'radius_y' in opis:
			radii[1] = float(opis['radius_y'])
		if 'radius_z' in opis:
			radii[2] = float(opis['radius_z'])

		axis_x = [1.0, 0.0, 0.0]
		axis_y = [0.0, 1.0, 0.0]
		axis_z = [0.0, 0.0, 1.0]

		if 'axis_x' in opis:
			qAxis = opis['axis_x'].split(",")
			axis_x = [float(qAxis[0]), float(qAxis[1]), float(qAxis[2])]
		if 'axis_y' in opis:
			qAxis = opis['axis_y'].split(",")
			axis_y = [float(qAxis[0]), float(qAxis[1]), float(qAxis[2])]
		if 'axis_z' in opis:
			qAxis = opis['axis_z'].split(",")
			axis_z = [float(qAxis[0]), float(qAxis[1]), float(qAxis[2])]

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
			qCoordsA = opis["coordsA"].split(",")
			qCoordsB = opis["coordsB"].split(",")
			qCoordsC = opis["coordsC"].split(",")
			
			vA = [float(qCoordsA[0]), float(qCoordsA[1]), float(qCoordsA[2])]
			vB = [float(qCoordsB[0]), float(qCoordsB[1]), float(qCoordsB[2])]
			vC = [float(qCoordsC[0]), float(qCoordsC[1]), float(qCoordsC[2])]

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
					qCoords = tekst.split(",")
					if len(qCoords) >= 3:
						points.append([float(qCoords[0]), float(qCoords[1]), float(qCoords[2])])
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
				obj.m_width = float(opis['width'])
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
			elif slowo in {'label', 'descr'}:
				tekst = self.parseType_string(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo in {'center', 'coords', 'origin'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['center'] = tekst
			elif slowo in {'normal', 'vector'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis['normal'] = tekst
			elif slowo == 'size':
				tekst = self.parseType_matrix(stream)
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

		center = [0.0, 0.0, 0.0]
		if 'center' in opis:
			qCenter = opis['center'].split(",")
			center = [float(qCenter[0]), float(qCenter[1]), float(qCenter[2])]

		normal = [0.0, 0.0, 1.0]
		if 'normal' in opis:
			qNormal = opis['normal'].split(",")
			normal = [float(qNormal[0]), float(qNormal[1]), float(qNormal[2])]

		size = [10.0, 10.0]
		if 'size' in opis:
			qSize = opis['size'].split(",")
			if len(qSize) == 1:
				size = [float(qSize[0]), float(qSize[0])]
			elif len(qSize) >= 2:
				size = [float(qSize[0]), float(qSize[1])]

		obj = AnnotationPlane(pC=center, pN=normal, size=size)
		if obj:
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
			print("Osiągnięto koniec pliku podczas parsowania właściwości 'frame'")
			return Motion.FrameVal()

		elif slowo != "{":
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return Motion.FrameVal()

		opis = {}

		frameTransformation = Transform()
		isTransformDefined = False

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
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
				if tekst:
					opis["matrix"] = tekst
			elif slowo == "rotation":
				tR = self.parseProperty_rotation(stream)
				frameTransformation.matrix = tR.matrix * frameTransformation.matrix
				isTransformDefined = True
			elif slowo == "translation":
				tT = self.parseProperty_translation(stream)
				frameTransformation.matrix = tT.matrix * frameTransformation.matrix
				isTransformDefined = True
			elif slowo == "order":
				slowo, _ = self.readWord(stream)
				if slowo:
					opis["order"] = slowo
			elif slowo in { "delay",  "time" }:
				slowo, _ = self.readWord(stream)
				if slowo:
					opis["time"] = slowo
			else:
				print("BŁĄD. Nierozpoznany symbol "+ slowo)

		if 'matrix' in opis:
			frameTransformation.fromRowMatrixStr(opis["matrix"], ",")
			isTransformDefined = True

		if isTransformDefined:
			timeS = float(opis["time"]) if 'time' in opis else 1.0
			msec = int(timeS * 1000.0)

			return Motion.FrameVal(msec, frameTransformation)

		return Motion.FrameVal()

	def parseProperty_sequence(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania właściwości 'sequence'")
			return []

		elif slowo != "{":
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return []

		seq = []
		count = 0

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania włąściwości 'sequence'")
				return None
			elif slowo == "}":
				print("Znaleziono klamrę zamykająca właściwość 'sequence'")
			elif slowo == "frame":
				frame = self.parseProperty_frame(stream)
				seq.append( frame )
			# elif slowo == "frameset":
			# 	frameset = self.parseProperty_frameset(stream)
			# 	seq += frameset
			else:
				print("BŁĄD. Nierozpoznany symbol "+ slowo)

		return seq

	def parseObject_animation(self, stream):
		slowo = self.skip_comments(stream)

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania obiektu 'animation'")
			return None

		elif slowo != "{":
			print("BŁĄD. Oczekiwano znaku { odczytano: "+slowo )
			return None

		opis = {}
		kids = []

		seq = []

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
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
			else:
				tmp = self.parseObject(stream, slowo)
				if tmp:
					kids.append(tmp)
				else:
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

		if slowo is None:
			print("Osiągnięto koniec pliku podczas parsowania właściwości 'rotation'")
			return None

		if slowo != "{":
			print("BŁĄD. Oczekiwano znaku { odczytano: "+ slowo)
			return Transform()

		opis = {}
		kids = []

		while slowo != "}":
			slowo = self.skip_comments(stream)

			if slowo is None:
				print("Osiągnięto koniec pliku podczas parsowania właściwości 'rotation'")
				return Transform()
			elif slowo == "}":
				print("Znaleziono klamrę zamykajacą właściwość 'rotation'")
			elif slowo in {'axis', 'origin'}:
				tekst = self.parseType_matrix(stream)
				if tekst:
					opis[slowo] = tekst
			elif slowo == "angle":
				slowo, _ = self.readWord(stream)
				if slowo:
					opis["angle"] = slowo
			else:
				print("BŁĄD. Nierozpoznany symbol "+ slowo)
				return Transform()

		t = Transform()
		if 'axis' in opis and 'angle' in opis:
			axisList = opis['axis'].split(',')
			axis = [ float(axisList[0]), float(axisList[1]), float(axisList[2]) ]

			angle = float(opis['angle'])

			origin = None
			if 'origin' in opis:
				originList = opis['origin'].split(',')
				origin = [ float(originList[0]), float(originList[1]), float(originList[2]) ]
			t.rotate(angle, axis, origin)
		return t

	def parseProperty_translation(self, stream):
		slowo =	self.parseType_matrix(stream)

		t = Transform()

		if slowo:
			axisList = slowo.split(',')
			axis = [ float(axisList[0]), float(axisList[1]), float(axisList[2]) ]
			t.translate(axis)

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

	def loadATMDL(self, path):
		with self._open_text_stream(path) as stream:
			self.atmdlFile = path
			print("\n\nParsuję plik: "+path)
			print(ParserATMDL.defs)
			kids = []
			while True:
				slowo = self.skip_comments(stream)
				if slowo in {'define', 'replace'}:
					slowo, _ = self.readWord(stream)
					if slowo in ParserATMDL.defs:
						self.back_defs[slowo] = ParserATMDL.defs[slowo]
					ParserATMDL.defs[slowo] = self.parseType_string(stream)
					print("\033[33mDEFINICJA: "+ slowo +" : "+ ParserATMDL.defs[slowo]+ "\033[0m")
				elif slowo:
					tmp = self.parseObject(stream, slowo)
					if tmp:
						kids.append(tmp)
					else:
						print("\033[33mNierozpoznany symbol: " + slowo + "\033[0m" )
				else:
					print("\033[31mKONIEC PLIKU\033[0m")
					break

			for d in self.back_defs.keys(): ParserATMDL.defs[d] = self.back_defs[d]

			if len(kids)==1 and kids[0].hasType("Transform"):
				root = kids[0]
			else:
				root = Transform()
				for tmp in kids:
					self.add_kid(root, tmp)
			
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
	"""Formatuje sekwencje liczb jako liste wartosci rozdzielonych przecinkami."""
	return ','.join(f'{float(v):.16g}' for v in values)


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
		path = files[0]
	else:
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
	    bloku shell.  None oznacza pominiecie bloku.  Domyslnie uzywana
	    jest funkcja _default_shell_resolver.  Wlasny resolver GUI moze
	    pokazac dialog, wywolac zapis przez odpowiedni parser i zwrocic
	    nowa sciezke.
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
		base_dir = os.path.dirname(os.path.abspath(path))
		context = {
			'base_dir': base_dir,
			'path': path,
			'use_relative_paths': use_relative_paths,
		}
		context.update(extra_context)
		if shell_path_resolver is not None:
			context['shell_path_resolver'] = shell_path_resolver
		robjects = list(obj) if isinstance(obj, (list, tuple)) else [obj]
		try:
			with open(path, 'w', encoding='utf-8', newline='\n') as f:
				f.write('# ATMDL scene file\n\n')
				for root in robjects:
					cls._write_node(f, root, 0, context)
			return True
		except Exception as e:
			print(f"WriterATMDL.save nie powiodl sie: {e}")
			return False

	@classmethod
	def _write_node(cls, stream, obj, indent, context):
		"""Deleguje zapis pojedynczego wezla do odpowiedniego zapisywacza."""
		for check_fn, write_fn in cls._type_writers:
			if check_fn(obj):
				return write_fn(cls, stream, obj, indent, context)
		print(
			f"WriterATMDL: brak zapisywacza dla typu {type(obj).__name__}"
			f" ('{getattr(obj, 'label', '?')}')"
		)
		return False

	@classmethod
	def _write_children(cls, stream, obj, indent, context):
		"""Rekurencyjnie zapisuje wszystkich potomkow obiektu."""
		for child in obj.children():
			cls._write_node(stream, child, indent, context)

	@staticmethod
	def _ind(n):
		return '\t' * n

	@classmethod
	def _write_common_props(cls, stream, obj, indent):
		"""Zapisuje wspolne wlasciwosci: label i descr."""
		ind = cls._ind(indent)
		label = getattr(obj, 'label', '') or ''
		descr = getattr(obj, 'description', '') or ''
		if label:
			stream.write(f'{ind}label "{_atmdl_escape_string(label)}"\n')
		if descr:
			stream.write(f'{ind}descr "{_atmdl_escape_string(descr)}"\n')


# --- Wbudowane funkcje zapisywaczy ---

def _atmdl_write_transform(writer_cls, stream, obj, indent, context):
	"""Zapisuje Transform jako blok 'transformation' z macierza i potomkami."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}transformation {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	mat_str = _atmdl_format_numbers(obj.matrix.flatten())
	stream.write(f'{writer_cls._ind(indent + 1)}matrix [{mat_str}]\n')
	writer_cls._write_children(stream, obj, indent + 1, context)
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
	ref_path = resolver(obj, context)

	if ref_path is None:
		return True  # resolver juz wypisal ostrzezenie

	ind = writer_cls._ind(indent)
	stream.write(f'{ind}shell {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	stream.write(f'{writer_cls._ind(indent + 1)}file "{_atmdl_escape_string(ref_path)}"\n')
	writer_cls._write_children(stream, obj, indent + 1, context)
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_object(writer_cls, stream, obj, indent, context):
	"""Zapisuje ogolny kontener sceny jako pusty shell bez referencji do pliku."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}shell {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
	writer_cls._write_children(stream, obj, indent + 1, context)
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
	stream.write(f'{writer_cls._ind(indent + 1)}radius {float(obj.radius):.16g}\n')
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
	stream.write(f'{writer_cls._ind(indent + 1)}width {float(obj.m_width):.16g}\n')
	stream.write(f'{writer_cls._ind(indent + 1)}color {_atmdl_format_color(obj.getColor())}\n')
	for point in getattr(obj, 'm_points', []):
		stream.write(f'{writer_cls._ind(indent + 1)}point [{_atmdl_format_numbers(point)}]\n')
	stream.write(f'{ind}}}\n')
	return True


def _atmdl_write_annotation_plane(writer_cls, stream, obj, indent, context):
	"""Zapisuje AnnotationPlane z centrum, normalna i rozmiarem."""
	ind = writer_cls._ind(indent)
	stream.write(f'{ind}plane {{\n')
	writer_cls._write_common_props(stream, obj, indent + 1)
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
		time_s = max(0.0, float(getattr(frame, 'msec', 0)) / 1000.0)
		stream.write(f'{writer_cls._ind(indent + 3)}time {time_s:.16g}\n')
		transform = getattr(frame, 'transform', None)
		if transform is None:
			transform = Transform()
		stream.write(
			f'{writer_cls._ind(indent + 3)}matrix '
			f'[{_atmdl_format_numbers(transform.matrix.flatten())}]\n'
		)
		stream.write(f'{writer_cls._ind(indent + 2)}}}\n')
	stream.write(f'{writer_cls._ind(indent + 1)}}}\n')
	writer_cls._write_children(stream, obj, indent + 1, context)
	stream.write(f'{ind}}}\n')
	return True


# --- Rejestracja wbudowanych zapisywaczy ---
# Rejestracja od ogolnych do szczegolowych: ostatnio zarejestrowany
# trafia na poczatek listy i jest sprawdzany jako pierwszy.

WriterATMDL.register_writer(
	lambda obj: isinstance(obj, Transform),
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
	lambda obj: type(obj) is Object,
	_atmdl_write_object,
)
