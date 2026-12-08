# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 12:58:12 2023

@author: pojdulos
"""
from PyQt5.QtCore import *
import os

class Parser(QObject):
	progressStarted = pyqtSignal(int, int, int, str)
	progressValueChanged = pyqtSignal(int)
	progressTextChanged = pyqtSignal(str)
	progressFinished = pyqtSignal()

	descr = "Generic parser"
	load_exts = []
	save_exts = []

	parsers = []

	def __init__(self):
		super( Parser, self ).__init__()

	def _emit_progress_started(self, min_value=0, max_value=100, value=0, text=""):
		self.progressStarted.emit(min_value, max_value, value, text)

	def _emit_progress_value(self, value):
		self.progressValueChanged.emit(value)

	def _emit_progress_text(self, text):
		self.progressTextChanged.emit(text)

	def _emit_progress_finished(self):
		self.progressFinished.emit()

	def supports_runtime_cancel(self):
		return True

	def _connect_worker_progress(self, worker):
		if hasattr(worker, 'progressChanged'):
			worker.progressChanged.connect(self.progressValueChanged)
		if hasattr(worker, 'statusChanged'):
			worker.statusChanged.connect(self.progressTextChanged)

	@classmethod
	def regParser(cls):
		if not cls in Parser.parsers:
			print(f"registering parser: {cls.__name__}")
			Parser.parsers.append(cls)
		else:
			print(f"parser: {cls.__name__} already registered")

	@staticmethod
	def unregParser( t ):
		if t in Parser.parsers:
			Parser.parsers.remove(t)

	@staticmethod
	def getLoadExts():
		ext = "All (*.*)"
		for parser in Parser.parsers:
			ext = parser.loadExts(ext)
		return ext

	@staticmethod
	def check_by_content(path):
		return False

	@staticmethod	
	def get_parser_class(path):
		for p in tuple(Parser.parsers):
			if p.canLoadExt(path=path) or p.check_by_content(path=path):
				return p
		return None

	@staticmethod	
	def get_instance(path):
		parser_cls = Parser.get_parser_class(path)
		if parser_cls is None:
			print(f"File format is not supported yet: {path}")
			return None
		if parser_cls.is_not_static():
			return parser_cls(path)
		return SyncParserAdapter(path, parser_cls)

	@staticmethod
	def load(path):
		for parser_cls in tuple(Parser.parsers):
			if parser_cls.canLoadExt(path=path) or parser_cls.check_by_content(path=path):
				obj = parser_cls.load(path)
				if obj is not None:
					obj.label = os.path.basename(path)
					if Parser.get_source_reference(obj) is None:
						Parser.mark_loaded_from_path(obj, path)
					if parser_cls.__name__ != "ParserATMDL":
						# ATMDL applies shell-authored labels and properties after this
						# nested load. Its document boundary records the final baseline.
						from .parsers.parserATMDL import _active_atmdl_document
						if _active_atmdl_document.get() is None:
							from .externalPersistence import record_loaded_external_baseline
							record_loaded_external_baseline(obj)
				return obj
		print(f"File format is not supported yet: {path}")
		return None

	@staticmethod
	def load_document(path, *, strict=False):
		"""Load explicit document roots without the legacy import wrapper."""
		parser_cls = Parser.get_parser_class(path)
		if parser_cls is None or not hasattr(parser_cls, "load_document"):
			return None
		roots = parser_cls.load_document(path, strict=strict)
		if roots is not None:
			Parser.mark_loaded_from_path(roots, path)
		return roots
	
	@staticmethod
	def save(obj, path, **save_options):
		"""Save through the selected parser, forwarding explicit format options."""
		succeeded, _accepted = Parser.save_with_result(obj, path, **save_options)
		return succeeded

	@staticmethod
	def save_with_result(obj, path, **save_options):
		"""Save and report whether this write established stable content evidence."""
		_, fext = os.path.splitext(path)
		fext = fext.lower()
		Parser.clear_save_warnings(obj)
		for parser_cls in Parser.parsers:
			if not parser_cls.canSaveExt(fext):
				continue
			from .externalPersistence import (
				capture_save_bookkeeping, complete_parser_save,
				parser_output_paths, restore_save_bookkeeping,
			)
			state = capture_save_bookkeeping(obj)
			targets = parser_output_paths(parser_cls, obj, path) or ()
			try:
				before = None
				if (not isinstance(obj, (list, tuple))
						and hasattr(obj, "external_content_fingerprint")
						and not getattr(parser_cls, "is_scene_document_parser", False)):
					before = obj.external_content_fingerprint()
				result = parser_cls.save(obj, path, **save_options) if save_options else parser_cls.save(obj, path)
				return complete_parser_save(obj, parser_cls, path, before, state, result)
			except Exception:
				restore_save_bookkeeping(state, targets)
				raise
		return False, False

	@classmethod
	def get_output_paths(cls, obj, path):
		"""Return every file a save operation may write, or ``None`` if unknown."""
		return (os.path.abspath(os.fspath(path)),)

	@classmethod
	def get_representation_paths(cls, obj, path):
		"""Return files whose presence and stats support a saved representation."""
		return cls.get_output_paths(obj, path)

	@staticmethod
	def _normalize_path(path):
		"""Return one normalized absolute filesystem path."""
		return os.path.abspath(os.path.normpath(os.fspath(path)))

	@staticmethod
	def _normalize_source_reference(source_reference):
		"""Return one normalized source-reference mapping or ``None``."""
		if not isinstance(source_reference, dict):
			return None
		kind = str(source_reference.get("kind", "")).strip().lower()
		if kind == "file":
			path = source_reference.get("path", None)
			if path is None or not str(path).strip():
				return None
			return {
				"kind": "file",
				"path": Parser._normalize_path(path),
			}
		if kind == "dicom_series":
			files = source_reference.get("files", [])
			if not isinstance(files, (list, tuple)):
				return None
			normalized_files = [
				Parser._normalize_path(path)
				for path in files
				if path is not None and str(path).strip()
			]
			if not normalized_files:
				return None
			return {
				"kind": "dicom_series",
				"files": normalized_files,
			}
		return None

	@staticmethod
	def _iter_source_tracked_objects(obj):
		"""Yield one object subtree that should share the same source reference."""
		if obj is None:
			return
		if isinstance(obj, (list, tuple, set)):
			for item in obj:
				yield from Parser._iter_source_tracked_objects(item)
			return

		yield obj
		children_getter = getattr(obj, "children", None)
		if callable(children_getter):
			for child in children_getter() or []:
				yield from Parser._iter_source_tracked_objects(child)

	@staticmethod
	def set_source_reference(obj, source_reference, overwrite_existing=True):
		"""Attach one normalized source reference to an object subtree.

		Parameters
		----------
		overwrite_existing:
		    Gdy False, wezly juz posiadajace wlasne source_reference nie zostana
		    nadpisane. Jest to istotne np. dla scen ATMDL, gdzie korzen sceny
		    powinien pamietac plik sceny, ale dzieci-shell musza zachowac swoje
		    oryginalne pliki geometrii.
		"""
		normalized = Parser._normalize_source_reference(source_reference)
		if normalized is None:
			return False

		for node in Parser._iter_source_tracked_objects(obj):
			if (not overwrite_existing) and Parser.get_source_reference(node) is not None:
				continue
			if normalized["kind"] == "file":
				node.source_reference = {
					"kind": "file",
					"path": normalized["path"],
				}
				setattr(node, "source_path", normalized["path"])
			elif normalized["kind"] == "dicom_series":
				node.source_reference = {
					"kind": "dicom_series",
					"files": list(normalized["files"]),
				}
				if hasattr(node, "m_dicom_files"):
					node.m_dicom_files = list(normalized["files"])
		return True

	@staticmethod
	def get_source_reference(obj):
		"""Return one normalized source reference inferred from object state."""
		if obj is None:
			return None

		explicit_reference = Parser._normalize_source_reference(getattr(obj, "source_reference", None))
		if explicit_reference is not None:
			return explicit_reference

		dicom_files = getattr(obj, "m_dicom_files", None)
		if isinstance(dicom_files, (list, tuple)):
			normalized_dicom_reference = Parser._normalize_source_reference(
				{"kind": "dicom_series", "files": list(dicom_files)}
			)
			if normalized_dicom_reference is not None:
				return normalized_dicom_reference

		for attr_name in ("source_path", "file_path", "path", "m_source_path"):
			path_value = getattr(obj, attr_name, None)
			if isinstance(path_value, str) and path_value.strip():
				return Parser._normalize_source_reference(
					{"kind": "file", "path": path_value}
				)

		return None

	@staticmethod
	def mark_loaded_from_path(obj, path):
		"""Record one file-based origin for freshly loaded nodes lacking their own source."""
		return Parser.set_source_reference(
			obj,
			{"kind": "file", "path": path},
			overwrite_existing=False,
		)

	@staticmethod
	def mark_saved_to_path(obj, path):
		"""Record one latest saved location for an object subtree."""
		return Parser.set_source_reference(obj, {"kind": "file", "path": path})

	@staticmethod
	def mark_saved_object_to_path(obj, path):
		"""Record a saved location on one object without changing child references."""
		normalized = Parser._normalize_source_reference({"kind": "file", "path": path})
		if obj is None or normalized is None:
			return False
		obj.source_reference = normalized
		obj.source_path = normalized["path"]
		return True

	@staticmethod
	def clear_save_warnings(obj):
		"""Remove accumulated save warnings from an object subtree."""
		for node in Parser._iter_source_tracked_objects(obj):
			if hasattr(node, "_save_warnings"):
				node._save_warnings = []

	@staticmethod
	def add_save_warning(obj, message):
		"""Append one save warning to an object subtree."""
		message = str(message).strip()
		if not message:
			return
		for node in Parser._iter_source_tracked_objects(obj):
			warnings = list(getattr(node, "_save_warnings", []))
			if message not in warnings:
				warnings.append(message)
			node._save_warnings = warnings

	@staticmethod
	def consume_save_warnings(obj):
		"""Return and clear save warnings collected on an object subtree."""
		collected = []
		seen = set()
		for node in Parser._iter_source_tracked_objects(obj):
			for message in getattr(node, "_save_warnings", []):
				if message in seen:
					continue
				seen.add(message)
				collected.append(message)
			if hasattr(node, "_save_warnings"):
				node._save_warnings = []
		return collected

	@staticmethod
	def get_save_parser_class(obj, path):
		_, fext = os.path.splitext(path)
		fext = fext.lower()
		for parser in Parser.parsers:
			if parser.canSaveExt(fext) and parser.canSaveObject(obj):
				return parser
		return None

	@staticmethod
	def getSaveParsers(obj):
		result = []
		for parser in Parser.parsers:
			if parser.canSaveObject(obj):
				result.append(parser)
		return result

	@staticmethod
	def getSaveExts(obj):
		filters = []
		for parser in Parser.getSaveParsers(obj):
			if len(parser.save_exts):
				patterns = ' '.join([f'*{ext}' for ext in parser.save_exts])
				filters.append(f"{parser.descr} ({patterns})")
		return ';;'.join(filters)
	
	@staticmethod	
	def inPlugin():
		return False
	
	###### CLASS METHODS #####
	@classmethod
	def	is_not_static(cls):
		return False

	@classmethod
	def canLoadExt(cls, path=None):
		if path:
			return path.endswith(tuple(cls.load_exts))
		return False

	@classmethod
	def canSaveExt(cls, ext):
		return ext in cls.save_exts

	@classmethod
	def canSaveObject(cls, obj):
		return False

	@classmethod
	def supports_save_progress(cls):
		return False

	@classmethod
	def manages_saved_source_reference(cls):
		"""Return True when the parser updates source_reference on save by itself."""
		return False

	@classmethod
	def loadExts(cls, ext):
		if len(cls.load_exts):
			if len(ext):
				ext = ext + ";;"
			ext = ext + cls.descr + " ("
			for e in cls.load_exts:
				ext = ext + "*" + e + ";"

			ext = ext[:-1] + ')'
		return ext


class ThreadedParser(Parser):
	loadingFinished = pyqtSignal(object)
	errorOccurred = pyqtSignal()

	def __init__(self, path, worker, worker_method_name, progress_text=""):
		super().__init__()
		self.path = path
		self._thread = QThread()
		self._worker = worker
		self._worker_method_name = worker_method_name
		self._progress_text = progress_text or "Wczytywanie pliku"
		self._cancel_requested = False
		self._completion_emitted = False

	def _cleanup_thread(self):
		if self._thread is not None:
			self._thread.quit()
			self._thread.wait()
		if self._worker is not None:
			self._worker.deleteLater()
		if self._thread is not None:
			self._thread.deleteLater()
		self._worker = None
		self._thread = None

	def _transform_loaded_data(self, data):
		return data

	def _error_prefix(self):
		return self.__class__.__name__

	def on_loading_finished(self, data):
		if self._completion_emitted:
			return
		self._completion_emitted = True
		obj = self._transform_loaded_data(data)
		self._cleanup_thread()
		self._emit_progress_finished()
		self.loadingFinished.emit(obj)

	def on_loading_error(self, msg):
		if self._completion_emitted:
			return
		self._completion_emitted = True
		self._cleanup_thread()
		self._emit_progress_finished()
		if msg != "Przerwano":
			print(f"{self._error_prefix()}: {msg}")
		self.errorOccurred.emit()

	def _on_thread_finished(self):
		if self._completion_emitted:
			return
		if self._cancel_requested:
			self.on_loading_error("Przerwano")
		else:
			self.on_loading_error("Watek zakonczyl sie bez wyniku")

	def on_stop_loading(self):
		if self._worker is not None and hasattr(self._worker, 'stop'):
			self._worker.stop()
		self._cancel_requested = True
		self._emit_progress_text("Cancelling... Please wait...")
		if self._thread is not None:
			self._thread.quit()

	def load_async(self, progressBar=None):
		self._cancel_requested = False
		self._completion_emitted = False
		self._emit_progress_started(0, 100, 0, self._progress_text)
		self._connect_worker_progress(self._worker)
		self._worker.moveToThread(self._thread)
		self._thread.started.connect(getattr(self._worker, self._worker_method_name))
		self._thread.finished.connect(self._on_thread_finished)
		self._worker.loadingFinished.connect(self.on_loading_finished)
		self._worker.errorOccurred.connect(self.on_loading_error)
		self._thread.start()


class SyncLoadWorker(QObject):
	loadingFinished = pyqtSignal(object)
	errorOccurred = pyqtSignal(str)
	statusChanged = pyqtSignal(str)

	def __init__(self, parser_cls, path):
		super().__init__()
		self._parser_cls = parser_cls
		self._path = path
		self._is_running = True

	def stop(self):
		self._is_running = False

	def run(self):
		try:
			self.statusChanged.emit(f"Wczytywanie {self._parser_cls.descr}")
			obj = self._parser_cls.load(self._path)
			if not self._is_running:
				self.errorOccurred.emit("Przerwano")
				return
			if obj is None:
				raise ValueError("Parser zwrocil pusty wynik")
			self.loadingFinished.emit(obj)
		except Exception as exc:
			self.errorOccurred.emit(str(exc))


class SyncParserAdapter(ThreadedParser):
	def __init__(self, path, parser_cls):
		self._parser_cls = parser_cls
		super().__init__(
			path,
			SyncLoadWorker(parser_cls, path),
			'run',
			f"Wczytywanie {parser_cls.descr}",
		)

	def load_async(self, progressBar=None):
		self._cancel_requested = False
		self._completion_emitted = False
		self._emit_progress_started(0, 0, 0, self._progress_text)
		self._connect_worker_progress(self._worker)
		self._worker.moveToThread(self._thread)
		self._thread.started.connect(getattr(self._worker, self._worker_method_name))
		self._thread.finished.connect(self._on_thread_finished)
		self._worker.loadingFinished.connect(self.on_loading_finished)
		self._worker.errorOccurred.connect(self.on_loading_error)
		self._thread.start()

	def _error_prefix(self):
		return f"{self._parser_cls.__name__}"

	def supports_runtime_cancel(self):
		return False
