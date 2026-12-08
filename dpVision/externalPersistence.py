"""Helpers for conservative external-object persistence bookkeeping."""

from __future__ import annotations

import copy
import logging
import os
from .fingerprint import FingerprintStatus
from .parser import Parser

logger = logging.getLogger(__name__)


def _representation_paths(obj, *, discovered_paths=None):
	paths = []
	ref = Parser.get_source_reference(obj)
	if ref:
		if ref["kind"] == "file":
			parser_cls = Parser.get_parser_class(ref["path"])
			# Scene documents describe the workspace; they are not external assets
			# owned by the objects they reference.
			if parser_cls is None or not getattr(parser_cls, "is_scene_document_parser", False):
				paths.append(ref["path"])
			if (discovered_paths is not None
					and parser_cls is not None
					and not getattr(parser_cls, "is_scene_document_parser", False)):
				paths.extend(discovered_paths)
			elif parser_cls is not None and not getattr(parser_cls, "is_scene_document_parser", False):
				try:
					representation = parser_cls.get_representation_paths(obj, ref["path"])
					if representation:
						paths.extend(representation)
				except (OSError, ValueError, TypeError):
					pass
		elif ref["kind"] == "dicom_series":
			paths.extend(ref.get("files", ()))
	baseline = getattr(obj, "_saved_content_baselines", {}).get("external")
	for evidence in getattr(baseline, "file_stats", ()):
		if evidence and evidence[0] not in paths:
			paths.append(evidence[0])
	return tuple(dict.fromkeys(paths))


def record_loaded_external_baseline(obj):
	"""Record a full-content baseline only when all referenced files exist."""
	ref = Parser.get_source_reference(obj)
	def failed(reason):
		logger.debug(
			"External baseline registration failed label=%r type=%s id=%#x reason=%s source=%r",
			getattr(obj, "label", ""), type(obj).__name__, id(obj), reason, ref)
		return False

	discovered_paths = None
	if ref and ref.get("kind") == "file":
		parser_cls = Parser.get_parser_class(ref["path"])
		if parser_cls is not None and not getattr(parser_cls, "is_scene_document_parser", False):
			try:
				inspect = getattr(parser_cls, "_inspect_representation_paths", None)
				if callable(inspect):
					discovered_paths, complete = inspect(obj, ref["path"])
					if not complete:
						return failed("external representation is incomplete")
				elif (hasattr(parser_cls, "is_representation_complete")
					and not parser_cls.is_representation_complete(obj, ref["path"])):
					return failed("external representation is incomplete")
			except (OSError, ValueError, TypeError):
				return failed("external representation inspection failed")
	paths = _representation_paths(obj, discovered_paths=discovered_paths)
	if not paths:
		return failed("no external representation paths were found")
	result = obj.external_content_fingerprint()
	if result.status is not FingerprintStatus.SUPPORTED:
		return failed(result.reason or "fingerprint content is unsupported")
	if not obj.record_saved_content_fingerprint(result, kind="external", paths=paths):
		return failed("fingerprint or external file evidence could not be registered")
	logger.debug(
		"External baseline registered label=%r type=%s id=%#x source=%r files=%d",
		getattr(obj, "label", ""), type(obj).__name__, id(obj), ref, len(paths))
	return True


def record_verified_save(obj, parser_cls, path, before):
	"""Record an accepted export when object content stayed stable while writing.

	A parser roundtrip is not a general fidelity measure: valid formats may omit
	object metadata such as labels. File evidence and the external-content
	fingerprint provide the persistence baseline without reloading the output.
	"""
	from .fingerprint import FingerprintStatus

	after = obj.external_content_fingerprint()
	if (before.status is not FingerprintStatus.SUPPORTED
			 or after.status is not FingerprintStatus.SUPPORTED
			 or before.digest != after.digest):
		return False
	paths = parser_cls.get_representation_paths(obj, path)
	if (paths is None or (hasattr(parser_cls, "is_representation_complete")
			and not parser_cls.is_representation_complete(obj, path))):
		return False
	return obj.record_saved_content_fingerprint(
		before, kind="external", paths=paths)


def save_external_object(obj, path, **save_options):
	"""Save through the registered parser and report accepted stable content."""
	parser_cls = Parser.get_save_parser_class(obj, path)
	if parser_cls is None:
		return False, False
	try:
		return Parser.save_with_result(obj, path, **save_options)
	except Exception:
		return False, False


def canonical_path(path):
	"""Return a normalized key for comparing filesystem destinations."""
	return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def collect_external_path_owners(roots):
	"""Map every referenced representation file to live external object ids."""
	owners = {}
	def visit(node):
		if node is None:
			return
		for path in _representation_paths(node):
			owners.setdefault(canonical_path(path), set()).add(id(node))
		children = getattr(node, "children", None)
		if callable(children):
			for child in children() or ():
				visit(child)
	for root in roots or ():
		visit(root)
	return owners


def parser_output_paths(parser_cls, obj, path):
	"""Return parser-predicted files for one write operation."""
	if parser_cls is None:
		return None
	return parser_cls.get_output_paths(obj, path)


def same_output_paths(first, second):
	"""Compare destination sets by canonical filesystem path."""
	if first is None or second is None:
		return False
	return {canonical_path(path) for path in first} == {canonical_path(path) for path in second}


def complete_parser_save(obj, parser_cls, path, before, snapshot, writer_succeeded):
	"""Apply the common source and evidence rules after a parser write."""
	targets = parser_output_paths(parser_cls, obj, path) or ()
	if not writer_succeeded:
		restore_save_bookkeeping(snapshot, targets)
		return False, False
	if not parser_cls.manages_saved_source_reference():
		if isinstance(obj, (list, tuple)):
			Parser.mark_saved_to_path(obj, path)
		else:
			Parser.mark_saved_object_to_path(obj, path)
	if before is None or getattr(parser_cls, "is_scene_document_parser", False):
		return True, None
	# A parser warning indicates that the written representation needs an
	# acknowledged approximation or omitted content. Do not mark the exact
	# in-memory content CLEAN against those files.
	if getattr(obj, "_save_warnings", ()):
		restore_save_bookkeeping(snapshot, targets)
		return True, False
	accepted = record_verified_save(obj, parser_cls, path, before)
	if not accepted:
		restore_save_bookkeeping(snapshot, targets)
	return True, accepted


class ExternalPathProtection:
	"""On-demand ownership and write reservations for external representations."""

	def __init__(self, roots=()):
		self.owners = collect_external_path_owners(roots)
		self.reserved_writes = {}

	def refresh_owners(self, roots):
		"""Refresh live representation owners while retaining write reservations."""
		self.owners = collect_external_path_owners(roots)

	def can_write(self, obj, paths):
		if not paths:
			return False
		for path in paths:
			key = canonical_path(path)
			if any(owner != id(obj) for owner in self.owners.get(key, ())):
				return False
			reserved = self.reserved_writes.get(key)
			if reserved is not None and reserved != id(obj):
				return False
		return True

	def can_write_scene_document(self, paths, obj=None, reservation=None):
		"""Check document destinations against live external representations."""
		if not paths:
			return False
		for path in paths:
			key = canonical_path(path)
			if any(owner != id(obj) for owner in self.owners.get(key, ())):
				return False
			if (key in self.reserved_writes
					and self.reserved_writes[key] != reservation):
				return False
		return True

	def reserve_write(self, obj, paths):
		if not self.can_write(obj, paths):
			return False
		for path in paths:
			self.reserved_writes[canonical_path(path)] = id(obj)
		return True


def capture_save_bookkeeping(obj):
	"""Copy source references and baselines for rollback after unsuccessful writes."""
	snapshot = []
	for node in Parser._iter_source_tracked_objects(obj):
		values = {}
		for name in (
			"source_reference", "source_path", "m_dicom_files", "_saved_content_baselines",
			"_dicom_original_datasets", "_dicom_metadata_modified",
			"_dicom_geometry_modified", "_dicom_pixel_data_modified", "modified",
		):
			value = getattr(node, name, None)
			if name == "_dicom_original_datasets":
				values[name] = (hasattr(node, name), value)
			else:
				values[name] = (hasattr(node, name), copy.deepcopy(value))
		snapshot.append((node, values))
	return snapshot


def restore_save_bookkeeping(snapshot, invalidated_paths=()):
	"""Restore persistence metadata, invalidating baselines for overwritten inputs."""
	invalidated = {canonical_path(path) for path in invalidated_paths}
	for node, values in snapshot:
		old_ref = values.get("source_reference", (False, None))[1]
		old_files = values.get("m_dicom_files", (False, None))[1] or ()
		if old_ref and old_ref.get("kind") == "file":
			old_paths = (old_ref.get("path"),)
		elif old_ref and old_ref.get("kind") == "dicom_series":
			old_paths = tuple(old_ref.get("files", ()))
		else:
			old_paths = tuple(old_files)
		for name in (
			"source_reference", "source_path", "m_dicom_files", "_saved_content_baselines",
			"_dicom_original_datasets", "_dicom_metadata_modified",
			"_dicom_geometry_modified", "_dicom_pixel_data_modified", "modified",
		):
			existed, value = values.get(name, (False, None))
			if existed:
				setattr(node, name, value if name == "_dicom_original_datasets" else copy.deepcopy(value))
			elif hasattr(node, name):
				delattr(node, name)
		if invalidated.intersection(canonical_path(path) for path in old_paths if path):
			baselines = dict(getattr(node, "_saved_content_baselines", {}))
			baselines.pop("external", None)
			node._saved_content_baselines = baselines
