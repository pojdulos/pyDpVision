"""Low overhead DEBUG timing events for import and rendering diagnostics."""

from __future__ import annotations

import logging
from collections import OrderedDict
import time
import uuid
import threading
import weakref


_LOGGER = logging.getLogger("dpVision.performance")
_ORIGINS = OrderedDict()
_OPERATION_CONTEXTS = {}
_MAX_ORIGINS = 128
_ORIGINS_LOCK = threading.Lock()
_MILESTONES = weakref.WeakKeyDictionary()
_OBJECT_OPERATIONS = weakref.WeakKeyDictionary()


def register_object_operation(obj, operation_id):
    """Associate timing context only while performance diagnostics are enabled."""
    if not _LOGGER.isEnabledFor(logging.DEBUG):
        return
    with _ORIGINS_LOCK:
        _OBJECT_OPERATIONS[obj] = operation_id


def object_operation_id(obj):
    """Return the ephemeral timing operation associated with an object."""
    if not _LOGGER.isEnabledFor(logging.DEBUG):
        return None
    with _ORIGINS_LOCK:
        return _OBJECT_OPERATIONS.get(obj)


def log_event(operation_id, name, **context):
    """Log one event relative to its registered monotonic operation start."""
    if not _LOGGER.isEnabledFor(logging.DEBUG):
        return
    now = time.perf_counter()
    with _ORIGINS_LOCK:
        started = _ORIGINS.get(operation_id)
        operation_context = dict(_OPERATION_CONTEXTS.get(operation_id, {}))
    _LOGGER.debug("E57_PERF %s", {
        "operation_id": operation_id, "event": str(name),
        "elapsed_seconds": None if started is None else now - started,
        "origin_available": started is not None, **operation_context, **context,
    })


def mark_once(obj, milestone):
    """Return true once per Python object and named render milestone."""
    with _ORIGINS_LOCK:
        marks = _MILESTONES.setdefault(obj, set())
        if milestone in marks:
            return False
        marks.add(milestone)
        return True


class PerformanceTrace:
    """Emit correlated monotonic phase timings without evaluating log payloads."""

    def __init__(self, operation_id=None, *, source=None, mode=None):
        self.operation_id = operation_id or uuid.uuid4().hex
        self.started = time.perf_counter()
        self.source = source
        self.mode = mode
        self.enabled = _LOGGER.isEnabledFor(logging.DEBUG)
        if self.enabled:
            self._remember_origin()

    def _remember_origin(self):
        """Store a bounded monotonic origin for enabled diagnostics."""
        with _ORIGINS_LOCK:
            _ORIGINS[self.operation_id] = self.started
            _OPERATION_CONTEXTS[self.operation_id] = {
                "source": self.source, "mode": self.mode}
            _ORIGINS.move_to_end(self.operation_id)
            while len(_ORIGINS) > _MAX_ORIGINS:
                expired, _ = _ORIGINS.popitem(last=False)
                _OPERATION_CONTEXTS.pop(expired, None)

    def event(self, name, **context):
        if not _LOGGER.isEnabledFor(logging.DEBUG):
            return
        with _ORIGINS_LOCK:
            origin_missing = self.operation_id not in _ORIGINS
        if origin_missing:
            self._remember_origin()
        log_event(self.operation_id, name, source=self.source,
                  mode=self.mode, **context)
