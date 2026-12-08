"""Low overhead DEBUG timing events for import and rendering diagnostics."""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import datetime, timezone
import json
import os
import time
import uuid
import threading
import weakref
import platform
from collections import Counter, deque


_LOGGER = logging.getLogger("dpVision.performance")
_ORIGINS = OrderedDict()
_OPERATION_CONTEXTS = {}
_MAX_ORIGINS = 128
_ORIGINS_LOCK = threading.Lock()
_MILESTONES = weakref.WeakKeyDictionary()
_OBJECT_OPERATIONS = weakref.WeakKeyDictionary()
_METRICS_ENABLED = False
_METRIC_COUNTS = Counter()
_METRIC_SAMPLES = {}
_METRIC_SAMPLE_TOTALS = Counter()
_METRIC_CARDINALITY_LIMIT = 64
_METRIC_MAX_SAMPLES = 4096
_FRAME_LAST = weakref.WeakKeyDictionary()
_FRAME_VIEW_IDS = weakref.WeakKeyDictionary()
_FRAME_VIEW_METRICS = {}
_FRAME_VIEW_LIMIT = 16
_FRAME_VIEW_COUNT = 0
_METRICS_LOCK = threading.RLock()


def metrics_enabled():
    """Return whether bounded performance metrics are currently collected."""
    return _METRICS_ENABLED


def set_metrics_enabled(enabled):
    """Toggle collection without discarding the current session's results."""
    global _METRICS_ENABLED
    enabled = bool(enabled)
    if _METRICS_ENABLED and not enabled:
        with _METRICS_LOCK:
            _FRAME_LAST.clear()
    _METRICS_ENABLED = enabled


def reset_metrics():
    """Start a new measurement session and clear all retained metric state."""
    global _FRAME_VIEW_COUNT
    with _METRICS_LOCK:
        _METRIC_COUNTS.clear()
        _METRIC_SAMPLES.clear()
        _METRIC_SAMPLE_TOTALS.clear()
        _FRAME_LAST.clear()
        _FRAME_VIEW_IDS.clear()
        _FRAME_VIEW_METRICS.clear()
        _FRAME_VIEW_COUNT = 0


def record_metric(name, value=1, *, sample=None):
    """Record a bounded full-session counter and optional recent-window sample."""
    if not _METRICS_ENABLED:
        return
    name = str(name)[:96]
    with _METRICS_LOCK:
        if name not in _METRIC_COUNTS and len(_METRIC_COUNTS) >= _METRIC_CARDINALITY_LIMIT - 1:
            name = "metrics.cardinality_overflow"
        _METRIC_COUNTS[name] += value
        if sample is not None:
            if name not in _METRIC_SAMPLE_TOTALS and len(_METRIC_SAMPLE_TOTALS) >= _METRIC_CARDINALITY_LIMIT - 1:
                name = "metrics.cardinality_overflow"
            samples = _METRIC_SAMPLES.get(name)
            if samples is None:
                samples = _METRIC_SAMPLES[name] = deque(maxlen=_METRIC_MAX_SAMPLES)
            _METRIC_SAMPLE_TOTALS[name] += 1
            samples.append(float(sample))


def record_upload(resource, byte_count, elapsed_seconds=None):
    """Record one logical GL upload call without inspecting its payload."""
    if not _METRICS_ENABLED:
        return
    record_metric("upload." + resource + ".calls")
    record_metric("upload." + resource + ".logical_bytes", int(byte_count))
    if elapsed_seconds is not None:
        record_metric("upload." + resource + ".call_seconds", sample=elapsed_seconds)


def record_frame(viewer, elapsed_seconds):
    """Record callback duration and callback interval for an enabled viewer."""
    global _FRAME_VIEW_COUNT
    if not _METRICS_ENABLED:
        return
    now = time.perf_counter()
    with _METRICS_LOCK:
        previous = _FRAME_LAST.get(viewer)
        _FRAME_LAST[viewer] = now
        view_id = _FRAME_VIEW_IDS.get(viewer)
        if view_id is None:
            if _FRAME_VIEW_COUNT < _FRAME_VIEW_LIMIT:
                _FRAME_VIEW_COUNT += 1
                view_id = f"viewer-{_FRAME_VIEW_COUNT:02d}"
                _FRAME_VIEW_IDS[viewer] = view_id
                _FRAME_VIEW_METRICS[view_id] = {"counts": Counter(), "samples": {}, "totals": Counter()}
            else:
                view_id = "viewer-overflow"
                _FRAME_VIEW_METRICS.setdefault(
                    view_id, {"counts": Counter(), "samples": {}, "totals": Counter()})
        values = {"paintGL.cpu_seconds": float(elapsed_seconds)}
        if previous is not None:
            values["paintGL.interval_seconds"] = now - previous
        _record_frame_values_locked("all_viewers", values, update_global=True)
        _record_frame_values_locked(view_id, values)


def _record_frame_values_locked(view_id, values, *, update_global=False):
    stats = _FRAME_VIEW_METRICS.setdefault(
        view_id, {"counts": Counter(), "samples": {}, "totals": Counter()})
    stats["counts"]["paintGL.calls"] += 1
    if update_global:
        _METRIC_COUNTS["paintGL.calls"] += 1
    for name, value in values.items():
        samples = stats["samples"].get(name)
        if samples is None:
            samples = stats["samples"][name] = deque(maxlen=_METRIC_MAX_SAMPLES)
        stats["totals"][name] += 1
        samples.append(value)
        if update_global:
            _METRIC_SAMPLE_TOTALS[name] += 1
            global_samples = _METRIC_SAMPLES.get(name)
            if global_samples is None:
                global_samples = _METRIC_SAMPLES[name] = deque(maxlen=_METRIC_MAX_SAMPLES)
            global_samples.append(value)


def _sample_summary(samples, total):
    retained = len(samples)
    return {"values_recent": list(samples), "total_count": int(total),
            "retained_count": retained, "truncated_count": max(0, int(total) - retained)}


def metric_snapshot(*, reset=False):
    """Return a thread-safe snapshot with lifetime counts and recent samples.

    Sample distributions retain their most recent 4,096 observations per key;
    counters and sample totals cover the complete session since ``reset_metrics``.
    """
    global _FRAME_VIEW_COUNT
    with _METRICS_LOCK:
        distributions = {key: _sample_summary(values, _METRIC_SAMPLE_TOTALS[key])
                         for key, values in _METRIC_SAMPLES.items()}
        per_viewer = {}
        for view_id, stats in _FRAME_VIEW_METRICS.items():
            per_viewer[view_id] = {
                "counts_full_session": dict(stats["counts"]),
                "samples_recent_window": {
                    key: _sample_summary(values, stats["totals"][key])
                    for key, values in stats["samples"].items()},
            }
        result = {
            "enabled_at_snapshot": _METRICS_ENABLED,
            "aggregation_scope": "counts and sample totals cover full session; values are recent windows",
            "counts_full_session": dict(_METRIC_COUNTS),
            "samples_recent_window": distributions,
            "per_viewer": per_viewer,
            # R01 aliases remain for scripts already using the first schema.
            "counts": dict(_METRIC_COUNTS),
            "samples": {key: list(values) for key, values in _METRIC_SAMPLES.items()},
        }
        if reset:
            _METRIC_COUNTS.clear()
            _METRIC_SAMPLES.clear()
            _METRIC_SAMPLE_TOTALS.clear()
            _FRAME_VIEW_METRICS.clear()
            _FRAME_VIEW_IDS.clear()
            _FRAME_LAST.clear()
            _FRAME_VIEW_COUNT = 0
    return result


def export_metrics(path, *, metadata=None):
    """Write the current collector snapshot as explicit opt-in JSON export."""
    document = {
        "schema_version": "dpvision-performance-metrics-1.0",
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "application_revision": os.environ.get("PYDPVISION_REVISION"),
        "python": platform.python_version(),
        "scope": "bounded in-process diagnostics; OpenGL call return is not GPU completion or presentation",
        "metadata": metadata or {},
        "collector": metric_snapshot(reset=False),
    }
    target = os.fspath(path)
    with open(target, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return document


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
    if not _LOGGER.isEnabledFor(logging.DEBUG):
        return True
    with _ORIGINS_LOCK:
        marks = _MILESTONES.setdefault(obj, set())
        if milestone in marks:
            return False
        marks.add(milestone)
        return True


class PerformanceTrace:
    """Emit correlated monotonic phase timings without evaluating log payloads."""

    def __init__(self, operation_id=None, *, source=None, mode=None):
        self.source = source
        self.mode = mode
        self.enabled = _LOGGER.isEnabledFor(logging.DEBUG)
        # Preserve the public, always-present correlation identifier. UUID
        # creation is existing behavior; only the disabled clock read is
        # removed so callers can safely pass the ID to worker processes.
        self.operation_id = operation_id or uuid.uuid4().hex
        self.started = None
        if self.enabled:
            self.started = time.perf_counter()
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
        if self.operation_id is None:
            self.operation_id = uuid.uuid4().hex
        if self.started is None:
            self.started = time.perf_counter()
        with _ORIGINS_LOCK:
            origin_missing = self.operation_id not in _ORIGINS
        if origin_missing:
            self._remember_origin()
        log_event(self.operation_id, name, source=self.source,
                  mode=self.mode, **context)
