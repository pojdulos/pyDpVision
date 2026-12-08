"""Bounded collector and disabled timing-path regressions."""

from __future__ import annotations

import logging
import json

from dpVision import performance


def test_performance_trace_does_not_read_clock_while_debug_is_disabled(monkeypatch):
    monkeypatch.setattr(performance._LOGGER, "level", logging.WARNING)

    def fail_clock():
        raise AssertionError("disabled diagnostic path read the clock")

    monkeypatch.setattr(performance.time, "perf_counter", fail_clock)
    trace = performance.PerformanceTrace(source="unit", mode="disabled")
    assert isinstance(trace.operation_id, str) and trace.operation_id
    assert trace.started is None


def test_benchmark_collector_caps_raw_samples_and_resets_cleanly():
    performance.set_metrics_enabled(True)
    performance.reset_metrics()
    try:
        for value in range(performance._METRIC_MAX_SAMPLES + 3):
            performance.record_metric("sample", sample=value)
        snapshot = performance.metric_snapshot(reset=True)
        assert snapshot["counts"]["sample"] == performance._METRIC_MAX_SAMPLES + 3
        assert len(snapshot["samples"]["sample"]) == performance._METRIC_MAX_SAMPLES
        assert snapshot["samples"]["sample"][0] == 3.0
        sample_stats = snapshot["samples_recent_window"]["sample"]
        assert sample_stats["total_count"] == performance._METRIC_MAX_SAMPLES + 3
        assert sample_stats["retained_count"] == performance._METRIC_MAX_SAMPLES
        assert sample_stats["truncated_count"] == 3
        assert performance.metric_snapshot()["counts"] == {}
    finally:
        performance.set_metrics_enabled(False)


def test_toggle_preserves_snapshot_and_frame_counts_are_per_viewer(monkeypatch):
    class Viewer:
        pass

    ticks = iter((1.0, 1.01, 2.0))
    monkeypatch.setattr(performance.time, "perf_counter", lambda: next(ticks))
    performance.set_metrics_enabled(True)
    performance.reset_metrics()
    viewer_a, viewer_b = Viewer(), Viewer()
    try:
        performance.record_frame(viewer_a, 0.002)
        performance.record_frame(viewer_b, 0.003)
        performance.record_frame(viewer_a, 0.004)
        performance.set_metrics_enabled(False)
        snapshot = performance.metric_snapshot()
        assert snapshot["counts_full_session"]["paintGL.calls"] == 3
        assert snapshot["per_viewer"]["viewer-01"]["counts_full_session"]["paintGL.calls"] == 2
        assert snapshot["per_viewer"]["viewer-02"]["counts_full_session"]["paintGL.calls"] == 1
        assert snapshot["per_viewer"]["viewer-01"]["samples_recent_window"][
            "paintGL.interval_seconds"]["total_count"] == 1
        performance.set_metrics_enabled(True)
        assert performance.metric_snapshot()["counts_full_session"]["paintGL.calls"] == 3
    finally:
        performance.set_metrics_enabled(False)
        performance.reset_metrics()


def test_metric_key_cardinality_is_bounded(monkeypatch):
    monkeypatch.setattr(performance, "_METRIC_CARDINALITY_LIMIT", 4)
    performance.set_metrics_enabled(True)
    performance.reset_metrics()
    try:
        for index in range(20):
            performance.record_metric(f"key.{index}", sample=index)
        snapshot = performance.metric_snapshot()
        assert len(snapshot["counts_full_session"]) <= 4
        assert "metrics.cardinality_overflow" in snapshot["counts_full_session"]
    finally:
        performance.set_metrics_enabled(False)
        performance.reset_metrics()


def test_export_preserves_collected_results_after_toggle(tmp_path):
    performance.set_metrics_enabled(True)
    performance.reset_metrics()
    try:
        performance.record_metric("export.probe", 3, sample=1.25)
        performance.set_metrics_enabled(False)
        target = tmp_path / "metrics.json"
        performance.export_metrics(target, metadata={"scope": "test"})
        exported = json.loads(target.read_text(encoding="utf-8"))
        assert exported["collector"]["counts_full_session"]["export.probe"] == 3
        assert exported["metadata"]["scope"] == "test"
        assert performance.metric_snapshot()["counts_full_session"]["export.probe"] == 3
    finally:
        performance.reset_metrics()


