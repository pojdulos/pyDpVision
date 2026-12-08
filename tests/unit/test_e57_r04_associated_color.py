"""Associated JPEG behavior across spherical and Cartesian E57 GUI imports."""
from __future__ import annotations

import gc
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dpVision.parsers.parserE57 import E57LoaderWorker, ParserE57, _iter_sphere_grids
from dpVision.parsers.e57_color_image import load_associated_color_jpeg
from dpVision.performance import PerformanceTrace


def _fixture_generator():
    script = Path(__file__).parents[2] / "tests" / "fixtures" / "e57_associated_fixture.py"
    spec = importlib.util.spec_from_file_location("r04_fixture", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(path, mode, enabled=True):
    worker = E57LoaderWorker(str(path), mode, enabled)
    emitted, failed = [], []
    worker.loadingFinished.connect(emitted.append)
    worker.errorOccurred.connect(failed.append)
    worker.run()
    assert not failed, failed
    assert len(emitted) == 1
    return emitted[0]


def _jpeg(path, shape):
    h, w = shape
    y, x = np.indices((h, w))
    rgb = np.stack(((x * 37 + y * 11) % 256,
                    (x * 13 + y * 43) % 256,
                    (x * 19 + y * 29) % 256), axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(path, quality=100, subsampling=0)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def test_cartesian_gui_modes_use_sidecar_and_disable_returns_source_rgb(tmp_path):
    fixture = _fixture_generator()
    source = tmp_path / "organized.e57"
    expected = fixture.write_fixture(source, scan_count=2)
    sidecars = [tmp_path / f"organized_{index}_color.jpg" for index in range(2)]
    decoded = [_jpeg(sidecar, expected["shape"]) for sidecar in sidecars]

    for mode in ("spherical", "cartesian_resident", "cartesian_disk"):
        root = _run(source, mode, True)
        grids = list(_iter_sphere_grids(root))
        assert len(grids) == 2
        if mode == "cartesian_disk":
            assert all(grid._storage.temporary and not grid.rgb.flags.writeable
                       for grid in grids)
        for index, grid in enumerate(grids):
            assert grid.e57_color_provenance["source"] == "associated_external_jpeg"
            assert grid.e57_color_provenance["filename"] == sidecars[index].name
            if grid.is_cartesian:
                assert (grid.row_index_offset, grid.column_index_offset) == (5, 9)
                assert np.array_equal(grid.rgb, decoded[index])
            else:
                expected_legacy = np.asarray(Image.fromarray(decoded[index]).resize(
                    (grid.w, grid.h), getattr(Image, "Resampling", Image).BILINEAR))
                assert np.array_equal(grid.rgb, expected_legacy)
        with pytest.raises(ValueError, match="external image"):
            ParserE57.save(root, str(tmp_path / "rejected.e57"))
        del root, grids, grid
        gc.collect()

    for mode in ("spherical", "cartesian_resident", "cartesian_disk"):
        root = _run(source, mode, False)
        grids = list(_iter_sphere_grids(root))
        assert len(grids) == 2
        for grid in grids:
            assert grid.e57_color_provenance["source"] == "embedded_e57_point_rgb"
            if grid.is_cartesian:
                assert tuple(grid.rgb[0, 0]) == (255, 0, 0)
        del root, grid
        gc.collect()


def test_between_point_layout_precedence_and_legacy_resampling(tmp_path):
    fixture = _fixture_generator()
    source = tmp_path / "layout.e57"
    expected = fixture.write_fixture(source)
    indexed = tmp_path / "layout_0_color.jpg"
    generic = tmp_path / "layout_color.jpg"
    between = (expected["shape"][0] - 1, expected["shape"][1] - 1)
    indexed_rgb = _jpeg(indexed, between)
    _jpeg(generic, expected["shape"])

    rgb, info = load_associated_color_jpeg(source, 0, *expected["shape"])
    assert info["filename"] == indexed.name
    assert info["layout"] == "between_point_cells"
    assert info["mapping_policy"] == "legacy_between_point_sampling"
    assert np.array_equal(rgb, indexed_rgb)

    resized_rgb, resize_info = load_associated_color_jpeg(
        source, 0, expected["shape"][0] + 2, expected["shape"][1] + 2)
    with Image.open(indexed) as image:
        expected_resized = np.asarray(image.convert("RGB").resize(
            (expected["shape"][1] + 2, expected["shape"][0] + 2),
            getattr(Image, "Resampling", Image).BILINEAR))
    assert resize_info["mapping_policy"] == "bilinear_resize_to_point_grid"
    assert np.array_equal(resized_rgb, expected_resized)

    root = _run(source, "cartesian_disk", True)
    grid = next(_iter_sphere_grids(root))
    assert grid.rgb.shape == (expected["shape"][0] - 1,
                              expected["shape"][1] - 1, 3)
    assert grid.e57_color_provenance["mapping_policy"] == "legacy_between_point_sampling"
    sampled = grid.get_rgb_at_indices(np.asarray([8]), np.asarray([8]))[0]
    neighborhood = grid.rgb[7:9, 7:9].astype(np.float32)
    assert np.array_equal(sampled, neighborhood.mean(axis=(0, 1)))


def test_missing_and_unreadable_images_fall_back_to_embedded_rgb(tmp_path):
    fixture = _fixture_generator()
    source = tmp_path / "plain.e57"
    fixture.write_fixture(source)
    image, info = load_associated_color_jpeg(source, 0, 18, 54)
    assert image is None
    assert info["source"] == "embedded_e57_point_rgb"

    broken = tmp_path / "plain_0_color.jpg"
    broken.write_bytes(b"not a jpeg")
    image, info = load_associated_color_jpeg(source, 0, 18, 54)
    assert image is None
    assert len(info["errors"]) == 1
    root = _run(source, "cartesian_resident", True)
    grid = next(_iter_sphere_grids(root))
    assert grid.e57_color_provenance["source"] == "embedded_e57_point_rgb"
    assert grid.e57_color_provenance["image_errors"]


def test_legacy_channel_statistics_are_gated_by_debug_flag(capsys):
    from dpVision.parsers import _e57_subprocess as legacy

    rgb = np.asarray([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    selected = np.ones((1, 2), dtype=bool)
    previous = legacy.DEBUG_COLOR_SOURCE
    try:
        legacy.DEBUG_COLOR_SOURCE = False
        legacy._log_legacy_color_source(0, "e57_point_records", rgb, selected)
        ordinary = __import__("json").loads(
            capsys.readouterr().out.split("COLOR_SOURCE:", 1)[1])
        assert ordinary["channels"]["shape"] == [1, 2, 3]
        assert "minimum" not in ordinary["channels"]

        legacy.DEBUG_COLOR_SOURCE = True
        legacy._log_legacy_color_source(0, "e57_point_records", rgb, selected)
        detailed = __import__("json").loads(
            capsys.readouterr().out.split("COLOR_SOURCE:", 1)[1])
        assert detailed["channels"]["chromatic_samples"] == 2
        assert detailed["channels"]["minimum"] == [0, 0, 0]
    finally:
        legacy.DEBUG_COLOR_SOURCE = previous
