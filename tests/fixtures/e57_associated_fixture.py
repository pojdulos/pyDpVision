"""Generate organized E57 RGB fixtures, including deterministic multi-scan inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pye57
import pye57.libe57 as lib


HEIGHT = 18
WIDTH = 54
ROW_MINIMUM = 5
COLUMN_MINIMUM = 9
RGB_BY_COLUMN = np.asarray(
    ((255, 0, 0), (0, 255, 0), (0, 0, 255)), dtype=np.uint8)


def write_fixture(path: str | Path, scan_count: int = 1) -> dict:
    """Write a deterministic 18x54 E57 scan and return independent expectations."""
    if isinstance(scan_count, bool) or int(scan_count) != scan_count or scan_count < 1:
        raise ValueError("scan_count must be a positive integer")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.repeat(np.arange(ROW_MINIMUM, ROW_MINIMUM + HEIGHT), WIDTH)
    columns = np.tile(np.arange(COLUMN_MINIMUM, COLUMN_MINIMUM + WIDTH), HEIGHT)
    x = (columns - (COLUMN_MINIMUM + (WIDTH - 1) / 2)) * 0.02
    y = (rows - (ROW_MINIMUM + (HEIGHT - 1) / 2)) * 0.02
    z = np.full(rows.shape, 0.25, dtype=np.float64)
    rgb = RGB_BY_COLUMN[(columns - COLUMN_MINIMUM) % len(RGB_BY_COLUMN)]
    invalid = np.zeros(rows.shape, dtype=np.uint8)
    invalid[0] = 1

    with pye57.E57(str(path), mode="w") as e57:
        for scan_index in range(int(scan_count)):
            imf = e57.image_file
            scan = lib.StructureNode(imf)
            scan.set("guid", lib.StringNode(imf,
                f"{{A75C0000-0000-4000-8000-{scan_index + 3:012d}}}"))
            scan.set("name", lib.StringNode(imf, f"r04-point-rgb-chart-{scan_index}"))

            index_bounds = lib.StructureNode(imf)
            for key, value in (
                    ("rowMinimum", ROW_MINIMUM),
                    ("rowMaximum", ROW_MINIMUM + HEIGHT - 1),
                    ("columnMinimum", COLUMN_MINIMUM),
                    ("columnMaximum", COLUMN_MINIMUM + WIDTH - 1),
                    ("returnMinimum", 0), ("returnMaximum", 0)):
                index_bounds.set(key, lib.IntegerNode(imf, value))
            scan.set("indexBounds", index_bounds)

            pose = lib.StructureNode(imf)
            rotation = lib.StructureNode(imf)
            for key, value in zip(("w", "x", "y", "z"), (1.0, 0.0, 0.0, 0.0)):
                rotation.set(key, lib.FloatNode(imf, value))
            pose.set("rotation", rotation)
            translation = lib.StructureNode(imf)
            for key, value in zip(("x", "y", "z"), (0.0, 0.0, 0.0)):
                translation.set(key, lib.FloatNode(imf, value))
            pose.set("translation", translation)
            scan.set("pose", pose)

            cartesian_bounds = lib.StructureNode(imf)
            for key, values in (("x", x), ("y", y), ("z", z)):
                cartesian_bounds.set(f"{key}Minimum", lib.FloatNode(imf, float(values.min())))
                cartesian_bounds.set(f"{key}Maximum", lib.FloatNode(imf, float(values.max())))
            scan.set("cartesianBounds", cartesian_bounds)

            prototype = lib.StructureNode(imf)
            for key, values in (("cartesianX", x), ("cartesianY", y), ("cartesianZ", z)):
                prototype.set(key, lib.FloatNode(imf, float(values[0]), lib.E57_DOUBLE,
                                                 float(values.min()), float(values.max())))
            prototype.set("rowIndex", lib.IntegerNode(
                imf, ROW_MINIMUM, ROW_MINIMUM, ROW_MINIMUM + HEIGHT - 1))
            prototype.set("columnIndex", lib.IntegerNode(
                imf, COLUMN_MINIMUM, COLUMN_MINIMUM, COLUMN_MINIMUM + WIDTH - 1))
            prototype.set("cartesianInvalidState", lib.IntegerNode(imf, 0, 0, 1))
            for key in ("colorRed", "colorGreen", "colorBlue"):
                prototype.set(key, lib.IntegerNode(imf, 0, 0, 255))
            points = lib.CompressedVectorNode(
                imf, prototype, lib.VectorNode(imf, True))
            scan.set("points", points)
            e57.data3d.append(scan)

            names = ["cartesianX", "cartesianY", "cartesianZ", "rowIndex",
                     "columnIndex", "cartesianInvalidState", "colorRed",
                     "colorGreen", "colorBlue"]
            arrays, buffers = e57.make_buffers(names, len(rows))
            values = {"cartesianX": x, "cartesianY": y, "cartesianZ": z,
                      "rowIndex": rows, "columnIndex": columns,
                      "cartesianInvalidState": invalid,
                      "colorRed": rgb[:, 0], "colorGreen": rgb[:, 1],
                      "colorBlue": rgb[:, 2]}
            for name in names:
                arrays[name][:] = values[name]
            writer = points.writer(buffers)
            writer.write(len(rows))
            writer.close()

    return {
        "shape": [HEIGHT, WIDTH],
        "scan_count": int(scan_count),
        "row_index_offset": ROW_MINIMUM,
        "column_index_offset": COLUMN_MINIMUM,
        "rgb_by_column": RGB_BY_COLUMN.tolist(),
        "valid_record_count": int(len(rows) - 1),
        "invalid_source_index": [ROW_MINIMUM, COLUMN_MINIMUM],
        "external_image_files": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output .e57 path")
    parser.add_argument("--expected", type=Path,
                        help="Optional JSON path for independent fixture expectations")
    args = parser.parse_args()
    expected = write_fixture(args.output)
    if args.expected:
        args.expected.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(args.output), **expected}))


if __name__ == "__main__":
    main()
