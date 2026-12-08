"""Isolated E57 writer for authoritative Cartesian organized grids."""

import json
import os
import sys

import numpy as np


def write(npz_path, target_path):
    import pye57
    import pye57.libe57 as lib
    from pyquaternion import Quaternion

    source = np.load(npz_path, allow_pickle=False)
    metadata = json.loads(str(source["metadata"]))
    with pye57.E57(target_path, mode="w") as output:
        imf = output.image_file
        for index, info in enumerate(metadata):
            prefix = f"scan_{index}_"
            xyz = source[prefix + "xyz"]
            row = source[prefix + "row"].astype(np.uint16, copy=False)
            col = source[prefix + "column"].astype(np.uint16, copy=False)
            valid = source[prefix + "valid"].astype(np.bool_, copy=False)
            if not len(xyz) or not valid.any():
                raise ValueError("E57 export requires at least one valid point per scan")
            if not np.isfinite(xyz).all():
                raise ValueError("E57 cannot represent nonfinite Cartesian coordinates")
            if row.max(initial=0) > 65535 or col.max(initial=0) > 65535:
                raise ValueError("E57 row/column index exceeds supported 16-bit writer range")
            intensity = source[prefix + "intensity"] if prefix + "intensity" in source else None
            rgb = source[prefix + "rgb"] if prefix + "rgb" in source else None
            pose = np.asarray(info["pose"], dtype=np.float64)
            rotation = Quaternion(matrix=pose[:3, :3]).elements
            translation = pose[:3, 3]

            # E57 Cartesian bounds describe valid local point coordinates;
            # pose is metadata and must not be applied to this box.
            # Compute bounds without a full
            # transformed coordinate copy.
            lower = np.full(3, np.inf)
            upper = np.full(3, -np.inf)
            for start in range(0, len(xyz), 500_000):
                block = xyz[start:start + 500_000][valid[start:start + 500_000]].astype(np.float64)
                if len(block):
                    lower = np.minimum(lower, block.min(axis=0))
                    upper = np.maximum(upper, block.max(axis=0))

            scan = lib.StructureNode(imf)
            scan.set("guid", lib.StringNode(imf, "{" + __import__("uuid").uuid4().__str__() + "}"))
            scan.set("name", lib.StringNode(imf, info["name"]))
            ibox = lib.StructureNode(imf)
            bounds = [int(value) for value in info["index_bounds"]]
            for key, value in zip(("rowMinimum", "rowMaximum", "columnMinimum", "columnMaximum"), bounds):
                ibox.set(key, lib.IntegerNode(imf, value))
            for key, value in (("returnMinimum", 0), ("returnMaximum", 0)):
                ibox.set(key, lib.IntegerNode(imf, value))
            scan.set("indexBounds", ibox)
            bbox = lib.StructureNode(imf)
            for axis, key in enumerate(("x", "y", "z")):
                bbox.set(key + "Minimum", lib.FloatNode(imf, lower[axis]))
                bbox.set(key + "Maximum", lib.FloatNode(imf, upper[axis]))
            scan.set("cartesianBounds", bbox)
            pose_node = lib.StructureNode(imf)
            rot = lib.StructureNode(imf)
            for key, value in zip(("w", "x", "y", "z"), rotation):
                rot.set(key, lib.FloatNode(imf, float(value)))
            pose_node.set("rotation", rot)
            trans = lib.StructureNode(imf)
            for key, value in zip(("x", "y", "z"), translation):
                trans.set(key, lib.FloatNode(imf, float(value)))
            pose_node.set("translation", trans)
            scan.set("pose", pose_node)
            prototype = lib.StructureNode(imf)
            precision = lib.E57_SINGLE if xyz.dtype == np.float32 else lib.E57_DOUBLE
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            for axis, key in enumerate(("cartesianX", "cartesianY", "cartesianZ")):
                prototype.set(key, lib.FloatNode(imf, float((lo[axis] + hi[axis]) / 2),
                                                 precision, float(lo[axis]), float(hi[axis])))
            prototype.set("rowIndex", lib.IntegerNode(imf, bounds[0], bounds[0], bounds[1]))
            prototype.set("columnIndex", lib.IntegerNode(imf, bounds[2], bounds[2], bounds[3]))
            prototype.set("cartesianInvalidState", lib.IntegerNode(imf, 0, 0, 1))
            fields = ["cartesianX", "cartesianY", "cartesianZ", "rowIndex", "columnIndex",
                      "cartesianInvalidState"]
            if intensity is not None:
                finite_intensity = intensity[np.isfinite(intensity)]
                if len(finite_intensity) != len(intensity):
                    raise ValueError("nonfinite intensity values cannot be exported")
                imin, imax = float(intensity.min()), float(intensity.max())
                prototype.set("intensity", lib.FloatNode(imf, imin, lib.E57_SINGLE, imin, imax))
                fields.append("intensity")
            if rgb is not None:
                for key in ("colorRed", "colorGreen", "colorBlue"):
                    prototype.set(key, lib.IntegerNode(imf, 0, 0, 255))
                    fields.append(key)
            codecs = lib.VectorNode(imf, True)
            points = lib.CompressedVectorNode(imf, prototype, codecs)
            scan.set("points", points)
            output.data3d.append(scan)
            arrays, buffers = output.make_buffers(fields, 500_000)
            writer = points.writer(buffers)
            try:
                for start in range(0, len(xyz), 500_000):
                    end = min(start + 500_000, len(xyz))
                    n = end - start
                    arrays["cartesianX"][:n] = xyz[start:end, 0]
                    arrays["cartesianY"][:n] = xyz[start:end, 1]
                    arrays["cartesianZ"][:n] = xyz[start:end, 2]
                    arrays["rowIndex"][:n] = row[start:end]
                    arrays["columnIndex"][:n] = col[start:end]
                    arrays["cartesianInvalidState"][:n] = ~valid[start:end]
                    if intensity is not None:
                        arrays["intensity"][:n] = intensity[start:end]
                    if rgb is not None:
                        arrays["colorRed"][:n] = rgb[start:end, 0]
                        arrays["colorGreen"][:n] = rgb[start:end, 1]
                        arrays["colorBlue"][:n] = rgb[start:end, 2]
                    writer.write(n)
            finally:
                writer.close()
    source.close()


if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2])
