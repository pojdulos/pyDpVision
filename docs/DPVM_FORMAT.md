# DPVM Geometry Sidecar Format

DPVM is the optional exact-geometry extension used by pyDpVision DPV archives.
It complements the existing XML and embedded OBJ/MTL files. The OBJ/MTL
representation remains the geometry fallback for older readers. DPVM is a
language-neutral binary format; implementations must not interpret it as a
Python or NumPy serialization.

The archive XML references the sidecar with the `native` attribute on the
existing `<file format="obj">` element and identifies it with
`native_version="1"`. A version 1 sidecar has the `.dpvm` suffix. Readers that
do not understand these attributes can continue to use the existing OBJ
fallback if they ignore unknown XML attributes and archive members.

## Version 1 byte layout

All integer and floating-point values are little-endian. There is no padding
between fields or array payloads.

| Field | Encoding | Meaning |
| --- | --- | --- |
| Magic | 8 bytes, ASCII `DPV MESH` | Sidecar signature |
| Version | unsigned 16-bit | `1` |
| Polygon mode | unsigned 16-bit | `0` legacy triangle mode; `1` authoritative polygon mode |
| Array count | unsigned 32-bit | `9` in version 1 |

Each array record follows in ascending ID order:

| Field | Encoding | Meaning |
| --- | --- | --- |
| Array ID | unsigned 16-bit | ID from the table below |
| Type code | unsigned 8-bit | `1` float32, `2` unsigned 8-bit, `3` unsigned 32-bit, `4` unsigned 64-bit |
| Rank | unsigned 8-bit | Number of dimensions, 0 through 4 |
| Shape | `rank` unsigned 64-bit values | Dimensions in row-major order |
| Payload length | unsigned 64-bit | Number of following payload bytes |
| Payload | `Payload length` bytes | Contiguous row-major array data |

Readers must require records in ascending ID order, require the exact type code
listed for each ID, and check that payload length equals the product of the
shape dimensions and element width. Reject duplicate or unknown IDs, invalid
rank or shape, truncated or trailing data, non-finite floating-point
coordinates/attributes, out-of-range indices, invalid offsets, and attribute
row counts that do not match the derived geometry.

## Arrays

| ID | Name | Type | Shape and meaning |
| --- | --- | --- | --- |
| 1 | Vertex coordinates | code 1, float32 | `(vertex_count, 3)`, local-space XYZ |
| 2 | Polygon indices | code 3, unsigned 32-bit | `(corner_count,)`, preserving polygon and corner order |
| 3 | Polygon offsets | code 4, unsigned 64-bit | `(polygon_count + 1,)`, starts at zero and ends at the index count |
| 4 | Vertex colors | code 2, unsigned 8-bit | `(vertex_count, 4)` RGBA, or `(0, 4)` when absent |
| 5 | Vertex normals | code 1, float32 | `(vertex_count, 3)`, or `(0, 3)` when absent |
| 6 | Derived-triangle colors | code 2, unsigned 8-bit | `(triangle_count, 4)` RGBA, or `(0, 4)` when absent |
| 7 | Derived-triangle normals | code 1, float32 | `(triangle_count, 3)`, or `(0, 3)` when absent |
| 8 | Texture coordinates | code 1, float32 | `(texture_coordinate_count, 2)` UV values |
| 9 | Derived-triangle texture indices | code 3, unsigned 32-bit | `(triangle_count, 3)` corner indices into array 8, or `(0, 3)` when absent |

In legacy mode, every polygon-offset interval must contain exactly three
indices. In polygon mode, intervals contain three or four indices. Quads are
interpreted using the fixed fan `(0,1,2), (0,2,3)`. Arrays 6, 7 and 9 address
that derived triangle sequence, not the source polygon sequence. They must not
be used to replace arrays 2 and 3.

Material coefficients, active material, rendering flags, texture image bytes,
labels, descriptions, hierarchy and transformations are recorded in the
versioned XML extension and existing OBJ/MTL/image members. GPU resources and
handles are never serialized. The logical render mode (triangles, lines, or
points), texture toggle and smooth-shading toggle are stored. Texture image
members use PNG encoding. When a native sidecar is present, the reader restores
geometry and XML state directly without first parsing OBJ; OBJ/MTL remains for
readers that do not support DPVM and for older archives without a sidecar.

## Compatibility and limitations

This implementation reads and writes DPVM v1 and restores the supported Mesh
state represented by these arrays and the versioned XML state. Existing OBJ/MTL files remain present so older readers can
load a conventional triangle mesh. Those readers may triangulate quads and
therefore lose authoritative polygon mode, polygon face records, and any
attribute association that OBJ/MTL cannot represent. Retaining the legacy
representation increases archive size and save/load work; the exact overhead
depends on compression and the OBJ/MTL representation. The overhead is workload-dependent.

The public [`ParserDPV.cpp`](https://github.com/pojdulos/dpVision/blob/dpworks/src/core/ParserDPV.cpp),
[`ParserDPV_load.cpp`](https://github.com/pojdulos/dpVision/blob/dpworks/src/core/ParserDPV_load.cpp),
[`ParserDPV_save.cpp`](https://github.com/pojdulos/dpVision/blob/dpworks/src/core/ParserDPV_save.cpp),
and [`Transform.cpp`](https://github.com/pojdulos/dpVision/blob/dpworks/src/core/Transform.cpp)
sources on `dpworks` were reviewed for archive member paths, XML hierarchy and
transformations, and OBJ/MTL handling. That is a source-level assessment only.
The C++ application was not built or run against these archives, and it has no
DPVM reader. The extension remains optional and unknown ZIP members/XML
attributes are additive, but runtime interoperability with the C++ application
is unverified.
