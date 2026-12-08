# `dpVision.meshops`

`meshops` provides source-polygon topology analysis, geometric degeneracy
diagnostics, and small cleanup operations for host `Mesh` objects. Analysis is
read-only. Cleanup returns a new detached mesh and never modifies or attaches
the input or output to scene management. The algorithms do not depend on a
viewer, OpenGL context or properties panel.

## Mesh representations

The API supports legacy triangle meshes (`Mesh.m_faces`) and meshes with
authoritative source polygon connectivity: source triangles, quads, and mixed
triangle/quad polygons. Polygon IDs follow `Mesh.getPolygons()` order; for a
legacy mesh, each triangle face is one polygon. In polygon mode, analysis reads
the source polygons. The triangles derived for rendering are not the source
topology: in particular, a quad's rendering diagonal is not an edge here.

All vertex IDs refer to the original `Mesh.m_vertices` rows. An undirected edge
is represented as `(min_vertex_id, max_vertex_id)`. Results are immutable
dataclasses containing tuples, with edges and ID lists in deterministic sorted
order unless an ordered boundary path is specified.

## Public API

The package exports five functions and six data classes.

### Functions

#### `analyze_topology(mesh) -> MeshTopology`

`mesh` is a pyDpVision `Mesh` with a vertex array and valid triangle/quad
connectivity. The function reads `m_vertices` and `getPolygons()`. It does not
copy or mutate the source mesh. Empty meshes and empty polygon connectivity are
supported. This function does not perform general input validation; invalid
legacy connectivity or incompatible objects may raise the underlying Python or
NumPy exception.

#### `analyze_mesh(mesh, relative_area_tolerance=1e-12) -> MeshDiagnostics`

`mesh` has the same requirements as `analyze_topology`. The tolerance is a
finite, nonnegative numeric value. Negative values, NaN and either infinity
raise `ValueError`; nonnumeric values raise `TypeError`. The tolerance defaults
to `1e-12`.

For each polygon without repeated vertex IDs, the geometric area estimate is
the sum of triangle areas in the mesh's fixed fan triangulation. Twice this area
is compared with:

```text
relative_area_tolerance * (longest polygon boundary edge length squared)
```

This local scale is unaffected by unrelated isolated vertices. A polygon is
reported as zero/near-zero area when the comparison value is less than or equal
to the threshold. A polygon with repeated vertex IDs is reported as a
topological degeneracy and is not also tested for zero area. The combined
degenerate IDs are the sorted union of repeated-index and zero-area IDs.

#### `trace_boundary_edges(boundary_edges) -> (chains, branches)`

`boundary_edges` is an iterable of endpoint pairs containing nonnegative
integer vertex IDs. Either endpoint order is accepted and normalized to
`(min_vertex_id, max_vertex_id)`. Duplicate undirected edges, including reversed
duplicates, are collapsed deterministically. A non-iterable collection or edge
pair, non-integer endpoint, wrong pair length, negative ID or self-edge is
rejected with `TypeError` or `ValueError`. The function returns tuples of
`BoundaryChain` and `BoundaryBranch` instances. Traversal consumes each
normalized edge at most once and terminates for every accepted input.

#### `remove_unused_vertices(mesh) -> MeshOperationResult`

Removes vertices not referenced by any source polygon. Referenced vertices
keep their input order; polygon order, winding and triangle/quad types remain
unchanged. Coincident coordinates are not welded. A mesh without polygons has
no referenced vertices, so all its vertices are removed. A no-op still returns
an independent mesh and identity maps.

#### `remove_degenerate_polygons(mesh, relative_area_tolerance=1e-12) -> MeshOperationResult`

Removes only source polygons listed by `analyze_mesh()` as repeated-index or
zero/near-zero area. The same finite, nonnegative tolerance and exception
contract applies. Surviving source polygon order, winding and types are
preserved; vertices and their indices remain unchanged, even when a removed
polygon leaves vertices unused. Run `remove_unused_vertices()` separately to
compact them. It does not repair self-intersections, winding, holes or
triangulation.

Both operations require an exact pyDpVision `Mesh` with three-dimensional
coordinates and valid triangle/quad connectivity. Invalid legacy indices,
misaligned populated attributes, custom instance attributes, unknown
`Mesh` subclasses, or custom material fields are rejected with an actionable
`TypeError` or `ValueError`. Materials must use the standard `Mesh.Material`
type; texture images must be `QImage` instances. Operations do not apply
parent-transform matrices; coordinates remain in the input mesh's local frame.

### Data classes

All six data classes are frozen. Their sequence-valued fields are tuples.

#### `MeshTopology`

| Field or property | Contents |
| --- | --- |
| `edges` | Unique canonical edge pairs, sorted lexicographically. |
| `edge_to_polygons` | Tuple parallel to `edges`; each entry lists distinct incident polygon IDs in ascending order. |
| `vertex_to_polygons` | One tuple per source vertex, listing incident polygon IDs in ascending order. |
| `polygon_adjacency` | One tuple per source polygon. Two polygons are adjacent when they share an edge. Every pair sharing an edge is adjacent, including pairs on an edge incident to more than two polygons. Sharing only a vertex does not connect polygons. |
| `vertex_adjacency` | One tuple per source vertex, listing vertices joined to it by a source polygon boundary edge. |
| `boundary_edges` | Edges incident to exactly one distinct polygon. |
| `non_manifold_edges` | Edges incident to more than two distinct polygons. This edge count alone does not establish global manifoldness. |
| `components` | Edge-connected polygon components. Each component is a tuple of source polygon IDs, sorted internally; components follow ascending first polygon ID. |
| `isolated_vertices` | Vertex IDs with no source polygon incidence. |
| `edge_orientations` | Tuple parallel to `edges` and `edge_to_polygons`. Each value corresponds to that edge's distinct incident polygon: `+1` traverses from lower to higher vertex ID, `-1` traverses in reverse, and `0` means that polygon traverses the edge in both directions. |
| `malformed_polygon_edges` | Sorted `(edge, polygon_id)` pairs where that polygon traverses the same undirected edge more than once. |
| `inconsistent_orientation_edges` | Property returning edges with exactly two distinct incident polygons whose orientation codes are equal and nonzero. |

Incidence is counted once per distinct `(edge, polygon ID)`, even when a
malformed polygon traverses an edge repeatedly. Thus malformed repeated edge
usage can coexist with the edge being reported as a boundary edge when only
that one distinct polygon is incident. Repeated use does not by itself make the
edge non-manifold. A zero orientation code is excluded from inconsistent
orientation results.

#### `BoundaryChain`

| Field | Contents |
| --- | --- |
| `vertices` | Ordered vertex path. Open paths start at the smaller endpoint; closed paths start at the smallest vertex and repeat it at the end. |
| `edges` | The chain's unique canonical edges, sorted lexicographically. This tuple is not in traversal order. |
| `closed` | Whether the path is a closed loop. |

#### `BoundaryBranch`

| Field | Contents |
| --- | --- |
| `vertices` | Sorted vertex IDs in a connected boundary-edge component containing a vertex of boundary degree greater than two. |
| `edges` | Unique canonical edges in that component, sorted lexicographically. |

Branched components are reported separately and are not split into guessed
simple chains. `MeshTopology.boundary_chains()` returns the same pair of tuples
as `trace_boundary_edges()` for its boundary edges.

#### `MeshDiagnostics`

| Field | Contents |
| --- | --- |
| `vertex_count`, `polygon_count`, `edge_count` | Counts for original vertices, source polygons and unique source edges. |
| `boundary_edge_count`, `non_manifold_edge_count` | Counts of the corresponding `MeshTopology` edge tuples. |
| `component_sizes` | Number of source polygons in each edge-connected component, in component order. |
| `isolated_vertex_count` | Number of vertices without polygon incidence. |
| `repeated_vertex_polygon_ids` | Source polygon IDs containing a repeated vertex ID. |
| `zero_area_polygon_ids` | Source polygon IDs whose fan area is at or below the local tolerance; repeated-index polygons are skipped by this check. |
| `degenerate_polygon_ids`, `degenerate_polygon_count` | Sorted union of repeated-index and zero-area polygon IDs, and its length. |
| `inconsistent_orientation_edge_count` | Number of edges returned by `MeshTopology.inconsistent_orientation_edges`. |

#### `MeshOperationResult`

| Field or property | Contents |
| --- | --- |
| `mesh` | Independent detached output `Mesh`. It has no parent and contains no copied scene descendants. Mesh settings and supported attributes are copied; OpenGL resources are reset. |
| `vertex_old_to_new` | Immutable tuple indexed by original vertex ID. Retained IDs map to output IDs; removed IDs map to `-1`. |
| `polygon_old_to_new` | Immutable tuple indexed by original source polygon ID, with the same `-1` sentinel. |
| `vertex_new_to_old`, `polygon_new_to_old` | Reverse tuples indexed by output ID, containing the corresponding original IDs. |
| `report` | `MeshOperationReport` with operation name, before/after vertex and polygon counts, removed counts and warnings. |

#### `MeshOperationReport`

`operation` is `remove_unused_vertices` or `remove_degenerate_polygons`.
`vertex_count_before`, `vertex_count_after`, `polygon_count_before`,
`polygon_count_after`, `removed_vertex_count` and `removed_polygon_count` are
integer counts. `warnings` is a tuple of strings. Mapping tuples contain
immutable Python integers and do not alias mesh arrays.

### Cleanup attribute behavior

`m_vcolors` and `m_vnormals` are vertex-indexed and follow vertex compaction.
`m_fcolors` and `m_fnormals` are indexed by derived rendering triangles, as
confirmed by `Mesh` render-buffer construction. They are retained or selected
by the source polygon's derived triangle rows; a quad therefore owns two rows
in these arrays. `m_tindices` also has one row per derived triangle but its
values index `m_tcoords`, a separate UV coordinate table. When texture indices
equal mesh triangle indices and the UV table has one row per vertex, the UVs
share vertex indexing and are compacted with vertices. Otherwise UV coordinate
IDs and the table are preserved, while rows for removed derived triangles are
selected from `m_tindices`.

Materials, CPU texture images, render settings and other standard mesh state
are deep-copied. Context-bound GPU texture handles are not copied; when a CPU
image is available the result warns that it will be uploaded lazily. A
GPU-only texture without a CPU image is rejected. Populated arrays with
ambiguous or invalid indexing are rejected instead of being silently dropped
or misaligned. The operations do not recompute stored normals. Custom dynamic
mesh/material attributes are rejected because their index semantics cannot be
inferred safely.

## Determinism, mutation and limitations

Topology tuples use source IDs and deterministic sorting. Component traversal,
edge ordering and boundary path starting points do not depend on hash iteration
order. Analysis is read-only; it does not modify vertices, connectivity,
attributes, caches or rendering state.

The geometric check uses the fixed fan used by `Mesh`, not a robust polygon
area, planarity or self-intersection algorithm. It does not identify duplicate
faces or vertex-link non-manifoldness. A mesh with no edge incident to more
than two polygons is not necessarily globally manifold. Malformed or
out-of-range legacy mesh connectivity is not comprehensively validated.
Cleanup operations validate connectivity and populated known attributes before
building output meshes; this is not a general mesh repair or validation
framework. Legacy meshes remain legacy triangle meshes and authoritative
source topology remains authoritative triangle/quad topology.

## Examples

Analyze an authoritative quad without including its rendering diagonal:

```python
from dpVision.mesh import Mesh
from dpVision.meshops import analyze_mesh, analyze_topology

quad = Mesh.createFromPolygons(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    [[0, 1, 2, 3]],
)
topology = analyze_topology(quad)
assert topology.edges == ((0, 1), (0, 3), (1, 2), (2, 3))
assert topology.boundary_chains()[0][0].closed
assert analyze_mesh(quad).degenerate_polygon_count == 0
```

Trace an open boundary path and inspect a malformed legacy face:

```python
from dpVision.mesh import Mesh
from dpVision.meshops import analyze_topology, trace_boundary_edges

chains, branches = trace_boundary_edges(((1, 0), (2, 1), (0, 1)))
assert chains[0].vertices == (0, 1, 2)
assert not chains[0].closed and not branches

legacy = Mesh.create([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 0]])
topology = analyze_topology(legacy)
assert topology.malformed_polygon_edges == (((0, 1), 0),)
assert topology.boundary_edges == ((0, 1),)
```

Remove an isolated vertex and degenerate source polygons while retaining maps
back to the input IDs:

```python
from dpVision.mesh import Mesh
from dpVision.meshops import remove_degenerate_polygons, remove_unused_vertices

source = Mesh.createFromPolygons(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 4, 4]],
    [[0, 1, 2]],
)
filtered = remove_degenerate_polygons(source)
compacted = remove_unused_vertices(filtered.mesh)
assert compacted.vertex_old_to_new == (0, 1, 2, -1)
assert compacted.mesh.parent is None
assert source.m_vertices.shape == (4, 3)
```

Launch the bounded visual demonstration from the repository root:

```powershell
.venv\Scripts\python.exe dev\mesh_cleanup_operations_demo.py
```

## Prepared spatial queries

`MeshSpatialIndex` builds a reusable closest-point and first-hit ray index over
the mesh's current derived triangles. Open3D is an optional runtime dependency;
install the tested backend with `python -m pip install open3d==0.20.0`. Importing
`dpVision.meshops` and using its other APIs does not require Open3D. Constructing
an index without it raises an `ImportError` with this installation command.

```python
import numpy as np
from dpVision.meshops import MeshSpatialIndex

index = MeshSpatialIndex(mesh, batch_size=65536)
closest = index.closest_points(np.array([[0.2, 0.3, 1.0]]))
rays = index.cast_rays(
    np.array([[0.2, 0.3, 2.0]]), np.array([[0.0, 0.0, -2.0]]))
print(closest.points, closest.distances, closest.source_polygon_ids)
print(rays.hit, rays.t, rays.points)
```

The index accepts an individual `(3,)` coordinate or a batch `(N, 3)` for
closest points. Ray origins and directions must each be `(3,)` or `(N, 3)` and
have matching row counts. Results always retain a query dimension, including a
single query. Coordinates and distances use float64 NumPy arrays; IDs use
int64, and hit masks use bool. `ClosestPointResult` fields are `points`,
`distances`, `triangle_ids`, `source_polygon_ids`, and `barycentric`.
`RaycastResult` fields are `hit`, `t`, `points`, `triangle_ids`,
`source_polygon_ids`, and `barycentric`. Result arrays are read-only. Barycentric
rows are weights for triangle vertices 0, 1, and 2, sum to one, and reconstruct
the reported point from those vertices. At shared edges, vertices, or tied
nearest regions, a valid triangle ID may vary.

The default index frame is mesh-local. To query in world coordinates, pass an
explicit finite affine local-to-world matrix as `transform=...`; the index
transforms and indexes the triangles themselves. This is required for correct
world-space closest points under non-uniform scale. Query points and ray
directions are then expressed in that transformed frame. The class does not
inspect parent transforms; use the composed matrix from the host transformation
API. Transformed ray parameters preserve `origin + t * direction`, and `t` is
Euclidean distance only for normalized directions. Rays are two-sided and
return only the first hit.

At construction the index copies its coordinates, triangles, mapping, and
backend geometry. It is a snapshot: later mesh edits do not update it. Build a
new `MeshSpatialIndex` to reflect edits. Both query methods split work into
`batch_size` chunks (default 65,536) and return complete results in input order.
The index retains the scene for repeated calls and does not retain the Mesh
object. Traditional triangle meshes map triangle ID `i` to source polygon `i`;
authoritative triangles, quads, and mixed meshes use the host-derived fan
triangles and its triangle-to-source-polygon map.

Mesh vertices, connectivity, and zero-area triangles are validated before
backend construction. Degenerate triangles and triangles collapsed to zero
area by float32 conversion are rejected; no geometry is repaired. Open3D
stores float32 geometry, so the index subtracts the transformed
bounding-box center in float64 before conversion, then restores result
coordinates in float64. This reduces loss for large absolute offsets but cannot
preserve arbitrary detail across extreme coordinate ranges. Closest distances
are recomputed from float64 query and returned coordinates. Ray `t` is the
backend float32 parameter. Open surfaces are supported; no signed distance or
watertightness behavior is implied. Misses have `hit=False`, IDs `-1`, `t=inf`,
and NaN point/barycentric values. Invalid arrays raise `TypeError` or
`ValueError`; backend construction and query failures raise `RuntimeError` with
operation and batch size context. Native allocation failures may not always be
recoverable by Python.

Run `python dev/mesh_spatial_demo.py` with Open3D installed, then open the
generated `experiment-results/mesh-spatial-0.13.0/spatial-demo.obj` in
pyDpVision. It contains a non-planar source quad mesh and colored geometry for
query points, closest points, their connecting segments, ray origins, and ray
hits. The output is a development inspection artifact, not a GUI feature.

## Mesh-plane intersection

`intersect_mesh_plane(mesh, origin, normal, tolerance=None, transform=None)`
returns `PlaneIntersectionResult` with an `IntersectionGraph` and ordered
`IntersectionContour` paths. It intersects the derived triangle surface,
including fixed-fan quad and mixed-mesh triangulation, without changing the
source mesh or requiring Open3D.

The plane and output use mesh-local coordinates by default. An explicit affine
4x4 `transform` maps vertices into the plane/output frame; parent transforms
are never composed. Calculations and output coordinates use float64. Default
tolerance is `1e-12` times the transformed bounding-box diagonal (scale floor
one); an explicit value is absolute distance. Vertices within tolerance are
classified on-plane. This geometric tolerance does not connect distinct
topological vertices.

Shared original vertices and edges are identified by topology. Unrelated nearby
contours are not welded. Coplanar triangles contribute the boundary of each
coplanar triangle region, suppressing internal edges and quad fan diagonals.
Overlapping duplicate coplanar faces are handled by edge incidence, not a
geometric union. Provenance IDs refer to derived triangles. Isolated touching
vertices are omitted; zero-length segments are not emitted.

The graph exposes float64 `vertices`, unique undirected `edges`, vertex
`degrees`, connected `components`, `branch_vertices`, and per-edge triangle
`provenance`. Contour arrays omit the repeated first point for closed paths and
carry explicit `closed` status. Deterministic maximal paths stop at every node
whose degree is not two. Branching components remain represented by the graph;
path orientation has no global inside/outside meaning. Ambiguous triangles are
listed in `ambiguous_triangle_ids`. The graph does not repair or certify
malformed or non-manifold source topology, resolve self-overlap, smooth curves,
or infer surface regions.

`contours_to_annotation_paths(result)` converts paths to `AnnotationPath`
objects. `AnnotationPath` accepts `(N,3)` NumPy input, has independent empty
defaults, supports `closed=True`, and retains `addPoint()` and existing
color/selection/line-width behavior.

```python
result = intersect_mesh_plane(mesh, origin=[0, 0, 0], normal=[0, 0, 1])
for contour in result.contours:
    print(contour.closed, contour.length, contour.points)
paths = contours_to_annotation_paths(result)
```

Extreme finite coordinates can overflow float64 intermediate differences; the
operation does not rescale arbitrary dynamic ranges.
