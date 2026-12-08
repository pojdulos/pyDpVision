# `dpVision.meshops`

`meshops` provides source-polygon topology analysis, geometric degeneracy
diagnostics, extraction and cleanup operations for host `Mesh` objects. Analysis is
read-only. Geometry operations return new detached meshes and never modify or attach
the input or output to scene management. The algorithms do not depend on a
viewer, OpenGL context or properties panel.

Nonmanifold topology is a structural property of a mesh, not necessarily an
error. Whether it is undesirable depends on the intended representation and
downstream algorithms. MeshOps diagnostics describe topology, while
topology-changing operations are explicitly requested by the caller.

## Architectural scope: host versus plugins

`dpVision.meshops` is the home for reusable, application-independent mesh
algorithms that can support different experiments and plugins. Examples of
potential host capabilities include mesh clipping and splitting, mesh joining,
boundary matching/bridging, hole filling/capping, spatial queries, and mesh
validation. Listing an operation here does not mean it is already implemented;
the Public API section below describes actual available functionality.

Plugin-specific workflows remain in their plugins. A plugin chooses the input
geometry, parameters, operation order, and application-specific acceptance
criteria, while invoking generic host operations as needed. In particular,
SplintMaker's dental preparation and splint construction workflow should
remain in its plugin rather than becoming host functionality.

Where appropriate, reusable geometry operations can separate proposal or
computation, validation, and mutation so automatic, scripted, and interactive
callers can share the same geometry behavior. This is a design guideline, not a
required interface for every operation.

Implement generic operations incrementally in response to demonstrated needs,
with explicit geometry and error contracts, rather than anticipating every
possible variant or reproducing historical C++ implementations verbatim.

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

### Scene object state and detached outputs

Mesh operations accept standard state attached by the application after
construction. Geometry and topology arrays are validated and remapped according
to each operation's contract. Ordinary object properties, display preferences,
materials and CPU texture images are copied by detached shell construction.
Context-bound runtime state is reset using the existing `BaseObject` and `Mesh`
copy lifecycle; OpenGL handles, cached render buffers, shader uniforms,
`_last_is_transparent`, shader failure state, frame counters and pending texture
release queues are not carried into a result.

`Parser.load()` records a normalized `source_reference` and the compatibility
field `source_path` for the file that supplied an object.
`Parser.get_source_reference()` also consults those fields when ATMDL writes a
scene shell. A topology-modified mesh therefore drops both fields when the
detached result is created; it does not claim the original file still
represents the result. The operation's source-ID maps and provenance remain
available in its result. After explicitly saving the modified mesh to a new
file through `Parser.save()`, the parser records that new file as the
authoritative source reference, which ATMDL can safely use on a later save.

| State | Origin and role | Detached output handling |
| --- | --- | --- |
| Vertices, source polygons, derived triangles, vertex/face colors and normals, UV data | `Mesh`, importers, and geometry operations; geometry- or topology-indexed | Validate and remap using the operation's attribute contract; unsupported or ambiguous populated layouts still fail. |
| Labels, description, selection/lock state, visibility, render mode, materials, CPU texture image | `BaseObject`/`Mesh`, properties panels, and importers; persistent or ordinary scene preferences | Deep-copy as standard object state; do not copy the parent, children, or context-owned GPU texture object. |
| Render buffers, GPU handles, shader/uniform caches, `_last_is_transparent`, `_shader_failed`, `_frame_count`, pending texture releases | `Mesh` rendering and lazy initialization; temporary context/runtime state | Reset to safe empty defaults; invalidate geometry-dependent caches. |
| `source_path`, `source_reference` | `Parser.mark_loaded_from_path()` / `mark_saved_to_path()`; external persistence reference, not merely descriptive history | Accept on input, remove from topology-modified output. A later explicit save establishes a new authoritative reference. |
| Other dynamic Mesh or material fields | External/custom code; semantics and mapping unknown | Output construction rejects them explicitly. Read-only analyses do not reject them solely because they cannot be copied. |

This changes only shared input validation's handling of unrecognized object
fields: geometry-only inspection can proceed, while operations that construct a
detached output still reject unsupported dynamic state. Concatenation retains
its documented all-policy rejection. No arbitrary attribute mapping is
performed.

## Public API

The package exports topology analysis, cleanup and extraction, spatial query, intersection,
projection, local patching and boundary bridging operations, together with
their result data classes.

### Duplicate polygon removal and relative orientation

`remove_duplicate_polygons(mesh, *, opposite_winding="preserve",
attribute_conflicts="reject", triangulation_conflicts="preserve")` returns a
detached `MeshOperationResult`.
Duplicate identity is cyclic source-vertex connectivity: rotations and reversed
cycles match, while arbitrary quad permutations and geometrically coincident
polygons with different vertex IDs do not. Triangle, quad and mixed source
topology are retained. Within each safely equivalent subset, the lowest source
polygon ID is the representative, and retained polygons remain in source
order. For uncertified alternate-diagonal groups, each distinct derived
triangle-connectivity subset has its own representative. This lets cyclic
nonplanar quads sharing a diagonal collapse while retaining alternate
piecewise-planar surfaces. The same partitioning applies when
`opposite_winding="collapse"`; a subset may include either winding. Vertex IDs,
coordinates, attributes and unused vertices remain unchanged.

The default `opposite_winding="preserve"` removes duplicates within each
winding class, retaining one representative of each direction and reporting
the remaining representative IDs for opposite-winding pairs. The explicit
`"collapse"` option applies the same safely equivalent subsets across both
directions, retaining the lowest ID per subset when the geometry policy allows
removal. Same-winding duplicate quads with the same
derived triangle connectivity are equivalent. If cyclically shifted quads use
different diagonals, the default removes them across diagonals only when both
source sequences are certified planar and convex, for which either diagonal
covers the same flat disk. Within each identical-diagonal subset, duplicates
still collapse to its lowest ID. Nonplanar, concave, degenerate or otherwise
uncertified alternate diagonal representatives are retained and reported. Explicit
`triangulation_conflicts="representative"` permits removal and records each
geometry-changing choice; it uses the representative's piecewise-planar
surface. This is not a general surface-equivalence test.

Derived-triangle colors and normals are compared by undirected triangle
connectivity, not row order. Expected opposite-winding face normals are sign
adjusted during comparison. When alternate diagonals prevent triangle matching,
only uniform per-polygon face rows can be compared safely. Effective texture
associations are compared by source vertex and UV coordinate; unresolved
internal-diagonal UV seams and conflicting associations are reported as
`m_tindices`. When populated UV associations accompany alternate quad
diagonals, matching corner UVs do not establish matching piecewise-affine
interpolation. The default reports
`m_tindices:alternate_diagonal_interpolation` and rejects removal; explicit
`attribute_conflicts="representative"` is required to select one diagonal's
texture interpolation. No general UV interpolation equivalence test is done.
`attribute_conflicts="reject"` rejects conflicting rows;
`"representative"` explicitly keeps the selected representative's face and
texture rows. Differences between two retained opposite-winding representatives
do not count as conflicts under the default preserve policy. Vertex attributes
are unaffected. Reports distinguish removed IDs and their duplicate-to-
representative mappings from actual retained representative IDs, ambiguous
duplicates, remaining opposite-winding representatives, topology incidence
changes, boundary/nonmanifold edges, component counts, polygon/triangle counts,
policy and elapsed time. Actual retained-polygon provenance remains in
`polygon_new_to_old`; removed IDs map to `-1` in `polygon_old_to_new`.
Topology summary incidence counts distinct source polygon IDs per undirected
edge, matching `analyze_topology()` even when malformed legacy connectivity
traverses the same edge repeatedly within one polygon. Components are computed
with union-find without expanding incident polygon pairs.

`orient_polygons_consistently(mesh)` returns a detached
`MeshOperationResult` after parity propagation on authoritative source edges.
Boundary edges add no constraint. Nonmanifold, malformed and other unresolved
incidence configurations remain barriers and are reported; consistency is only
claimed within eligible groups. Contradictory parity systems reject the whole
operation. For each orientable group the algorithm chooses the parity
complement with fewer reversed polygons; ties keep the lowest source polygon
ID unchanged. This establishes relative winding only and does not infer an
outward direction or certify a solid.

Polygon IDs, vertex IDs, sizes, coordinates, undirected edges, edge incidence
and edge-connected components are preserved. Reversed quads keep their first
vertex fixed, so the host's 0-to-2 fan diagonal and piecewise-planar surface
remain unchanged. Vertex colors are preserved. `vertex_normals="preserve"`
(default) keeps externally supplied shared normals unchanged; they can encode
custom smoothing and may not agree with corrected winding. The explicit
`vertex_normals="recompute"` option calls the host's area-weighted
`Mesh.calcVN()` on corrected derived triangles. No shared normals are blindly
negated. `face_normals="preserve"` (default) maps stored derived-face normals
by triangle connectivity and negates rows on reversed polygons;
`face_normals="recompute"` calls `Mesh.calcFN()`. Face colors map by the same
triangle connectivity. Populated texture coordinates or indices are rejected
for orientation because corner remapping is unsupported.
Custom dynamic state and malformed supported attribute layouts follow the
shared detached-output rejection policy. The report records groups, per-group
and global barriers, reversals, actual inconsistent orientation edges before
and after, eligible inconsistent edges after barrier exclusion, parity
contradictions after propagation, remaining barriers, normal handling and
elapsed time. The output is rejected if any eligible edge remains inconsistent,
even when a parity assignment is still otherwise solvable. Outward orientation
is a separate future capability.

These APIs are independent operations; no automatic repair pipeline is
provided. Backward compatibility: both are additive exports and do not change
existing diagnostic behavior or signatures. New operation keyword policies are
opt-in; the conservative defaults preserve ambiguous alternate quad surfaces,
reject conflicting removed-polygon attributes and preserve externally supplied
vertex normals.

```python
from dpVision.mesh import Mesh
from dpVision.meshops import orient_polygons_consistently, remove_duplicate_polygons

checked_meshes = [obj for obj in checked() if isinstance(obj, Mesh)]
if not checked_meshes:
    raise ValueError("Check a Mesh in the workspace first")
source = checked_meshes[0]
# Independent operations, each retaining its detached result in the console.
duplicate_result = remove_duplicate_polygons(source)
orientation_result = orient_polygons_consistently(source)
print(duplicate_result.report, orientation_result.report)
```

The two results above are computed independently from the checked source. Keep
`source`, `duplicate_result.mesh` and `orientation_result.mesh` in the console
namespace for separate inspection. The demo below writes separately loadable
source and result OBJ files.

This compact live-console example creates a known duplicate pair and a separate
misoriented pair, computes both detached results independently, adds all three
meshes to the workspace, and leaves complete reports in the persistent
namespace:

```python
from dpVision.globals import AP
from dpVision.mesh import Mesh
from dpVision.meshops import analyze_extended_mesh, analyze_topology
from dpVision.meshops import orient_polygons_consistently, remove_duplicate_polygons

live_source = Mesh.createFromPolygons(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0], [5, 1, 0]],
    [[0, 1, 2], [1, 2, 0], [3, 4, 5], [4, 5, 6]])
live_source.label = "0.31 source: duplicate and reversed winding"
live_before = analyze_extended_mesh(live_source)
live_duplicate_result = remove_duplicate_polygons(live_source)
live_orientation_result = orient_polygons_consistently(live_source)
live_duplicate_after = analyze_extended_mesh(live_duplicate_result.mesh)
live_orientation_after = analyze_extended_mesh(live_orientation_result.mesh)
print({
    "source_polygons": live_source.polygonCount(),
    "duplicate_groups_before_after": (
        len(live_before.duplicate_polygon_groups),
        len(live_duplicate_after.duplicate_polygon_groups)),
    "duplicate_result_polygons": live_duplicate_result.mesh.polygonCount(),
    "orientation_reversed_ids": live_orientation_result.report.reversed_polygon_ids,
    "inconsistent_edges_before_after": (
        len(analyze_topology(live_source).inconsistent_orientation_edges),
        len(analyze_topology(live_orientation_result.mesh).inconsistent_orientation_edges)),
    "orientation_result_polygons": live_orientation_result.mesh.polygonCount(),
})
live_duplicate_result.mesh.label = "0.31 duplicate removal result"
live_orientation_result.mesh.label = "0.31 orientation result"
AP.addObject(live_source)
AP.addObject(live_duplicate_result.mesh)
AP.addObject(live_orientation_result.mesh)
```

`live_before`, `live_duplicate_after`, `live_orientation_after`,
`live_duplicate_result.report` and `live_orientation_result.report` remain
available for full inspection. The orientation result is intentionally
independent of the duplicate-removal result.

Run `.venv/Scripts/python.exe dev/meshops_polygon_repair_demo.py` to create
separate source/result OBJ files, before/after diagnostics, reload checks and
bounded operation timings under `experiment-results/` for application
inspection.

### Controlled vertex welding

The additive APIs find_weld_candidates(mesh, *, tolerance, vertex_ids=None)
and weld_vertices(mesh, *, groups, tolerance, representative="first",
allow_component_joining=False, attribute_conflicts="reject",
vertex_normals="preserve", face_normals="preserve", min_area_ratio=0.01)
provide independent candidate discovery and transactional welding.

Tolerance is an absolute Euclidean distance in mesh-local coordinate units,
evaluated from stored source coordinates in float64. It must be finite and
nonnegative. Zero groups exactly equal coordinate rows without enumerating
coincident pairs. Positive tolerances use deterministic representative-radius
grouping: eligible IDs are processed in ascending source-ID order, each
unassigned representative claims only currently unassigned vertices within
tolerance, and groups do not grow transitively through members. Every member
lies within tolerance of the selected existing representative, and group
diameter is at most twice tolerance subject to float64 rounding. Results are
deterministic for identical input and selection but ordering-dependent. This
does not guarantee all close pairs share a group, permutation invariance,
optimal clustering or a diameter at most tolerance. Selection is normalized
by source ID and never adds unselected vertices.

Welding accepts explicit groups, including candidate results, and returns a
detached VertexWeldResult. The complete group collection is applied as one
transaction. Invalid connectivity, geometry, topology or attributes reject
the whole request by raising WeldValidationError, whose immutable diagnostics
identify relevant source groups, polygons, triangles, edges or vertices. No
unsafe subset is returned and groups are not retried individually.

Groups are disjoint and normalized deterministically; the lowest source ID is
the retained representative identity. The first policy retains its stored
position; centroid uses the float64 arithmetic mean. Every member is checked
against the stored output representative after conversion to the host vertex
dtype. The requested tolerance bounds actual displacement. This does not
imply the centroid minimizes maximum displacement or is within half the group
diameter. Surviving vertices retain source order, including unused vertices;
only absorbed members are removed. source_to_output maps every input vertex
to a compact output ID, output_to_representative identifies the retained
source ID, and output_to_sources lists all source contributors. Polygon and
derived-triangle IDs remain identity mappings and are exposed as
polygon_source_to_output and triangle_source_to_output.

The transaction preserves source polygon count/order/IDs, sizes and fixed-fan
triangulation. It rejects repeated output corners, collapsed source edges,
newly degenerate or reversed affected derived triangles, and area below
min_area_ratio times original area. This ratio is a catastrophic area-loss
guard, not a triangle quality target. Affected pre-existing degenerate derived
triangles reject because a reliable comparison is unavailable; remote
pre-existing degeneracies are left alone. It compares cyclic duplicate
relationships by source polygon identity, edge incidence by remapped edge,
local vertex links over changed vertices and their neighbors, component joining
by actual edge-connected polygon components, and newly inconsistent orientation
across manifold edges. A valid resulting link is permitted even when welding
repairs a defective source link, subject to every other validation. If an
affected result link remains defective, the operation requires the same source
polygon corner membership and local link-edge structure, with an injective
mapping over distinct original link neighbors. Bijective index renumbering is
allowed; identifying distinct neighbors, changing link multiplicities, or
absorbing additional source fans into a defective link rejects when that result
remains defective. Ambiguous correspondence rejects without a general defect
severity metric. Link signatures inspect only incident source polygons from the
topology summaries. Remote existing defects outside the affected neighborhood
remain permitted. allow_component_joining=True permits joining source
polygon components only when other validations pass. It does not permit
single-point contact with a disconnected vertex link.

Vertex colors and preserved normals must match inside each group by default.
attribute_conflicts="representative" explicitly retains the lowest-ID
member's conflicting vertex attributes and reports them; vertex_normals="recompute"
uses Mesh.calcVN() and can change imported smoothing. Derived triangle colors
remain in source triangle order. face_normals="preserve" retains imported
values that may no longer agree with geometry; "recompute" uses Mesh.calcFN().
Explicit indexed UV coordinates and triangle-corner indices are copied
unchanged, independently of welded geometric identity, preserving seams.
Populated UV coordinates without explicit indices reject as ambiguous.
Materials and detached runtime resource handling follow the existing MeshOps
output policy.

Reports distinguish source IDs, representative IDs and compact output IDs and
include geometry/topology changes, component and link summaries, attribute
conflicts, displacement, and operation/validation time. operation_seconds is
end-to-end wall time. validation_seconds measures the mapping-through-topology
validation block and excludes initial argument/input validation and final output
assembly. phase_seconds provides measured mapping/coordinate, triangle geometry,
edge incidence/duplicate, vertex-link/component/orientation, and output
assembly/reporting durations. For empty groups, operation_seconds and
validation_seconds cover validation and detached identity construction;
requested normal recomputation is intentionally skipped because the empty
transaction preserves source attributes exactly. Candidate discovery
uses a spatial index for positive tolerance and does not materialize all
neighbor pairs; dense queries can still be quadratic in reported neighbors.
Duplicate cyclic classes are checked by retaining each source polygon's
original class identity, without expanding polygon pairs. Exact grouping is
expected linear in vertex count plus hashing. Welding builds
complete before/after topology and link summaries and is O(V + P + T) in
ordinary inputs plus spatial/reporting overhead; pathological high incidence,
dense groups and large reports increase time or memory. The welding report's
phase timings are diagnostic measurements rather than performance guarantees.
It does not run
unrelated triangle-quality diagnostics, detect global self-intersections,
infer seam correspondence, select a maximal safe subset, or implement general
repair. Selective or neighborhood-batched welding remains a possible future
performance improvement, not a committed stage. Backward compatibility: these
are additive APIs; prior MeshOps signatures and behavior are unchanged. For
this API correction, valid resulting links may repair affected source defects.
An affected link that remains defective must preserve its relevant original
corner/link structure with no many-to-one identification among distinct source
neighbors; uncertain changes reject. Remote defects remain permitted. Duplicate-
heavy inputs retain the same decision with linear class-membership storage
instead of quadratic polygon-pair storage.

```python
from dpVision.globals import AP
from dpVision.mesh import Mesh
from dpVision.meshops import find_weld_candidates, weld_vertices

checked_meshes = [obj for obj in checked() if isinstance(obj, Mesh)]
if not checked_meshes:
    raise ValueError("Check a Mesh in the workspace first")
weld_source = checked_meshes[0]
weld_candidates = find_weld_candidates(weld_source, tolerance=1e-5)
print(weld_candidates.groups)
# Inspect or edit source-ID groups before applying the transaction.
weld_result = weld_vertices(weld_source, groups=weld_candidates.groups,
    tolerance=1e-5)
print(weld_result.report)
AP.addObject(weld_result.mesh)
# A rejected transaction raises WeldValidationError and leaves weld_source intact.
```

Run .venv/Scripts/python.exe dev/meshops_welding_demo.py to generate synthetic
OBJ cases, reload checks, JSON reports and bounded timings under
experiment-results/.

### Mesh concatenation

`concatenate_meshes(meshes, *, transforms=None, attribute_policy="strict")`
combines two or more base `Mesh` objects in input order and returns a detached
`MeshConcatenationResult`.
It copies each vertex row and authoritative source polygon without welding
coincident points, deleting duplicate faces, bridging gaps, or changing source
meshes. Triangles, quads, mixed topology, disconnected parts, isolated vertices
and empty source meshes are retained. Legacy triangle meshes are represented as
authoritative triangle polygons in the result.

`vertex_old_to_new` and `polygon_old_to_new` contain one immutable tuple per
source mesh; each tuple maps its original IDs to global output IDs. The
`vertex_provenance` and `polygon_provenance` tuples are in output order and
contain `(source_ordinal, source_element_id)`. These maps can remap explicit
boundary chains for later `propose_boundary_bridge()` calls. `report` records
per-source and output counts, the chosen policy, preserved and discarded
attribute categories, affected source IDs, reasons, material/texture decisions
and warnings.

Without `transforms`, vertex coordinates and normals are copied in their local
numeric frames. If supplied, `transforms` must contain one proper rigid 4x4
matrix per mesh; each maps source-local coordinates into the common output
frame. Parent/scene transforms are never inspected. Scaling, shear, reflection,
and malformed matrices are rejected. Transformed normals are rotated and
normalized, with zero normals retained as zero. Output coordinates are stored
using Mesh's float32 representation.

The `attribute_policy` controls how non-geometric state is handled:

- `"strict"` (default) preserves the earlier contract. Compatible vertex
  colors/normals, derived-triangle face colors/normals, UV tables and triangle
  UV indices are copied. Partial coverage on geometry-bearing sources, dtype
  disagreement, malformed or unindexed UV data, and incompatible material or
  texture state raise `ValueError`. Empty meshes contribute no rows and do not
  count as missing coverage. Face attribute rows follow `Mesh.getTriangles()`;
  quads contribute two derived-triangle rows. Material dictionaries and the
  active material must match, including CPU image content. Context-owned GPU
  textures are not copied; CPU images remain available for lazy upload.
- `"compatible"` evaluates each supported category independently. A complete,
  valid category is preserved while incomplete, malformed or incompatible
  categories are omitted and explained in `report.discarded_attributes`,
  `report.affected_sources` and `report.discard_reasons`. Color and normal
  categories can therefore have different outcomes. Texture UV arrays and
  indices are kept only when every polygon-bearing source has a valid,
  compatible layout. A material mismatch uses the standard default material
  and disables texture rendering; valid UV data can still be retained when its
  layout is compatible. GPU-only texture resources are reported as lost.
- `"geometry_only"` validates and combines geometry while discarding all source
  attributes, materials, textures and rendering configuration. The output uses
  fresh `Mesh` defaults. The report identifies populated discarded categories
  and affected sources.

All policies reject unknown custom dynamic Mesh attributes and invalid
geometry/connectivity. Only `compatible` and `geometry_only` bypass validation
of source attributes that they can discard; no source is modified.
Backward compatibility: omitting `attribute_policy` selects `"strict"`, which
retains the original signature, validation failures and preservation behavior.
The two additional policies are opt-in.

```python
from dpVision.meshops import concatenate_meshes

result = concatenate_meshes((mesh_a, mesh_b), attribute_policy="compatible")
chain_a_out = tuple(result.vertex_old_to_new[0][i] for i in chain_a)
chain_b_out = tuple(result.vertex_old_to_new[1][i] for i in chain_b)
print(result.report.discarded_attributes, result.report.discard_reasons)
```

The output does not imply connectedness or manifoldness. Concatenation performs
no geometric intersection checks and cannot establish that later bridging is
valid; validate a proposed bridge explicitly before applying it.

### Local face subdivision along constraints

`split_mesh_faces(mesh, constraints, *, tolerance=None)` returns a detached
`FaceSplitResult`. Each `FaceConstraint(triangle_id, start, end, identity=None,
start_identity=None, end_identity=None)` uses a derived triangle ID from
`Mesh.getTriangles()` and two mesh-local XYZ
points. Endpoints must lie on the named triangle within tolerance. The default
absolute distance tolerance is `1e-9 * mesh extent` (with the smallest positive
float64 as a floor); source coordinates are converted once to a float64 working
copy for geometric calculations, while output coordinates follow Mesh float32
storage.
No scene transform is inspected.

The operation uses SciPy Delaunay triangulation and bounded local edge flips to
recover noncrossing constraint and source-boundary edges. It supports interior
and boundary endpoints and multiple segments in one triangle. Source-edge
insertions are shared topologically and propagated to adjacent derived
triangles. Unaffected source polygons are retained; affected source polygons,
including quads, are represented by triangles matching their original derived
fan surface. Vertex colors are linearly interpolated; vertex normals are
linearly interpolated then normalized (zero remains zero). Derived-triangle
face colors and normals follow their source triangle. Textured material
resources, UVs, custom Mesh state, coplanar overlap, crossing or partially
overlapping constraints, and numerically unresolved edge recovery are rejected
or unsupported. Segment orientation predicates use a scale-derived float64
roundoff threshold; physical association and endpoint classification use the
caller distance tolerance with length-scaled area thresholds. Caller endpoint
arrays are copied before plane projection or snapping. Every bounded endpoint
projection/snap is reported with its input constraint and endpoint index.
Barycentric edge and corner association uses the signed physical distance to
each opposite edge, so elongated triangles do not reuse a single longest-edge
scale for every endpoint feature.

After constraint recovery, local triangles are checked against boundary edges
derived from source-edge vertex IDs and inserted-vertex provenance. A triangle
is considered for removal as a numerical boundary sliver only when all three
local vertices belong to the same source boundary edge and its projected
orientation magnitude is at most `64 * float64_epsilon * local_extent^2`.
Removal is accepted only if every required point and constraint/boundary edge
remains, no edge has incidence greater than two, and the exact expected source
boundary is restored. This is not a general small-area filter; otherwise the
triangulation is retained and rejected with a diagnostic naming the source
derived triangle, local point count, boundary differences and overconnected
edges.

Local triangulation UV coordinates are constructed from vertex provenance:
source vertices are projected into the source triangle frame, source-edge
vertices are interpolated between the projected edge endpoints using their
stored edge parameter, and source-triangle interior vertices use their stored
barycentric coordinates. Before triangulation, each reconstructed point is
checked against its actual pre-storage XYZ coordinate within a float64
arithmetic bound. This changes only the local triangulation coordinates; output
XYZ positions and final float32 storage checks are unchanged.

`identity` identifies the constraint record and remains separate from endpoint
identity. `start_identity` and `end_identity` optionally identify shared graph
vertices across constraints in one subdivision call for one source mesh.
Supported tokens are integers (excluding booleans), strings, bytes, and tuples
recursively composed from those values. `None` means no identity and retains
the conservative coordinate-only association behavior. Repeated identities
must have coordinate spread no greater than the existing subdivision
tolerance and must resolve to the same source feature: a source vertex ID, a
sorted source-edge vertex-ID pair, or the same derived triangle ID for an
interior point. The identity is not global and does not weld distinct source
features. Reuse across incompatible source features or inconsistent
coordinates is rejected. Coordinates are sorted and averaged in float64 to
form an input-order-independent representative. Each original caller endpoint
is retained for the existing final tolerance-plus-storage-rounding residual
check. Distinct identities are never used to reconcile endpoints; coincident
distinct explicit identities in one source triangle are rejected.

Pair-specific intersection barycentrics should use the two intersection graph
vertex IDs as `start_identity` and `end_identity`. This prevents independent
barycentric reconstruction from reclassifying small float64 coordinate
differences as distinct endpoints. The same graph ID may be shared across
incident triangles only when each association resolves to the same source
edge or vertex feature.

Existing nonmanifold source edges are supported. If an edge has incidence
multiplicity `d`, subdivision creates one shared ordered vertex chain and each
chain edge retains exactly the same `d` incident source triangles, with their
source-face provenance and local edge winding verified. Inserted points on a
shared edge propagate to every incident derived triangle, including triangles
without explicit constraints. New internal edges must have exactly two incident
derived triangles from the same source derived triangle, with opposite edge
directions. Output connected components must preserve complete source component
membership through polygon provenance. This is subdivision only: no sheet
pairing, separation, welding or repair is performed. Validation indexes source
and output edge incidence once and checks chain correspondence; it does not
infer preservation from global boundary or nonmanifold edge counts. For a quad,
these checks use fixed-fan derived triangles for local subdivision while
unaffected output polygon provenance remains authoritative.

Each affected derived triangle is checked independently for positive area,
source winding, containment, area conservation, use of every input point,
required constraint and source-boundary edges, and one/two-edge incidence.
Shared-edge subdivisions use common output IDs and preserve the complete local
boundary chain. The assembled float32 Mesh is checked for newly introduced
vertex collapse only among IDs sharing an affected derived triangle; unrelated
coincident source vertices and components remain separate. Stored affected
triangles are checked for zero/local-roundoff area and winding inversion, and
their summed area error is bounded by accumulated per-vertex float32 rounding
error at the source-face-local scale. Unchanged output triangles are not
rejected based on a global model extent.

Each inserted stored point is checked against its intended source-edge or
source-triangle geometry. Its displacement allowance is the Euclidean norm of
one float32 ULP per coordinate at that point, plus a float64 arithmetic
roundoff allowance; source-edge distance and source-triangle plane/containment
residuals use the same bound. The report diagnostics include the maximum
observed inserted-point displacement and maximum one-ULP bound. Stored
constraint endpoints must remain within the caller distance tolerance plus the
endpoint's one-ULP storage bound. Caller tolerance and storage rounding remain
separate. Geometry outside these bounds is rejected. Affected triangles whose
minimum altitude is unresolved relative to the selected distance tolerance
are rejected.

The result includes original-to-output polygon ID tuples (one source polygon
can map to several output triangles), output-to-source polygon
and derived-triangle provenance, inserted-vertex provenance, constraint edge
chains, affected polygons, area change and elapsed time. A chain is oriented
from that input constraint's start to end; duplicate or reversed geometric
constraints share recovery work while retaining one chain record per caller
identity. Chains are verified against the edges belonging to their own source
derived-triangle subdivision, and stored path vertices are checked against the
associated segment using caller tolerance plus their local float32 ULP bound.
The report diagnostics record every endpoint adjustment (including
roundoff-scale edge-parameter coalescence), the maximum inserted-vertex storage
displacement, and the maximum one-ULP bound. The final stored chain endpoints
are checked against the original caller endpoints using caller tolerance plus
the endpoint storage bound. `unique_constraint_count` counts unique
undirected input segments. Tolerance-based endpoint projection and association
are reported in diagnostics. `phase_seconds` reports source topology indexing,
constraint association, shared-edge allocation/propagation, local
triangulation, and output assembly/validation timing for repeatable profiling;
these summed phase values exclude some function entry and report construction
overhead and are diagnostic rather than a performance guarantee.
The method does not split surfaces, remove geometry, perform Boolean
operations, or certify universal robustness. The bounded edge-flip backend may
reject valid difficult or near-degenerate PSLGs. General normalization of
crossing segments, partial collinear overlaps and unresolved endpoint
associations is not implemented. Local overlap validation and some constraint
processing have quadratic complexity. Float32 storage limits detail at large
coordinate offsets. UV and texture preservation are unsupported. Exact
repeated caller coordinates on a shared edge are parameterized from the caller
point when it lies within the existing edge-association tolerance; genuinely
distinct nearby points remain subject to the existing ambiguous-insertion
rejection. Difficult valid configurations can still fail explicitly during
triangulation or constraint recovery. SciPy is already a project dependency;
no dependency was added. The function signature, tolerance defaults and output
model are unchanged. Backward compatibility: manifold inputs retain their
prior behavior; meshes previously rejected solely due to an affected
nonmanifold edge are now accepted only when the source-edge chain and
provenance checks pass. The two endpoint-identity fields are optional and do
not change callers that omit them. Configurations previously rejected because
roundoff created a source-boundary sliver may now succeed only when
source-edge provenance, the numerical area bound, all required edges and
vertices, and exact boundary incidence jointly prove its removal safe; other
cases remain rejected with expanded local topology diagnostics.

```python
from dpVision.meshops import FaceConstraint, split_mesh_faces

result = split_mesh_faces(mesh, [FaceConstraint(0, (0.2, 0.2, 0), (0.6, 0.2, 0))])
print(result.report.affected_source_polygons, result.report.constraint_edge_chains)
```

### Submesh extraction and connected components

`extract_submesh(mesh, polygon_ids, *, compact_vertices=True)` returns a
`MeshOperationResult` containing a detached copy of the selected source
polygons. IDs refer to `Mesh.getPolygons()` order: in polygon mode these are
authoritative source polygon IDs, while a quad's two derived rendering
triangles are not separate selectable polygons. For legacy meshes each
triangle face is one source polygon. Duplicate IDs are ignored and output
polygons always follow source order. Negative, out-of-range, Boolean and
non-integer IDs are rejected. Triangle/quad types, winding, connectivity and
vertex order are retained without welding, repair, clipping or triangulation.

With compaction enabled, only referenced source vertices are retained in their
original order. Set `compact_vertices=False` to retain the complete source
vertex array and IDs. Forward maps contain `-1` for removed elements; reverse
maps refer directly to source IDs. Empty and full selections are valid. The
operation preserves supported vertex attributes, derived-triangle face
attributes, UV representations, material state, CPU images and applicable
rendering settings using the cleanup copy contract. Ambiguous or unsupported
populated state is rejected. GPU texture handles are not copied; CPU images
are copied for lazy upload.

`split_connected_components(mesh, *, compact_vertices=True)` returns a
deterministic tuple of `MeshOperationResult` objects, ordered by the
lowest source polygon ID in each component. Components come from
`analyze_topology()` and therefore use shared source edges: polygons touching
only at a vertex stay separate. Geometrically coincident vertices with
different IDs do not connect. Isolated vertices are omitted, and polygon-free
meshes return an empty tuple. Each output maps directly to the input mesh. A
source vertex shared by separate edge-connected components appears in each
compact output as an independent vertex row. With compaction disabled, every
component retains the full vertex array, which can multiply memory use by the
number of components.

These operations select or separate existing source polygons; extraction is
not geometric clipping, and component separation is not geometric
segmentation. Neither operation repairs topology or establishes manifoldness.
They preserve the existing strict supported-attribute contract and do not
recompute stored normals. These APIs are additive and do not change existing
cleanup signatures or behavior.

```python
from dpVision.meshops import extract_submesh, split_connected_components

region = extract_submesh(mesh, [2, 0])  # output remains in source polygon order
parts = split_connected_components(mesh)
for part in parts:
    print(part.polygon_new_to_old, part.vertex_new_to_old)
```

### Local boundary triangle patches

`propose_boundary_patch(mesh, *, vertices=None, edges=None, triangles=None,
description=None)` creates an immutable proposal without changing the source.
Supply one three-ID `vertices` tuple or `triangles` triples for explicit
connectivity. Alternatively, supply two consecutive **oriented** boundary
edges `(a,b), (b,c)` to propose the corner-closing triangle `(b,a,c)`, whose
winding opposes both source boundary edges. No candidate search or new vertex
generation is performed. Selection errors are retained as proposal
diagnostics. The proposal records referenced IDs, consumed boundary edges, a
description, and a signature of the source geometry, polygon topology and
supported attributes.

`validate_boundary_patch(mesh, proposal)` returns `PatchValidation` with
`valid`, `status`, structured `diagnostics`, and geometric `quality` values.
Statuses distinguish `valid`, `invalid`, and `unsupported`; a valid candidate
with poor measured quality remains valid and is distinguishable through its
reported minimum angle, area and aspect ratio rather than an arbitrary global
threshold. Diagnostics include invalid selection/boundary, stale proposal,
invalid winding, non-manifold edge, duplicate face, degenerate triangle,
invalid vertex link, source-surface intersection and unsupported attributes.
The bounded intersection check compares each proposed triangle with source
derived triangles and with the other proposed triangles. A shared source vertex
permits contact only at that point; a shared edge permits contact only along
that edge. Coplanar triangles sharing an edge are rejected when they occupy the
same side and overlap. Other coplanar overlaps and ordinary noncoplanar
crossings are also checked. Near-coplanar and extreme-scale cases remain
limited by floating-point tolerances, so this is not a general collision
certificate.
Quality reports new edge lengths, triangle areas, minimum angle and edge-length
aspect ratio; these measurements do not reject an otherwise valid patch.

Set `allow_component_merge=True` on the proposal only when connecting distinct
source components is intended; otherwise validation reports
`UNINTENDED_COMPONENT_MERGE`.

`apply_boundary_patch(mesh, proposal, validation=None)` rechecks the source
signature and validation, then returns `MeshPatchResult` containing a detached
patch Mesh and detached combined Mesh. Both preserve the source vertex array
and IDs; the patch stores only proposed faces and the combined mesh appends
triangles while retaining authoritative source polygon connectivity. Vertex
colors and normals retain their vertex-indexed values. Populated face colors,
face normals, texture coordinates or texture indices are unsupported because
new-face mapping and UV seam policy are undefined. Unknown custom Mesh state is
rejected by the shared meshops input validation. The source remains unchanged.

```python
from dpVision.meshops import (
    apply_boundary_patch, propose_boundary_patch, validate_boundary_patch,
)

proposal = propose_boundary_patch(mesh, vertices=(0, 1, 2))
validation = validate_boundary_patch(mesh, proposal)
if validation.valid:
    result = apply_boundary_patch(mesh, proposal, validation)
```

This intentionally small API supports explicit local triangles and a two-edge
corner. It does not implement an advancing front, large-hole reconstruction,
surface fitting, or remeshing. Callers choose the selected elements and may
preview `proposal.triangles` before applying the validated result.

Run `dev/mesh_patching_demo.py` from the repository root to write a nonplanar
corner case and two sequential public-API operations under
`experiment-results/mesh-patching-0.19.0/`. Each valid step includes source,
patch and combined OBJ files plus `diagnostics.json`.

### Local boundary bridging

`propose_boundary_bridge(mesh, chain_a, chain_b, *, anchors=None,
options=None, allow_component_merge=False)` proposes a triangle strip between
two explicitly selected open boundary chains. Each chain is an ordered sequence
of at least two distinct existing vertex IDs. Every consecutive pair must be a
source boundary edge; chains must be vertex-disjoint, simple and open. The
proposal uses only existing vertices, leaves the source unchanged, and is
compatible with `validate_boundary_patch()` and `apply_boundary_patch()`.

The source face winding determines chain direction. The proposal normalizes
either supplied chain ordering so the strip uses the opposite direction along
each attached source boundary edge. This also fixes endpoint correspondence for
an oriented strip; no automatic endpoint search or source-face reversal occurs.
There is no supported anchor syntax in this initial version. `anchors` and
`options` must be `None`; ambiguous or inconsistent source winding is rejected
with proposal diagnostics. Open chains only are supported. Connecting separate
source components requires `allow_component_merge=True` and is checked again by
the common validator.

The strip is a monotone path through the `(len(chain_a), len(chain_b))` advance
grid. Each path step adds one triangle, so a complete strip has
`len(chain_a) + len(chain_b) - 2` triangles. Dynamic programming minimizes the
sum of per-triangle scores. For side lengths `l_i` and doubled area `area2`, the
score is the mean side length multiplied by
`sum(l_i**2) / (2*sqrt(3)*area2)`. The shape factor is 1 for an equilateral
triangle and grows as the triangle becomes less well shaped. Ties retain the
first predecessor visited in deterministic A-advance-then-B-advance order.
Degenerate steps are excluded. The globally lowest-cost path is not retried if
common validation rejects it for intersections or topology.

Validation retains the patch validator's edge/vertex link, winding,
component-merge and bounded triangle intersection checks. The numerical
intersection limitations described above apply. Quality additionally reports
`bridge_triangle_count`, unique `cross_chain_connections` as `(vertex pair,
length)` records, and total `bridge_area`. Poor quality is measured, not
rejected by a universal threshold. Coordinates and distances use the mesh's
coordinate units; this version has no configurable distance cutoff.

The dynamic program takes `O(m*n)` states for chain vertex counts `m` and `n`,
with constant transition work per state; validation additionally compares
proposed triangles against source derived triangles and each other. The
operation does not close the rest of an opening, add Steiner vertices,
resample, repair notches, prove global manifoldness, or reconstruct a surface.

```python
from dpVision.meshops import (
    apply_boundary_patch, propose_boundary_bridge, validate_boundary_patch,
)

proposal = propose_boundary_bridge(mesh, ordered_edge_chain_a,
    ordered_edge_chain_b)
validation = validate_boundary_patch(mesh, proposal)
if validation.valid:
    result = apply_boundary_patch(mesh, proposal, validation)
    print(dict(validation.quality)["cross_chain_connections"])
```

Run `.venv/Scripts/python.exe dev/mesh_boundary_bridging_demo.py` from the
repository root to write source, bridge and combined OBJ files plus diagnostics
under `experiment-results/mesh-bridging-0.20.0/`.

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

#### `segment_mesh_by_edge_barriers(mesh, barrier_edges) -> EdgeBarrierSegmentation`

Returns deterministic regions of authoritative source polygon IDs after
blocking selected source edges. `regions` are internally sorted tuples and
ordered by minimum polygon ID; `polygon_to_region` gives the resulting region
ID for each source polygon. `barrier_edges` are normalized, deduplicated and
lexicographically sorted. Each `BarrierIncidence` reports the sorted distinct
incident polygons and the sorted distinct resulting regions incident to that
edge. `source_component_count` describes the original edge-connected polygon
components before barriers.

The input must be an iterable of two-integer endpoint pairs. Boolean,
non-integral, out-of-range, self, and absent source edges are rejected; repeated
and reversed edges normalize to one barrier. Boundary and nonmanifold source
edges are valid. All incident polygons connect across an unblocked
nonmanifold edge and all connectivity through a blocked edge is removed.
Alternative paths may keep a blocked edge's incident polygons in one region.
Triangles, quads, and mixed source topology use polygon boundaries; rendering
diagonals, vertex-only contacts, and geometrically coincident distinct vertex
IDs do not connect polygons. Malformed repeated traversal keeps the existing
`analyze_topology()` distinct-polygon incidence semantics.

```python
from dpVision.meshops import extract_submesh, segment_mesh_by_edge_barriers

segmentation = segment_mesh_by_edge_barriers(mesh, [(12, 18), (18, 24)])
parts = tuple(extract_submesh(mesh, ids).mesh for ids in segmentation.regions)
```

This operation is read-only and reports connectivity only. It does not detect
intersections, physically cut edges, duplicate vertices, or classify regions
spatially. A barrier can remain internal to one extracted region; segmentation
does not imply a physical cut or exactly two fragments. Its preparation cost
includes `analyze_topology()`; region construction then unions incident
polygons once per source edge rather than expanding nonmanifold edge pairs.

#### `analyze_extended_mesh(mesh) -> ExtendedMeshDiagnostics`

Additive read-only diagnostics reuse `analyze_topology()` source-polygon
incidence. `duplicate_vertex_groups` contains exact-equal stored XYZ coordinate
groups by distinct source vertex ID; it does not imply topological equivalence
and performs no proximity clustering or welding. `duplicate_polygon_groups`
contains canonical cyclic vertex sequences and separate same/opposite winding
source polygon IDs. Arbitrary quad permutations and geometric overlap with
different vertex IDs are not duplicates.

`vertex_links` classifies isolated vertices, connected local face fans,
boundary/interior link shapes, malformed links, multiple disconnected fans,
and incidence to high-incidence edges. Fan groups are built from the
authoritative polygon link, not derived quad diagonals or global components.
High-incidence edges are not paired. A link can carry multiple defect
classifications.

`orientation_groups` propagate flip parity only across edges with exactly two
incident polygons and unambiguous directed use. `reversed_polygon_ids` is one
deterministic set of reversals that satisfies those constraints when possible;
`contradictory_edges` records inconsistent cycles. High-incidence and malformed
edges are barriers and appear in `orientation_barrier_edges`. Results describe
only this adjacency graph and do not claim global orientability.

`triangle_quality` reports derived-triangle IDs and source-polygon provenance,
float64 area, minimum interior angle in degrees, maximum edge length, and
`shape_quality = 4*sqrt(3)*area/sum(edge_length**2)` (one for equilateral,
approaching zero for poor shape and degeneracy). Angles use float64 `atan2`
from edge-vector cross magnitude and dot product. A triangle is marked
degenerate only when its stored coordinates give zero area or a zero-length
edge; very poor but nonzero triangles remain valid with small measured quality.
Degenerate angles and shape quality are NaN. No universal threshold or geometry
change is applied. Complexity is linear in vertices, polygon corners and
derived triangles aside from deterministic sorting of local incidence.

#### `separate_nonmanifold_vertices(mesh, *, vertex_ids=None) -> VertexSeparationResult`

This operation separates selected vertices whose authoritative source polygon
links contain at least two disconnected, individually valid local fans. Fan
membership follows `analyze_extended_mesh()`'s vertex-link convention: each fan
must be a simple boundary path or interior cycle, and every incident source
polygon must belong to exactly one fan. This is a local polygon-link decision;
the fans may still belong to one global edge-connected polygon component.
`vertex_ids=None` is an explicit request to process all eligible vertices; it
is not an automatic background repair policy. An explicit iterable is
normalized to ascending unique source IDs. Ordinary manifold and isolated
vertices remain unchanged; defective unsupported selections are listed in
`report.skipped_vertices` with a reason.

Eligible partitions are found on the original topology and applied as one
combined detached transaction. For each source vertex, fans sort by minimum
source polygon ID. The original ID remains assigned to the first fan; exact
coordinate copies are appended in ascending source-vertex order and remap the
other fans' polygon corners. Polygon count/order, corner order, source winding,
and the host's fixed-fan triangle order remain unchanged. Validation checks the
constructed Mesh, exact ordered triangle coordinates, source-edge incidence
and traversal correspondence, neighboring links, duplicate polygon classes,
and source polygon component membership. A mandatory validation failure raises
`RuntimeError` and returns no partial result.

Disconnected local fans can result from incomplete sampling or removal of
surface polygons, while a nonmanifold vertex can also represent an intentional
point contact. Separation preserves stored surface geometry but changes
topological connectivity and can change model semantics. Applying it before
reconstructing missing surface fragments may be undesirable; the caller decides
whether it suits the intended representation and downstream algorithm. It is
useful when preparing surfaces for algorithms that require manifold topology.

`VertexSeparationResult.source_to_outputs` is a complete one-to-many map;
`output_to_source` maps every output row back to its original source vertex.
Polygon and derived triangle source-to-output maps are identity tuples.
`report.fan_assignments` records `(source_vertex_id, output_vertex_id,
source_polygon_ids)` for every accepted fan. Supported vertex colors/normals
are copied to new rows; derived triangle colors/normals and valid independent
indexed UV coordinates/indices are retained exactly. A copied vertex normal
may average normals across the former disconnected fans; independently
recomputing normals can be useful after separation, but this operation does not
do so. `affected_degenerate_triangle_source_ids` reports pre-existing zero-area
derived triangles touching an accepted vertex; their coordinates are retained
and their geometry is not repaired.

The report also includes before/after vertex, polygon, derived-triangle,
boundary-edge, nonmanifold-edge and edge-connected component counts; selected,
eligible, separated and appended source/output IDs; skipped source vertices;
remaining vertex-link defects, nonmanifold edge IDs and malformed polygon-edge
incidences; component membership and geometry/attribute validation flags; and
separate timings for topology/link
diagnostics, eligibility/partitioning, mapping, output construction and
combined validation.

Vertex separation scans source corners and local link incidence, then builds
and validates one detached output. Its ordinary path is linear in vertices,
polygon corners and derived triangles, plus deterministic sorting and report
assembly. It compares each source edge's incident polygon set once after
corner correspondence is established and does not expand incident polygon
pairs.

Nonmanifold edge incidence, malformed or branched links, repeated corners,
ambiguous fan partitions and incident malformed edges are not repaired.
Duplicate polygons, inconsistent winding, degeneracy, self-intersections and
T-junctions are outside the operation's repair scope. A clean mesh or empty
selection returns a detached identity result. Separated vertex copies remain
geometrically coincident and can look unchanged in a shaded view. Welding those
copies may recreate the original disconnected local fan. Controlled
nonmanifold edge separation is documented below.

#### `separate_nonmanifold_edges(mesh, *, edge_partitions) -> EdgeSeparationResult`

This operation separates selected nonmanifold source edges according to
explicit partitions of their incident source polygon IDs. Each undirected edge
must have at least three incident polygons. Every incident polygon must occur
exactly once in at least two nonempty groups, and each group contains one or
two polygons. A mapping that specifies both directions of the same edge is
rejected. All selections are interpreted on the same original Mesh and form
one all-or-nothing transaction. An empty mapping returns a detached unchanged
mesh.

The operation changes only vertex identities at polygon corners. Source
polygon count, order, arity, winding and corner order are retained; no polygon
is created, removed, reordered or geometrically altered. Original coordinates
and supported vertex attributes are copied to duplicated identities. Distinct
source vertices are never merged, and unused source vertices remain present.
Supported polygon, derived-triangle and independently indexed texture
attributes, transforms and standard Mesh metadata follow the detached Mesh
shell policy. Custom dynamic Mesh state, repeated polygon vertex identities,
malformed repeated source edges and texture coordinates without explicit
indices are rejected where their preservation is ambiguous.

At each affected source vertex, the solver creates one node for every source
polygon corner. Every non-selected source edge adds equality constraints
between all of its incident polygon corners at each endpoint. A selected edge
adds equality constraints only within each requested group, separately at both
endpoints. Union-find computes the finest corner partition satisfying those
equalities. Components are ordered by their first `(source_polygon_id,
corner_id)`; the first retains the original source vertex ID and remaining
components receive appended IDs in ascending source vertex order. The output
edge pair distinguishes groups when either endpoint identity differs. A
different identity at both endpoints is not required. The solver validates
the requested edge partition pairs after component assignment; if two groups
still share the same endpoint pair, the complete request raises
`EdgeSeparationError` with representative equality paths at both endpoints.

The equality-component assignment is the finest assignment permitted by the
constraints. Corners in one component cannot be separated without violating
an equality constraint; distinct components may keep distinct IDs. Thus if
the finest assignment cannot distinguish two requested edge groups, merging
components cannot make them distinguishable. Selecting another edge replaces
full incidence equalities by within-group equalities, so the constraint
relation only becomes finer. Previously feasible unchanged partitions remain
feasible when additional selected constraints are added, though a newly
selected partition can itself be infeasible. These claims concern exact
topological feasibility only, not geometric quality, orientation or global
manifoldness.

`EdgeSeparationResult.source_to_outputs` maps each source vertex to all output
identities; `output_to_source` gives the source identity for each output row.
Polygon and derived-triangle source-to-output maps are identity tuples.
`report.requested_partitions` and `realized_partitions` use source polygon IDs;
`source_edge_to_outputs` records source-edge to output-edge provenance.
Created identities, newly exposed boundaries, remaining nonmanifold output
edges, remaining disconnected/malformed vertex-link defects, topology counts,
component counts and phase timings are also reported. An extra duplicated
identity with one valid fan is not reported as a defective link. Remaining
unrelated defects are retained. This operation does not run vertex separation
automatically; callers may subsequently invoke
`separate_nonmanifold_vertices()` as a separate transaction.

#### Read-only canonical completion planning

`find_nonmanifold_edge_networks(mesh)` returns deterministic
`NonmanifoldEdgeNetwork` records. Edge networks connect through shared source
vertex IDs and report source edge IDs, source vertex IDs, incident source
polygon IDs and each edge's source incidence count. Distinct networks have no
shared source vertex. Corner equality constraints are local to one source
vertex, so planning constraints in one network cannot alter another network's
induced partitions. Coordinate coincidence and derived triangle diagonals do
not connect networks.

`plan_nonmanifold_edge_repair(mesh, *, selected_edges=None,
forced_partitions=None)` returns an immutable `NonmanifoldEdgeRepairPlan` and
does not construct a Mesh or mutate the input. `selected_edges=None` selects
every source edge with incidence greater than two; an explicitly empty
selection selects none. A forced partition mapping must be a subset of the
selected edges, and each value must completely partition that edge's source
incident polygons into singleton/pair groups. An empty forced mapping leaves
the selected edges free; it does not clear the selected scope. Selected edges
without forced partitions are free, and unselected edges preserve their full
source incidence.

The planner imposes corner equality only for preserved-edge full incidence and
forced groups. It derives induced groups from endpoint corner-component
signatures. Every forced edge must match its normalized groups exactly; every
free edge must have induced groups of size at most two. The induced partition
is the canonical finest completion. It makes no geometric pairing choice and
does not optimize pair count. The result reports selected/forced/free edges,
normalized forced and induced partitions, feasibility, failing edges and
reasons (with labeled equality paths for forced conflicts), executable
partitions when feasible, pair/singleton counts, predicted boundary edge
count, remaining unselected nonmanifold edges and planning time. An infeasible
plan retains induced partitions and never contains an executable partition
map. Pair/singleton counts and predicted boundary count on an infeasible plan
describe its induced partition under the requested equality constraints; they
do not describe a feasible executable output. Invalid or unsupported input
raises an exception; mathematical infeasibility is represented by
`feasible=False`. Failure reasons include
labeled equality paths for forced conflicts and representative paths for a
free edge whose induced group exceeds two; free selected edges are excluded
from those paths because they impose no equalities.

`plan.execute(mesh)` checks the authoritative source polygon topology and
vertex count against the planning snapshot, then delegates the complete
induced partition map to `separate_nonmanifold_edges()`. A changed topology or
an infeasible plan is rejected. Geometry and compatible attributes may differ
if the source topology remains identical; the strict executor independently
validates the actual input and output. Execution preserves the strict API's
atomicity, polygon topology, supported attributes and indexed UV associations.
Remaining nonmanifold edges and vertex-link defects are output diagnostics,
not planner claims of global repair.

#### Geometry-guided automatic edge repair

`plan_automatic_nonmanifold_edge_repair(mesh, *, selected_edges=None,
policy="conservative", max_deviation_deg=30.0, min_margin_deg=10.0)` returns
an immutable `AutomaticNonmanifoldEdgeRepairPlan`. It evaluates all pairs of
incident source polygons using their transverse surface directions around each
selected edge. The score is `acos(clip(-dot(r_i, r_j), -1, 1))` in degrees;
zero means flat continuation. Coordinates and calculations use mesh-local
float64 geometry. Legacy triangle meshes and authoritative triangle/quad
polygons are supported. For quads, the edge-adjacent fixed-fan triangle
supplies the direction; the internal rendering diagonal is never a candidate
source edge. Pair scores do not depend on polygon winding. The separate
`winding_compatible` field is diagnostic only. Zero-length edges, nonfinite
coordinates, and degenerate transverse triangles produce invalid evaluations
with no fabricated score. In the host's fixed fan `(0,1,2),(0,2,3)`, quad
boundary sides `(0,1),(1,2),(2,3),(3,0)` use third corners `2,0,0,2`.

Direction construction scales edge and offset vectors before crossing them.
When the cross product is within a roundoff bound, exact rational arithmetic
on the stored binary float64 coordinates distinguishes exact collinearity from
a representable near-collinear triangle. This avoids an added geometric
rejection tolerance, but the result is still limited by the precision of the
input coordinates and float64 intermediates; extreme finite differences can
overflow before scaling and are reported invalid. It is not a certified
predicate for intended real-valued geometry.

The `conservative` policy accepts disjoint preferences only when their score is
at most `max_deviation_deg` and beats every competing pair sharing either
polygon by at least `min_margin_deg`. This margin is an angular score gap, not
a confidence or probability. Values 30 and 10 degrees are initial heuristics,
not universal thresholds. The `connectivity` policy greedily creates a
deterministic disjoint matching from geometrically valid pairs, sorted by
deviation and polygon IDs. It has no conservative angle cutoff, leaves an odd
incident polygon unmatched, and skips invalid candidates; ties are resolved by
source polygon IDs. It is not an exact maximum-pair solver.

Both policies preserve already induced mandatory pairs and propose complete
per-edge partitions, including singleton groups. Each proposal is checked with
`plan_nonmanifold_edge_repair()` while keeping the selected scope fixed. A
preference is accepted only when the conditional request is feasible and does
not reduce the current realized pair count or discard a currently induced
pair. The final canonical completion may pair polygons even when no geometric
preference was accepted. Reports keep
geometry-preferred pairs separate from topology-induced pairs, and include
pair evaluations, proposed/accepted/rejected decisions, ambiguous and invalid
cases, baseline/final pair and singleton counts, predicted boundaries,
remaining unselected nonmanifold edges, feasibility count and phase timings.
`ambiguous_pairs` contains raw geometrically valid evaluations within the
conservative score-margin band; it does not mean only pairs currently
available after topology-induced groups. `unavailable_pairs` lists valid
evaluated pairs that conflict with a different realized pair on the same edge.
A realized pair is never listed as unavailable, regardless of whether it was
geometry-preferred or topology-induced. Rejected whole-edge preferences remain
in `decisions`;
when T10 rejects an infeasible partition, `feasibility_failure_reasons`
retains its edge failure diagnostics. Remaining defects are reported through
`failing_edges` and `remaining_unselected_nonmanifold_edges`.
Reported repair networks are components of the selected scope, so excluded
nonmanifold edges do not appear as selected work.
Sequential local decisions can miss a better joint combination; no global
optimizer or maximum-pair claim is made. An infeasible all-free restricted
scope is reported as-is and is never silently expanded.

`plan.execute(mesh)` rejects changed topology or any changed source coordinate
before delegating to the strict executor. This geometry check is additive and
does not change the topology-only stale-plan behavior of
`NonmanifoldEdgeRepairPlan`. Execution retains strict separation's source
polygon, coordinate, supported attribute, indexed UV, and input-immutability
checks. Neither planning policy certifies intended topology, orientation,
global manifoldness, geometric embedding or downstream suitability.

Automatic planning prepares validated source connectivity, edge incidence,
corner incidence, endpoint-to-edge adjacency and the topology fingerprint once
per operation. The canonical baseline and conditional whole-edge requests
reuse that private context. The final plan reuses the baseline or last accepted
feasible conditional result and does not run a duplicate final feasibility
evaluation. Conflict-path diagnostics expand only edges
incident to the two requested source endpoints. This removes repeated global
preparation but does not make conditional equality completion incremental.
Strict execution still rebuilds its own validation and provenance state and
can dominate runtime on large meshes.

```python
from dpVision.mesh import Mesh
from dpVision.meshops import plan_automatic_nonmanifold_edge_repair

source = Mesh.createFromPolygons(
    [[0, 0, 0], [0, 0, 1], [1, 0, .5], [-1, 0, .5], [0, 1, .5]],
    [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
automatic = plan_automatic_nonmanifold_edge_repair(source, policy="conservative")
print(automatic.feasible, automatic.geometry_preferred_pairs,
      automatic.topology_induced_pairs, automatic.decisions)
if automatic.feasible:
    separated = automatic.execute(source)
```

#### Bounded alternative partition search

`plan_alternative_nonmanifold_edge_repair(mesh, *, selected_edges=None,
forced_partitions=None, max_evaluations_per_network=4096,
max_total_evaluations=20000)` is an additive
planner for deterministic alternative complete partitions. Connectivity admits
every singleton/pair partition, including pairs whose continuation score is
undefined. Its lexicographic objective is maximum realized pair count, then
maximum count of pairs with valid geometry, minimum sum of their continuation
deviations, then lexicographically smallest source-polygon partitions.
Undefined scores have no invented angle and rank below defined pairs only in
the geometric-validity tie-break. Winding compatibility remains diagnostic.

Caller-forced partitions are validated by the existing T10 normalizer and stay
fixed. The canonical all-free completion initializes the incumbent. Every
candidate is evaluated against the original full selected scope and preserved
unselected incidences using the one prepared topology context; the mesh is not
reduced. Networks connect through selected source edges sharing source vertex
IDs. They are searched independently because their equality constraints touch
disjoint source vertices; the combined chosen partitions are checked again by
global T10 before returning. This decomposition proves a global optimum only
for the declared additive objective and independent domains. It does not
extend to future cross-network objectives such as intersections, global
orientation or total connected components.

Both partition and network-product generators are iterative, so supported
input depth does not consume Python recursion depth. Exact enumeration is
skipped for a free edge with incidence above 256; geometric pair scores and
greedy proposals are also skipped for that edge. The report gives
`enumeration_safety_limit_reason` separately from budget exhaustion, retains
the feasible incumbent and does not claim full-objective optimality. Per-edge
domains are generated lazily and deterministically. The unrestricted
count uses `P(0)=P(1)=1`, `P(n)=P(n-1)+(n-1)P(n-2)`; a network estimate is the
product of its free-edge counts, with each caller-forced edge contributing
one. The per-network and total limits count complete candidate T10 evaluations,
including the greedy incumbent's conditional candidates, which can consume
the entire budget and leave no enumeration evaluations; the canonical
incumbent and final combined T10 validation are reported in the global
feasibility total but do not consume either search budget. The existing greedy
connectivity result is recomputed against the same prepared context and used as
an improved incumbent when admissible. Limits are evaluation counts, not timing
claims. A budget-limited feasible result remains executable and is not an
infeasibility finding. Reports separately count greedy candidate evaluations,
enumeration evaluations, and feasible/rejected enumerated configurations. Reports
separate pair-count optimality from full
lexicographic optimality: attaining the simple `sum(floor(incidence/2))` bound
proves the primary objective, but does not prove angular tie quality. Full
objective optimality is claimed only when that network's declared domain is
exhausted. Status values distinguish
`feasible_full_objective_optimum_proven`,
`feasible_pair_count_optimum_proven`, `feasible_budget_exhausted`, and
`feasible_enumeration_safety_limit`. The pair upper bound counts exact pairs
on caller-forced edges plus `floor(incidence/2)` on each free edge.

The alternative planner is connectivity-only and always returns
`AlternativeNonmanifoldEdgeRepairPlan` on success. Conservative planning
remains available through the existing automatic planner, whose behavior is
unchanged.

```python
from dpVision.mesh import Mesh
from dpVision.meshops import plan_alternative_nonmanifold_edge_repair

source = Mesh.createFromPolygons(
    [[0, 0, 0], [0, 0, 1], [1, 0, .5], [-1, 0, .5], [0, 1, .5]],
    [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
search = plan_alternative_nonmanifold_edge_repair(
    source, max_evaluations_per_network=4096,
    max_total_evaluations=20000)
print(search.feasible, search.final_pair_count, search.network_searches)
if search.feasible:
    separated = search.execute(source)
```

The alternative plan checks source topology and coordinates before execution,
then delegates to strict detached edge separation. It preserves the same
source polygons, coordinates, supported attributes, indexed UVs and input
immutability. It does not delete faces, add cuts, weld vertices, alter winding
or certify intended topology, global manifoldness, geometric separation,
watertightness, self-intersection freedom or downstream suitability.

Backward compatibility: this is an additive API. Existing topology-only
planner semantics and strict separation signatures and behavior are unchanged.
R01 appends defaulted report fields for unavailable pair evaluations and T10
failure details, preserving prior positional field order and the existing
`ambiguous_pairs` interpretation as raw geometric score ambiguity.

The alternative search result retains every computed `EdgePairEvaluation`,
including invalid scores with `continuation_deviation_deg=None`, separately
from scores for final realized pairs. A free edge above the incidence safety
limit has no pair-score records. Per-network records report source edge
incidence, estimated unrestricted configuration count, declared domain,
incumbent and best objectives, separate greedy/enumeration counts, search
status, pair-count upper bound and both optimality claims. The global result
reports canonical and final counts, final realized pair scores and the exact
executable T10 plan.

Small synthetic Python Console examples:

```python
import numpy as np
from dpVision.mesh import Mesh
from dpVision.meshops import (
    find_nonmanifold_edge_networks, plan_nonmanifold_edge_repair,
    analyze_topology,
)

def nm_fixture():
    vertices = np.asarray([[i, (i * i) % 7, (i * 3) % 5]
                           for i in range(7)], dtype=np.float32)
    polygons = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2],
                [0, 1, 4], [0, 3, 5], [0, 2, 6]]
    return Mesh.createFromPolygons(vertices, polygons)

mesh = nm_fixture()
print(find_nonmanifold_edge_networks(mesh))

# Automatic canonical completion.
automatic = plan_nonmanifold_edge_repair(mesh)
print(automatic.feasible, automatic.induced_partitions)

# Force one edge while the other two interacting NM edges stay free.
partial = plan_nonmanifold_edge_repair(
    mesh, forced_partitions={(0, 1): [[0], [1, 4]]})
print(partial.feasible, partial.free_edges, partial.executable_partitions)

# The same forced request alone is infeasible on this fixed selected scope.
bad = plan_nonmanifold_edge_repair(
    mesh, selected_edges=[(0, 1)],
    forced_partitions={(0, 1): [[0], [1, 4]]})
print(bad.feasible, bad.failing_edges, bad.failure_reasons)

# Execute a feasible plan and inspect authoritative polygon topology.
result = partial.execute(mesh)
print(analyze_topology(result.mesh).non_manifold_edges)
```

The operation does not guarantee a globally manifold, consistently oriented,
watertight, non-self-intersecting or intersection-free result. Coincident
copies can retain geometric contacts and crossings. It does not choose groups,
pair polygons geometrically, cut additional edges, move vertices or repair
unrelated defects. Polygon orientation, duplicate faces, degeneracy and
unreferenced vertices are not otherwise repaired.

The design is related to prior work on polygon cutting/stitching and topology
graph repair, but this explicit-partition feasibility formulation and its
monotonicity argument are not attributed to those papers. The design was
developed through independent AI-assisted consultation and mathematical
review; review corrected an initial incorrect condition requiring different
identities at both endpoints. The correct condition is that endpoint identity
pairs differ, which requires a difference at either endpoint.

Bibliographic metadata was checked against the author bibliography, ACM
record and journal paper:

- A. Gueziec, G. Taubin, F. Lazarus and B. Horn, “Cutting and Stitching:
  Converting Sets of Polygons to Manifold Surfaces,” *IEEE Transactions on
  Visualization and Computer Graphics*, 7(2), 136–151 (2001),
  [doi:10.1109/2945.928166](https://doi.org/10.1109/2945.928166).
- M. Attene, M. Campen and L. Kobbelt, “Polygon Mesh Repairing: An
  Application Perspective,” *ACM Computing Surveys*, 45(2), 1–33 (2013),
  [doi:10.1145/2431211.2431214](https://doi.org/10.1145/2431211.2431214).
- J. Charton, S. Baek and Y. Kim, “Mesh repairing using topology graphs,”
  *Journal of Computational Design and Engineering*, 8(1), 251–267 (2021),
  [doi:10.1093/jcde/qwaa076](https://doi.org/10.1093/jcde/qwaa076).

```python
from dpVision.meshops import separate_nonmanifold_edges

result = separate_nonmanifold_edges(mesh, edge_partitions={
    (12, 78): [[105, 207], [301, 412]],
    (12, 90): [[500], [601, 602]],
})
print(result.report.realized_partitions)
print(result.report.created_vertex_ids)
```

The report separates input validation/topology indexing, local equality
components, corner/edge provenance assembly, detached Mesh construction and
output topology/geometry/attribute validation. The constraint graph adds at
most one representative link per incident polygon within each equality group,
so it does not expand high-incidence edges into all polygon pairs. Full-mesh
indexing, copying and validation still scale with the source mesh. Run
`.venv/Scripts/python.exe dev/meshops_edge_separation_demo.py
experiment-results/meshops-edge-separation-review` with a new output directory
to generate seeded cases, OBJ reload checks and bounded timings over mesh
size, selected edge count and local incidence. The CPU timings do not describe
desktop rendering.

Python Console example for a synthetic two-fan fixture:

```python
import numpy as np
from dpVision.mesh import Mesh
from dpVision.meshops import analyze_extended_mesh, separate_nonmanifold_vertices
from dpVision.globals import AP

source = Mesh.createFromPolygons(
    np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float32),
    [[0, 1, 2], [0, 3, 4]])
before = analyze_extended_mesh(source)
print(before.vertex_links[0])
separated = separate_nonmanifold_vertices(source)
print(separated.source_to_outputs[0], separated.report.fan_assignments)
print(analyze_extended_mesh(separated.mesh).vertex_links[0])
AP.addObject(separated.mesh)
```

`dev/meshops_vertex_separation_demo.py <new-output-directory>` writes synthetic
source/result OBJ files and JSON reports, reloads each output through the host
OBJ loader, and records whether distinct coincident vertex identities survive
serialization. It also reports bounded timings on increasing polygon meshes.
These CPU timings do not describe desktop rendering.

```python
import time
from dpVision.mesh import Mesh
from dpVision.meshops import analyze_extended_mesh

checked_meshes = [obj for obj in checked() if isinstance(obj, Mesh)]
if not checked_meshes:
    raise ValueError("Check a Mesh in the workspace first")
mesh = checked_meshes[0]
started = time.perf_counter()
meshops_diagnostics = analyze_extended_mesh(mesh)  # retained in console namespace
meshops_elapsed = time.perf_counter() - started
quality = meshops_diagnostics.triangle_quality
valid_quality = [q for q in quality if not q.degenerate]
issues = [v for v in meshops_diagnostics.vertex_links if any(
    kind not in ("boundary_manifold", "interior_manifold") for kind in v.classifications)]
print({
    "vertices": len(mesh.m_vertices), "polygons": mesh.polygonCount(),
    "triangles": mesh.triangleCount(),
    "duplicate_coordinate_groups": len(meshops_diagnostics.duplicate_vertex_groups),
    "duplicate_polygon_groups": len(meshops_diagnostics.duplicate_polygon_groups),
    "nonmanifold_or_unresolved_vertices": [
        (v.vertex_id, v.classifications) for v in issues[:50]],
    "vertex_issue_count": len(issues),
    "orientation_group_count": len(meshops_diagnostics.orientation_groups),
    "orientation_contradictions": sum(
        len(g.contradictory_edges) for g in meshops_diagnostics.orientation_groups),
    "orientation_barrier_count": len(meshops_diagnostics.orientation_barrier_edges),
    "degenerate_triangle_count": sum(q.degenerate for q in quality),
    "minimum_angle_degrees": min((q.minimum_angle_degrees for q in valid_quality), default=None),
    "median_minimum_angle_degrees": float(np.median(
        [q.minimum_angle_degrees for q in valid_quality])) if valid_quality else None,
    "minimum_shape_quality": min((q.shape_quality for q in valid_quality), default=None),
    "median_shape_quality": float(np.median(
        [q.shape_quality for q in valid_quality])) if valid_quality else None,
    "elapsed_seconds": meshops_elapsed,
})
```

In the Python Console, `checked()` returns checked workspace objects and
`meshops_diagnostics` retains the complete report for further inspection.
Run `.venv/Scripts/python.exe dev/meshops_extended_diagnostics_demo.py` to
write synthetic OBJ cases, JSON reports and bounded scaling data under the
versioned `experiment-results/meshops-extended-diagnostics-0.30.0-*` directory.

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

#### `fill_planar_hole(mesh, domain, *, tolerance=None) -> PlanarHoleFillResult`

Fills one explicitly selected planar domain in an exact base `Mesh`. Construct
`domain` as `PlanarFillingDomain(outer, holes=())`, where each loop is an
ordered sequence of source vertex IDs and omits the repeated closing ID. The
outer loop must be counter-clockwise and each hole loop clockwise in the
inferred 2D frame. Hole association is explicit; disconnected loops are never
grouped by proximity. Every selected edge must be an actual source boundary
edge incident to one polygon, every loop vertex must have boundary degree two,
and source edge winding must oppose the patch boundary winding.

The operation fits a plane to selected boundary vertices, retains their source
3D coordinates, and validates planarity against `tolerance`. The default is
`1e-9 * max(boundary bounding-box diagonal, 1)` in mesh coordinate units. An
explicit tolerance is finite, positive and absolute. Contours that intersect,
touch, have invalid nesting, or have degenerate area/clearance are rejected.
Malformed or invalid topology raises `ValueError` (wrong Python types raise
`TypeError`). Valid requests outside the implementation, including
nonplanarity and unsupported populated face/texture attributes, raise
`UnsupportedFillingError`, a `NotImplementedError` subclass.

The selected backend is Shapely 2.1 or newer's
`constrained_delaunay_triangles()`, which requires GEOS 3.10 or newer. It
supports polygon holes and documents preservation of polygon boundary edges.
The host dependency is `shapely>=2.1`; Shapely is BSD 3-Clause licensed and GEOS
is LGPL 2.1. The evaluated alternatives were `triangle` (LGPL-3.0 Python
wrapper around Shewchuk Triangle, whose upstream license restricts commercial
redistribution), `meshpy` (MIT wrapper with Triangle and TetGen backends
carrying their own restrictive and AGPL terms), and `mapbox_earcut` (ISC, but
without a documented constrained-Delaunay guarantee or correctness guarantee
for arbitrary input). SciPy was installed but does not expose an equivalent
constrained polygon triangulation API. This polygon backend adds no Steiner
vertices.
Unexpected output coordinates that do not map to input source IDs are rejected.

The result's `patch` and `combined` meshes retain the original vertex array and
source IDs. `patch` contains only the generated triangles; `combined` preserves
source polygons and appends those triangles. No coordinate welding, internal
vertices, smoothing or curvature reconstruction is performed. Vertex-indexed
colors and normals retain their source values. Populated face colors/normals and
texture coordinates/indices are rejected rather than dropped. The operation
does not mutate the source mesh. It checks boundary constraints, triangle area
coverage, float32 nondegeneracy, affected vertex links, and bounded intersections
against non-adjacent source triangles. It does not claim global manifoldness or
global watertightness of unrelated source geometry.

```python
from dpVision.meshops import PlanarFillingDomain, fill_planar_hole

domain = PlanarFillingDomain(outer=(12, 18, 25, 31))
result = fill_planar_hole(mesh, domain)
print(result.triangles, result.backend)
```

This version does not infer loop relationships, support branched/open chains,
fill arbitrary nonplanar openings, add interior vertices, repair ambiguous
topology, or guarantee intersection absence against every distant source
component. Narrow passages at or below the numerical clearance tolerance are
unsupported. Reproduce the synthetic cases with `dev/mesh_hole_filling_demo.py`;
the ignored result directory contains separate source, patch and combined OBJ
files and machine-readable diagnostics.

Both operations require an exact pyDpVision `Mesh` with three-dimensional
coordinates and valid triangle/quad connectivity. Invalid legacy indices,
misaligned populated attributes, custom instance attributes, unknown
`Mesh` subclasses, or custom material fields are rejected with an actionable
`TypeError` or `ValueError`. Materials must use the standard `Mesh.Material`
type; texture images must be `QImage` instances. Operations do not apply
parent-transform matrices; coordinates remain in the input mesh's local frame.

### Data classes

Result data classes are frozen. Their sequence-valued fields are tuples.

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

#### `PlanarFillingDomain`

| Field | Contents |
| --- | --- |
| `outer` | Ordered source vertex IDs forming the CCW outer boundary. |
| `holes` | Explicitly associated clockwise source vertex ID loops. |

#### `PlanarHoleFillResult`

| Field | Contents |
| --- | --- |
| `patch` | Detached triangle Mesh over original source vertices and IDs. |
| `combined` | Detached source Mesh with patch triangles appended. |
| `boundary_edges` | Canonical source boundary edges consumed by the patch. |
| `triangles` | Generated triangle connectivity in source vertex IDs. |
| `planarity_error`, `tolerance` | Maximum boundary plane residual and accepted tolerance, in source units. |
| `backend` | Shapely/GEOS constrained-Delaunay backend description. |

`UnsupportedFillingError` distinguishes valid geometry outside the implemented
contract from invalid input, which raises `ValueError`.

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

### Direct ray queries

`cast_mesh_rays()` and `intersect_mesh_rays()` scan derived triangles directly
with NumPy float64 arithmetic and do not import or require Open3D. Use them for
isolated queries, frequently modified meshes, or when every intersected
primitive must be retained. Use `MeshSpatialIndex` for repeated nearest-hit or
closest-point queries against static geometry, where preparation can be
amortized.

```python
import numpy as np
from dpVision.meshops import (
    HIT_EDGE, HIT_VERTEX, cast_mesh_rays, intersect_mesh_rays,
)

# One arbitrary ray; direction is deliberately not normalized.
nearest = cast_mesh_rays(mesh, [0.2, 0.3, 2.0], [0.0, 0.0, -2.0])
assert nearest.hit.shape == (1,)
print(nearest.t, nearest.points, nearest.source_polygon_ids)

# A finite segment has direction end-start and parameter interval [0, 1].
start, end = np.array([0.2, 0.3, 2.0]), np.array([0.2, 0.3, -1.0])
segment_hits = intersect_mesh_rays(mesh, start, end - start, t_max=1.0)

# A ray batch can use one interval or one lower/upper bound per ray.
all_hits = intersect_mesh_rays(
    mesh, [[0.2, 0.3, 2.0], [0.8, 0.2, 2.0]],
    [[0.0, 0.0, -1.0], [0.0, 0.0, -2.0]],
    t_min=[0.25, 0.0], t_max=[10.0, 1.0],
)
ray = 0
lo, hi = all_hits.ray_splits[ray:ray + 2]
print(all_hits.t[lo:hi], all_hits.triangle_ids[lo:hi])
print(all_hits.source_polygon_ids[lo:hi], all_hits.barycentric[lo:hi])
print((all_hits.flags[lo:hi] & HIT_EDGE) != 0)
print((all_hits.flags[lo:hi] & HIT_VERTEX) != 0)
```

The direct NumPy all-hit result is CSR: `ray_splits` has `ray_count + 1`
entries and each other array has one row per primitive hit. It retains coincident triangles and
separate hits on shared derived edges and vertices. These are raw primitive
intersections, not unique geometric surface events or material crossings.
`HIT_EDGE` and `HIT_VERTEX` classify barycentric coordinates within
`CLASSIFICATION_TOLERANCE` (currently `1e-12`); this tolerance does not widen
the accepted triangle. A derived-triangle edge can be an internal diagonal of
an original polygon. Flags neither establish multiplicity nor certify the
absence of other special cases. `HIT_VERTEX` is set when at least two weights
are near zero and is combined with `HIT_EDGE`; an edge hit has at least one
near-zero weight. Coplanar overlap intervals are not represented.

Nearest-hit `RaycastResult.flags` classifies only the chosen representative
triangle. Direct nearest misses have zero flags because classification was
available and found no hit. The existing `RaycastResult` constructor keeps its
original six required fields and defaults `flags` to `None`; that value means a
legacy producer did not provide classification. Prepared Open3D and direct
NumPy ray producers both provide flags, using their documented backend-specific
barycentric tolerances.

The default frame is mesh-local. To query in world coordinates, pass an
invertible affine local-to-world `transform`; rays are transformed back to
mesh-local coordinates without normalizing directions, so `t` is preserved
under nonuniform scaling. The module does not inspect scene hierarchy. Apply
the composed transform from the host transformation API explicitly. `t` is a
parameter, not generally a physical distance; it equals distance only when the
query direction is unit length.

The kernel is two-sided Moller-Trumbore. Parallelism uses exact floating-point
zero determinant rejection, not an absolute epsilon or an exact predicate.
Finite closed intervals include both endpoints. Repeated-index triangles and
triangles whose finite edge-vector cross product has all-zero components are
skipped; malformed connectivity, nonfinite inputs, and nonfinite edge/cross
arithmetic are rejected. Degeneracy classification does not square cross
components, avoiding avoidable norm underflow or overflow. Coplanar rays return
no discrete hit.
Chunking bounds triangle temporaries (`chunk_size`, default 32,768); each
triangle chunk's edges and degeneracy mask are prepared once and reused across
the ray batch. Computation is vectorized over triangles and does not allocate
the rays-by-triangles Cartesian product. Returned arrays are owned, read-only
float64/int64/uint8 arrays. Nearest results use the existing `RaycastResult`
miss sentinels and retain a leading ray dimension. Exact ties choose the lowest
triangle ID.
Source polygon IDs follow the Mesh triangle-to-polygon map; legacy triangle
meshes use identity IDs.

`MeshSpatialIndex` builds a reusable closest-point index and prepared ray
query interface over the mesh's current derived triangles. It supports nearest
hits and Open3D-reported multiple intersections. Open3D is an optional runtime
dependency; install the tested backend with
`python -m pip install open3d==0.20.0`. Importing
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

# Closed parameter interval; a finite segment uses [0, 1].
bounded = index.cast_rays([0.2, 0.3, 2.0], [0.0, 0.0, -2.0],
                         t_min=0.25, t_max=1.0)
reported = index.list_intersections(
    [[0.2, 0.3, 2.0]], [[0.0, 0.0, -2.0]], t_min=0.25, t_max=1.0)
```

The index accepts an individual `(3,)` coordinate or a batch `(N, 3)` for
closest points. Ray origins and directions must each be `(3,)` or `(N, 3)` and
have matching row counts. Results always retain a query dimension, including a
single query. Coordinates and distances use float64 NumPy arrays; IDs use
int64, and hit masks use bool. `ClosestPointResult` fields are `points`,
`distances`, `triangle_ids`, `source_polygon_ids`, and `barycentric`.
`RaycastResult` fields are `hit`, `t`, `points`, `triangle_ids`,
`source_polygon_ids`, `barycentric`, and `flags`. Result arrays are read-only. Barycentric
rows are weights for triangle vertices 0, 1, and 2, sum to one, and reconstruct
the reported point from those vertices. At shared edges, vertices, or tied
nearest regions, a valid triangle ID may vary. `flags` uses `HIT_EDGE` and
`HIT_VERTEX`; a vertex sets both. Prepared-index classification uses
barycentric proximity tolerance `1e-5`, chosen to cover float32 backend
interpolation error. It classifies only the reported derived triangle and never
changes hit acceptance. Miss flags are zero. Flags do not establish source
polygon boundary membership or primitive multiplicity.

The default index frame is mesh-local. To query in world coordinates, pass an
explicit finite affine local-to-world matrix as `transform=...`; the index
transforms and indexes the triangles themselves. This is required for correct
world-space closest points under non-uniform scale. Query points and ray
directions are then expressed in that transformed frame. The class does not
inspect parent transforms; use the composed matrix from the host transformation
API. Transformed ray parameters preserve `origin + t * direction`, and `t` is
Euclidean distance only for normalized directions. Rays are two-sided and
`cast_rays()` returns only the nearest hit in the query interval. To reuse a local-frame index with world rays, apply
the inverse composed world transform to both the ray origin and direction;
affine transforms, including nonuniform scale, preserve `t` when neither
direction is normalized.

Backward compatibility: existing `cast_rays(origins, directions)` calls keep
their signature behavior, hit fields and miss sentinels. The optional bounds
and `list_intersections()` are additive. The trailing `RaycastResult.flags`
field remains optional for older producers; prepared-index results now provide
classified flags, while legacy six-argument construction still defaults to
`None`.

`cast_rays(origins, directions, *, t_min=0, t_max=inf)` retains the existing
unbounded forward behavior when bounds are omitted. Bounds may be scalars or
one value per ray and define closed intervals `0 <= t_min <= t_max`; a finite
segment is `[0, 1]`. Positive lower bounds shift the query origin by
`t_min * direction`, then convert the backend parameter back to the original
ray convention. This lets a later eligible hit survive an earlier excluded
hit. The shifted origin and ray still pass through float32 conversion. Rounding
the shifted origin across a surface can change whether an endpoint hit is
reported, so interval predicates are not exact, including at finite endpoints.
Float64 output arrays do not imply float64 backend accuracy.

`list_intersections(...)` supports the same arguments and returns
`MeshRayIntersections` in CSR form: `ray_splits` has length `R+1`; each interval
`[ray_splits[i], ray_splits[i+1])` contains that ray's sorted hits. The other
arrays provide original-convention `t`, positions, representative derived
triangle IDs, source polygon IDs, barycentrics and classification flags.
Batches are merged into global offsets and sorted by ray, `t`, then triangle
ID. These are intersections Open3D reported, not direct raw primitive hits.
Open3D may suppress coincident triangles and shared edges or vertices;
representative selection among suppressed hits is not guaranteed. No complete
multiplicity, universal deduplication, unique surface event, entry/exit,
watertight volume crossing, or coplanar overlap semantics are promised. Reported
hits are not additionally deduplicated.

At construction the index copies its coordinates, triangles, mapping, and
backend geometry. It is a geometry snapshot: later source coordinate or
topology edits do not update it. Build a new `MeshSpatialIndex` to reflect
edits. All query methods split work into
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
are recomputed from float64 query and returned coordinates. Ray `t` is derived
from backend float32 parameters and the shifted origin. Open surfaces are
supported; no signed distance or watertightness behavior is implied. Misses
have `hit=False`, IDs `-1`, `t=inf`,
and NaN point/barycentric values. Invalid arrays raise `TypeError` or
`ValueError`; backend construction and query failures raise `RuntimeError` with
operation and batch size context. Native allocation failures may not always be
recoverable by Python.

Run `python dev/mesh_spatial_demo.py` with Open3D installed, then open the
generated `experiment-results/mesh-spatial-0.13.0/spatial-demo.obj` in
pyDpVision. It contains a non-planar source quad mesh and colored geometry for
query points, closest points, their connecting segments, ray origins, and ray
hits. The output is a development inspection artifact, not a GUI feature.

### Coincident and near-coincident surface estimates

`analyze_surface_overlap(mesh_a, mesh_b, *, distance_tolerance,
normal_angle_tolerance_deg, sample_spacing, normal_mode="unoriented",
transform_a=None, transform_b=None, max_samples=2_000_000)` returns
`SurfaceOverlapResult` with independent A-to-B and B-to-A estimates. Tolerances
and spacing use calculation-frame length units. Explicit affine transforms map
each input to that frame; parent transforms are never inspected. Source meshes
and attributes are not modified.

Each transformed derived triangle receives the centroids of a complete regular
triangle subdivision. The subdivision count is the ceiling of the longest edge
over `sample_spacing` (at least one). The quadrature includes both upright and
inverted subdivision cells, for exactly `n*n` samples. Every sample has weight
`triangle_area / (n*n)`; weights sum to the analyzed area, including quads
through their two derived triangles. The result reports the largest actual
subdivision edge length for A-to-B and B-to-A. `max_samples` is a hard
per-direction bound: required `n*n` counts are checked before sample arrays are
allocated; exceeding the limit raises `MemoryError` without reducing the
requested resolution. Sample generation is vectorized per triangle. Degenerate
source triangles contribute no area or samples.

Although empty surfaces are handled as having no area or correspondences, the
analysis is bidirectional, so each nonempty input is also passed to
`MeshSpatialIndex` as a target. Both meshes therefore must satisfy that index's
input requirements, including having no zero-area or float32-collapsed derived
triangles. Repeated-index triangles and invalid connectivity are rejected as
well. No geometry is repaired.

Every sample retains source derived-triangle and polygon IDs, position,
barycentric coordinates, and area weight. The nearest-target result retains
closest position, distance, target triangle and polygon IDs, and target
barycentrics. A sample is accepted only when both distance and geometric
triangle-normal angle pass. `unoriented` compares absolute normal alignment;
`oriented` preserves winding direction. `distance_accepted` and
`normal_accepted` are reported independently, with distance-only area and the
area rejected by the normal criterion after passing distance. Per-triangle and
per-polygon accepted area and continuous coverage fractions are available so
selection thresholds can be changed without repeating spatial queries.
Coverage fractions are clamped to `[0, 1]` to suppress negligible accumulation
drift. Distance and angle summary tuples contain `(sample_count, minimum,
area_weighted_mean, area_weighted_p95)` for finite hit samples.

```python
from dpVision.meshops import analyze_surface_overlap

result = analyze_surface_overlap(
    scan_a, scan_b, distance_tolerance=0.15,
    normal_angle_tolerance_deg=12, sample_spacing=0.5,
    normal_mode="unoriented",
)
print(result.a_to_b.overlap_fraction, result.b_to_a.overlap_fraction)
print(result.a_to_b.polygon_coverage)
```

These are finite sampling estimates, not exact overlap areas. Boundary estimates
depend on sample spacing; finite deterministic quadrature of boundary
classifications need not converge monotonically. Face normals depend on each
input tessellation. Open3D uses recentered float32 coordinates for closest-point
queries. The reported precision warning compares the requested tolerance with
a heuristic scale estimate; it is not a certified numerical error bound. A
small reported distance is not proof of exact coincidence. At exactly zero
normal-angle tolerance, a floating-point cross-product error bound recognizes
arithmetic roundoff for parallel normals; it is not an added geometric angle
tolerance. Nearest triangles can be ambiguous at edges, corners, duplicate
surfaces, and equally close layers; correspondence is neither unique nor
bijective. A-to-B and B-to-A accepted areas are separate directional estimates
and must not be summed as an intersection area. Proximity does not establish
that regions represent the same physical surface.

The correction demonstration is run with `python dev/mesh_surface_overlap_demo.py`
and writes separately under
`experiment-results/mesh-surface-overlap-0.25.0-review-correction/`, preserving
the earlier demonstration directory. It retains the prior catalogue and adds
an oblique non-aligned planar convergence experiment with an analytical exact
overlap area, a separately reported distance-boundary band contribution, four
spacings, triangulation and winding comparisons, directional absolute and
relative errors, counts, effective spacings, and phase timings. Proximity-area
estimates are reported separately from the exact geometric overlap area.
Accepted/distance-rejected/normal-rejected sample positions for partial planar,
non-aligned planar and transverse cases are exported as colored PLY point
clouds and reload through `ParserPLY`. The colors are green accepted, red
distance rejected, and orange normal rejected. The blue-yellow-red mesh colors
encode zero, partial, and full polygon coverage. Vertex-color interpolation
can blur polygon boundaries and is not an exact overlap boundary. Selected
meshes contain whole source polygons only.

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

## Mesh-to-mesh intersection

`intersect_meshes(mesh_a, mesh_b, *, transform_a=None, transform_b=None,
tolerance=None)` returns `MeshMeshIntersectionResult`. It operates read-only on
the host's derived triangles, so legacy triangles and authoritative triangle,
quad and mixed meshes are supported. `triangle_id_a/b` address those derived
arrays; `polygon_id_a/b` address authoritative polygons (legacy triangle IDs
are also their polygon IDs). Quad IDs follow the fixed fan mapping. Contact
`kind` is `point`, `segment`, `coplanar_point`, `coplanar_edge`,
`coplanar_area`, or `degenerate`. Coplanar overlap records identify their pair
and area but deliberately create no transverse graph segment.

The result fields are: `contacts` (all detected triangle-pair records),
`points` (the point table for every detected contact),
`segments` (unique transverse segment records), `graph` (the
`IntersectionGraph` for transverse segments), `contours` (maximal graph paths),
`point_contacts` (point-table IDs for isolated point contacts, including
coplanar point contact), `coplanar_contacts` (indices into `contacts` for all
coplanar classifications), `ambiguous_pairs` (derived triangle ID pairs),
`ambiguous_endpoint_associations` (feature-key collisions with coordinates
farther apart than tolerance), `unresolved_graph_configurations` (raw partial
collinear segment overlaps that need subdivision reconciliation),
`contours_complete` (true when no currently detected graph-assembly problem
was found; this is not a certificate that all geometric intersections or
contours are complete),
`degenerate_triangle_ids_a/b` (skipped derived IDs), `tolerance`,
`angular_tolerance`, and `statistics`.

Each `MeshTriangleContact` has derived `triangle_id_a/b`, source
`polygon_id_a/b`, `kind`, `point_ids` into `points`, `segment_ids` into the
result's `segments` tuple, pair-local `endpoint_barycentrics` in `point_ids`
order, and `area` (nonzero only for positive-area coplanar overlap). Each
`MeshIntersectionSegment` has `vertex_ids` into `points`, all contributing
`triangle_pairs` and `polygon_pairs`, a `canonical_barycentric_pair`, and
`pair_barycentrics` containing endpoint barycentrics for every contributing
triangle pair. `barycentric_a/b` are endpoint values for the named canonical
pair. Barycentric tuples follow each derived triangle's vertex order and
reconstruct coordinates in the common frame after applying its explicit
transform. Segment vertex IDs refer to `points`; graph edge IDs refer to
`graph.vertices`. The graph contains only endpoints of transverse segments;
isolated and coplanar contacts remain in `points` and `contacts`.
`MeshIntersectionStatistics` reports the A and B triangle counts,
their product (`theoretical_pair_count`), broad-phase and tested candidate
counts, contact-record count, and broad, narrow, graph-assembly and total
seconds. The graph's
edge provenance is a tuple of contributing triangle-pair tuples aligned with
the sorted graph edges.

All coordinates and barycentrics are float64 in the common calculation frame.
Each optional affine transform maps that mesh's local coordinates into this
frame; scene parent transforms are never inspected. Default distance tolerance
is `1e-12 * max(mesh A diagonal, mesh B diagonal, 1)`; an explicit tolerance is
absolute and nonnegative. Parallelism uses a separate fixed sine threshold of
`1e-12`. These are floating point predicates, not exact or certified geometry
tests. Barycentrics use oriented areas in the dominant 2D projection rather
than a cancellation-prone Gram determinant. A nondegenerate triangle whose
barycentrics cannot be represented raises `FloatingPointError` with the
derived triangle pair; nonfinite barycentrics are never returned. Coplanar
clipping uses exact projected half-plane boundaries in local coordinates.
Tolerance does not expand clip edges or snap constructed vertices. Triangle
inclusion uses physical edge distances, including for thin triangles.
Tolerance-band contacts whose coordinates do not lie on both exact triangle
surfaces within coordinate-scaled roundoff are listed in `ambiguous_pairs`.
Degenerate derived triangle IDs are returned and those triangles are excluded
from contact detection. Near-parallel separated pairs within the ambiguity
band are also listed in `ambiguous_pairs`.

Candidate generation uses SciPy `cKDTree` over conservative triangle
circumspheres, then filters candidates with tolerance-expanded AABBs. SciPy is
already a project dependency. It reports input counts, theoretical pairs,
broad-phase candidates, tested candidates, contacts and elapsed times. Dense
overlap can still require quadratic narrow-phase work. `points` and graph vertices are the
same immutable float64 array. Graph edges describe only transverse segments;
`segments` retain every contributing triangle pair and source polygon pair,
plus pair-specific endpoint barycentrics. Contact point IDs also include
point-only and coplanar contacts. Endpoint keys use the source vertex,
edge or derived-triangle feature on both meshes; coordinate proximity alone
does not join contours. A reused feature key with coordinates discrepant by
more than tolerance is retained as a separate unresolved endpoint and listed
in `ambiguous_endpoint_associations`. Raw partially overlapping collinear
segments sharing a source polygon pair are listed in
`unresolved_graph_configurations`; they are not split or reconciled. This
diagnostic currently examines only segment pairs that share source
polygon-pair provenance; other overlapping graph configurations may go
undetected. `contours_complete` is false when either graph diagnostic is
nonempty, and true means only that no such currently detected graph-assembly
problem was found. It does not certify complete geometric intersection
detection, contour completeness, or absence of other unresolved geometry.
Branch vertices remain explicit and maximal contours stop at them. Closed
contour point lists omit a repeated endpoint.

This API is additive; `intersect_mesh_plane()` and its result types retain their
existing signature and behavior. No mesh mutation, splitting, Boolean
operation, coplanar region union, snapping or topology repair is performed.

```python
from dpVision.meshops import intersect_meshes

result = intersect_meshes(mesh_a, mesh_b, transform_b=world_from_b)
for contact in result.contacts:
    print(contact.kind, contact.triangle_id_a, contact.polygon_id_b)
for contour in result.contours:
    print(contour.closed, contour.points)
print(result.statistics)
```

## Mesh-plane clipping

`clip_mesh_by_plane(mesh, origin, normal, *, keep="both", tolerance=None,
transform=None)` returns `MeshPlaneClipResult` containing detached `negative`
and `positive` meshes. It clips the mesh's derived triangles and creates actual
intersection vertices and triangle fragments. Source quads and mixed meshes use
the same fixed fan as `Mesh`; output is triangulated. The result also provides
`negative_source_polygons` and `positive_source_polygons`, one source polygon ID
per output triangle, plus per-side `*_ambiguous_triangles` IDs referring to
input derived triangles whose classification is near the tolerance boundary.
Per-side `*_degenerate_triangles` identifies source derived triangles whose
clipped contact produced only a point/line or a zero-area fragment; such
fragments are omitted. Degenerate input triangles and output triangles that
collapse during float32 storage raise `ValueError`.

Signed distance is `dot(point - origin, normalized_normal)`: negative retains
distance `<= 0`, positive retains distance `>= 0`. A nonzero normal is
normalized. The default absolute distance tolerance is `1e-12 * max(mesh
diagonal, 1)` in the clipping frame. Signed distances with absolute value at
most the tolerance are classified as zero, but source vertex coordinates are
not projected onto the plane. These vertices belong to both sides. Thus a
triangle with a vertex inside the tolerance band and neighbors on opposite
sides is partitioned at that shared on-band vertex; its outputs meet there
without a gap. Any geometric deviation of such a boundary from the exact plane
is bounded by the tolerance. Wholly on-plane derived triangles are retained
in both outputs. A contact that leaves only a line or point emits no
zero-area face. `keep` accepts `"negative"`, `"positive"`, or `"both"`; the
unrequested side is an empty detached mesh. Fully retained geometry is copied
as triangles. No cut cap is generated, so clipped closed surfaces have an open
boundary.

Original vertices and intersections are indexed by source vertex IDs and
undirected source edge IDs. Thus adjacent derived triangles share an edge
intersection, including when the edge is a quad fan diagonal. Distinct source
vertices with equal coordinates are never welded. Fragment winding follows the
input derived-triangle winding. Coordinates and intersection parameters are
computed in float64; the host `Mesh` stores output coordinates as float32, so
small features can collapse at storage precision. Explicit `transform` is a
finite invertible affine local-to-clipping-frame matrix; output vertex
coordinates are in that frame, and parent scene transforms are not composed.

Vertex colors and normals with the host vertex-indexed layout are retained;
values on generated edge vertices are linearly interpolated (integer color
channels are cast to their original dtype). Face colors and normals are copied
from the source derived triangle for each fragment. With an explicit
`transform`, populated vertex and face normals use the inverse transpose of its
linear component and are normalized; zero normals remain zero. Output faces
retain the source-derived vertex order. For a transform with negative
determinant, the normal map is multiplied by `-1` so transformed normals align
with the geometric normals implied by that retained winding. This convention
preserves index winding and its oriented face normals; it differs from treating
the inverse-transpose result alone as an unoriented outward normal. When
`transform=None`, normal arrays retain their existing copy/interpolation values
without normalization. Populated texture coordinates/indices are rejected
because clipping can create UV seams that a
shared geometric vertex cannot represent safely. Invalid indices, repeated
triangle vertices, zero-area derived triangles, malformed known attributes,
custom dynamic Mesh state, and unsupported texture layouts fail explicitly.
The source mesh is not mutated. Output provenance refers to source polygons,
not derived triangle IDs; the ambiguity tuples refer to derived triangle IDs.

```python
from dpVision.meshops import clip_mesh_by_plane

result = clip_mesh_by_plane(mesh, origin=[0, 0, 0], normal=[0, 0, 1], keep="both")
print(result.negative.triangleCount(), result.positive.triangleCount())
print(result.negative_source_polygons)
```

Run `.venv/Scripts/python.exe dev/mesh_clipping_demo.py` on Windows to create
source and uncapped clipped OBJ meshes under
`experiment-results/mesh-clipping-0.17.0/` for direct application inspection.

## Mesh projection to a height field

`project_meshes_to_height_field(meshes, *, origin, spacing, shape,
transforms=None, batch_size=65536, margin=None, include_source_ids=True)`
returns a `HeightFieldProjection`. It builds one
`MeshSpatialIndex` snapshot for each input and uses its batched ray casting;
Open3D remains optional and is required only when the operation is called.
Each transform is an explicit affine map from that mesh's local coordinates to
the projection frame. Parent scene transforms are not composed automatically.

The grid's `origin` is the lower-left sample `(x, y)` in projection-frame
coordinates. `spacing` is a positive scalar or `(dx, dy)` pair in the source
geometry's coordinate units. `shape=(rows, columns)` determines the sample
count; X varies by column and Y by row. Rays always use local direction
`(0, 0, -1)`. Position and orient the projection frame with the explicit mesh
transform; the core API does not inspect scene hierarchy. Ray origins use each
transformed mesh's verified maximum Z plus `margin`, or a default margin of 1%
of its Z extent (with a floating-point scale floor). Therefore, rays return the
highest intersection for each XY sample when their coverage includes all
relevant geometry. Valid result point X/Y coordinates are exactly the
corresponding float64 grid sample coordinates; the numerical ray parameter
affects only Z. Multiple meshes are combined by maximum returned Z; ties retain
the earlier input mesh. This matches the reference
CSiateczka1 `zrobWycisk2` highest-Z update for downward rays, while replacing its
mutable vertex-pointer map with explicit numerical arrays and using
`MeshSpatialIndex` for intersection queries.

`HeightFieldProjection` contains float64 `origin`, `spacing`, `heights`, and
`points`; boolean `mask`; `mesh_ids`; fixed local direction `(0, 0, -1)`; and
`shape`.
Misses are `False` in `mask`, NaN in `heights` and `points`, and -1 in IDs.
Optional `triangle_ids` and `source_polygon_ids` are `None` when provenance is
disabled. Arrays are read-only. `x_coordinates` and `y_coordinates` expose the
sample coordinates. `to_mesh(quads=True)` converts valid samples into a
detached host Mesh, retaining vertices in row-major sample order and adding
only quads whose four corners are valid. `quads=False` emits a fixed diagonal
pair of triangles per complete cell. No cell bridges a missing sample, and no
closure, thickening, smoothing, or gap filling is performed. Mesh storage
currently converts coordinates to the host Mesh's float32 vertex array even
though raw projection results are float64. A cell is omitted if that conversion
collapses either triangle in its fixed diagonal split to zero area.

Open3D's ray scene stores float32 geometry and ray values. Its bounding-center
translation mitigates large coordinate offsets, but cannot preserve arbitrary
detail when the coordinate range or feature scale exceeds float32 precision.
The returned hit points and heights are float64 representations of backend
results, not higher precision intersections. Construction and query errors,
including degenerate triangles and float32-collapsed geometry, are propagated
with the spatial-index diagnostics. Source meshes are not mutated; each index
is a query-time snapshot. Temporary ray inputs are bounded by `batch_size`,
while the returned grid arrays scale with `rows * columns`.

Run `.venv/Scripts/python.exe dev/mesh_heightfield_demo.py` on Windows (or
`python dev/mesh_heightfield_demo.py` in the project environment). It writes an
OBJ inspection scene to `experiment-results/mesh-heightfield-0.16.0/`, showing
a non-planar source, a projection with uncovered border samples, two sources,
their upper-envelope projection, and a positioned projection frame. The frame
transform is composed explicitly as
`mesh_to_grid = inverse(grid_to_world) @ mesh_to_world`; source and projected
copies are written in world coordinates for inspection. Open the OBJ in
pyDpVision to inspect it.

#### Reusable edge-repair planning context

`prepare_edge_repair_context(mesh)` validates and indexes authoritative source
topology once and returns an `EdgeRepairPlanningContext`. The context exposes
read-only counts and tuples through `source_vertex_count`,
`source_polygon_count`, `source_nonmanifold_edges`,
`incident_polygon_ids(edge)`, and `nonmanifold_edge_networks(selected_edges=None)`.
Network queries return the existing immutable `NonmanifoldEdgeNetwork`
records. The context does not expose its incidence or corner maps as public
API.

The context captures an immutable snapshot of vertex coordinates and source
polygon connectivity. It does not follow later changes to the original Mesh;
prepare a new context to plan against modified data. A context call can use a
different selected scope and forced partition request each time. It does not
retain a prior request. Returned `NonmanifoldEdgeRepairPlan`,
`AutomaticNonmanifoldEdgeRepairPlan`, and
`AlternativeNonmanifoldEdgeRepairPlan` values remain usable after the context
is deleted. Their execution checks are unchanged: canonical plans bind to
source topology only and can execute with changed coordinates, while automatic
and alternative plans also bind to source geometry.

The context reuses the canonical, automatic, and alternative algorithms and
returns their existing plan types. Automatic options are `policy`,
`max_deviation_deg`, and `min_margin_deg`. Alternative search options are
`max_evaluations_per_network` and `max_total_evaluations`. Existing standalone
planner signatures, defaults, behavior, and result types remain unchanged.

`context.preparation_seconds` reports the one-time source validation, indexing,
and fingerprint preparation. Each returned plan's `phase_seconds` reports only
that request's work; its `source_indexing` (or canonical input validation)
entry is zero for context calls. Alternative plans report
`preparation_count == 0` for a context call and `1` for a standalone call.
Automatic `feasibility_evaluation_count` and alternative
`feasibility_evaluation_count` retain their existing meanings. The context is
a snapshot and does not provide automatic invalidation or a thread-safety
guarantee.

```python
from dpVision.meshops import prepare_edge_repair_context

# `mesh` is an already loaded source Mesh, for example the user's Abel mesh.
context = prepare_edge_repair_context(mesh)
print(context.source_vertex_count, context.source_polygon_count,
      context.source_nonmanifold_edges)

canonical = context.plan()
automatic = context.plan_automatic(policy="conservative")
alternative = context.plan_alternative(
    max_evaluations_per_network=4096, max_total_evaluations=20000)

# Reuse the same captured source snapshot for another request.
restricted = context.plan(selected_edges=context.source_nonmanifold_edges[:2])
for name, result in (("canonical", canonical), ("automatic", automatic),
                     ("alternative", alternative), ("restricted", restricted)):
    phases = dict(result.phase_seconds)
    print(name, result.feasible, phases.get("planning_total"),
          getattr(result, "feasibility_evaluation_count", None))
print("one-time preparation", context.preparation_seconds)
```

This example does not prescribe or measure Abel partitions. Planning results
remain proposals; executing a returned plan is an explicit caller action.

Backward compatibility: the reusable context is additive. Standalone planning
functions and all existing plan execution and timing semantics are preserved;
only context-based accounting excludes the already incurred one-time
preparation from per-request timing.

## Mesh-to-mesh cutting workflow

`cut_mesh_by_mesh(mesh_a, mesh_b, *, targets="both", transform_a=None,
transform_b=None, intersection_tolerance=None,
subdivision_tolerance_a=None, subdivision_tolerance_b=None)` composes the
existing `intersect_meshes()`, `split_mesh_faces()`,
`segment_mesh_by_edge_barriers()` and `extract_submesh()` operations. It computes
the intersection once. `targets` is exactly `"a"`, `"b"` or `"both"`; only
requested sides are subdivided and segmented. The additive API does not change
any existing operation signature or behavior.

`MeshCutResult` exposes the existing `MeshMeshIntersectionResult`, requested
side results (`a` and `b`, with `None` for unrequested sides), requested target
names, overall status and phase timings. Status is `"no_intersection"`,
`"embedded_separating"` or `"embedded_non_separating"`. The latter two describe
whether the embedded barriers increase polygon-region count over the input
component count. They do not claim that the geometry was physically cut.
`has_transverse_intersection` reflects whether the intersection contains
segments. Intersection diagnostics remain available on the nested result.

Each `MeshCutSideResult` exposes `subdivision`, `split_result`, `mesh`,
`segmentation`, `transform`, `region_count`, `extract_region()` and
`extract_all_regions()`. `split_result` is the existing `FaceSplitResult` for
an embedded intersection and is `None` for no intersection. In the latter
case, `subdivision` is the existing `MeshOperationResult` from extracting all
polygons without vertex compaction; it provides a detached copy with unchanged
topology and index mapping. An empty intersection still segments the existing
source components with an empty barrier set.

Intersection transforms map each input's local XYZ coordinates to one explicit
calculation frame. `None` means identity. Matrices must be finite, invertible
and affine; no scene parent is inspected. The operation reconstructs constraints
from every pair-specific barycentric record in float64 and keeps output
coordinates, polygons, attributes and winding in each source mesh's local
frame. The result's immutable transform snapshot records the supplied frame.
Intersection tolerance is absolute in the shared calculation frame. Each
subdivision tolerance is absolute in its own target's local frame; when omitted,
the underlying operation's default applies independently. Nonuniform scaling
and shear can change conditioning and metric tolerance behavior.

The integrated operation rejects ambiguous triangle pairs or endpoint
associations, unresolved or incomplete intersection graphs, coplanar contacts,
degenerate input triangles, and any requested-side subdivision,
constraint-chain or segmentation failure. A point-only triangle-pair contact
is accepted only when it is a redundant graph vertex of degree at least two,
and each incident segment's pair-specific barycentrics identify the same
source vertex or edge on both meshes. Graph-point coincidence alone is not
sufficient. Isolated contacts, contacts missing either source-side feature
provenance, and mixed configurations containing any unrepresented contact are
rejected. `MeshCutError` identifies the failed
phase and target, retains the computed intersection when available, and chains
the underlying exception. A failed second side does not return a partial result.
Input meshes and scene state are never modified. Open or branching contours are
not rejected solely for being open or branching; they must pass the existing
intersection and subdivision diagnostics. Mixed supported and unsupported
contacts reject the complete operation.

Transverse subdivision does not support textured meshes with populated UV
coordinates or texture associations; use an untextured mesh for this operation.

Constraint identities are `(segment_id, triangle_pair)` and graph vertex IDs
remain endpoint identities. Every submitted identity must be present in the
subdivision's recovered chain report. Barriers are all consecutive output
vertex pairs from those chains, normalized, deduplicated and sorted. A chain can
contain multiple edges and chains can share edges; chain and edge counts need
not match.

Region IDs and `FaceSplitResult` provenance refer to the output topology created
by the operation. Extraction is on demand and returns existing
`MeshOperationResult` records. Extracted meshes and cut-side meshes are
detached. The result records are immutable, but their contained `Mesh` objects
are mutable. If a caller changes an output mesh, its stored segmentation and
region mappings may become stale; do not use them after modifying that mesh.
This API performs no physical edge cutting, inside/outside classification,
Boolean operation, hole filling or topology repair.

```python
from dpVision.meshops import cut_mesh_by_mesh

result = cut_mesh_by_mesh(a, b)
print(len(result.a.segmentation.regions))
print(len(result.b.segmentation.regions))
part = result.a.extract_region(0).mesh

# Supply scene transforms explicitly when the meshes are positioned in a scene.
result_a = cut_mesh_by_mesh(
    a, b,
    transform_a=a.getGlobalTransformation(),
    transform_b=b.getGlobalTransformation(),
    targets="a",
)
part_a = result_a.a.extract_region(0).mesh
```

In the desktop Python Console, selected detached fragments can be added to the
scene with the existing application service:

```python
from dpVision.globals import AP

for region_id in (0, 1):
    fragment = result.a.extract_region(region_id).mesh
    fragment.label = f"A region {region_id}"
    AP.addObject(fragment)
```

The API and result-record behavior are additive. Existing intersection,
subdivision, segmentation and extraction contracts remain unchanged.
