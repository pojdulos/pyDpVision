# Volume geometry values

`dpVision.volumeGeometry` provides immutable geometry values independent of
voxel storage, scene objects, parsers and processing algorithms. Geometry is
object-local in millimeters. Arrays are stored ZYX; geometric indices and
affine coordinates are XYZ. Index `(0, 0, 0)` denotes the center of the first
sample. Scene placement is composed separately.

## Regular grids

`RegularGridGeometry(shape_zyx, origin_xyz, matrix_xyz, ...)` stores one full
affine matrix whose columns are the physical X, Y and Z step vectors. It
represents orthogonal G1 grids and general nonsingular affine G2 grids. The
matrix is retained as supplied; no normalization or orthogonalization occurs.
Negative determinants are valid. Nonfinite matrices and matrices with
`sigma_min <= 1e-12 * sigma_max` are rejected. The same relative singular-value
condition is applied to 3-by-2 slice in-plane matrices using their two singular
values. Orthogonality classification
uses the maximum absolute off-diagonal entry of the normalized Gram matrix and
a tolerance of `1e-10`.

The contract is `p = origin + A @ i`, `i = inv(A) @ (p-origin)`, metric
`A.T @ A`, cell volume `abs(det(A))`, and physical gradient
`inv(A).T @ gradient_index`. `step_lengths`, perpendicular slice separation,
and optional acquisition thickness are distinct values. The last must be
provided explicitly; it is never inferred from center spacing.

Sample-center bounds use indices `[0, N-1]`; centered-cell bounds use
`[-0.5, N-0.5]`. Empty dimensions have no bounds. Acquisition bounds enclose
each in-plane half-cell footprint and the explicitly known thickness along
that slice's normal. This AABB encloses acquisition slabs; it does not
reconstruct continuously occupied tissue.

Coordinate maps accept arrays with final dimension 3 and do not clamp, round or
resample. They reject nonfinite coordinates and gradients with `GeometryError`.
`transform_gradient(gradient_xyz)` accepts XYZ index-component order. The
homogeneous affine property is `affine_4x4`. Shape dimensions and slice
indices require integer values; floating-point values are not truncated.
Metadata strings must be nonempty when present, and provenance must use one of
the declared enum values.
`grids_congruent` compares the maximum displacement of all corresponding
sample-center corners against a caller-supplied physical tolerance; unknown
frame identifiers do not establish registration. `compose_intrinsic_affine`
returns `scene_transform @ affine_4x4` for an explicitly provided scene
affine and requires its homogeneous last row to equal `(0, 0, 0, 1)` exactly;
projective transforms are rejected. Transforming a ray direction does not
normalize it, preserving a physical scene-distance parameter.

## Slice stacks

`SliceStackGeometry` owns per-slice origins and either shared or per-slice
in-plane X/Y step vectors. `slice_geometry(k)` exposes an immutable
`SliceGeometry`; its 2D coordinates have final dimension 2 in XY order.
`local_to_slice_index` rejects points farther than its explicit default
`1e-8 mm` plane tolerance and requires that tolerance to be finite and
nonnegative. A general stack has no implicit 3D inverse, interpolation, or
global cell bounds. If any spatial shape dimension is zero, stack sample
corners have shape `(0, 3)`, and sample and acquisition bounds are undefined.

`classify_slice_stack` checks all layers, fits positions by anchored centered
float64 least squares, and reports maximum and RMS positional residuals,
maximum full-cell in-plane footprint displacement, and maximum actual
sample-corner displacement from the returned fitted affine when one is
returned. The combined corner displacement accounts for both layer-origin
and in-plane step differences; it can exceed either separate residual.
`max_position_residual_mm` is the centered least-squares diagnostic.
`max_fitted_position_residual_mm` measures residuals against the representable
absolute fitted origin and step; this second value gates G1/G2 acceptance. A
stack can therefore remain G3 when centered residuals fit but the actual
candidate affine exceeds the positional tolerance after float64 rounding.
Defaults are `1e-8 mm` for positional fit and in-plane footprint agreement,
`1e-10` for parallel-normal and orthogonality checks, and `1e-12` for the
relative singular-value check; the result reports all classifier tolerances.
No additional floating-point allowance is added to the physical tolerances.
Centered fit arithmetic subtracts the first slice origin. The returned-affine
residual uses coefficient differences anchored at each layer. Float64 rounding
can make the returned-affine residual larger than the centered diagnostic;
neither tolerance is enlarged automatically. Callers with known source
quantization may pass explicit larger tolerances. Float64 storage alone does
not establish source precision. Duplicate and nonmonotonic positions are
ambiguous only when both the oriented normal and in-plane geometry are common.
Stacks without a common oriented normal or with varying in-plane geometry are
classified G4 before the position-order check, including nonmonotonic G4 stacks.
Opposing normals are valid per-slice geometry and are never averaged to infer
an axis.
G3 denotes consistent parallel in-plane geometry with irregular positions;
G4 preserves varying slice orientation or in-plane geometry. G1/G2 results
include a candidate affine but do not replace or reorder the source stack.
Stacks with zero slices are incomplete for 3D classification. Zero X or Y
sample counts do not invalidate otherwise consistent per-slice geometry, so
such a multi-slice stack can still classify as G1/G2 or G3; its sample and
acquisition bounds remain undefined. Single-slice stacks are incomplete for 3D
classification; explicitly supplied valid 3D affines remain valid for
one-slice regular grids. Regular grids with any zero spatial dimension remain
valid affine geometry values but have no sample, cell, or acquisition bounds.

The classifier's numeric tolerances are policy defaults, not claims about
universal acquisition precision. Classification within tolerance is
approximate and does not establish exact grid equivalence or registration.
Unknown frame identifiers do not invalidate local coordinates and do not
establish registration between datasets. The module does not yet provide a
separate unknown-geometry placeholder value; callers should represent missing
or invalid input outside these valid geometry classes and must not substitute
an identity affine.

## Immutability and scope

Inputs are copied into private immutable byte strings; each array access builds
a fresh NumPy view over those bytes. Changing the returned view's shape or dtype
cannot alter later accesses or the geometry value. Geometry values use identity
equality and identity hashing; approximate physical equivalence is a separate
question answered by operations such as `grids_congruent`. Shallow and deep
copies return the same immutable geometry value. Pickle serialization is
explicitly unsupported. Geometry objects own no voxels and implement no scene,
parser, rendering, resampling, interpolation, or ray operations. This is an
independent geometry component: existing `Volumetric` and `BinaryVolume`
consumers, parsers, renderers, processing algorithms and persistence formats
are not migrated to it.
