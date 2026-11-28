# V13.3.13 hairline regression and correction

Archived P0 and freshly replayed P0 are identical. Fresh P1 and P2 are also
identical to their archived renders. Presence rejection changes the inputs
to a common compositor. It removes some accidental source coverage that
the overbroad positive-only S2 accessory mask supplied.

The upper-portrait audit compares high-matte pixels in the source-derived
face-height range where background weight rises from under half in P0 to
over half in P1/P2. The same 1,604 pixels cross this threshold in both arms.
The mean effective joint weight falls from 97.13% to 0.48%. Skin contribution
is zero in this set, and garment contributes zero to floating-point
precision. Mean background weight rises from 2.87% to 99.52%.
Of the 1,604 pixels, 1,562 equal the background canvas RGB (211, 211, 211)
exactly in P2. The pale lines are holes in source coverage.

The frozen raw hair mask contains 1,450 of these pixels, all labelled hair
by BiSeNet. SCHP classifies 1,445 as face/neck, and the existing head/neck
and visible-skin assets do not cover them. The refined Recovery hair
contains only six regression pixels. Thus a single-parser conflict and
the former accessory coverage jointly explain the regression.

The experimental correction derives upper anatomy from the protected face
height, raw hair claims, parser hair support and BiRefNet. It keeps only
connected observed scalp components anchored by parser hair consensus and
excludes confirmed garment and existing head/neck ownership. This restores
hair through its own ownership and leaves the saved independent skin asset
in place. It does not use P0 accessory shapes or labelled coordinates.
The existing coverage solver receives the corrected ownership and blends
the original source layer unchanged.

The prominent forehead lines disappear in the comparison. All 1,450
source-supported regression pixels regain majority source coverage.
Another 154 regression-set pixels still show the canvas at unsupported
silhouette/ear boundary locations where BiSeNet does not report hair.
Those pixels were not added to the hair asset. Within the supported region
the hairline regression is corrected, with residual boundary uncertainty.
Face similarity improves from .98882 to .99247 versus .99470 for P0.
Paper-thin boundary detail may still differ from P0.

The package supplies original and edge-treated source plates, original and
refined ownership masks, face and head/neck masks, matte, precoverage
alphas, effective garment/skin/joint alphas and pixelwise RGB weights.
Pixels and masks in the trace stay in the frozen 800 × 1024 frame.
