One source per test range T001-T050 (10 ranges), four uniform references, seven extra portraits. T031-T050 samples are cropped from the synthetic overview collage and are lower resolution; use real authorized photos for final validation. Test range labels are suggested grouping, not a verified mapping to your runner. Keep source and reference separate.

Fixtures are local only. Before running image-based tests on a fresh checkout,
restore the authorized test_dataset/ subtree from the private fixture backup
at the repository root. Preserve its extra_images/, test_images/ and
uniform_references/ paths. Keep these files out of commits.

The negative quality regression needs extra_images/blue_bg_boy.png.
The reference analyzer test needs all four canonical PNGs in uniform_references/.
The recovered PA_11 test also needs a locally generated decoder output.
The desktop app does not require these test fixtures.
