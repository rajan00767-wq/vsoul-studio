# V13.3.13 translation under-recovery

The automatic translated mask retains 11,437 of 14,808 reference bow pixels and selects another 272, for 75.84% IoU. The accepted region's footprint covers only 11,895 reference pixels (80.33%). Adding nearby source evidence changes coverage to 11,930 (80.56%), just 35 additional pixels. The accepted SAM crop already contains every reference pixel.

Of the 3,371 reference pixels missing from accessory ownership, 3,333 are absent from raw SAM and 38 are removed by ownership. A further 109 accessory-owned reference pixels receive less than half their RGB weight from the source. Against the independent polygons, photographic coverage is 84.37% on loops, 91.00% on the knot, and 56.21% on tails. The large visible defect is established at the proposal and decoder stages. Downstream changes alone would leave most of it uncorrected.

The original positive prompts include three independently labeled bow clicks and zero dress clicks. Changing the prompts alone leads SAM to select another region, and owned bow IoU falls to 0.13%. The wider crop keeps the original prompt coordinates and box, adds up to 40 sampled pixels on each side, and yields 73.03% raw IoU versus 75.48% in the control. Expanded support and the normalized local arm also select the wrong region at approximately 0.12% final IoU. These ablations show sensitivity to prompt location and local input boundaries even though the missing bow is physically inside the crop.

The bounded proposal expansion did not establish enough independent tail support. The translated production candidate stays at the reviewed mask in the output set. No ownership rule was changed.
