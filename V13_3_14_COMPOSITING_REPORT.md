# V13.3.14 compositing

The existing order remains target plate, source skin, then source hair/accessories over the output canvas. The opt-in mode retains registered neck RGB only at an independently supported opening. Neck and fabric are disjoint selections on the target plate. Closing the gap does not paste a second complete face or mask source anatomy. The source face remains protected by the existing alpha layers.

Opt-in subject alpha is the Porter-Duff union of three layer coverages, evaluated separately from the opaque backdrop. Transmittances are multiplied in integer precision and rounded once. It reflects actual combined coverage, unlike the max approximation used by the frozen path. Existing complementary seam coverage remains available per call and its default is preserved.

The first experimental replay made the alpha-hole gate fail after consensus cloth was removed without a replacement. The final branch requires opaque target coverage before removing the source joint sample. A separate uncertainty mask identifies unsupported pixels. The final branch adds no new near-background RGB, but its leftover side openings still fail the alpha-hole check.
