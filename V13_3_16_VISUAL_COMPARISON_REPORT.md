# V13.3.16 visual comparison

The replay exports all sixteen requested images and enlarged neck/collar and hairline/jaw crops. B and C preserve the eroded source face interior exactly. C reduces the internal face-to-hair seam by keeping shared pixels on one source layer. The rendered image still has a V-shaped neck seam, lateral blue slivers, and visible outer hair fringe. The final C revision removed the 95-pixel shoulder fragment. B leaves a larger open neck gap. Existing validator results were supplied for the frozen A image. For B and C, the cached replay measures opacity and protected RGB and does not claim full validator passes.

The cached transfer took about 0.19 s for B and 0.41 s for C in one CPU replay. These figures exclude loading, parsing, and inference. Replays and output hashes are in the metrics JSON. The focused tests cover geometry support, source preservation despite target invalidity, and opacity math.

The extended regression run passed 84 tests and reproduced the inherited strict flat-background matte failure. The focused V13.3.14 to V13.3.16 suite passed all 10 tests. The PA_04 photograph and frozen P2 mask still match their recorded SHA-256 values. The cached renderer evidence is revision bf40d8e.
