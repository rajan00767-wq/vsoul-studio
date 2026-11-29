# V13.3.13 valid-domain geometry

The historical validator measures torso position and bottom gap against the canvas. The sampled check applies the same thresholds and alpha fallback to the valid extent, counting only sampled pixels. It replaces two decisions in the experimental side-by-side verdict. The historical implementation and its verdicts are retained for review.

In crop-shift the final valid row is y=993 in the 1024-row output. Both suites reach that row, which has 800 foreground pixels. The final 30 rows are exact RGB (211, 211, 211) and have zero effective foreground alpha. The canvas-based gap score is 31 px. The sampled check gives 0 px and passes both bottom gates. Full photos, alpha plates, and sampling masks are in each case directory.

The geometry fixtures use bottom and side padding. With the torso reaching the sampled bottom both corrected gates pass. A 15-row internal gap fails the floating-torso gate and scores 16 px on the gap gate. A 40-row internal gap fails both gates and scores 41 px. The 30 px gap threshold, 30% background criterion, 95% reach criterion, and existing alpha criteria are preserved.

The halo and legacy object gates retain their historical decisions.
