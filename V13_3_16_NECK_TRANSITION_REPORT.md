# V13.3.16 neck transition

The V13.3.15 replay had 17,146 source neck boundary pixels and 45,301 target support pixels. 31,918 survived semantic intersection and valid-warp checks. The mutual high-opacity intersection had 31,403 samples, with 15,427 close enough to the boundary. Exactly zero of the latter had registered target opacity 255, so the support distance mask was empty at every candidate and the fade was zero.

C decouples skin-colour interpolation from alpha. It changes RGB only in mutually supported skin meeting a connected newly exposed target region and leaves source opacity intact. It applied a transition at 1,199 pixels. The V shape remained visible. The result supports fixing the eligibility logic, while demonstrating that restoring eligibility alone does not solve the exposure and geometry mismatch.
