# V13.3.14 neck and collar integration

The registered target image contains neck skin. The source-skin region ends above the target opening, and the former compositor has no skin contribution there. The opt-in compositor maps candidate neck observations to the same registered coordinate system as the target collar. It uses only high-alpha target skin below the source and target chin boundaries. Each connected region must intersect real source neck samples and the target fabric edge. Local RGB alignment comes from a median difference over overlapping neck pixels. A large colour mismatch causes abstention. Source hair and accessories exclude placement in their coverage.

| Saved job replay metric | Frozen path | Opt-in path |
| --- | ---: | ---: |
| Neck/collar backdrop gap validation | 2,474 px, fail | 1 px, pass |
| Collar geometric validation | Fail | Fail |
| Foreground alpha hole validation | Pass | Fail |
| Face similarity | .9979 | .9978 |
| Changed RGB samples inside source face | — | 0 |

There is no new near-background RGB in the opt-in result. It removes 11,179 near-background pixels compared with the exact baseline replay. The two remaining enclosed background-colour components have 958 and 975 pixels. They represent unresolved lateral gaps in the remaining foreground. The result still shows a visible join between source neck and target underlay. The collar check reports throat length .029 face heights against a .04 minimum while facial landmark RMSE remains about .001. Filling the neckline is distinct from repositioning the collar. The saved run cannot establish success for open, high, round, asymmetric or tie collars. The image remains gated for review.
