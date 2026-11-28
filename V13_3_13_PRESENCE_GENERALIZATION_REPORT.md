# V13.3.13 presence generalization after the hairline correction

This follow-up inspects the same six empty positive fixtures and checked
garment negative using saved P2 decisions and fresh CPU evidence footprints.
It introduces no new acceptance rule and does not rerun SAM. Yellow marks
the automatically evaluated footprint and turquoise marks synthetic
evaluation truth in the fixture overlays. The two are compared only offline.

| Synthetic case | Mechanism observed |
|---|---|
| Minimal hair overlap | Compact silhouette ornament with complete seed continuity. The supplied hair is about 8.8 pixels away and yields zero direct rim contact. |
| Long braid accessory | Compact, independently bounded object surrounded by garment. The local crop contains no supplied hair, so direct contact abstains. |
| Garment-surrounded accessory | The local crop again contains no supplied hair. A strong, coherent contour separates the target from garment. Local contact is unavailable. |
| Multiple accessory stress | Each crop contains two truth pieces. Largest-component selection represents about half of the seed at 0.500 continuity, while the contour and attachment are strong. |
| Thin braid | One large elongated hair-derived candidate is correctly withheld for weak compactness. The small real ornament has a strong bounded edge but no supplied local hair contact. |
| Strong lighting and shadow | The same low attachment geometry as the long-braid base fixture survives the lighting transform. The contour remains strong. The empty result cannot be assigned to lighting alone. |
| Checked garment negative | A coherent footprint is entirely semantic garment. Hair-rim contact and the high-contrast checked edge look object-like. The repeat check returns false on this footprint and its partial exposed edge bypasses the textile rejection. P2 still retains 575 forbidden pixels. |

These failures distinguish separated compact objects, long-range attachment,
split multi-piece objects and periodic garment edges. Local hair contact is
useful evidence in only some of those geometries. A future architecture would
need to test attachment pathways or multi-piece grouping and stronger
textile continuity independently. Global gate relaxation would also admit
checked fabric. No new threshold or routing rule was added in this pass.

The six empty positive results remain **abstentions**. The checked-garment
case remains an accepted false positive. PA_13 and PA_16 remain real smoke
tests, with both visible PA_13 bows detected and zero PA_16 masks accepted
under frozen P2. Those outcomes and the synthetic fixture results do not
establish production robustness.
