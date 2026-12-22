# V13.3.13 diagnostic quality ceiling

The five offline PA_04 arms use the same cached candidate, garment registration,
source edge-treated RGB, and Porter-Duff compositor. R0 and R1 reproduced the
archived D and Recovery photographs and ownership masks byte for byte.
No model or diffusion pass ran. The source photo reproduces the frozen
800 × 1024 input exactly from the accepted crop and Lanczos resize.
The original annotations remain unchanged.

R2 substitutes bow ownership and clears competing hair claims at the
labelled bow. R3 substitutes hair and bow ownership. R4 also suppresses
labelled dress from both protected source layers and rejects labelled exposed
skin in the majority registered garment domain. The protected face and
legitimate skin outside replacement fabric retain frozen R1 pixels. The
same applies to unlabelled, ambiguous and contested regions. The script
runs existing alpha preparation and coverage, then splices the frozen
effective alphas outside the edit domain to prevent neighbourhood effects
from changing excluded pixels. This splice is part of the offline control.
Every assisted arm passes exact RGB parity outside its edit domain.

| Arm | Rendered bow majority coverage | Bow majority with source-matching RGB | Evaluated dress retained | Evaluated wedge skin retained | Largest connected upper / lower braid |
|---|---:|---:|---:|---:|---:|
| R0 frozen D | 64.50% | 8,454 | 1,709 | 449 | 95.77% / 98.43% |
| R1 frozen Recovery | 68.33% | 9,158 | 1,777 | 449 | 95.79% / 98.43% |
| R2 diagnostic only, bow | 100% | 14,100 | 158 | 322 | 95.34% / 96.42% |
| R3 diagnostic only, hair and bow | 100% | 14,104 | 5 | 0 | 96.10% / 100% |
| R4 diagnostic only, hair, bow, dress and targeted skin | 100% | 14,104 | 0 | 0 | 96.10% / 100% |

All counts use the accepted provisional evaluation domain. Rendered bow
coverage measures effective joint alpha of at least 128 on 14,427 evaluated
bow pixels. Source-matching RGB additionally requires each final channel
to be within eight values of the original source. Dress and skin retention
measure majority effective source contribution. These are diagnostic
responses to label substitution.

## Photographic review

- **Bow and detached fragments.** The large holes in the loops and tails fill
  in R2 using actual floral source RGB. The detached fragment to the side of
  the bow largely disappears. The knot remains continuous. In R4, 323 bow
  pixels still fall outside the RGB match tolerance even though every evaluated
  bow pixel has majority joint alpha. Substituting untreated source RGB
  at the exact same effective weights corrects zero of those mismatches.
  Partial blending at the edges accounts for the measured difference.
- **Braid and wedge.** R3 removes the major dress patches along the lower braid
  and eliminates majority source skin inside the scored wedge. R4 clears the
  remaining five majority-source dress pixels. The lower braid remains
  continuous. The exposed neck inside the registered opening is preserved.
  In the full wedge crop, 280 excluded pixels retain R1, have majority source
  weight and match source RGB. This includes mixed boundaries, so the number
  does not measure residual skin.
- **Remaining floral edge and lower frame.** The visible sliver below the
  left loop overlaps excluded pixels. In that 26 × 24 patch, 301 excluded
  pixels remain byte-identical to R1 with majority source weight and
  source-matching RGB. A narrow bottom-of-braid crop has another 377 such
  excluded pixels. The plate itself changes by more than eight on zero pixels
  in either crop. These counts establish inheritance from R1 without assigning
  a garment or bow label to those pixels.
- **Collar and hairline.** The thin contour at the neckline follows the frozen
  registered garment alpha boundary. The R4 boundary trace contains both
  690 source-dominant, 687 garment-dominant and 13 background-dominant
  samples. Ten pixels within labelled skin and majority registered cloth
  retain some source alpha, all inside the preserved face mask.
  This shows a remaining layer handoff and
  establishes neither alignment error nor a need to change Porter-Duff
  blending. At the pale crown edge, the source-plate counterfactual changes
  zero traced pixels by more than eight. The pale edge mixes inherited
  source pixels and background through the existing matte.

## Architecture decision

For the evaluated bow interior, correct ownership is sufficient to recover
the photograph with the current compositor. Prioritize a **localized automatic
accessory extraction stage that can propose missing loop and tail pixels**.
The available category-specific proposals cover 73.91% of the labelled bow.
Even the broad union with hair semantics and earlier archived support covers
74.82%. More ownership rules over those proposals cannot supply the missing
pixels. The companion evidence report separates discovery from later losses.

The whole R4 photograph still has narrow unresolved boundaries. Before any
later photographic approval, inspect the inherited matte and the registered
garment/skin handoff with the exported RGB weights. The current comparison
cannot decide true ownership at excluded ribbon and braid boundaries. No
additional annotation was required for the current diagnosis, and no new
model or production rule was introduced.
