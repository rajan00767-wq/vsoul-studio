# V13.3.18 generation comparison

A is the archived unprotected raw decode. B is the archived hard-protected decode and C is the archived weighted decode. D uses one new conservative generation with the same source, garment reference, prompts, seed 42, 800×1024 resolution and four Lightning steps. E reuses D without a second Qwen pass.

A has continuous generated collar geometry but altered facial proportions and hair. B improves identity and retains hard tile edges. C reduces RGB error but produces a visible translucent neck and collar over the plaid.

| Candidate | Face RGB error | Hair RGB error | Visual outcome |
| --- | ---: | ---: | --- |
| A, unprotected | 51.96 | 97.39 | Continuous collar, altered face and hair |
| B, hard | 2.53 | 12.27 | Stair-step jaw and hair |
| C, weighted | 1.78 | 4.94 | Translucent neck patch over plaid and hair fringe |
| D, conservative | 3.16 | 11.36 | Translucent patch absent, visible jaw and hair steps |
| E, native restoration of D | 3.15 | 9.04 | Doubled hair contour, jaw step remains |

Errors are unregistered mean absolute RGB channel differences in the source head masks. D measures 76.85 visible-neck RGB error in the historical comparison mask. On the separate source-neck diagnostic mask, D and E both measure 76.76. E preserves the generated neck and collar pixels. It uses the same literal decode as D, with no new generation.
