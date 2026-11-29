# V13.3.17 generation comparison

A is the archived unprotected raw Qwen decode at 800×1024, seed 42, four Lightning steps and true CFG 1.2. B applies hard protection to confidently supported packed head tokens and leaves neck and garment changeable. C is the optional fractional boundary strategy. For attribution, the experimental runner uses the same exact archived conditioning and references, prompt, seed, resolution and diffusion settings. The five-block execution cap changes the hardware residency configuration relative to historical A.

The target reference is a garment-only image of a navy pointed-collar plaid shirt. It contains no face or hairstyle. The generation prompt already requests head and hair preservation. The raw A image changes facial proportions, skin rendering and hairstyle despite that guidance. The reference shows collar construction and sleeve geometry which the model can use to infer body fit. The same garment-only input is retained to avoid confounding the latent experiment with a second visual redesign.

B measured original face, hair and visible-neck RGB mean absolute errors of 2.53, 12.27 and 77.05 channel levels. A measured 51.96, 97.39 and 80.67. The raw B portrait is recognizably closer to the source and retains the navy plaid design, but has stair-step hair edges and a rectangular skin boundary at the collar. Switching to weighted C probes that packed-token boundary while keeping the garment reference and sampling settings fixed.

| Raw candidate | Face MAE | Hair MAE | Visible neck MAE | Visual outcome |
| --- | ---: | ---: | ---: | --- |
| A, archived unprotected | 51.96 | 97.39 | 80.67 | Continuous collar, changed face and hair |
| B, hard head protection | 2.53 | 12.27 | 77.05 | Stair-step jaw and hair edges |
| C, weighted transition | 1.78 | 4.94 | 24.30 | Neck and collar ghosting over plaid, light hair fringe |

The source, uniform and Image 1 pixels matched exactly across A, B and C. The weighted variant improved skin and hair resemblance yet introduced a visible translucent V over the shirt in the raw Qwen decode. This effect precedes postprocessing. The additional weighted region intersects 30,487 source transition pixels, of which 12 have a cloth claim from exactly one parser. That evidence does not attribute the entire ghosted region to original garment leakage. The units are unregistered RGB channel levels.
