# V13.3.13 legacy crown extractor regression

The PA_13 legacy extractor failed when the crown/upper ornament branch
processed at least 25 cleaned pixels and its scalar RGB saturation ratio was
at most .35. Python then evaluated the right side of the OR expression.
That operand was the image-wide Boolean array `is_vibrant`, which is a valid
pixel-candidate predicate and invalid as a single object truth value.

The experimental branch substitutes the already-computed component median
HSV predicate `is_vibrant_comp` only at this one object-level decision.
Pixel discovery remains unchanged. Taking any pixel over the whole image
would allow an unrelated saturated object to authorize the crown object.
The new scalar is enabled only by an explicit experimental extraction
keyword or per-call parse option. The production default remains off.

The minimal model-free regression creates a 104-pixel moderately saturated
crown component. Default extraction reproduces the exact array truth-value
error. The experimental call accepts the component. A more saturated
component already accepted through the original short circuit returns the
same mask and object area with the option enabled. The larger regression
suite also preserves the component ordering check.

| Frozen-semantic source | Default legacy result | Experimental result |
|---|---|---|
| PA_04 | 15,841 pixels | 15,841, exact mask parity |
| PA_13 | Array truth-value exception reproduced | Completes, 69,490 pixels |
| PA_16 | 197 pixels | 197, exact mask parity |

The PA_13 area is a recovered legacy proposal and has no pixel-accuracy
interpretation. The original exception and the prior smoke fallback are
recorded. The P-arm comparison keeps the frozen smoke priors to isolate
the presence and prompt changes. The experimental scalar fix is verified
independently and was not enabled in production.
