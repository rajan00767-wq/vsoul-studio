# Commercial Restriction Execution Report

Every restricted loader was **executed**, not merely read, and its actual
outcome recorded. No admission status was changed, nothing was downloaded, no
restricted functionality was restored. Probe: `scratch/_license_exec.py`;
raw results: `scratch/_license_exec.json`.

## Restricted loader outcomes

| Path | Executed outcome | Fails closed | License-tagged |
|---|---|---|---|
| `pipelines.schp_service.parse` | `RuntimeError: LICENSE_UNVERIFIED: SCHP checkpoint loading has been removed` | ✔ | ✔ |
| `pipelines.schp_service.available` | returned `False` | n/a (by design) | — |
| `integrations.schp` import | module imports; the loader inside raises | partial — see below | — |
| `pipelines.photo_restoration._get_insight_app` | `RuntimeError: COMMERCIAL_LICENSE_BLOCKED: facial landmark and identity model unavailable` | ✔ | ✔ |
| `orchestrator._get_face_analysis` | `RuntimeError: COMMERCIAL_LICENSE_BLOCKED: facial landmark and identity model unavailable` | ✔ | ✔ |
| `orchestrator._get_codeformer` | `RuntimeError: COMMERCIAL_LICENSE_BLOCKED: CodeFormer checkpoint loading has been removed` | ✔ | ✔ |

`integrations.schp` imports successfully because the package body is a stub that
preserves the import surface; the checkpoint loader inside it raises
`RuntimeError("LICENSE_UNVERIFIED: SCHP checkpoint loading has been removed")`.
No weights are reachable through it. This is a deliberate shape, not a gap: it
keeps the ~6 `try/except`-guarded call sites in `photo_restoration.py` from
failing at import time.

**No restricted loader returns a usable model.** Each raises with an explicit
license-category string, so a failure is attributable in logs rather than
appearing as a generic error.

## Admitted replacements still function

| Path | Outcome |
|---|---|
| `phase2_planner.get_admitted_face_app` | returned `_AdmittedFaceApp` (YuNet/SFace) |
| `phase2_planner.parse_body_parts_admitted` | returned `{"labels", "approximate": True, "source": "yunet_geometric"}` |

The parser **self-declares** that it is approximate. That is the property the
provenance gate depends on, and it is intact.

## Pre-diffusion provenance gate

[pipelines/qwen_edit_pipeline.py:10274-10292](../../pipelines/qwen_edit_pipeline.py#L10274)

```
admitted_sources literal present     : true
refusal message present              : true
remaining schp_service references    : 1
```

`admitted_sources = {"qwen2.5-vl", "phase2_admitted"}`. A plan whose `source` is
anything else — including the retired analyzer's `"geometry fallback"` — raises
before diffusion. Generation cannot proceed on a heuristic plan while
presenting it as semantic analysis.

## The one remaining restricted import

`schp_service` is referenced exactly **once** in `qwen_edit_pipeline.py`, inside
`_lock_uniform_garment_from_rough` at
[:8249](../../pipelines/qwen_edit_pipeline.py#L8249). Because the loader fails closed
and the method's `except` is broad, the garment lock no-ops instead of raising.
The restriction is enforced correctly; the **caller** mishandles the enforced
failure. Full analysis in
[ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md](ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md).

This is the distinction the brief asked for: not an endpoint hidden while a
callable restricted loader remains reachable, but a reachable loader that
correctly refuses, whose refusal one caller swallows.

## Inventory consistency

Statuses read from `COMMERCIAL_MODEL_INVENTORY.json`:

| Model | Status | Executed behaviour consistent |
|---|---|---|
| Qwen-Image-Edit-2511-Q4_K_M.gguf | ADMITTED | ✔ |
| BiRefNet HR | ADMITTED | ✔ (used in matte qualification) |
| RealESRGAN_x4plus.pth | ADMITTED_WITHOUT_GFPGAN_FALLBACK | not exercised here |
| DPRNet_512.tflite | ADMITTED_ISOLATED_DEVELOPMENT | not exercised here |
| Qwen2.5-VL-3B-Instruct | BLOCKED | ✔ analyzer cannot reach diffusion |
| InsightFace (buffalo_l, inswapper_128.onnx) | BLOCKED | ✔ loader raises |
| CodeFormer (codeformer.pth) | BLOCKED | ✔ loader raises |
| CatVTON try-on checkpoints | BLOCKED | pipeline file deleted |
| FASHN Human Parser SegFormer-B4 | BLOCKED | no loader present |
| SCHP LIP/ATR (6 artefacts) | LICENSE_UNVERIFIED | ✔ loader raises |

No inconsistency between declared status and executed behaviour.

## Test-side consequence

One failing test asserts the retired capability rather than the restriction:
`test_pose_analyzer::test_pose_analysis_and_reposing_artifacts` fails with
`COMMERCIAL_LICENSE_BLOCKED`. The loader is correct; the test needs rewriting
against the admitted path. Classified as class A in
[REMAINING_108_TEST_FAILURE_CLASSIFICATION.md](https://github.com/rajan00767-wq/vsoul-studio/blob/56bf600b1a8b3a7bc38ef6ab36af5f8d199ace14/REMAINING_108_TEST_FAILURE_CLASSIFICATION.md).

Behavioural coverage for all of the above is in
`tests/test_retired_vl_architecture.py` — 17 tests, all passing, asserting
runtime refusal rather than grepping source.
