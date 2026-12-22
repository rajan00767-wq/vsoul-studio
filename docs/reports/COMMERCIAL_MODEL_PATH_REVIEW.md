# Commercial Model Path Review

Working-tree behaviour at `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec` + uncommitted remediation. Nothing was restored, no admission status changed, no download performed. Verification was by direct execution of the guard functions and by source inspection — no new licensing investigation where evidence already existed.

**Verdict: no blocked or unverified model is reachable from an active production entry point in the working tree.** Two caveats, both recorded below.

---

## Executed verification

```
schp_service.available()                          → False
schp_service.parse(...)                           → RuntimeError: LICENSE_UNVERIFIED: SCHP checkpoint loading has been removed
SCHPForSemanticSegmentation.from_pretrained(...)   → RuntimeError: LICENSE_UNVERIFIED: …
SCHPForSemanticSegmentation.from_schp_checkpoint() → RuntimeError: LICENSE_UNVERIFIED: …
```

All three load paths fail closed. The guard is a single chokepoint, `integrations/schp/__init__.py`:

```python
def raise_checkpoint_unavailable() -> NoReturn:
    raise RuntimeError("LICENSE_UNVERIFIED: SCHP checkpoint loading has been removed")
```

called from `modeling_schp.py:375` and `:384`, and from `schp_service.parse()`.

## Weights absent from disk

| Path | Present |
| :--- | :--- |
| `models/schp-lip-20` | **No** |
| `models/insightface` | **No** |
| `models/qwen2.5-vl-3b-instruct` | **No** |

## Per-model status

### SCHP LIP/ATR — `LICENSE_UNVERIFIED`, fails closed

Module reduced to a 34-line stub preserving the full import surface (`CLOTHING_LABELS`, `BACKGROUND_LABEL`, `SOLID_LABELS`, `HAIR_LABEL`, `available`, `parse`, `fuse_with_birefnet`) so importers don't break at import time. Docstring: *"Compatibility entry points for the retired SCHP checkpoint."*

Five SCHP entries were **added** to `COMMERCIAL_MODEL_INVENTORY.json` with path, sha256, source URL, pinned `source_revision`, `code_license: MIT`, `license: "Explicit original pretrained-weight grant unverified"`, `commercial_rights: false`, `redistribution_verified: false`.

Importers — `birefnet_service.py:27`, `face_masked_retinex.py:36`, `photo_restoration.py:130`, `gradio_app.py` ×4 — all import names that still exist.

> **Caveat 1.** `photo_restoration.py:130` imports `CLOTHING_LABELS, parse` without importing `available`. `parse()` now always raises. Whether every call is wrapped was not traced to a conclusion. This is a robustness question, **not** a licensing leak — the restriction holds either way.

### InsightFace — `BLOCKED`, fails closed

Working-tree `photo_restoration.py:30`:

```python
def _get_insight_app():
    """Fail closed for callers that require facial landmarks or identity embeddings."""
    raise RuntimeError("COMMERCIAL_LICENSE_BLOCKED: facial landmark and identity model unavailable")
```

Replaces the HEAD version, which constructed `FaceAnalysis(name="buffalo_l", …)`. Callers: `face_masked_retinex.py:41`, `orchestrator.py:108-110`, `photo_restoration.py:52`, `uniform_review.py:21,133`. All now receive the refusal.

`download_models.py` no longer fetches the `buffalo_l` pack; the `VSOUL_COMMERCIAL_STRICT` opt-out that previously guarded it is gone along with the download block — **a strict improvement**, since the escape hatch no longer exists.

> **Note.** On the *clean committed checkpoint*, `_get_insight_app()` still succeeds — the `insightface` package resolves weights from its own cache despite `models/insightface` being absent. So the HEAD commit does **not** fail closed, and the uncommitted remediation is what actually closes this path. This is a point in the remediation's favour.

### Qwen2.5-VL-3B-Instruct — `BLOCKED`, removed

`MODEL_DIR`, `_run_vl_worker()`, the NF4 subprocess machinery and the prompt cache are deleted from `uniform_vl_analyzer.py`. `download_models.py` no longer fetches it. `analyze()` returns local-CV `fallback()`, which is then refused by the `admitted_sources` gate — see `UNIFORM_ANALYZER_FALLBACK_REVIEW.md`.

### CatVTON — `BLOCKED`, deleted

`pipelines/catvton_pipeline.py` (1023 lines) deleted. **No Python file in the repo imports `catvton_pipeline`.** Clean removal.

### CodeFormer — `BLOCKED`

Remaining references: `orchestrator.py:83` (`_get_codeformer`, legacy SDXL product) and `photo_restoration.py:90` (`self._codeformer = None`). Also named in the restricted-token lists of `scripts/verify_qwen_runtime.py:57`, `scripts/qwen_gpu_load_preflight.py:61`, `scripts/v13_3_23_minimal.py:25` — i.e. as a thing to *detect*, not load.

> **Caveat 2.** `pipelines/orchestrator.py` still serves `/api/uniform`, `/api/sdxl/*`, `/api/analyze` per CLAUDE.md, and retains `_get_codeformer`. Whether that method can still reach weights was **not** traced to a conclusion in this pass. It is a legacy surface outside the Qwen path, but it is HTTP-reachable and should be confirmed before public release.

### Admitted models — unchanged

| Model | Status |
| :--- | :--- |
| Qwen-Image-Edit-2511 Q4_K_M GGUF | `ADMITTED` (Apache-2.0) |
| BiRefNet HR | `ADMITTED` (MIT) |
| DPRNet_512.tflite | `ADMITTED_ISOLATED_DEVELOPMENT` — preserved |
| RealESRGAN_x4plus.pth | `ADMITTED_WITHOUT_GFPGAN_FALLBACK` — preserved, now with path/sha256/source added |

---

## Enforcement test changes — net stricter

`tests/test_commercial_license_enforcement.py`:

- One assertion widened, `== "BLOCKED"` → `in {"BLOCKED", "LICENSE_UNVERIFIED"}`, to accommodate the **new, additional** category.
- One test **added**: `test_schp_loading_is_unavailable`, asserting all three SCHP load paths raise `RuntimeError` matching `LICENSE_UNVERIFIED`.

No admission was weakened to make a test pass.

---

## Conclusions

1. **The working tree closes commercial paths the committed checkpoint leaves open** — decisively so for InsightFace, which still constructs at HEAD.
2. **No blocked/unverified model is reachable from the shipped Qwen uniform-swap path** in the working tree.
3. **Two items need closing before public release:** the `photo_restoration.py` SCHP-caller guard (robustness), and `orchestrator._get_codeformer` on the HTTP-reachable legacy surface (licensing).
4. Reverting the remediation would **re-open** the InsightFace path. That is a concrete argument against discarding this work.

All restrictions preserved. The public commercial-release hold is unchanged and `VSOUL_PUBLIC_RELEASE_ENABLED` remains unset.
