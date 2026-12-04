# Unresolved Issues Register

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec` · branch `v13.3-production-stabilization`
Supersedes the previous register and `FINAL_STABILIZATION_AUDIT.md` §9 where they conflict.

---

## Corrections carried into this revision

| Earlier claim | Corrected |
| :--- | :--- |
| 133 failures caused by the uncommitted deletions | **Wrong.** Clean checkpoint fails **129** alone. 125 common; deletions cause 8, fix 4 |
| 12 `NameError`s signal removed symbols | **Wrong.** One test-harness bug; all names verified present in production code |
| Deletions may be accidental code loss | **No loss found.** Coherent licensing remediation |
| Uniform Swap "runs silently degraded" on the analyzer fallback | **Wrong.** `admitted_sources` gate refuses generation before diffusion. Real defect is 30 missing keys in the admitted phase2 plan |
| 129 failures ≈ 129 defects | **Wrong.** ~15–25 distinct root causes |

---

## Blockers

### B1 — Matte generation broken at HEAD
18 behavioural failures. `qwen_edit_pipeline.py:6329` derives the foreground mask from SCHP labels ("SCHP is the foreground authority for this operation"); SCHP is retired and absent, mask falls below the 18% floor, `RuntimeError: semantic subject mask is too small`, then `Background color replacement failed` at `:7032`. **Pre-existing in committed code.** Needs owner intent on whether BiRefNet-only was the intended replacement.

### B2 — Quality gates not firing at HEAD
10 behavioural failures returning PASS where FAIL is specified — bindi removal, white buttons, **smoothed skin texture**, lighting mismatch, harsh sunlight, pose reintroduction. Three are repaired by the uncommitted work.

### B3 — Licensing remediation uncommitted
~3,100 lines, 20 files, 0 stashes. Closes the InsightFace path that HEAD leaves open. Now archived and restore-verified at `C:\Users\rajan\vsoul_recovery_5f7d0ae`, but not committed.

### B4 — Runtime admission stale and under-scoped
Binds `1c72564`; HEAD is `5f7d0ae`. `index.html` and `api/private_review.py` MISMATCH (documented, unrepaired). Covers 24 files; 75 modules are reachable from active entry points. Proposal: 73 bound, 53 additions, 6 justified exclusions.

### B5 — Production performance unproven
No end-to-end per-photograph timing on any hardware. No production-server, queue-wait or multi-worker figures. `<60 s` and `750/hr` unevidenced.

---

## Open

**O1 — Facial smoothing.** Corroborated on one subject; stage unattributed; confounded by 690×1025 → 420×550 resolution gap. **New lead:** the product's own smoothed-skin detector fails its test on the clean checkpoint (see B2) — pursue that before further visual comparison. No evidence links it to the analyzer fallback, and none is claimed.

**O2 — Analyzer contract gap.** `fallback()` emits 43 keys; admitted `phase2_planner` emits 13. Thirty keys resolve to `None` downstream — `hair_accessories` (10 reads), `hair_style` (6), `shirt_color_and_pattern` (3), `badge_bbox` (3), `shirt_collar`, `sleeve_length`, `measured_sunlight_severity` (2 each). Silent quality loss. No confidence or provenance reaches the operator; no REVIEW_REQUIRED tier exists.

**O3 — `fallback()` hardcodes garment facts** (`"checkered shirt"`, `"mandarin band collar"`, `"V-neck vest"`). Harmless only because the `admitted_sources` gate blocks it. That gate is load-bearing and untested.

**O4 — 8 retired-architecture tests** need replacement with assertions on intended restricted/fallback behaviour. Not to be deleted.

**O5 — SCHP caller guard.** `photo_restoration.py:130` imports `CLOTHING_LABELS, parse` without `available`; `parse()` always raises. Robustness, not a licensing leak.

**O6 — CodeFormer on the legacy HTTP surface.** `orchestrator._get_codeformer` remains, and `orchestrator.py` still serves `/api/uniform`, `/api/sdxl/*`, `/api/analyze`. Not traced to a conclusion.

**O7 — Source-text test debt.** 54 of 129 clean failures (42%) assert on `.py` source text, not behaviour — 35 in `test_uniform_prompt.py`, 9 in `test_uniform_dynamic_only.py`. Inflates the count ~5× and breaks on every refactor.

**O8 — Test-harness bug.** `test_uniform_review_gate.py::_load_measure()` execs into a 3-name namespace; 8 failures. One-line class of fix.

**O9 — Missing fixture.** `uploads\d864f4d8-…_Studio Portrait of a Young Boy (1).png`; 5 failures.

**O10 — Human visual acceptance (B1) and release authorization (D6)** still PENDING.

**O11 — Baseline count stale.** `V13_3_44_REGRESSION_RESULTS.txt` records 18; the same four files now hold 28. All 18 pass.

---

## Closed

- **Collection stall** — did not reproduce (1012/1013 collected, 0 errors).
- **Accidental code loss** — none found.
- **Working tree at risk of loss** — archived and restore-verified: 20/20 tracked files byte-identical, 40/40 untracked files verified, `catvton_pipeline.py` deletion correctly reproduced.
- **Private review security** — 13/13 properties pass; all private-review, private-submit and approved-only-delivery tests pass in **both** trees.
- **School-ID adaptive framing** — 23/23 pass in both trees.
- **Blocked models reachable from the shipped path** — none in the working tree; two caveats at O5/O6.
- **"Fallback silently implies semantic analysis"** — disproven; generation is refused before diffusion.

---

## Preserved, unchanged

Public commercial-release hold (`VSOUL_PUBLIC_RELEASE_ENABLED` unset) · restricted model blocks · SCHP licensing restrictions · DPRNet isolated-development status · RealESRGAN conditional admission · mandatory photographic approval · approved-only delivery · six frozen acceptance cases · Q01/Q02/Q03/Q05 photographic evidence · four-step aspect-preserving configuration · recovery prompt · dynamic collar handling · adaptive framing · badge removal · shared adaptive lighting · private browser approval and delivery security · all 20 modified files · all untracked paths · deleted `catvton_pipeline.py` · `runtime_admission.json` (sha256 `841868ef…` unchanged).

Zero Qwen inferences · zero permits · zero model downloads · zero new dependencies · zero production-code modifications · zero restorations · zero commits · zero admission refresh · zero licensing changes · no worktrees · no parallel development · `C:/AI/vsoul-perf` untouched · no public delivery.

Audit-only helper scripts were written under `scratch/` (`_classify_failures.py`, `_subcluster.py`, `_split.py`, `_delta.py`, `_depmap.py`, `_manifest.py`) and read source and logs only.
