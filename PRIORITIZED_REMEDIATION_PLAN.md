# Prioritized Remediation Plan

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec` · branch `v13.3-production-stabilization`
**Baseline now:** 1027 collected, **108 failed**, 913 passed (was 133 failed / 874 passed).
Supersedes the previous plan. Items R1 and R2 of that plan are **closed and were misdiagnosed**; see below.

---

## Closed in this phase

| Item | Outcome |
| :--- | :--- |
| ~~R1 Matte generation broken~~ | **Not a defect.** Production already uses the admitted parser; tests patched the retired module. 18 → 1 failure. Admitted components clear the subject floor on 7/7 frozen photographs |
| ~~R2 Quality gates not firing~~ | **Not a threshold defect.** The smoothing detector measured `texture_ratio 0.0003` against a `0.40` FAIL threshold but was never reached — `cand_box` was `None` because the test patched blocked InsightFace. 4 → 1 failure |
| ~~R5 CodeFormer / SCHP caller caveats~~ | **Both already closed.** `orchestrator._get_codeformer` raises `COMMERCIAL_LICENSE_BLOCKED`; all six SCHP call sites in `photo_restoration.py` are inside `try/except` |
| ~~R6 harness namespace~~ | Fixed. 8 → 3 class-E failures |
| R3 retired-architecture tests | 14 behavioural replacements added and passing; originals not deleted |

---

## Open, in priority order

### P1 — Passport framing measurement · 5 failures · **highest remaining**
`actual_head_height 274.0 must match chin_y - crown_y (370), not tight bbox height (150)`. Crown-to-chin head height, collar-geometry rejection, accessory detection outside the hair mask, and job isolation. Re-verified **after** retargeting mocks — genuine behavioural defects, not mock drift. Directly affects School-ID deliverable geometry.

### P2 — Pale accessory lost in strict background replacement · 1 failure
`_replace_flat_border_background_strict` removes a pale, border-connected hair flower even when the parser labels it as subject. Isolated with `scratch/_strict_probe.py`; reproduces with the admitted parser correctly stubbed. Needs a design decision — how to separate a pale accessory from border-connected backdrop — not a threshold tweak. Photographic-quality impact on bow/flower cases.

### P3 — Quality-validator fail-open default · **no failing test, by design**
`quality_validator.py:862`: when no face is detected, `face_texture_preservation` returns `{"status": "PASS", "score": 1.0, "details": "N/A"}`. A mandatory photographic check should not pass by default when its precondition is unmet. Had this returned `UNCERTAIN`, the smoothing bug would have announced itself instead of hiding for months. Changing it alters gate behaviour on every job — propose, review, then apply.

Related: `texture_ratio = cand_var / max(1.0, src_var)` floors the denominator, biasing toward FAIL on genuinely low-texture sources. Latent; not currently triggered.

### P4 — Analyzer schema contract · specified, not implemented
26 consumed fields resolve to `None` on the admitted path (`hair_accessories` ×10 reads, `hair_style` ×6, `head_hair_hotspot_present` ×6). Full contract in `UNIFORM_ANALYZER_SCHEMA_REPORT.md`: three value states (KNOWN/UNKNOWN/N/A), per-field provenance, removal of the hardcoded `"checkered shirt"` guesses, and a consequential/advisory split routing to `REVIEW_REQUIRED` using the vocabulary already in `pipelines/adaptive_lighting.py`.

Expect this to route a meaningful share of jobs to review. That is the honest outcome; measure the operator cost on the frozen cases first.

### P5 — Compositing · 4 failures
Shoulder-width recovery, connector painting to disconnected dark patches, pixel-tuple mismatches.

### P6 — Studio quality gates · 3 failures
`'PASS' != 'FAIL'` on face/neck lighting mismatch, harsh sunlight, pose reintroduction.

### P7 — Remaining stale mock targets · 10 occurrences, 5 modules
`test_uniform_garment_lock.py` (4), `test_uniform_fit_and_halo.py` (2), `test_uniform_crop.py`, `test_uniform_sunlight_repair.py`, `test_uniform_swap_regression.py` (1 each). Most currently pass, so they are latent rather than failing — but they are testing against a stub production no longer consults, which means they are not testing what they claim.

### P8 — Source-text assertion debt · 59 failures, 55% of the total
Tests grepping `.py` source text rather than exercising behaviour. Break on every refactor; inflate the count roughly 5×. Convert the highest-churn (`test_uniform_prompt.py` ~35, `test_uniform_dynamic_only.py` ~9). Ongoing hygiene, not a gate.

### P9 — Missing fixture · 5 failures
`uploads\d864f4d8-…_Studio Portrait of a Young Boy (1).png`.

### P10 — Retire the 6 superseded architecture tests
Now covered by `tests/test_retired_vl_architecture.py`. Removal needs explicit approval given the standing instruction not to delete tests.

### P11 — Runtime admission · do not refresh yet
75 reachable modules, 16 bound, **59 unbound**, 11 dirty. Proposal in `UPDATED_RUNTIME_DEPENDENCY_MANIFEST.json`: 73 bound, 53 additions, 6 justified exclusions, 221 dynamic import sites reviewed. Two known mismatches (`index.html`, `api/private_review.py`, both from `5f7d0ae`) remain documented and unrepaired.

### P12 — Production performance · unchanged
No end-to-end per-photograph timing on any hardware. `<60 s` and `750/hr` unproven. Needs the production GPU server.

### P13 — Commit the licensing remediation
Still uncommitted, 0 stashes. Archived and restore-verified, but the archive is insurance, not a substitute.

---

## Standing correction

Three consecutive reports of mine attributed test failures to production defects that did not exist — the SCHP matte "blocker", the quality-gate "blocker", and the CodeFormer caveat. In each case the production code had already migrated to admitted components and I read a stale comment or an unverified symbol instead of the actual import. **The remaining 108 should be assumed to contain more of the same until each is individually probed against unmodified production code**, as was done here with `_matte_mock_probe.py`, `_texture_probe2.py` and `_strict_probe.py`.
