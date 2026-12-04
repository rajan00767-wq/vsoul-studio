# Clean Checkpoint Test Report

**Commit verified:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Working directory used:** `C:\Users\rajan\AppData\Local\Temp\vsoul_clean_5f7d0ae` — outside the project tree
**Project working tree:** untouched. Not used for any test run in this report.

---

## Headline result

**The committed checkpoint is NOT healthy. It fails 129 tests on its own, with the working tree entirely out of the picture.**

This **overturns BLOCKER-1 of `FINAL_STABILIZATION_AUDIT.md`**, which attributed the 133 failures to the uncommitted deletions. That attribution was wrong. 125 of the 133 are pre-existing in committed code. Only 8 belong to the working tree.

---

## Snapshot construction and integrity

```
git archive -o %TEMP%\vsoul_5f7d0ae.tar 5f7d0aedc2caab047b0eadcebddcb5e9f599eeec
tar -x -f %TEMP%\vsoul_5f7d0ae.tar -C %TEMP%\vsoul_clean_5f7d0ae
→ 723 files extracted
```

Non-destructive: `git archive` reads the object database and writes outside the repo. No checkout, no worktree, no branch, no index change.

**Blob identity verified** — `git hash-object` on each extracted file equals `git rev-parse HEAD:<path>`:

| File | Blob matches HEAD |
| :--- | :--- |
| `pipelines/uniform_vl_analyzer.py` | YES |
| `pipelines/uniform_review.py` | YES |
| `index.html` | YES |
| `api/private_review.py` | YES |

`VL_CACHE_VERSION = "content-v34-literal-plaits-and-multiple-hair-attachments"` confirmed present in the snapshot — i.e. the snapshot genuinely holds pre-deletion code.

> Raw SHA-256 of snapshot files differs from the working tree for a second reason beyond content: `git archive` applies CRLF normalization. Byte hashes are therefore not comparable across the two; `git hash-object` is, and it matches. Recorded so the two hash columns in `RECOVERY_MANIFEST.json` are not misread.

Interpreter: the project venv `C:\AI\vsoul-studio\.venv\Scripts\python.exe`, reused as permitted. No dependency installed.

### Fixture availability — the run was performed twice

The first run lacked gitignored asset directories, producing failures that are **missing fixtures, not implementation defects**:

```
FileNotFoundError: [CONFIG_ERROR] Lightning 4-step inference requested (4 steps),
but Lightning LoRA file is missing at: ...        ×10 occurrences
```

Read-only NTFS junctions were then created for `models` and `uploads` pointing at the project copies, and the suite was re-run. **This is the result that should be quoted.**

| | Run 1 (no fixtures) | Run 2 (fixtures via junction) |
| :--- | ---: | ---: |
| Failed | 133 | **129** |
| Passed | 869 | **873** |
| Skipped | 10 | 10 |

Exactly 4 failures were fixture-driven and are excluded from the real count:

- `tests/test_v11_modular_pipeline_integration.py::test_config_from_job_metadata`
- `tests/test_v11_modular_pipeline_integration.py::test_uniform_swap_config_invariants`
- `tests/test_v13_3_14_ownership_stabilization.py::test_only_corroborated_replaceable_cloth_is_withheld`
- `tests/test_v13_3_44_compositing.py::test_v13_3_44_disables_destructive_rgb_restoration`

Zero tests newly failed when fixtures were added.

---

## E. Full collection

```
.venv\Scripts\python.exe -m pytest tests --collect-only -q --no-header
→ 1012 tests collected in 15.51s, 0 errors
```

**No stall.** (Working tree collects 1013 — one extra, from the locally modified `tests/test_commercial_license_enforcement.py` which adds `test_schp_loading_is_unavailable`.)

## F. Full execution

```
.venv\Scripts\python.exe -m pytest tests -q --no-header -p no:cacheprovider
→ 129 failed, 873 passed, 10 skipped, 19 subtests passed in 113.15s
```

| Metric | Clean checkpoint |
| :--- | ---: |
| Collected | 1012 |
| Executed | 1012 |
| Passed | 873 (+19 subtests) |
| **Failed** | **129** |
| Skipped | 10 |
| Collection errors | 0 |
| Stalls / timeouts | none |

## A–D. Focused areas (first run; fixture caveat applies to C)

| Area | Command | Result |
| :--- | :--- | :--- |
| **A. Uniform prompt** | `pytest tests/test_uniform_prompt.py tests/test_uniform_prompt_budget.py tests/test_uniform_prompt_badge.py` | **48 failed**, 101 passed, 1 skipped |
| **B. Uniform review / approval** | `pytest tests/test_uniform_review.py tests/test_uniform_review_gate.py tests/test_approved_only_delivery.py tests/test_private_browser_review.py tests/test_private_submit.py` | **6 failed**, 41 passed |
| **C. Matte / compositing** | `pytest tests/test_uniform_matte.py tests/test_uniform_composite.py tests/test_v13_3_44_compositing.py` | **23 failed**, 73 passed |
| **D. School ID framing** | `pytest tests/test_school_id_adaptive_framing.py tests/test_v13_3_29_school_id.py tests/test_natural_school_id.py tests/test_v13_3_37_adaptive_framing.py` | **23 passed**, 0 failed |

All 6 area-B failures are in `test_uniform_review_gate.py`. **Every private-review, private-submit and approved-only-delivery test passes on the clean checkpoint** — the private qualification surface is healthy in committed code, matching the security review in the stabilization audit.

---

## Failures are implementation defects, not missing fixtures

After fixtures were supplied, the error signatures on the clean checkpoint are identical in kind and count to the working tree:

| Signature | Clean | Working tree |
| :--- | ---: | ---: |
| `RuntimeError` | 14 | 14 |
| `NameError` | 12 | 12 |

Clean-checkpoint `NameError` breakdown — **all present in committed code**:

| Error | Count |
| :--- | ---: |
| `NameError: name 'QwenEditPipeline' is not defined` | 5 |
| `NameError: name 'logger' is not defined` | 5 |
| `NameError: name 'fit_prompt_to_token_budget' is not defined` | 1 |
| `NameError: name 're' is not defined. Did you forget to import 're'` | 1 |

Also on the clean checkpoint: `RuntimeError: Background color replacement failed; raw Qwen output is retained.` and `RuntimeError: semantic subject mask is too small`.

**The `NameError`s the stabilization audit cited as "the signature of symbols removed from a module while callers remain" are present in the committed code and are not caused by the deletions.** That inference was incorrect.

Residual fixture-shaped failures that remain real test-data problems, present in both trees:

```
FileNotFoundError: uploads\d864f4d8-18aa-4708-aaaa-e99feb16e9fc_Studio Portrait of a Young Boy (1).png   ×5
```

---

## Verdict

A clean-checkpoint pass is **not** claimed and cannot be. The tests executed — 1012 collected, 1012 run, 113s, no stall — and 129 failed.

The committed application is **not healthy**. The baseline for any further work is 129 pre-existing failures, not zero.
