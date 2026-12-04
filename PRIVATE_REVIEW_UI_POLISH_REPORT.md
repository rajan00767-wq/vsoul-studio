# Private Review UI Polish Report

**Base checkpoint:** `e973b4d332e6c69b38a62d1b011fe41b7896b651`

**Scope:** private operator review UI and its summary payload only

**Public release:** **HELD**

## Authorization and state handling

The UI continues to use separate expiring, exact-job grants for view, approve, reject, and download. The consumed photographic execution permit is not used as review authority. Approval and rejection remain one-shot decisions, and ordinary public requests cannot issue operator grants.

The browser reloads authoritative job status on load, selection, polling, and after decisions. It treats a strict Redis read failure as temporarily unavailable and disables actions. A failed row no longer prevents other independently authorized jobs from loading. Feedback, visible findings, and rejection reasons are associated with the selected job. Candidate approval continues through `approve_reviewed_job()` and remains SHA-256 bound to the reviewed image. The browser does not assign `output_path`.

## Review controls

- The ten photographic checks must each have an allowed resolved value and a non-empty note before approval becomes available.
- The operator must separately check the explicit approval confirmation.
- Rejection requires a reason of at least three characters; the backend remains authoritative.
- Approved downloads require an authoritative `done` state, explicit approved review metadata, a job-specific download grant, and a well-formed candidate digest. The backend rechecks the stored approval digest before serving bytes.
- The ZIP endpoint receives individual job-bound download grants and includes only approved, hash-verified results. Duplicate basenames retain the existing numbered suffix behavior.
- Synthetic records are labelled “SYNTHETIC FIXTURE · NOT A REAL ACCEPTED PHOTOGRAPH”.
- Visible labels now use “School ID Background”. Background values and image dimensions were not changed.
- Disabled actions have a clear visual disabled treatment.

## Browser validation

FastAPI ran locally in qualification-only mode against an isolated Redis database. Four synthetic fixtures exercised independent pending, approved, rejected, and rejected-after-review states. No jobs were queued to a worker.

Observed in the live browser:

- Initial counts: 4 total, 2 pending review, 1 approved, 1 rejected.
- Ten unresolved checks kept approval disabled. Resolving all ten without the confirmation checkbox still kept approval disabled.
- Explicit confirmation enabled approval. The existing approval service moved only that job to `done`; the page showed “Approved for private qualification review only.”
- Rejection required a reason; the selected job then showed its recorded reason and disabled download. Navigating to another candidate cleared the prior reason and findings.
- The individual approved download completed. The ZIP action reported two approved results; the backend ZIP regression checks confirm only approved, hash-verified files are present and duplicate names are disambiguated.
- After page refresh, re-entering view grants restored statuses from Redis: 4 total, 2 approved, 2 rejected, 0 pending. The browser did not repeat or enqueue inference.

Live screenshots of the unresolved checklist, approved private result, rejection reason, and refreshed bulk counts were captured in the browser validation output for this task. The screenshots are synthetic-only. The pre-existing files under `scratch/private_browser_runtime/screenshots/` were left untouched because they depict earlier states.

Private source/preview access used synthetic files already placed under the private job directories. The private submission form was not submitted because it would require consuming a photographic execution permit, which this phase prohibits.

## Security and regression results

- `tests/test_private_browser_review.py tests/test_private_submit.py`: **14 passed**, 1 existing AnyIO deprecation warning.
- `tests/test_commercial_release_gate.py tests/test_approved_only_delivery.py`: **16 passed**, 1 existing AnyIO deprecation warning.
- Recorded four-file stabilization baseline: **28 passed**, 1 existing AnyIO deprecation warning. The checked-in `V13_3_44_REGRESSION_RESULTS.txt` records 18 tests from an earlier selection; the same four file paths currently collect 28 because `test_v13_3_44_compositing.py` now contains additional cases. No baseline failure was observed.
- Full repository test collection did not finish within the bounded run (over two minutes without reaching execution); it was stopped before any full-suite result was available.
- Added backend checks cover explicit approval, unresolved checks, rejected and pending download denial, cross-job credentials, expired view authority, replay, changed candidate hash, synthetic status, approved-only ZIP contents, and duplicate-filename handling.
- Public release hold tests passed. No commercial release flag or runtime admission record was changed.

## Native-resolution facial detail finding

The cached original and processed pair were inspected at native size and in pixel crops. The processed face shows visually apparent smoothing and loss of fine skin texture. Fine moustache strands and some tiny marks are softer; the eye and eyebrow shapes and recognizable facial features remain broadly consistent, with small lash/brow details softened. The expression is broadly retained, though the processed lips appear slightly more closed. This is a visual finding, not a resampling-based quantitative measurement. It does not decide approval or rejection.

The supporting crop contact sheet remains at `scratch/private_browser_runtime/facial-detail-native.jpg`; the original and candidate evidence were not edited. No new Qwen inference ran.

## Scope controls

No model, dependency, runtime admission record, frozen acceptance case, four-step baseline, Q01–Q05 evidence item, or `C:/AI/vsoul-perf` artifact was changed. No permit was created or consumed. No paid API was used. Local API and Redis processes were stopped after validation, and temporary synthetic grants were revoked.

The source changes affect the static `index.html` review interface and the `api/private_review.py` job summary. The qualification runtime binding/admission record was deliberately not refreshed or edited under the explicit no-runtime-record-change restriction. No unchanged licensing review was repeated.
