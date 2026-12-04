# Private browser workflow

Date: 2026-12-04  
Code/test checkpoint: `b6c0dcdd26043d26db49096bf0d008dec364d6bd`  
Application binding checkpoint: `1c72564146d43ffce36e88e1df3cf3a41ccf580a`

## Operator authorization

The workflow uses local, random bearer grants stored on disk only as salted SHA-256 digests. Each grant is bound to one canonical UUID job, one operator identity, one scope, and a short expiry (30 minutes by default, with a two-hour maximum). The browser has no grant-issuance endpoint. An operator issues grants locally with `scripts/issue_private_operator_grant.py` and gives the tab only the grants needed for that job.

Scopes remain distinct: `execute`, `view`, `approve`, `reject`, and `download`. Execution additionally requires the existing one-shot photographic inference permit bound to that job's source and reference hashes. The inference permit is never used as approval authority. Execute, approve, and reject grants are consumed once under a cross-process file lock. View and download are read-only, scoped, expiring grants. A UUID is validated before path construction; source and candidate paths must be inside their job-bound private roots.

## Private routes

- `POST /api/private/jobs/{job_id}/submit`: source and uniform-reference upload; exact permit hash, background, output-size, four-step, and CFG checks; distinct execute grant; strict Redis creation and queueing.
- `GET /api/private/jobs/{job_id}`: job-bound status and progress.
- `GET /api/private/jobs/{job_id}/source` and `/preview`: private original and candidate images, each requiring view authority.
- `POST /api/private/jobs/{job_id}/approve`: explicit operator confirmation, complete checklist, notes, exact reviewed SHA-256, and the existing `approve_reviewed_job` transition service.
- `POST /api/private/jobs/{job_id}/reject`: explicit reason and one-use reject authority.
- `GET /api/private/jobs/{job_id}/download`: approved-only private result.
- `POST /api/private/zip`: approved-only private archive; each included job has its own download grant. Original basenames are preserved with the existing duplicate suffix policy.

Private approvals set no public result URL and do not enable customer delivery. Public workflows require both the existing artifact checks and the explicit `VSOUL_PUBLIC_RELEASE_ENABLED=1` setting. The setting remained unset and the public release stayed held.

## Browser workflow

The private operator panel supports separate grant columns, private source/reference selection, background RGB and output-size controls, live status, independent job selection, original and processed images side by side, image enlargement, quality findings, the ten-item photographic checklist, pass/accepted-with-note/fail states with required notes, explicit approve, reasoned reject, individual approved download, pending navigation, counts, and approved-only ZIP download.

No numerical identity metric can approve a photograph. The browser requires the operator to complete each checklist item and explicitly approve. A correctable checklist error is returned before the one-use approval grant is consumed; the grant is consumed atomically before the state transition.

## Validation

Focused regression command:

```text
python -m pytest tests/test_private_browser_review.py tests/test_private_submit.py tests/test_approved_only_delivery.py tests/test_terminal_receipt.py tests/test_commercial_release_gate.py -q
46 passed, 1 warning
```

Additional checks: Python compilation for affected modules; `git diff --check`; all 24 application hashes in `runtime_admission.json` match the bound files. Existing model, interpreter, GPU, dependency, native-runtime, and licensing evidence was carried forward. The manifest records zero diffusion invocations.

Live local integration used FastAPI on `127.0.0.1:18000`, isolated Redis on `127.0.0.1:16379`, and the built-in queue worker. Six independent synthetic/cached jobs exercised processing, pending, approved, rejected, and failed states. The browser approved two synthetic duplicate-name candidates (including accepted-with-note), rejected one with a reason, and left the copied cached Q03 candidate pending. It downloaded an individual approved result and a ZIP. The ZIP contained only `ReviewDemo.png` and `ReviewDemo_1.png`; pending, rejected, processing, and failed jobs were omitted. A synthetic queued worker case terminated at the public release hold without Qwen inference.

Live security responses: missing authority `403`; cross-job authority `403`; expired authority `403`; changed candidate hash `409` with the job still pending; modified path traversal and replay checks are covered by focused tests. The consumed cached photographic permit was rejected by the browser submit path before queue admission. A focused route test separately verified a synthetic authorized submission's source/reference matching, uniform background and 600×800 settings, one-shot queue admission, and replay rejection with a stub queue; it did not start inference.

A valid public upload returned `403 COMMERCIAL_RELEASE_BLOCKED`; Redis queue length stayed zero. Redis-backed private status returned `200` with the job's view grant and `403` without it. Refreshing the browser cleared its in-memory grants and did not resubmit work.

No new Qwen inference, model, paid API, matting investigation, retry, or public release occurred. The four-step CFG 1 baseline, Q01–Q05 evidence, six frozen cases, and `C:/AI/vsoul-perf` were preserved.

## Screenshots

- [Private review dashboard](scratch/private_browser_runtime/screenshots/private-review.jpg)
- [Checklist and visible findings](scratch/private_browser_runtime/screenshots/private-review-findings.jpg)

## Runtime bindings and evidence

- Browser/FastAPI binding: `http://127.0.0.1:18000/` (`main:app`), with its one-by-one queue worker.
- Redis: `redis://127.0.0.1:16379/0`, isolated from the pre-existing port 6379 service.
- API process interpreter: repository `.venv` Python; no model inference was performed.
- Existing internal qualification interpreter/artifact/GPU/dependency evidence remains in `scratch/uniform_qualification/runtime_admission.json`; its new scoped application binding is 24 committed files, manifest SHA-256 `841868ef6673301a5c180c5932397abaf32fd47696eb63beac7761f8851c5122`.
- Updated production acceptance checklist: `scratch/uniform_qualification/production_acceptance_checklist.json` (public release remains held).

The private browser workflow is complete for internal qualification review. This checkpoint is not a public production release or customer-delivery approval.
