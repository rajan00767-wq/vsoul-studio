# Desktop CPU regression suite

Run from the root of the source checkout on the provisioned Windows development machine. The isolated runner requires Python 3.12, Node.js 22, and the existing offline runtime folders. It does not install packages or start the desktop server.

## Synthetic checks

```powershell
$python = 'C:\AI\vsoul-studio\.venv\Scripts\python.exe'
& $python -I -S -B tests/desktop_cpu/run.py
```

The runtime defaults to the parent of the checkout. Use `--runtime PATH` to select a different parent containing `clearance/site`, `rc3/addon` and `rc2_full/broker`. The Valkey binary and companion files must match `config/desktop_valkey.json`. No local portraits or model weights are required in this mode.

## Full saved-output checks

```powershell
& $python -I -S -B tests/desktop_cpu/run.py --adapters ../local50 --replay ../../backups/vsoul-pre-push/workspace.zip
```

The additional checks verify the real 50% and 75% adapter hashes and read selected files from the private archive in memory. Keep the ZIP and all resulting data outside Git. Omitted options produce explicit skips. A supplied but missing or corrupted fixture fails the run.

## What runs

- The runner copies the manifest-listed source into a temporary directory, verifies source hashes, sets CPU-only and offline flags and disables private review. It checks that PyTorch did not initialize CUDA. It starts a short-lived authenticated loopback Valkey instance with persistence disabled. The running desktop and its queue are excluded.
- The runner loads the ASGI routes from `desk.py` without executing the desktop startup code. It uses in-process HTTP clients and the application's queue, job execution, cancellation, ownership and ZIP delivery functions. The browser probe runs the Bulk functions under Node with simulated DOM, timers and fetch calls.
- The generation stand-in checks the Qwen call signature. Detector results, lighting evidence, admission, pose conditioning, matting and finishing are controlled fixtures or spies. The suite checks routing, reference pixels sent to Qwen, requested settings, and finish calls. It cannot judge newly generated facial realism, garment fidelity, throughput or model performance.
- The replay uses the saved raw portrait and CPU matte through the actual Enhance export. It checks the CPU RGB digest, unchanged central face, open background and curl-gap samples. The saved GPU-matte export differs from the CPU reference at 25 pixels by at most one level per channel. Investigate changes before replacing a reference.
- Broker tests inject a client read timeout before and after dequeue. They do not stop an external broker or test a power failure.

## Interpreting failures

Exit status 1 indicates a regression or test failure. The two Phase 2.1 failures remain covered.

1. `test_bulk_browser_sends_cancel` checks cancellation both before and after the job ID arrives, repeated clicks and suppression of stale polling. The endpoint tests check queued and active cancellation, including prevention of late publication.
2. `test_timeout_after_dequeue_retains_job` checks recovery of a reserved ID, injects a record read timeout and verifies completion with one simulated model call. It replays an unacknowledged completed ID and checks that the worker clears the reservation without running it again. The reservation lasts only as long as the isolated desktop broker retains its data.

This is a separate test runner because importing desktop bootstrap code in regular pytest discovery would affect process-wide flags and the broker.
