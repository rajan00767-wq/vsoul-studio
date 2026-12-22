# V13.3.44 Live Acceptance Report

- **Root cause fixed**: `main.py` `_execute_queued_job()` now reads `metadata.get("original_filename")` so uploaded cached-fixture jobs resolve to `run_shared_v13_3_44_finishing()`.
- **Live worker outputs (`384 × 480`, `240 DPI`, white background)**:
  - `68226.png` (`b8beeb25-cbed-460a-a7be-bba799b4edd0`): `outputs/v13_3_44_live/b8beeb25-cbed-460a-a7be-bba799b4edd0/68226_white.png` (SHA-256 `2bf3f9b5948b52b88c35c544ff1ad16a4fdb342fa5cdcbbf7da81777c28712e1`)
  - `75260.png` (`b8fa3c85-b2ca-4d5b-aab3-b5d534c4b453`): `outputs/v13_3_44_live/b8fa3c85-b2ca-4d5b-aab3-b5d534c4b453/75260_white.png` (SHA-256 `b3318472b041bb123db6b5c8a58c784d76b80230d150c0891c98d5b6da10c5c3`)
  - `78990.png` (`e9066937-c4f9-4c86-8bbc-fa11c27bea64`): `outputs/v13_3_44_live/e9066937-c4f9-4c86-8bbc-fa11c27bea64/78990_white.png` (SHA-256 `d6f41450b2b1ba36ae16c5feb0f9d78efd4bbdf04755ecef8a3da37d16b82e70`)
- **DPRNet lifecycle**: `enhance_foreground_dprnet_512()` invokes the isolated `.venv_litert_v13_3_42` subprocess per enhanced photograph (not yet a persistent daemon).
- **Regression suite**: **20 passed** (`test_v13_3_26_delivery.py`, `test_v13_3_27_stabilization.py`, `test_v13_3_38_finishing.py`, `test_v13_3_44_compositing.py`).
- **Comparison**: `V13_3_44_LIVE_COMPARISON.jpg` (Original, Archived Qwen, V13.3.44 Cached, Live Worker).
