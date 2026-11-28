"""V13.3.12 runtime + peak VRAM benchmark and production orchestrator verification.

Runs PA_04 through the real `UniformSwapOrchestrator` (the production entry
point used by `scripts/run_production_acceptance.py`), not through the
compositor-only transformation suite.

Two fresh runs, for runtime repeatability.

NOTE on the cached path: passing `cached_raw_candidate` does NOT bypass
diffusion in production mode. `cache_manager.validate_external_candidate`
requires verified provenance when `diagnostic_mode=False` and rejects the
PA_04 debug candidate, after which the orchestrator forces fresh generation
(orchestrator.py ~line 471). That is correct behaviour, so a "cached vs fresh"
subtraction is not measurable here and is not attempted. The diffusion /
post-processing split is derived from the in-run progress stage marks instead.

Peak VRAM comes from `torch.cuda.max_memory_allocated/reserved`, reset before
each run, plus a 0.25 s background sampler over `torch.cuda.mem_get_info` so
the true device-level peak (including allocator-external and driver overhead)
is captured, not just the PyTorch allocator's view.

Writes `outputs/production_acceptance/pa04_v13_3_12/runtime_vram.json`.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Mirror main.py: an Application Control policy blocks the optional `kernels`
# DLL on this machine, and the failed import would mask the real run.
import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import torch  # noqa: E402

from pipelines.uniform_swap.config import UniformSwapConfig  # noqa: E402
from pipelines.uniform_swap.orchestrator import UniformSwapOrchestrator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_12_benchmark")

OUT_BASE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_12"
OUT_BASE.mkdir(parents=True, exist_ok=True)

# PA_04 case, exactly as frozen in scripts/run_production_acceptance.py
SRC = ROOT / "test_dataset" / "test_images" / "T016-T020" / "no_bows.png"
REF = ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png"
BG = (211, 211, 211)
CACHED_CANDIDATE = (
    ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "raw_candidate_resized.png"
)

GB = float(2 ** 30)


class VramSampler:
    """Samples true device-level VRAM use, which the allocator counters miss."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.peak_used_gb = 0.0
        self.total_gb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                self.total_gb = total_b / GB
                self.peak_used_gb = max(self.peak_used_gb, (total_b - free_b) / GB)
            except Exception:  # device busy / driver hiccup — keep sampling
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "VramSampler":
        if torch.cuda.is_available():
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def reset_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def run_once(label: str, cached_candidate: Path | None) -> dict:
    logger.info("=== %s ===", label)
    reset_cuda()

    config = UniformSwapConfig(
        steps=4,
        raw_diffusion_cache_policy="disabled" if cached_candidate else "force_regenerate",
        diagnostic_mode=False,
        background_color=BG,
        output_resolution=(800, 1024),
    )

    stage_marks: list[tuple[str, float]] = []

    def progress(pct: int, desc: str = "") -> None:
        stage_marks.append((f"{pct}% {desc}", round(time.time() - t0, 2)))
        logger.info("[progress %s] %s", pct, desc)

    orch = UniformSwapOrchestrator()
    rec: dict = {"label": label, "cached_candidate": str(cached_candidate) if cached_candidate else None}

    t0 = time.time()
    with VramSampler() as sampler:
        try:
            res = orch.run(
                person_image_input=SRC,
                uniform_template_input=REF,
                config=config,
                job_id=f"bench_{label}",
                output_dir=OUT_BASE / "benchmark",
                debug_dir=OUT_BASE / "benchmark" / f"{label}_debug",
                progress_callback=progress,
                cached_raw_candidate=cached_candidate,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            rec["status"] = getattr(res, "status", "unknown")
            rec["defects"] = list(getattr(res, "defects", None) or [])
            dp = getattr(res, "delivered_path", None)
            rec["delivered_path"] = str(dp) if dp else None
            vr = getattr(res, "validation_report", None) or {}
            rec["similarity"] = round(float(vr.get("similarity", 0.0) or 0.0), 4)
            rec["geometry_rmse"] = round(float(vr.get("geometry_rmse", 0.0) or 0.0), 4)
            rec["validation_passed"] = bool(vr.get("passed", False))
        except torch.cuda.OutOfMemoryError as e:
            rec["status"], rec["error"] = "cuda_oom", str(e)[:400]
        except Exception as e:  # noqa: BLE001 - recorded, never swallowed
            rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"
            logger.exception("%s failed", label)

    rec["runtime_seconds"] = round(time.time() - t0, 2)
    rec["stage_marks"] = stage_marks
    if torch.cuda.is_available():
        rec["peak_torch_allocated_gb"] = round(torch.cuda.max_memory_allocated() / GB, 3)
        rec["peak_torch_reserved_gb"] = round(torch.cuda.max_memory_reserved() / GB, 3)
        rec["peak_device_used_gb"] = round(sampler.peak_used_gb, 3)
        rec["device_total_gb"] = round(sampler.total_gb, 3)
    logger.info(
        "%s: status=%s runtime=%.1fs peak_device=%.2fGB",
        label, rec.get("status"), rec["runtime_seconds"], rec.get("peak_device_used_gb", 0.0),
    )
    return rec


def main() -> None:
    for p in (SRC, REF):
        if not p.exists():
            raise SystemExit(f"missing required input: {p}")

    results = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "device_total_gb": round(torch.cuda.get_device_properties(0).total_memory / GB, 2)
        if torch.cuda.is_available() else 0.0,
        "case": "PA_04_NoBows_Vest",
        "target_runtime_seconds": 60,
        "runs": [],
    }

    results["runs"].append(run_once("fresh_inference_1", None))
    results["runs"].append(run_once("fresh_inference_2", None))

    # Derive the split from stage marks: diffusion spans the "Initializing
    # 4-step Lightning" mark through the final "Rendering high-detail" mark.
    for r in results["runs"]:
        marks = r.get("stage_marks") or []
        start = next((t for lbl, t in marks if "Initializing 4-step" in lbl), None)
        end = next((t for lbl, t in marks if "Rendering high-detail" in lbl), None)
        if start is not None and end is not None:
            r["diffusion_seconds"] = round(end - start, 2)
            r["pre_diffusion_seconds"] = round(start, 2)
            r["post_diffusion_seconds"] = round(r["runtime_seconds"] - end, 2)

    runtimes = [r["runtime_seconds"] for r in results["runs"] if r.get("runtime_seconds")]
    if runtimes:
        results["runtime_seconds_mean"] = round(sum(runtimes) / len(runtimes), 2)
        results["runtime_seconds_spread"] = round(max(runtimes) - min(runtimes), 2)
        results["meets_60s_target"] = max(runtimes) < 60

    out = OUT_BASE / "runtime_vram.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== V13.3.12 RUNTIME / VRAM ===")
    print(f"GPU: {results['gpu']} ({results['device_total_gb']} GB)")
    for r in results["runs"]:
        print(f"\n{r['label']}: status={r.get('status')} passed={r.get('validation_passed')}")
        print(f"  runtime          : {r.get('runtime_seconds')} s  (target < 60 s)")
        print(f"    pre-diffusion  : {r.get('pre_diffusion_seconds')} s"
              f" | diffusion: {r.get('diffusion_seconds')} s"
              f" | post: {r.get('post_diffusion_seconds')} s")
        print(f"  peak device VRAM : {r.get('peak_device_used_gb')} / {r.get('device_total_gb')} GB")
        print(f"  peak torch alloc : {r.get('peak_torch_allocated_gb')} GB"
              f"  reserved: {r.get('peak_torch_reserved_gb')} GB")
        print(f"  delivered        : {r.get('delivered_path')}")
        if r.get("defects"):
            print(f"  defects          : {r['defects']}")
        if r.get("error"):
            print(f"  ERROR            : {r['error']}")
    if "runtime_seconds_mean" in results:
        print(f"\nmean runtime {results['runtime_seconds_mean']} s"
              f" (spread {results['runtime_seconds_spread']} s)"
              f" | meets <60 s target: {results['meets_60s_target']}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
