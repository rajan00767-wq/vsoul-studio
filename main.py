"""
FastAPI Application Entry Point.
AI pipeline runs in ai_worker.py (separate process, managed by Supervisor).
This process handles only HTTP requests, WebSocket streaming, and cleanup.
"""

import asyncio
import gc
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from api import session_ownership
from utils.job_eta import estimate_job_time
from fastapi.responses import FileResponse
from api.commercial_release import (
    RELEASE_BLOCK_REASON,
    workflow_health,
    run_health_check,
    require_internal_pilot_release,
    require_model_workflow_release,
    require_offline_enhance_release,
    require_qwen_enhance_release,
    require_queued_model_workflow_release,
)

# Transformers 5.x imports the optional `kernels` package whenever it is
# installed. On this managed Windows machine its native kernels_data DLL is
# blocked by Application Control, although none of this application's models
# require Hub Kernels. Mark that optional integration unavailable before the
# API imports SCHP/Qwen modules so server startup remains deterministic.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics"))
# This process runs every queued job back to back in one CUDA context, so the
# caching allocator's fragmentation accumulates across jobs. Job two then
# failed with "CUDA out of memory. Tried to allocate 80.00 MiB ... 371.77 MiB
# is reserved by PyTorch but unallocated" on an otherwise idle 8 GB card. The
# isolated prompt-encoder worker already sets this; the server that actually
# runs diffusion did not. It must be set before torch is first imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Every model this server loads is an admitted local artifact, and the private
# qualification runtime is verified under OS egress denial. The loaders were
# relying on per-call local_files_only to stay offline, so one unpinned call
# was enough to reach the Hub. Deny it at the loader level for the whole
# process, before transformers/diffusers read their constants. These are set
# unconditionally, not with setdefault: an inherited HF_HUB_OFFLINE=0 would
# otherwise silently re-enable remote fetches.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
LIVE_ONLY = os.getenv("VSOUL_LIVE_ONLY") == "1"

if not LIVE_ONLY:
    try:
        import transformers.utils.import_utils as _transformers_import_utils
        _transformers_import_utils.is_kernels_available = lambda *args, **kwargs: False
    except Exception:
        pass

if LIVE_ONLY:
    from api.delivery_routes import router as api_router
    from api.uniform_submission import uniform_batch, uniform_swap

    api_router.post("/uniform", dependencies=[Depends(require_model_workflow_release)])(uniform_swap)
    api_router.post("/internal/pilot/uniform", dependencies=[Depends(require_internal_pilot_release)])(uniform_swap)
    api_router.post("/uniform/batch", dependencies=[Depends(require_model_workflow_release)])(uniform_batch)
    orchestrator = None
else:
    from api.routes import router as api_router, orchestrator
from utils.logger import get_logger
import job_store as _js

if LIVE_ONLY:
    _js.REDIS_URL = os.getenv("VSOUL_LIVE_REDIS_URL", _js.REDIS_URL)

logger = get_logger(__name__)

UPLOADS_DIR = Path("uploads")
OUTPUTS_DIR = Path("outputs")
UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


# ─── Background tasks (API process only) ──────────────────────────────────────

async def _cleanup_loop():
    """Every 30 min: delete old files and expired job records in Redis."""
    while True:
        await asyncio.sleep(1800)
        # Keep completed portraits for seven days. Some Windows filesystems
        # report mtimes with a one-day clock skew relative to Python's epoch;
        # a 24-hour cutoff could therefore delete a result immediately after
        # generation and leave a completed job pointing at a missing file.
        cutoff = time.time() - (7 * 86400)

        # Delete intermediate step files — but only ones older than an hour.
        # Deleting unconditionally raced with in-flight jobs: a cleanup tick
        # could remove _bg.png/_enhanced.png between two pipeline stages,
        # leaving the job "done" pointing at a file that no longer exists.
        intermediate_cutoff = time.time() - 3600
        intermediate_suffixes = (
            "_enhanced.png", "_face.png", "_bg.png", "_leveled.png",
            "_upscaled.png", "_enhanced.jpg", "_face.jpg"
        )
        for f in list(OUTPUTS_DIR.iterdir()):
            try:
                if (
                    f.is_file()
                    and any(f.name.endswith(s) for s in intermediate_suffixes)
                    and f.stat().st_mtime < intermediate_cutoff
                ):
                    f.unlink()
            except OSError:
                pass

        # Delete old uploads / outputs
        for directory in (UPLOADS_DIR, OUTPUTS_DIR):
            for f in directory.iterdir():
                try:
                    if f.is_file() and f.stat().st_mtime < cutoff:
                        f.unlink()
                except OSError:
                    pass

        # Purge old Redis job records
        try:
            stale = []
            for jid in _js.scan_all_jobs():
                j = _js.get_job(jid)
                if j and j.get("status") in ("done", "failed", "timeout"):
                    if j.get("_ts", time.time()) < cutoff:
                        stale.append(jid)
            for jid in stale:
                _js.delete_job(jid)
            if stale:
                logger.info("[CLEANUP] Removed %d stale job records from Redis", len(stale))
        except Exception as e:
            logger.warning("[CLEANUP] Redis scan error: %s", e)

        # Self-heal jobs orphaned by a crashed worker: one still marked
        # "processing" with no progress for 5+ min, or one still "queued"
        # that was never picked up for 10+ min. Previously only reachable
        # via a manual POST /api/admin/cleanup call.
        try:
            killed = _js.kill_stuck_processing_jobs(300)
            cleaned = _js.clean_stale_queued_jobs(600)
            if killed or cleaned:
                logger.info("[CLEANUP] Self-healed stuck jobs: killed=%d cleaned=%d",
                            len(killed), len(cleaned))
        except Exception as e:
            logger.warning("[CLEANUP] Stuck-job sweep error: %s", e)

        # Purge old ZIP files
        from api.delivery_routes import expire_archives
        from api.client_uniform import expire_client_files
        zip_cutoff = time.time() - 86400
        try:
            expire_archives(zip_cutoff)
            await asyncio.to_thread(expire_client_files, cutoff)
        except OSError:
            logger.warning("[CLEANUP] Unable to inspect managed portrait files")
        for f in OUTPUTS_DIR.iterdir():
            try:
                if f.is_file() and f.name.startswith("zip_") and f.stat().st_mtime < zip_cutoff:
                    f.unlink()
            except OSError:
                pass


# ─── Dedicated Single-Worker Queue Loop (1 Process/Job at a Time) ──────────────

async def _execute_queued_job(job_id: str, job: dict):
    """Executes a queued job strictly 1-by-1 sequentially."""
    metadata = job.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            import json
            metadata = json.loads(metadata)
        except Exception:
            metadata = {}

    job_type = metadata.get("type", "orchestrator")
    lighting_preview = False
    enhance_admitted = False
    uniform_admitted = False
    client_direct = False

    try:
        if LIVE_ONLY and (job_type != "uniform_swap" or metadata.get("engine") != "fashn_live_review"):
            raise ValueError("This server only executes live FASHN review jobs")
        if job_type == "local_enhance":
            from api import client_uniform
            from local_enhance import render
            if not client_uniform.eligible(job):
                raise RuntimeError("Invalid local enhancement request")
            enhance_admitted = True
            def progress(percent, message):
                current = _js.get_job(job_id, strict=True)
                if not current or current.get("status") == "cancelled":
                    raise JobCancelledError("Cancelled")
                _js.update_job(job_id, strict=True, status="processing", stage="portrait_processing",
                               progress=min(99, max(int(percent), current.get("progress",0))),
                               message=message, _last_update=str(time.time()))
                _js.worker_heartbeat(job_id, status="processing")
            progress(3, "Preparing portrait…")
            path = await asyncio.to_thread(render, job_id, job, progress)
            await asyncio.to_thread(client_uniform.complete, _js, job_id, path,
                                    job["original_filename"], job["owner_session_hash"])
            return
        if job_type == "uniform_swap":
            await require_queued_model_workflow_release(job_type, metadata)
            uniform_admitted = True
            from api import client_uniform
            if metadata.get("client_direct") is True:
                if not client_uniform.eligible({**job, "metadata": metadata}):
                    raise RuntimeError("This submission is no longer eligible for direct export.")
                client_direct = True
        if job_type == "offline_enhance":
            await asyncio.to_thread(require_offline_enhance_release)
        if job_type == "qwen_enhance":
            require_qwen_enhance_release()
            enhance_admitted = True
        if not LIVE_ONLY and job_type == "qwen_uniform_internal_qualification":
            from pipelines.qwen_uniform_qualification import run_qualification

            if (_js.get_job(job_id) or {}).get("status") == "cancelled":
                return
            def qualification_progress(percent, message):
                if (_js.get_job(job_id) or {}).get("status") == "cancelled":
                    raise JobCancelledError("Internal qualification cancelled")
                _js.update_job(job_id, status="processing", stage="qualification",
                               progress=min(99, percent), message=message)

            qualification_candidate = await asyncio.to_thread(run_qualification, job_id, qualification_progress)
            if (_js.get_job(job_id) or {}).get("status") != "cancelled":
                source_name = Path(job.get("input_path") or "photograph.png").name
                preview = Path(qualification_candidate)
                output_hashes = {}
                if job.get("preparation_hashes"):
                    from hashlib import sha256
                    from PIL import Image

                    raw = preview
                    preview = raw.with_name(f"{job_id}_framed_preview.png")
                    with Image.open(raw) as decoder:
                        if decoder.size != (432, 576):
                            raise ValueError("Unexpected direct decoder dimensions")
                        decoder.resize((600, 800), Image.Resampling.LANCZOS).save(preview)
                    output_hashes = {
                        "untouched_decoder_sha256": sha256(raw.read_bytes()).hexdigest(),
                        "framed_output_sha256": sha256(preview.read_bytes()).hexdigest(),
                        "untouched_decoder_path": str(raw),
                    }
                _js.update_job(
                    job_id, status="qualification_review", stage="qualification_review",
                    progress=100, message="Internal qualification artifacts are ready for local review",
                    output_path="", result_url="", diagnostic_path=str(preview),
                    original_filename=job.get("original_filename") or source_name,
                    private_qualification=True, school_id_operator_review=True,
                    school_id_delivery_eligible=False,
                    **output_hashes,
                )
            return
        if not LIVE_ONLY:
            from pipelines import adaptive_lighting

            workflow = {"qwen_enhance": "advanced", "offline_enhance": "quick", "uniform_swap": "uniform"}.get(job_type)
            if job_type == "qwen_enhance" and metadata.get("mode") in ("quick", "offline"):
                workflow = "quick"
            if job_type == "orchestrator":
                workflow = "bulk" if metadata.get("batch") else "auto"
            accepted_portrait_owns_lighting = (
                job_type == "uniform_swap" and metadata.get("internal_pilot_authorized") is True
                and getattr(app.state, "studio_portrait_preparer", None) is not None
            )
            if workflow and adaptive_lighting.enabled() and not accepted_portrait_owns_lighting:
                if (_js.get_job(job_id) or {}).get("status") == "cancelled":
                    return
                decision, reason, corrected = await asyncio.to_thread(
                    adaptive_lighting.private_preview, job["input_path"], job_id, workflow,
                )
                if (_js.get_job(job_id) or {}).get("status") == "cancelled":
                    return
                # A terminal decision stops at operator review and never reaches
                # generation. A cleared decision is recorded and falls through,
                # so one eligible job still runs exactly one primary inference.
                if decision in adaptive_lighting.TERMINAL_DECISIONS:
                    if client_direct:
                        raise RuntimeError("Please upload a clear portrait with even lighting.")
                    lighting_preview = True
                    _js.update_job(job_id, status="qualification_review", stage="qualification_review",
                                   progress=100, message=f"{decision}: {reason}",
                                   output_path="", result_url="")
                    return
                _js.update_job(job_id, stage="lighting_cleared", progress=5,
                               message=f"{decision}: {reason}",
                               lighting_decision=decision, lighting_reason=reason)
                if corrected:
                    job = {**job, "input_path": corrected}
        if job_type == "offline_enhance":
            # The shared background task also checks admission before rendering.
            from api.routes import _run_offline_enhance
            from pipelines.offline_enhance import backdrop_rgb

            await asyncio.to_thread(
                _run_offline_enhance, job_id, Path(job["input_path"]),
                backdrop_rgb(str(metadata.get("background_color") or "white")),
                int(metadata.get("upscale_factor") or 1),
            )
            return
        if not LIVE_ONLY and job_type not in ("qwen_enhance", "uniform_swap"):
            raise RuntimeError(RELEASE_BLOCK_REASON)
        if not uniform_admitted:
            await require_queued_model_workflow_release(job_type, metadata)
        loop = asyncio.get_running_loop()
        _cached_fix = (
            _v13_3_44_finishing.resolve_authorized_cached_fixture(
                job.get("original_filename") or metadata.get("original_filename") or metadata.get("download_name") or job.get("input_path", "")
            )
            if _v13_3_44_finishing.is_v13_3_44_finishing_enabled()
            else None
        )
        if _cached_fix is not None and job_type != "uniform_swap":
            _res44 = _v13_3_44_finishing.run_shared_v13_3_44_finishing(
                fg_path=_cached_fix["fg_path"],
                alpha_path=_cached_fix["alpha_path"],
                crop_box=_cached_fix["crop_box"],
                output_dir=Path("outputs") / "v13_3_44_live" / job_id,
                stem=_cached_fix["stem"],
            )
            _out_white = _res44["exported"]["white"]
            _js.update_job(
                job_id,
                status="done",
                stage="done",
                progress=100,
                message="V13.3.44 cached finishing complete",
                output_path=_out_white,
                result_url=f"/{_out_white.replace(chr(92), '/')}",
                completed_at=str(time.time()),
            )
            logger.info("[V13_3_44_LIVE] job=%s dprnet=%s crop=%s ms=%.1f", job_id, _res44["dprnet"], _res44["crop_box"], _res44["total_ms"])
            return
        if job_type == "qwen_enhance":
            def _cb(n, desc="", status="processing", stage="portrait_processing"):
                current_job = _js.get_job(job_id)
                if current_job and current_job.get("status") == "cancelled":
                    raise JobCancelledError("Enhancement cancelled by user")
                pct = int(round((n * 100) if isinstance(n, float) and n <= 1 else n))
                current_progress = int((current_job or {}).get("progress") or 0)
                _js.update_job(
                    job_id,
                    status=status,
                    # Pipeline stages can overlap slightly; never make the
                    # user-facing percentage move backwards.
                    progress=min(99, max(1, current_progress, pct)),
                    stage=stage,
                    message=desc or "Enhancing portrait…",
                    _last_update=str(time.time()),
                )
                _js.worker_heartbeat(job_id, status="processing")

            _cb(0.05, "Preparing portrait…")

            input_path = job.get("input_path")
            upscale_factor = int(metadata.get("upscale_factor", 1))
            orig_filename = job.get("original_filename") or metadata.get("original_filename") or metadata.get("download_name") or "photo.png"

            from pipelines import phase2_planner as _p2_planner
            if _p2_planner.is_phase2_planner_enabled() and input_path and Path(input_path).exists():
                from PIL import Image as _P2Image
                import numpy as _p2np
                _p2_rgb = _p2np.array(_P2Image.open(input_path).convert("RGB"))
                _p2_assess = _p2_planner.assess_source_phase2(_p2_rgb, job.get("analysis") if isinstance(job.get("analysis"), dict) else None)
                _p2_plan = _p2_planner.plan_phase2_processing(_p2_assess)
                logger.info("[PHASE2A_ENHANCE_PLAN] job=%s plan=%s", job_id, _p2_plan)
                if "REJECTED_INPUT" in _p2_plan:
                    _msg = "; ".join(_p2_assess["gate"]["reasons"])
                    _js.update_job(job_id, status="needs_review", stage="needs_review", progress=100, message=_msg)
                    return

            from gradio_app import (
                ENGINE_PORTRAIT_RECOMMENDED,
                map_client_background,
                process_single_enhance,
            )

            background_color = metadata.get("background_color", "white")
            bg_name, custom_hex = map_client_background(str(background_color))

            result = await loop.run_in_executor(
                None,
                lambda: process_single_enhance(
                    input_path,
                    ENGINE_PORTRAIT_RECOMMENDED,
                    "Standard ICAO Passport (35 x 45 mm / 3.5 x 4.5 cm)",
                    True,
                    True,
                    bg_name,
                    custom_hex,
                    1.12,
                    True,
                    True,
                    upscale_factor,
                    # Enhancement uses the versioned backend prompt only.
                    # Ignore values from older cached browser pages.
                    "",
                    _cb,
                    int(metadata.get("steps", 20)),
                    prompt_mode=str(metadata.get("prompt_mode") or "dynamic"),
                    output_size=(int(metadata.get("width") or 600), int(metadata.get("height") or 800)),
                ),
            )
            named_path, msg, _candidate_path = (*result, None)[:3]
            if not named_path:
                raise RuntimeError(msg or "Enhancement failed")

            if (_js.get_job(job_id) or {}).get("status") == "cancelled":
                return

            # The pipeline output is keyed by job id.  Do not copy it onto the
            # original filename: that mutable URL can show a prior browser-cached
            # result while a newer job has already completed.
            rel_out = f"outputs/{Path(named_path).name}"
            _js.update_job(
                job_id,
                status="done",
                stage="done",
                progress=100,
                message=msg or "✓ Enhancement Complete",
                output_path=rel_out,
                result_url=f"/{rel_out}",
                original_filename=orig_filename,
                completed_at=str(time.time()),
            )
            logger.info("[QUEUE_WORKER_DONE] Qwen Enhance job=%s -> %s", job_id, named_path)

        elif job_type == "uniform_swap":
            _js.update_job(
                job_id,
                status="processing",
                stage="uniform_merge",
                progress=8,
                message="Fitting school uniform…",
                started_at=str(time.time()),
            )
            person_path = job.get("input_path")
            uniform_path = metadata.get("uniform_path")
            orig_name = job.get("original_filename") or metadata.get("download_name") or "person.png"
            bg_color = metadata.get("bg_color") or "4,126,246"
            generation_mode = str(metadata.get("generation_mode") or metadata.get("profile") or "quality")

            if metadata.get("engine") == "fashn_live_review":
                from api.fashn_live_delivery import complete_live_job

                await complete_live_job(job_id, job, _js, destination=Path("outputs/debug_phases"))
                return

            if metadata.get("engine") == "fashn_cached_review":
                from api.fashn_cached_delivery import review_cached_fashn

                diagnostic, framing = await loop.run_in_executor(
                    None, lambda: review_cached_fashn(
                        person_path, uniform_path, str(bg_color), job_id,
                        destination=Path("outputs/debug_phases"),
                        cache=Path("outputs/production_acceptance/v13_3_25"),
                    ),
                )
                if (_js.get_job(job_id) or {}).get("status") == "cancelled":
                    return
                _js.update_job(
                    job_id, status="needs_review", stage="needs_review", progress=100,
                    message="Cached FASHN candidate requires photographic review",
                    diagnostic_path=f"outputs/debug_phases/{diagnostic.name}",
                    output_path="", result_url="", original_filename=orig_name,
                    defects=framing.get("reasons", []) or ["photographic_quality_unqualified"],
                )
                return

            # qwen_vl_image_edit_uniform_swap pipeline execution
            from pipelines.uniform_swap import UniformSwapConfig, uniform_swap_orchestrator

            # Authoritative configuration propagation from job metadata
            config = UniformSwapConfig.from_job_metadata(
                metadata,
                requested_width=metadata.get("width"),
                requested_height=metadata.get("height"),
            )
            if _v13_3_44_finishing.is_v13_3_44_finishing_enabled():
                config.rgb_identity_restoration = "off"
                config.latent_identity_lock = "off"
                config.true_cfg_scale = 1.0
                config.steps = 4
                config.seed = 42
                config.conditioning_resolution = 512
                _v13_3_44_finishing.validate_v13_3_44_generation_config(config)
                try:
                    from PIL import Image as _PILImage
                    import numpy as _np
                    _src_rgb = _np.array(_PILImage.open(job["input_path"]).convert("RGB"))
                    _qgate = _v13_3_44_finishing.assess_input_quality_gate(
                        _src_rgb, job.get("analysis") if isinstance(job.get("analysis"), dict) else None
                    )
                    if not _qgate["allow_qwen"]:
                        if client_direct:
                            raise ValueError("Please upload a clear, front-facing portrait.")
                        _msg = "; ".join(_qgate["reasons"])
                        _js.update_job(job_id, status="needs_review", stage="needs_review", message=_msg)
                        logger.info("[V13_3_44_GATE] job=%s blocked=%s reasons=%s", job_id, _qgate["disposition"], _msg)
                        return
                    _comp = _v13_3_44_finishing.analyze_source_completeness(_src_rgb)
                    _cplan = _v13_3_44_finishing.plan_canvas_expansion(_src_rgb, _comp)
                    if _cplan["pad_top"] > 0:
                        _exp_rgb = _v13_3_44_finishing.expand_conditioning_canvas(_src_rgb, _cplan)
                        _PILImage.fromarray(_exp_rgb).save(job["input_path"])
                    _sid = _v13_3_44_finishing.build_source_identification(_src_rgb, job.get("analysis") if isinstance(job.get("analysis"), dict) else None)
                    _uid = _v13_3_44_finishing.build_uniform_identification(metadata.get("uniform_path"))
                    config.positive_prompt = _v13_3_44_finishing.build_dynamic_uniform_prompt(
                        _sid, uniform_id=_uid, completeness=_comp, bg_color=config.background_color
                    )
                    logger.info("[V13_3_44_PROMPT] job=%s plan=%s prompt=%s", job_id, _cplan, config.positive_prompt)
                except Exception as _pe:
                    if client_direct:
                        raise
                    logger.warning("[V13_3_44_PROMPT] fallback: %s", _pe)
            logger.info(
                "[QUEUE_WORKER] Uniform swap job=%s config: strategy=%s, latent_lock=%s, rgb_rest=%s, steps=%d, res=%s, bg=%s",
                job_id, config.conditioning_strategy, config.latent_identity_lock, config.rgb_identity_restoration,
                config.steps, config.generation_resolution, config.background_color
            )

            def _cb(n, desc=""):
                pct = int(round((n * 100) if n <= 1 else n))
                current_job = _js.get_job(job_id)
                # See _uniform_cb above: a progress tick that unconditionally
                # writes status="processing" silently undoes a user's cancel.
                if current_job and current_job.get("status") == "cancelled":
                    raise JobCancelledError("Uniform swap cancelled by user")
                _js.update_job(
                    job_id,
                    status="processing",
                    progress=min(99, max(8, pct)),
                    message=desc or "Fitting school uniform…",
                    _last_update=str(time.time()),
                )
                _js.worker_heartbeat(job_id, status="processing")

            from pipelines import phase2_planner as _p2

            studio_uniform = _p2.is_phase2_planner_enabled() or metadata.get("engine") == "qwen-image-edit"
            neck_review = {"status": "REVIEW_REQUIRED", "reason": "neck_compositing_not_evaluated"}


            def _run_uniform_job():
                if studio_uniform:
                    import hashlib
                    from PIL import Image
                    from pipelines.qwen_studio_background import run_studio_uniform

                    generation_background = ",".join(str(value) for value in config.background_color)
                    if str(bg_color).strip().lower() == "transparent":
                        generation_background = "transparent"
                    pilot_directory = None
                    reference_sha256 = None
                    if metadata.get("internal_pilot_authorized") is True:
                        from uuid import UUID

                        pilot_directory = Path("scratch/uniform_qualification") / str(UUID(job_id)) / "pilot_artifacts"
                        reference_sha256 = hashlib.sha256(Path(uniform_path).read_bytes()).hexdigest()
                    provider_options = {}
                    if pilot_directory is not None:
                        configured_provider = getattr(app.state, "qualified_studio_semantic_provider", None)
                        if configured_provider is not None:
                            provider_options["neck_input_provider"] = configured_provider
                    with Image.open(uniform_path) as reference:
                        return run_studio_uniform(
                            person_path, reference, job_id=f"qwen_uniform_{job_id}",
                            background=generation_background,
                            collar_type=config.collar_type,
                            size=(int(metadata.get("width") or 600), int(metadata.get("height") or 800)),
                            progress_callback=_cb,
                            review_details=None if client_direct else neck_review,
                            **({"client_direct": True, "direct_seed": metadata.get("seed")} if client_direct else {}),
                            pilot_directory=pilot_directory,
                            reference_sha256=reference_sha256,
                            **provider_options,
                        )
                return uniform_swap_orchestrator.run(
                    person_path,
                    uniform_path,
                    config=config,
                    job_id=f"qwen_uniform_{job_id}",
                    progress_callback=_cb,
                )

            from pipelines.studio_neck_compositing import AwaitingStudioSemanticReview, StudioNeckPreflightReview

            try:
                delivery_res = await loop.run_in_executor(None, _run_uniform_job)
            except AwaitingStudioSemanticReview as exc:
                if client_direct:
                    raise RuntimeError("Unable to fit the uniform. Try a different portrait or uniform reference.") from exc
                if (_js.get_job(job_id) or {}).get("status") != "cancelled":
                    manifest = Path("scratch/uniform_qualification") / job_id / "pilot_artifacts" / "manifest.json"
                    _js.update_job(job_id, status="needs_review", stage="awaiting_semantic_review", progress=100,
                                   message=str(exc), semantic_manifest_path=str(manifest.resolve()),
                                   private_qualification=True, school_id_delivery_eligible=False,
                                   diagnostic_path="", output_path="", result_url="",
                                   neck_compositing_review={"status": "REVIEW_REQUIRED", "reason": str(exc)},
                                   defects=[str(exc)])
                return
            except StudioNeckPreflightReview as exc:
                if client_direct:
                    raise RuntimeError("Unable to fit the uniform. Try a different portrait or uniform reference.") from exc
                from api.school_id_review import record_uniform_review_candidate

                record_uniform_review_candidate(_js, job_id, None, orig_name,
                                                neck_review={"status": "REVIEW_REQUIRED", "reason": str(exc)})
                return
            if not delivery_res:
                raise RuntimeError("Qwen Image Edit uniform swap failed")

            if studio_uniform:
                if client_direct:
                    from skin_finish import finish_local
                    await asyncio.to_thread(finish_local, person_path, delivery_res)
                    await asyncio.to_thread(client_uniform.complete, _js, job_id, delivery_res,
                                            orig_name, job["owner_session_hash"])
                    return
                from api.school_id_review import record_uniform_review_candidate
                record_uniform_review_candidate(_js, job_id, delivery_res, orig_name, neck_review=neck_review)
                return

            # Task 7: Correct production delivery gating
            if hasattr(delivery_res, "passed") and not delivery_res.passed:
                diag_name = delivery_res.diagnostic_path.name if delivery_res.diagnostic_path else "candidate.png"
                failure_msg = f"Needs review: {'; '.join(delivery_res.defects)}" if delivery_res.defects else "Uniform swap flagged for review"
                if _v13_3_44_finishing.is_v13_3_44_finishing_enabled():
                    _trace = getattr(delivery_res, "trace", {}) or {}
                    _sim = getattr(delivery_res, "similarity", None)
                    if _sim is None:
                        _sim = getattr(delivery_res, "identity_similarity", None)
                    if _sim is None:
                        _sim = _trace.get("similarity", 0.0)
                    _rmse = getattr(delivery_res, "geometry_rmse", None)
                    if _rmse is None:
                        _rmse = _trace.get("geometry_rmse", 0.0)
                    if not _sim:
                        import json as _json
                        _dec_p = Path("outputs") / "debug_phases" / f"qwen_uniform_{job_id}_21_final_production_decision.json"
                        if not _dec_p.exists():
                            _dec_p = Path("outputs") / "debug_phases" / f"qwen_uniform_{job_id[:8]}_21_final_production_decision.json"
                        if _dec_p.exists():
                            _dec_d = _json.loads(_dec_p.read_text())
                            _sim = _dec_d.get("similarity", 0.0)
                            _rmse = _dec_d.get("geometry_rmse", _rmse or 0.0)
                    _adp = _v13_3_44_finishing.evaluate_adaptive_quality(
                        similarity=float(_sim or 0.0),
                        geometry_rmse=float(_rmse or 0.0),
                        stage="raw_qwen",
                        pose_correction_executed=False,
                        has_source_ribbons=True,
                        has_source_earrings=True,
                        raw_defects=list(delivery_res.defects or []),
                    )
                    logger.info("[V13_3_44_ADAPTIVE] job=%s disposition=%s critical=%s warnings=%s", job_id, _adp["disposition"], _adp["critical_defects"], _adp["minor_warnings"])
                    if _adp["disposition"] in ("PASS", "WARNING") and diag_name:
                        _out_p = f"outputs/debug_phases/{diag_name}"
                        _js.update_job(
                            job_id,
                            status="needs_review",
                            stage="needs_review",
                            progress=100,
                            message="Eligible for operator approval (warnings)" if _adp["minor_warnings"] else "Eligible for operator approval",
                            output_path="",
                            result_url="",
                            diagnostic_path=_out_p,
                            defects=_adp["critical_defects"],
                            warnings=_adp["minor_warnings"],
                        )
                        return
                logger.warning("[QUEUE_WORKER] Job %s gated for review: %s", job_id, failure_msg)
                import json as _json
                stage_timings = getattr(delivery_res, "trace", {}).get("stages", {})
                exec_time = getattr(delivery_res, "trace", {}).get("total_duration_seconds", 0)
                _js.update_job(
                    job_id,
                    status="needs_review",
                    stage="needs_review",
                    progress=100,
                    message=failure_msg,
                    source_quality_notes=_json.dumps(delivery_res.defects),
                    diagnostic_path=f"outputs/debug_phases/{diag_name}",
                    output_path=f"outputs/debug_phases/{diag_name}" if diag_name else "",
                    result_url=f"/outputs/debug_phases/{diag_name}" if diag_name else "",
                    defects=delivery_res.defects,
                    stage_timings=stage_timings,
                    execution_time=exec_time,
                )
                return

            named_path = delivery_res.delivered_path if hasattr(delivery_res, "delivered_path") and delivery_res.delivered_path else Path(delivery_res)
            rel_out = f"outputs/{Path(named_path).name}"
            # Surface measured ceilings on this upload to whoever submitted
            # it. A log line reaches the operator of the server, not the
            # person who chose the photo, and these two limits are properties
            # of the upload that no pipeline stage can recover: the only fix
            # is a different source image.
            quality_notes = []
            import json as _json
            try:
                audit_path = Path("outputs") / (
                    Path(named_path).name.replace("_uniform.png", "_instructions.json")
                )
                if audit_path.exists():
                    audit = _json.loads(audit_path.read_text(encoding="utf-8"))
                    if audit.get("source_detail_sufficient") is False:
                        quality_notes.append(
                            "the uploaded face is smaller than the delivered frame, "
                            "so facial detail stays soft"
                        )
                    if audit.get("torso_evidence_sufficient") is False:
                        quality_notes.append(
                            "the upload shows little chest below the chin, "
                            "so the body fit is approximate"
                        )
            except Exception as note_error:
                logger.warning(
                    "[QUEUE_WORKER] Could not read source-quality notes: %s",
                    note_error,
                )
            # Defects measured on the delivered portrait itself. These used to
            # reach only the server log, so the person who uploaded the photo
            # was never told the render had a known problem - job 5a1bbeaa
            # shipped a visibly stretched neck with a clean completion
            # message. The review stage always delivers, so a note is the
            # only way the user learns to retry or pick another photo.
            try:
                review_path = Path("outputs") / (
                    Path(named_path).name.replace(
                        "_uniform.png", "_visual_review.json",
                    )
                )
                if review_path.suffix == ".json" and review_path.exists():
                    review = _json.loads(review_path.read_text(encoding="utf-8"))
                    if "neck_stretched_measured" in (
                        review.get("advisory_failures") or []
                    ):
                        quality_notes.append(
                            "the fitted collar sits lower than in your photo, "
                            "so the neck looks longer than it should"
                        )
                    for warning, text in (
                        ("head_cropped", "the top of the head is clipped"),
                        ("face_artifacts", "the face shows rendering artifacts"),
                        ("harsh_hair_glare", "bright glare remains on the hair"),
                    ):
                        if warning in (review.get("quality_warnings") or []):
                            quality_notes.append(text)
            except Exception as review_error:
                logger.warning(
                    "[QUEUE_WORKER] Could not read delivered-portrait review: %s",
                    review_error,
                )
            completion_message = "School uniform fitting complete!"
            if quality_notes:
                completion_message += (
                    " Note: " + "; ".join(quality_notes)
                    + ". A higher-resolution half-body photo gives a better result."
                )
            stage_timings = getattr(delivery_res, "trace", {}).get("stages", {})
            exec_time = getattr(delivery_res, "trace", {}).get("total_duration_seconds", 0)
            _js.update_job(
                job_id,
                status="done",
                stage="done",
                progress=100,
                message=completion_message,
                source_quality_notes=_json.dumps(quality_notes) if quality_notes else "",
                output_path=rel_out,
                result_url=f"/{rel_out}",
                original_filename=orig_name,
                completed_at=str(time.time()),
                stage_timings=stage_timings,
                execution_time=exec_time,
            )
            if _v13_3_44_finishing.is_v13_3_44_finishing_enabled():
                logger.info("[V13_3_44] Invoking V13.3.44 finishing for uniform job=%s", job_id)
            logger.info("[QUEUE_WORKER_DONE] Uniform job=%s -> %s", job_id, named_path)

        else:
            # Standard pipeline job
            config = job.get("config", {})
            if isinstance(config, str):
                import json
                try:
                    config = json.loads(config)
                except Exception:
                    config = {}

            def _cb(progress, message, status="processing", stage="", extra=None):
                # Same cooperative-cancel contract as the uniform routes: stop
                # at the next progress tick instead of writing "processing"
                # back over the user's cancel and running to completion.
                current_job = _js.get_job(job_id)
                if current_job and current_job.get("status") == "cancelled":
                    raise JobCancelledError("Enhancement cancelled by user")
                fields = {
                    "status": status,
                    "progress": int(progress),
                    "message": message,
                    "_last_update": str(time.time()),
                }
                if stage:
                    fields["stage"] = stage
                if extra:
                    fields.update(extra)
                _js.update_job(job_id, **fields)
                _js.worker_heartbeat(job_id, status="processing")

            _js.update_job(
                job_id,
                status="processing",
                stage="init",
                progress=10,
                message="Enhancing photo — Stage: Initializing",
                started_at=str(time.time()),
            )

            # Development-only cached-generation fixture path (disabled by default)
            _cached_fix = (
                _v13_3_44_finishing.resolve_authorized_cached_fixture(job.get("input_path", ""))
                if _v13_3_44_finishing.is_v13_3_44_finishing_enabled()
                else None
            )
            if _cached_fix is not None:
                _res44 = _v13_3_44_finishing.run_shared_v13_3_44_finishing(
                    fg_path=_cached_fix["fg_path"],
                    alpha_path=_cached_fix["alpha_path"],
                    crop_box=_cached_fix["crop_box"],
                    output_dir=Path("outputs") / "v13_3_44_live" / job_id,
                    stem=_cached_fix["stem"],
                )
                _out_blue = _res44["exported"]["blue"]
                _js.update_job(
                    job_id,
                    status="done",
                    stage="done",
                    progress=100,
                    message="V13.3.44 cached finishing complete",
                    output_path=_out_blue,
                    result_url=f"/{_out_blue.replace(chr(92), '/')}",
                    completed_at=str(time.time()),
                )
                logger.info("[V13_3_44_LIVE] job=%s dprnet=%s crop=%s ms=%.1f", job_id, _res44["dprnet"], _res44["crop_box"], _res44["total_ms"])
                return

            output_path = await orchestrator.run(
                job_id=job_id,
                input_path=job["input_path"],
                config=config,
                progress_callback=_cb,
            )

            rel_out = f"outputs/{Path(output_path).name}"
            _js.update_job(
                job_id,
                status="done",
                stage="done",
                progress=100,
                message="Enhancement complete",
                output_path=rel_out,
                result_url=f"/{rel_out}",
                completed_at=str(time.time()),
            )
            logger.info("[QUEUE_WORKER_DONE] Orchestrator job=%s -> %s", job_id, output_path)

    except JobCancelledError:
        _js.remove_from_queue(job_id)
        logger.info("[QUEUE_WORKER] Job %s cancelled during processing", job_id)
        return
    except Exception as exc:
        logger.exception("[QUEUE_WORKER] Job %s failed: %s", job_id, exc)
        _js.remove_from_queue(job_id)
        if (_js.get_job(job_id) or {}).get("status") == "cancelled":
            return
        if metadata.get("client_direct") is True:
            _js.update_job(job_id, strict=True, status="failed", stage="failed", progress=0,
                           output_path="", result_url="", completed_at=str(time.time()),
                           message=("Enhancement failed. Use a clear, front-facing portrait." if job_type == "local_enhance" else "Portrait could not be completed. Check the portrait and uniform and retry."),
                           error_message="No finished portrait was produced.")
            return
        _js.update_job(
            job_id,
            status="failed",
            stage="failed",
            progress=0,
            message=f"Processing failed: {str(exc)[:120]}",
            error_message=str(exc),
            completed_at=str(time.time()),
        )
    finally:
        # qwen_enhance and uniform_swap are the only job types that actually
        # run Qwen diffusion on the GPU (offline_enhance/orchestrator are
        # CPU-only). The uniform path is ~1400 lines of post-processing after
        # diffusion and was the original cause of the cross-job OOM this
        # cleanup exists for (see _release_cuda_between_jobs docstring) --
        # it was never actually covered by this guard.
        if not LIVE_ONLY and (enhance_admitted or uniform_admitted) and not lighting_preview:
            _release_cuda_between_jobs(job_id)


def _release_cuda_between_jobs(job_id: str) -> None:
    """Drop this job's GPU allocations before the next one starts.

    Every queued job shares one CUDA context in this process, and the uniform
    route runs ~1400 lines of post-processing after diffusion without releasing
    anything. Job two then died with "CUDA out of memory. Tried to allocate
    80.00 MiB" while 5.56 GiB was still allocated on an idle card. Reclaiming at
    the job boundary keeps a long-running server from degrading into a restart.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return
        before = torch.cuda.memory_allocated()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()
        logger.info(
            "[QUEUE_WORKER] Released GPU memory after job %s: %.2f GiB -> %.2f GiB",
            job_id, before / 1024 ** 3, after / 1024 ** 3,
        )
    except Exception as cleanup_error:
        # Never let reclamation failure mask the job's own outcome.
        logger.warning(
            "[QUEUE_WORKER] GPU cleanup after job %s failed: %s", job_id, cleanup_error,
        )


from pipelines import v13_3_44_finishing as _v13_3_44_finishing


async def _queue_worker_loop():
    """
    Dedicated FIFO / Priority Single-Worker Queue Loop.
    Executes strictly ONE job at a time sequentially.
    """
    logger.info("[QUEUE_WORKER] Dedicated 1-by-1 Queue Worker running...")
    loop = asyncio.get_event_loop()
    while True:
        try:
            _js.worker_heartbeat(status="idle")

            desktop = os.getenv("VSOUL_LOCAL_DESKTOP") == "1"
            if desktop:
                job_id = await asyncio.to_thread(_js.pop_from_queue, 1, reserve=True)
            else:
                job_id = await loop.run_in_executor(None, _js.pop_from_queue, 1)
            if not job_id:
                await asyncio.sleep(0.5)
                continue

            if desktop:
                try:
                    job = await asyncio.to_thread(_js.get_job, job_id, strict=True)
                except _js.JobStoreUnavailable:
                    # Further failures leave the reservation for the next iteration.
                    await asyncio.sleep(0.1)
                    job = await asyncio.to_thread(_js.get_job, job_id, strict=True)
                if not job or job.get("status") != "queued":
                    # A lost acknowledgement must never replay a completed job.
                    await asyncio.to_thread(_js.acknowledge_desktop_job, job_id)
                    continue
            else:
                job = await loop.run_in_executor(None, _js.get_job, job_id)
            if not job:
                continue

            if job.get("status") in ("done", "failed", "cancelled", "qualification_review"):
                _js.remove_from_queue(job_id)
                continue

            logger.info("[QUEUE_WORKER] Processing job %s strictly 1-by-1", job_id)
            _js.worker_heartbeat(job_id, status="processing")
            await _execute_queued_job(job_id, job)
            if desktop:
                await asyncio.to_thread(_js.acknowledge_desktop_job, job_id)

        except asyncio.CancelledError:
            logger.info("[QUEUE_WORKER] Queue worker task stopped.")
            break
        except Exception as e:
            logger.exception("[QUEUE_WORKER] Worker loop error: %s", e)
            await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[STARTUP] AI Image Platform (API) starting up...")
    logger.info("[STARTUP] Upload dir: %s", UPLOADS_DIR.absolute())
    logger.info("[STARTUP] Output dir: %s", OUTPUTS_DIR.absolute())
    logger.info("[STARTUP] Redis: %s", "OK" if _js.health_check() else "UNAVAILABLE")
    logger.info("[STARTUP] Queue length on start: %d", _js.queue_length())

    # Lets an external watchdog (see run_watchdog.ps1) find and kill this
    # exact process if the GPU worker ever wedges in a way no in-process
    # mechanism can recover from -- a hung thread can't be cancelled, only
    # the whole process killed and restarted.
    try:
        Path("logs").mkdir(exist_ok=True)
        Path("logs/server.pid").write_text(str(os.getpid()))
    except OSError:
        logger.warning("[STARTUP] Could not write logs/server.pid; external watchdog cannot target this process")

    cleanup_task = asyncio.create_task(_cleanup_loop())
    worker_task = asyncio.create_task(_queue_worker_loop())
    yield
    cleanup_task.cancel()
    worker_task.cancel()
    if os.getenv("VSOUL_STUDIO_RESIDENT_QUALIFICATION") == "1":
        from pipelines.qwen_studio_background import close_qualification_pipeline

        await asyncio.to_thread(close_qualification_pipeline)
    if os.getenv("VSOUL_FASHN_RESIDENT") == "1":
        from api.fashn_live_delivery import close_resident

        await asyncio.to_thread(close_resident)
    logger.info("[SHUTDOWN] API process shutting down...")



app = FastAPI(
    title="AI Image Enhancement Platform",
    description="Fully self-hosted AI image enhancement",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("VSOUL_ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# User files are served through session-checked download routes only.

@app.get("/")
async def serve_frontend():
    # The UI is a single local HTML document that changes frequently during
    # development. Chrome can otherwise keep a stale/empty renderer document
    # across a server restart while health polling continues successfully.
    # Always serve the current file and force revalidation of the page itself;
    # portrait downloads are private.
    return FileResponse(
        "index.html",
        headers={
            "Cache-Control": "no-store, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


app.include_router(api_router, prefix="/api")


# ─── WebSocket: stream job progress from Redis ────────────────────────────────

@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    """
    Streams job progress to the connected client by polling Redis every 1.5s.
    Closes automatically when job reaches 'done' or 'failed'.
    """
    await websocket.accept()
    last_progress = -1
    last_status   = ""
    loop = asyncio.get_event_loop()

    try:
        for _ in range(500):   # max ~12.5 minutes
            job = await loop.run_in_executor(None, _js.get_job, job_id)

            if not job or not session_ownership.visible_to(websocket, job):
                await websocket.send_json({"type": "error", "message": "Job not found"})
                break

            status   = job.get("status", "queued")
            progress = int(job.get("progress", 0))

            if progress != last_progress or status != last_status:
                payload = {
                    "type":     "progress",
                    "progress": progress,
                    "message":  job.get("message", ""),
                    "stage":    job.get("stage", ""),
                    "status":   status,
                }

                if status == "done":
                    payload["type"]        = "complete"
                    payload["output_url"] = f"/api/download/{job_id}"
                elif status in ("failed", "timeout"):
                    payload["type"]    = "error"
                    payload["message"] = job.get("error_message") or job.get("message", "Enhancement failed. Retry?")

                # Add queue position for queued jobs
                if status == "queued":
                    payload["queue_position"] = await loop.run_in_executor(
                        None, _js.queue_position, job_id
                    )

                payload.update(estimate_job_time(job, payload.get("queue_position", 0)))

                await websocket.send_json(payload)
                last_progress = progress
                last_status   = status

                if status in ("done", "failed", "timeout"):
                    break

            await asyncio.sleep(1.5)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.debug("WebSocket error for job %s: %s", job_id, e)


# ─── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return await run_health_check(_read_health)


def _read_health():
    redis_ok = _js.health_check()
    gpu = _check_gpu()
    return {
        "status":       "ok",
        "server_status": "healthy" if redis_ok else "degraded",
        "timestamp":    time.time(),
        "version":      "2.0.0",
        **workflow_health(redis_ok, gpu, live_only=LIVE_ONLY),
        "gpu_available": gpu,
        "models_loaded": _check_models(),
        "redis":        redis_ok,
        "queue_length": _js.queue_length(),
        "active_workers": _js.active_workers(),
        "max_workers": int(__import__("os").getenv("AI_MAX_WORKERS", "1")),
        "average_processing_time": round(_js.average_processing_time(), 1),
        "estimated_wait_time": _js.estimated_wait_time(max_workers=int(__import__("os").getenv("AI_MAX_WORKERS", "1"))),
        "job_counts": _js.job_counts(),
    }


def _check_gpu() -> bool:
    if LIVE_ONLY:
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _check_models() -> dict:
    model_dirs = ["sdxl", "realesrgan", "gfpgan", "controlnet", "sam"]
    status = {}
    for m in model_dirs:
        path = Path("models") / m
        status[m] = path.exists() and any(path.iterdir()) if path.exists() else False
    return status


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )

class JobCancelledError(RuntimeError):
    """Raised by a progress callback when the user cancels a running job."""
