"""Test-only Qwen loader probe. Uses the production loader and stops before forward passes."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from scripts.commercial_model_admission import Artifact, admit, checked_file


ROOT = Path(__file__).resolve().parents[1]
BASE_REVIEW = ROOT / "outputs/production_acceptance/v13_3_41/qwen_artifact_admission.json"
MODEL_ROOT = ROOT / "models/qwen_image_edit"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify_local_use(review_path):
    """Validate the separately reviewed permission to initialize local artifacts."""
    review = read(review_path)
    if (review.get("scope") != "qwen_gpu_local_load_only"
            or review.get("operator_authorized") is not True
            or not str(review.get("reviewer", "")).strip()):
        raise RuntimeError("An explicit, reviewed local-use load-only authorization is required")
    application_review = review.get("application_review_manifest")
    if application_review is not None:
        path = checked_file(ROOT, application_review["path"], application_review["sha256"])
        application = read(path)["application_files"]
        from pipelines.qwen_uniform_qualification import _APP_FILES

        if not _APP_FILES <= application.keys():
            raise RuntimeError("Load-only application review does not bind the required runtime files")
        for name, entry in application.items():
            checked_file(ROOT, name, entry["sha256"])
    known = read(BASE_REVIEW)["artifacts"]
    required = set(known) | {"config/qwen_image_edit_2511_transformer.json"}
    for component in ("text_encoder", "processor", "tokenizer", "vae", "scheduler"):
        paths = [p for p in (MODEL_ROOT / component).rglob("*") if p.is_file()]
        if not paths:
            raise RuntimeError(f"Missing component: {component}")
        required.update(p.relative_to(ROOT).as_posix() for p in paths)
    runtime = review["runtime_rights"]
    checked_file(ROOT, runtime["path"], runtime["sha256"])
    reviewed = {name: Artifact(**entry) for name, entry in review["artifacts"].items()}
    for name, weight in known.items():
        if name not in reviewed or reviewed[name].sha256 != weight["sha256"]:
            raise RuntimeError(f"Missing or different previously verified weight: {name}")
    if any(key != value.path for key, value in reviewed.items()):
        raise RuntimeError("Artifact IDs must identify the exact loader paths")
    return admit(ROOT, tuple(sorted(required)), reviewed)


def install_audit(output, allowed):
    allowed = {str(Path(p).resolve()).casefold() for p in allowed}
    stream = Path(output).open("x", encoding="utf-8")

    def audit(event, args):
        entry = None
        if event == "open" and isinstance(args[0], (str, bytes)):
            import os
            path = Path(os.fsdecode(args[0]))
            if path.suffix.lower() in {".safetensors", ".gguf", ".onnx", ".bin", ".pth", ".task"}:
                resolved = str(path.resolve())
                entry = {"event": "model_open", "path": resolved,
                         "blocked": resolved.casefold() not in allowed}
        elif event == "import" and args[0].split(".")[0] in {
            "insightface", "fashn_human_parser", "gfpgan", "codeformer"
        }:
            entry = {"event": "restricted_import", "module": args[0], "blocked": True}
        elif event == "socket.connect":
            entry = {"event": "network_attempt", "address": repr(args[1])}
        if entry:
            stream.write(json.dumps(entry) + "\n")
            stream.flush()
            if entry.get("blocked"):
                raise RuntimeError(f"Unreviewed runtime access: {entry}")

    sys.addaudithook(audit)

    import safetensors
    import safetensors.torch

    def traced_open(opener):
        def wrapped(filename, *args, **kwargs):
            path = str(Path(filename).resolve())
            if path.casefold() not in allowed:
                stream.write(json.dumps({"event": "native_tensor_open", "path": path, "blocked": True}) + "\n")
                stream.flush()
                raise RuntimeError(f"Unreviewed safetensors artifact: {path}")
            handle = opener(filename, *args, **kwargs)
            stream.write(json.dumps({"event": "native_tensor_open", "path": path, "blocked": False}) + "\n")
            stream.flush()
            return handle
        return wrapped

    safetensors.safe_open = traced_open(safetensors.safe_open)
    safetensors.torch.safe_open = traced_open(safetensors.torch.safe_open)


def snapshot(start, output, phase):
    import psutil
    import torch

    process = psutil.Process()
    snapshot = {
        "stage": phase, "seconds": time.perf_counter() - start,
        "rss_bytes": process.memory_info().rss,
        "peak_working_set_bytes": getattr(process.memory_info(), "peak_wset", None),
        "native_modules": sorted({x.path for x in process.memory_maps()
                                  if x.path.lower().endswith((".dll", ".pyd", ".exe"))}),
        "cuda_initialized": torch.cuda.is_initialized(),
        "cuda_build": torch.version.cuda,
    }
    if torch.cuda.is_initialized():
        snapshot["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        snapshot["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        snapshot["gpu"] = torch.cuda.get_device_name()
    with Path(output).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(snapshot) + "\n")


def load_only_encoder_source(source, evidence, allowed, metrics):
    """Keep the application loader prefix and discard all encoder forward code."""
    anchor = "images = [Image.open(path).convert("
    end = source.index(anchor)
    if "Qwen2_5_VLForConditionalGeneration.from_pretrained(" not in source[:end]:
        raise RuntimeError("Encoder loader boundary changed")
    # Keep the production helper's exact initialization, then return an empty
    # conditioning placeholder needed only to reach the other constructors.
    import re
    output = re.search(r'^torch\.save\(\{"items": encoded\}, "([^"]+)"\)', source, re.M)[1]
    prefix = (
        "import time\nfrom scripts.qwen_gpu_load_preflight import install_audit, snapshot\n"
        "from scripts.verify_qwen_runtime import assert_external_denied\n"
        f"install_audit({str(evidence / 'gpu_encoder_audit.jsonl')!r}, "
        f"{[str(p) for p in allowed.values()]!r})\n"
        "assert_external_denied()\nchild_start = time.perf_counter()\n"
    )
    return (prefix + source[:end] +
            f"snapshot(child_start, {str(metrics)!r}, 'encoder_loaded')\n"
            f"torch.save({{'items': [{{'embeds': torch.zeros((1, 1, 1)), 'mask': torch.ones((1, 1), dtype=torch.bool)}}]}}, {output!r})\n")


class LoadOnlyComplete(Exception):
    pass


def preflight(review_path, evidence):
    allowed = verify_local_use(review_path)
    if read(evidence / "python_egress.json")["parent"]["winerror"] != 10013:
        raise RuntimeError("Fresh OS-level network denial was not demonstrated")
    install_audit(evidence / "gpu_parent_audit.jsonl", allowed.values())

    from unittest.mock import patch
    from PIL import Image
    from pipelines import qwen_edit_pipeline as qwen
    from pipelines.uniform_encoder_inputs import QUALIFICATION_ENCODER_LIMITS
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the limited process")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    metrics = evidence / "gpu_load_stages.jsonl"
    original_run = subprocess.run
    original_lora = qwen.QwenImageEditPlusPipeline.load_lora_weights
    encoder_runs = 0

    def loader_child(argv, *args, **kwargs):
        nonlocal encoder_runs
        script = Path(argv[1])
        if encoder_runs or not script.name.startswith("enc_worker_") or argv[0] != sys.executable:
            raise RuntimeError("Unexpected or repeated preflight subprocess")
        encoder_runs += 1
        source = script.read_text(encoding="utf-8")
        script.write_text(load_only_encoder_source(source, evidence, allowed, metrics), encoding="utf-8")
        return original_run(argv, *args, **kwargs)

    def no_diffusion(*args, **kwargs):
        raise RuntimeError("Diffusion entry was reached during the load-only preflight")

    def load_adapter_and_exit(pipeline, *args, **kwargs):
        if kwargs.get("weight_name") != qwen.LORA_FILE.name:
            raise RuntimeError("Unexpected Lightning adapter")
        original_lora(pipeline, *args, **kwargs)
        snapshot(started, metrics, "transformer_vae_scheduler_adapter_loaded")
        raise LoadOnlyComplete

    started = time.perf_counter()
    try:
        with (patch.object(qwen.subprocess, "run", loader_child),
              patch.object(qwen.QwenImageEditPlusPipeline, "__call__", no_diffusion),
              patch.object(qwen.QwenImageEditPlusPipeline, "load_lora_weights", load_adapter_and_exit)):
            qwen.QwenEditPipeline().qwen_edit_enhancer(
                Image.new("RGB", (432, 576)), prompt="Load-only probe", steps=4,
                reference_images=[Image.new("RGB", (432, 576))],
                studio_output_size=(600, 800), studio_artifact_directory=evidence,
                studio_encoder_limits=QUALIFICATION_ENCODER_LIMITS,
            )
    except LoadOnlyComplete:
        pass
    else:
        raise RuntimeError("Expected loader-only stop was not reached")
    if encoder_runs != 1:
        raise RuntimeError("The isolated encoder itself was not initialized")
    observations = [
        json.loads(line)
        for trace in ("gpu_parent_audit.jsonl", "gpu_encoder_audit.jsonl")
        for line in (evidence / trace).read_text(encoding="utf-8").splitlines()
    ]
    if any(item.get("blocked") for item in observations):
        raise RuntimeError("A restricted access attempt occurred during initialization")
    observed = {item["path"].casefold() for item in observations
                if item["event"] in {"model_open", "native_tensor_open"}}
    missing_observations = [
        name for name in read(BASE_REVIEW)["artifacts"]
        if str(allowed[name]).casefold() not in observed
    ]
    if missing_observations:
        raise RuntimeError(f"Missing observed load events for verified weights: {missing_observations}")

    def digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    (evidence / "gpu_load_manifest.json").write_text(json.dumps({
        "status": "load_only_complete",
        "review_sha256": digest(review_path),
        "artifact_sha256": {name: digest(path) for name, path in allowed.items()},
        "encoder_subprocesses": encoder_runs, "diffusion_invocations": 0,
    }, indent=2), encoding="utf-8")
