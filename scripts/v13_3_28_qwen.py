"""Local pose-only diagnostic using the shared Qwen inference implementation."""

import argparse
import gc
import hashlib
import json
import os
import sys
from threading import Event, Thread
from time import perf_counter
import types

import v13_3_24_gpu as base
from commercial_model_admission import checked_file
from v13_3_25_batch import face_provider
from v13_3_28_scope import DEST, enter, require_gpu_available

SOURCE = base.ACCEPT / "v13_3_27/authorized_pose_input.png"
MODEL = base.ACCEPT / "v13_3_28/qwen_package"
CONFIG = base.ROOT / "config/qwen_image_edit_2511_transformer.json"
LORA = MODEL / "loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
LORA_EIGHT = MODEL / "loras/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
LORA_EIGHT_SHA256 = "a9e81a58a78f260f67b337a6f615e8fa4cd3bc79847c77b7d61a581b789b1ba8"
GGUF = MODEL / "qwen-image-edit-2511-Q4_K_M.gguf"
PROMPT = (
    "Adjust only the head and natural neck orientation to face the camera. Keep the same person, neutral "
    "expression, mouth, natural skin tone and texture, hairstyle, clothes, shoulders, lighting and background. "
    "Preserve the original portrait composition and every visible accessory."
)
IDENTITY_PROMPT = (
    "Correct only the head orientation toward a natural front-facing studio portrait. Preserve the original "
    "person's recognizable facial geometry, eye shape, eye color, eyebrow shape, nose structure, lips, jawline, "
    "facial proportions, natural skin texture, expression, age, hairstyle, clothing and accessories. Do not "
    "beautify, smooth, reshape or symmetrize the face. Maintain natural neck and shoulder anatomy. "
    "Preserve the original background and lighting as closely as possible."
)
INDEPENDENT_ENHANCEMENT_PROMPT = (
    "Improve the lighting and photographic clarity of this portrait. Correct mild underexposure "
    "and uneven brightness with natural soft studio-style illumination. Preserve the person's exact "
    "recognizable facial features, proportions, natural skin tone, expression, eyes, hairstyle and texture. "
    "Maintain original clothing, background, camera angle and body position. Do not reshape or reconstruct "
    "the face, beautify, whiten, excessively smooth the skin or add makeup. Preserve facial hair and personal "
    "accessories. Improve only existing lighting, tonal balance and clarity. Do not replace the uniform, "
    "remove the background or correct pose."
)
SUNLIGHT_PROMPT = (
    "Correct only the harsh sunlight and uneven facial illumination to produce natural, soft studio lighting "
    "suitable for a school ID card photograph. Preserve the original facial features, skin tone, expression, "
    "hairstyle, eyes, clothing and accessories. Do not beautify, whiten, smooth or reshape the face. "
    "Preserve natural facial texture, the exact camera pose, framing, and the original background."
)
BLUE_PROMPT = (
    "Edit Picture 1 only. Correct the garment in Picture 1 using Picture 3 as the exact school-uniform "
    "reference: replace the remaining old checked shoulder fabric, match the navy collar and button placket, "
    "and continue the light blue plaid naturally across the shoulders. Use Picture 2 as the reference for "
    "the same student, both original blue hair bows, both braid ties, braids, expression, and neck. "
    "Preserve those details, the original pose, natural skin texture, and crop. Do not beautify the face or "
    "change the background. Return one photograph, with no panels or borders."
)


def professional_uniform_prompt(profile):
    if profile.get("tie") not in {"absent", "reference"} or profile.get("badge") not in {"absent", "reference"}:
        raise ValueError("Declare tie and badge requirements in the approved profile")
    neck_policy = profile.get("neck_accessories")
    neck_instruction = {
        "REMOVE": ". Remove personal neck accessories, including necklaces, chains, beads and pendants, "
                  "to produce a clean professional school ID photograph. ",
        "PRESERVE": " and personal neck jewelry. ",
    }
    if neck_policy is not None and neck_policy not in neck_instruction:
        raise ValueError("Unknown neck accessory policy")
    accessory_end = (" and other accessories. " if neck_policy is None else
                     neck_instruction[neck_policy] + "Preserve natural neck skin and anatomy. "
                     "Remove original clothing ties, badges and logos. "
                     "Follow the configured school uniform tie and badge requirements. ")
    return (
        "Edit only Picture 1. Replace only the student's original clothing with the exact uniform in Picture 2. "
        "Make the uniform neatly pressed and naturally fitted at the shoulders, with aligned collar points, "
        "a straight centered button placket and accurate colors and plaid. Remove all visible old clothing. "
        + ("Keep the exact reference badge and placement. " if profile["badge"] == "reference" else
           "Use no badge. Remove all school badges, logos, emblems and lettering from the garment, "
           "including any shown in either image. Continue the surrounding cloth and pattern naturally "
           "through those areas without patches or texture distortion. ")
        + ("Keep the exact reference tie. " if profile["tie"] == "reference" else "Use no tie. ")
        + ("Use only the approved target school uniform. Do not add undershirts, inner T-shirts, "
           "white neckline inserts, additional collars, unapproved ties or any garment layers absent "
           "from the reference. Maintain natural exposed neck skin. "
           if profile.get("strict_uniform_layers") is True else "")
        + "Preserve the original recognizable face, facial proportions, expression, skin tone and texture, "
          "neck anatomy, hairstyle, braids, ribbons, ties in hair, glasses, bindi, earrings"
        + (", hair clips" if neck_policy is not None else "")
        + accessory_end
        + "Do not reshape, beautify, smooth, whiten, or reconstruct the face. Preserve the original head "
          "orientation, framing, lighting and background. Return one photograph with no panels or borders."
    )


def professional_refinement_prompt(profile):
    return (
        "Refine only the existing uniform in Picture 1. Use Picture 2 as the approved reference. "
        "Straighten the button placket, align the collar and press the existing fabric without "
        "changing neck or shoulder anatomy, coverage, skin, hair or accessories. "
        + professional_uniform_prompt(profile).replace(
            "Replace only the student's original clothing with the exact uniform in Picture 2.",
            "Maintain the existing uniform and its approved design from Picture 2."
        ).replace("Remove all visible old clothing. ", "")
    )


def unified_professional_prompt(profile):
    garment_prompt = professional_uniform_prompt({**profile, "strict_uniform_layers": True})
    return (
        "Transform the supplied portrait into a professional studio-quality school ID photograph. "
        + garment_prompt.replace("orientation, framing, lighting and background.",
                 "orientation and framing. Do not unnecessarily change the background.")
        .replace("Return one photograph with no panels or borders.", "")
        + " Balance studio exposure with soft, natural light. Correct mild underexposure, uneven brightness "
          "and unwanted color casts only where needed. Improve clarity of existing facial details, eyes and hair "
          "while maintaining natural texture. Preserve eye shape, nose, lips, jawline and facial hair. "
          "Do not invent missing details, add makeup or excessively smooth the skin. "
          "Return one realistic photograph with no panels or borders."
    )


LOADER_CONFIGS = {
    "processor": {"added_tokens.json", "merges.txt", "preprocessor_config.json", "special_tokens_map.json",
                  "tokenizer_config.json", "tokenizer.json", "video_preprocessor_config.json", "vocab.json"},
    "scheduler": {"scheduler_config.json"},
    "text_encoder": {"config.json", "generation_config.json", "model.safetensors.index.json"},
    "tokenizer": {"added_tokens.json", "chat_template.jinja", "merges.txt", "special_tokens_map.json",
                  "tokenizer_config.json", "vocab.json"},
    "vae": {"config.json"},
}


def validate_artifacts():
    prior = json.loads((base.ACCEPT / "v13_3_27/qwen_narrow_runtime_review.json").read_bytes())
    expected = {}
    for path, item in prior["artifacts"].items():
        if path.startswith("models/qwen_image_edit/"):
            relative = path.removeprefix("models/qwen_image_edit/")
        elif path.startswith("models/loras/"):
            relative = path.removeprefix("models/")
        else:
            raise ValueError("Unexpected Qwen artifact provenance")
        expected[MODEL / relative] = item["sha256"]
    loader_weights = {GGUF, LORA, MODEL / "vae/diffusion_pytorch_model.safetensors", *(
        MODEL / f"text_encoder/model-{i:05d}-of-00004.safetensors" for i in range(1, 5)
    )}
    if set(expected) != loader_weights:
        raise RuntimeError("Unexpected model artifact set")
    for path, digest in expected.items():
        checked_file(base.ROOT, path.relative_to(base.ROOT).as_posix(), digest)
    metadata = json.loads((base.ACCEPT / "v13_3_25/qwen_publisher_tree.json").read_bytes())
    published = {row["path"]: row for row in metadata if row["type"] == "file"}
    files = {p for folder in LOADER_CONFIGS for p in (MODEL / folder).iterdir() if p not in expected}
    required = {MODEL / folder / name for folder, names in LOADER_CONFIGS.items() for name in names}
    if files != required:
        raise ValueError(f"Qwen loader configuration mismatch: {sorted(str(p) for p in files ^ required)}")
    for path in sorted(required | {CONFIG}):
        relative = "transformer/config.json" if path == CONFIG else path.relative_to(MODEL).as_posix()
        row = published.get(relative)
        if row is None:
            raise ValueError(f"Unreviewed Qwen loader file: {relative}")
        data = path.read_bytes()
        if path == CONFIG:
            official = (base.ROOT / "models/models--Qwen--Qwen-Image-Edit-2511/snapshots"
                        / "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9" / relative).read_bytes()
            matches = (hashlib.sha1(f"blob {len(official)}\0".encode() + official).hexdigest() == row["oid"]
                       and json.loads(data) == json.loads(official))
        elif "lfs" in row:
            matches = hashlib.sha256(data).hexdigest() == row["lfs"]["oid"]
        else:
            matches = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == row["oid"]
        if not matches:
            raise ValueError(f"Qwen configuration failed publisher match: {relative}")
    return len(expected), len(files) + 1


def run(only_smoke=False, experiment="A", case=None, resolution="a", neck_accessory_policy=None,
        generation_size=None):
    if generation_size is not None and (
        experiment != "badge_free_resolution" or resolution != "a"
        or len(generation_size) != 2 or max(generation_size) != 512
        or any(not isinstance(side, int) or side < 64 or side % 16 for side in generation_size)
    ):
        raise ValueError("The experimental output canvas must match the locked 512-pixel profile")
    from PIL import Image
    from v13_3_23_minimal import read_bgr

    start = perf_counter()
    prefix = "qwen_pose" if experiment == "A" else f"qwen_pose_{experiment.lower()}"
    source_path = SOURCE
    comparison_path = SOURCE
    extra_images = ()
    resolution_audit = None
    portrait_edge, reference_edge = 512, 384
    source_hash = "4768b9be49f4d97cf96813cdb938946c93296a19f26dd67e5a46a4e12c6193ec"
    prompt = PROMPT if experiment == "A" else IDENTITY_PROMPT
    if experiment == "lighting":
        prefix = "qwen_lighting"
        prompt = SUNLIGHT_PROMPT
        source_path = DEST / "authorized_sunlight.png"
        comparison_path = source_path
        source_hash = "8e073cda2a4693b64cea57786f57e91b439b772ac1632622052ce22ac7f78be6"
    elif experiment == "blue_uniform":
        prefix = "qwen_blue_uniform"
        prompt = BLUE_PROMPT
        cohort = "v13_3_25/pilot-e9c53862cae6c1bb"
        source_path = base.ACCEPT / cohort / "raw.png"
        source_hash = "9563f8eaac07c8e46f312ad1dc39f36b8b18e59ef1acfcdf12ebb39c843f8d3e"
        comparison_path = checked_file(base.ACCEPT, f"{cohort}/original.png",
                                       "baf06873ab16e7ff681391f0a48c22e9640e9089909a35f9ab719020bae15ddd")
        garment = checked_file(base.ACCEPT, f"{cohort}/uniform_reference.png",
                               "f15d4a4b48da2b67c14c9e54bfe7098601e2e244bdd0d9cad39901cbced783e9")
        extra_images = (comparison_path, garment)
    elif experiment == "independent_enhancement":
        sys.path.insert(0, str(base.ROOT))
        from api.school_id_phase1 import reviewed_source_file

        manifest_path = DEST / "phase1_comparison_intake.json"
        selected = json.loads(manifest_path.read_bytes())["cases"][case]
        source_hash = selected["source_sha256"]
        source_path = comparison_path = checked_file(base.ACCEPT, selected["source"], source_hash)
        reviewed_source_file(source_path, manifest_path)
        prompt = INDEPENDENT_ENHANCEMENT_PROMPT
        prefix = f"qwen_independent_{case}"
        resolution_audit = {}
    elif experiment == "professional_uniform":
        manifest = json.loads((DEST / "uniform_comparison_intake.json").read_bytes())
        if case not in manifest["cases"]:
            raise ValueError("Select an authorized comparison case")
        selected = manifest["cases"][case]
        source_path = base.ACCEPT / selected["source"]
        source_hash = selected["source_sha256"]
        comparison_path = source_path
        reference = manifest["uniform_reference"]
        garment = checked_file(base.ACCEPT, reference["path"], reference["sha256"])
        extra_images = (garment,)
        prefix = f"qwen_uniform_{case}"
        prompt = professional_uniform_prompt(manifest["school_profile"])
    elif experiment in {"phase1_direct", "professional_refinement", "badge_free_resolution"}:
        sys.path.insert(0, str(base.ROOT))
        from api.school_id_phase1 import route_decision, source_decision

        manifest = json.loads((DEST / "phase1_comparison_intake.json").read_bytes())
        if case not in manifest["cases"]:
            raise ValueError("Select an authorized Phase 1 case")
        selected = manifest["cases"][case]
        reference = manifest["uniform_reference"]
        garment = checked_file(base.ACCEPT, reference["path"], reference["sha256"])
        comparison_path = checked_file(base.ACCEPT, selected["source"], selected["source_sha256"])
        source_path, source_hash = comparison_path, selected["source_sha256"]
        intake = source_decision(selected.get("source_face_reason"), selected["source_review"])
        if intake != "ELIGIBLE":
            raise ValueError(intake)
        prefix = f"qwen_phase1_{case}"
        profile = dict(manifest["school_profile"])
        if neck_accessory_policy is not None:
            profile["neck_accessories"] = neck_accessory_policy
        prompt = (unified_professional_prompt(profile) if profile.get("unified_enhancement") is True
                  else professional_uniform_prompt(profile))
        extra_images = (garment,)
        if experiment == "badge_free_resolution":
            if manifest["school_profile"]["badge"] != "absent":
                raise ValueError("Phase 1 requires badge-free uniforms")
            portrait_edge, reference_edge = {"a": (512, 384), "b": (768, 384), "c": (768, 512)}[resolution]
            prefix = f"qwen_badge_free_{case}_{resolution}"
            resolution_audit = {}
        if experiment == "professional_refinement":
            decision = route_decision("fashn_qwen_refinement", source=intake,
                                      observed_face=selected["intermediate_face_valid"],
                                      findings=selected["intermediate_review"])
            if decision != "UNIFORM_REFINEMENT_REQUIRED":
                raise ValueError(decision)
            source_path = base.ACCEPT / selected["intermediate"]
            source_hash = selected["intermediate_sha256"]
            prefix = f"qwen_refinement_{case}"
            prompt = professional_refinement_prompt(manifest["school_profile"])
    if not only_smoke and (DEST / f"{prefix}_claim.json").exists():
        raise RuntimeError(f"Experiment {experiment} already entered generation")
    lora, steps = (LORA_EIGHT, 8) if experiment == "C" else (LORA, 4)
    model_count, config_count = validate_artifacts()
    if experiment == "C":
        checked_file(MODEL, lora.relative_to(MODEL).as_posix(), LORA_EIGHT_SHA256)
    checked_file(base.ACCEPT, source_path.relative_to(base.ACCEPT).as_posix(), source_hash)
    torch, _, dlls = base.gpu_runtime()
    import transformers.utils.import_utils as transformer_imports
    transformer_imports.is_kernels_available = lambda *args, **kwargs: False
    from transformers import AutoTokenizer, AutoProcessor, Qwen2_5_VLForConditionalGeneration
    import diffusers.utils.import_utils as diffusion_imports
    diffusion_imports._bitsandbytes_available = False
    transformer_imports._bitsandbytes_available = False
    from diffusers import (
        AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, GGUFQuantizationConfig,
        QwenImageEditPlusPipeline, QwenImageTransformer2DModel,
    )
    from qwen_inference_core import _chunked_transformer_forward, _cpu_encode_vae_image, _decode_cpu_latents
    import pynvml

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    if only_smoke:
        if pynvml.nvmlDeviceGetMemoryInfo(gpu).free < 1024 * 2**20:
            raise RuntimeError("The single-layer Qwen smoke test requires 1024 MiB of free VRAM")
    else:
        require_gpu_available(pynvml, gpu)
    peak, stop = [0], Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
            stop.wait(.15)

    timings = {}

    def timed(name, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
        timings[name] = perf_counter() - start
        print(f"{name}: {timings[name]:.2f} s", flush=True)
        return result

    def load_transformer():
        return QwenImageTransformer2DModel.from_single_file(
            str(GGUF), config=str(CONFIG), local_files_only=True,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16)

    torch.cuda.reset_peak_memory_stats()
    watcher = Thread(target=sample, daemon=True)
    watcher.start()
    local = {"local_files_only": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL / "tokenizer"), **local)
        processor = AutoProcessor.from_pretrained(str(MODEL / "processor"), **local)

        def smoke():
            transformer = load_transformer()
            projection = transformer.img_in.to("cuda")
            with torch.inference_mode():
                output = projection(torch.zeros((1, 1, 64), device="cuda", dtype=torch.bfloat16))
            if output.shape[-1] != 3072 or not torch.isfinite(output).all():
                raise RuntimeError("Unexpected Qwen GGUF projection output")
            transformer.img_in.to("cpu")
            return list(output.shape)

        smoke_shape = timed("gguf_cuda_smoke", smoke)
        smoke_path = "qwen_gpu_smoke.json" if only_smoke else f"{prefix}_smoke.json"
        base.write_json(DEST / smoke_path, {
            "pid": os.getpid(), "shape": smoke_shape, "model_files_verified": model_count,
            "config_files_verified": config_count, "elapsed_seconds": timings["gguf_cuda_smoke"],
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        })
        if only_smoke:
            return
        gc.collect()
        torch.cuda.empty_cache()
        with Image.open(source_path) as im:
            image = im.convert("RGB")
        image.save(DEST / f"{prefix}_original.png")
        size = tuple(max(64, 16 * round(v * portrait_edge / max(image.size) / 16)) for v in image.size)
        reference = image.resize(size, Image.Resampling.LANCZOS)
        if generation_size is not None:
            size = generation_size
        conditioning = [reference]
        for path in extra_images:
            with Image.open(path) as extra:
                size_extra = tuple(max(64, 16 * round(v * reference_edge / max(extra.size) / 16)) for v in extra.size)
                if resolution_audit is not None:
                    resolution_audit["reference_original_size"] = extra.size
                conditioning.append(extra.convert("RGB").resize(size_extra, Image.Resampling.LANCZOS))
        if resolution_audit is not None:
            resolution_audit["conditioning_sizes"] = [photo.size for photo in conditioning]
            resolution_audit["vision_patch_size"] = processor.image_processor.patch_size
            preprocess = processor.image_processor.preprocess

            def record_vision_sizes(*args, **kwargs):
                output = preprocess(*args, **kwargs)
                resolution_audit["vision_grid_thw"] = output["image_grid_thw"].tolist()
                return output

            processor.image_processor.preprocess = record_vision_sizes

        def encode():
            model = timed("encoder_load", Qwen2_5_VLForConditionalGeneration.from_pretrained,
                str(MODEL / "text_encoder"), dtype=torch.bfloat16, device_map="auto",
                max_memory={0: "5500MiB", "cpu": "14GiB"}, low_cpu_mem_usage=True,
                attn_implementation="sdpa", **local)
            if "disk" in getattr(model, "hf_device_map", {}).values():
                raise RuntimeError("Unadmitted encoder disk offload")
            encoder = QwenImageEditPlusPipeline(tokenizer=tokenizer, text_encoder=model, transformer=None,
                                               vae=None, scheduler=None, processor=processor)
            with torch.inference_mode():
                emb, mask = encoder.encode_prompt(image=conditioning, prompt=prompt,
                                                  device=next(model.parameters()).device,
                                                  max_sequence_length=256)
            return emb.cpu(), mask.cpu() if mask is not None else None

        embeddings, mask = timed("encode", encode)
        gc.collect()
        torch.cuda.empty_cache()
        transformer = timed("transformer_load", load_transformer)
        transformer.forward = types.MethodType(_chunked_transformer_forward, transformer)
        transformer._qwen_experimental_blocks = 10
        vae = timed("vae_load", AutoencoderKLQwenImage.from_pretrained,
                    str(MODEL / "vae"), torch_dtype=torch.float32, **local).to("cpu")
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(MODEL / "scheduler"), **local)
        pipe = QwenImageEditPlusPipeline(tokenizer=tokenizer, processor=processor, text_encoder=None,
                                         transformer=transformer, vae=vae, scheduler=scheduler)
        def encode_vae(current_pipe, image, generator):
            if resolution_audit is not None:
                resolution_audit.setdefault("vae_input_shapes", []).append(list(image.shape))
            return _cpu_encode_vae_image(current_pipe, image, generator)

        pipe._encode_vae_image = types.MethodType(encode_vae, pipe)
        prepare = pipe.prepare_latents

        def cuda_latents(_pipe, *args, **kwargs):
            values = prepare(*args, **kwargs)
            return tuple(x.to(device="cuda", dtype=torch.bfloat16) if isinstance(x, torch.Tensor) else x
                         for x in values)

        pipe.prepare_latents = types.MethodType(cuda_latents, pipe)
        timed("adapter_load", pipe.load_lora_weights, str(lora.parent), weight_name=lora.name,
              adapter_name="lightning", **local)
        with (DEST / f"{prefix}_claim.json").open("x", encoding="utf-8") as claim:
            operation = {"lighting": "lighting_only", "blue_uniform": "garment_only",
                         "professional_uniform": "garment_only", "phase1_direct": "garment_only",
                         "professional_refinement": "garment_refinement",
                         "badge_free_resolution": "garment_only",
                         "independent_enhancement": "enhancement_only"}.get(experiment, "pose_only")
            json.dump({"pid": os.getpid(), "seed": 42, "steps": steps, "operation": operation,
                       "experiment": experiment, "prompt": prompt, "adapter": lora.name,
                       "true_cfg_scale": 1.0, "size": size, "source_size": image.size,
                       "reference_count": len(conditioning)}, claim, indent=2)
        if mask is None:
            mask = torch.ones(embeddings.shape[:2], dtype=torch.bool)
        with torch.inference_mode():
            latents = timed("denoise", pipe, image=conditioning if extra_images else reference,
                            prompt_embeds=embeddings.to("cuda"),
                            prompt_embeds_mask=mask.to("cuda"), num_inference_steps=steps, true_cfg_scale=1.0,
                            width=size[0], height=size[1], generator=torch.Generator("cpu").manual_seed(42),
                            output_type="latent").images
        del prepare, pipe, transformer
        gc.collect()
        torch.cuda.empty_cache()
        corrected = timed("decode", _decode_cpu_latents, vae, latents, size[1], size[0])
        out = DEST / f"{prefix}_corrected.png"
        corrected.save(out)
        provider = face_provider()
        from v13_3_23_minimal import describe
        original, result = map(read_bgr, (comparison_path, out))
        source_face, output_face = provider.inspect(original), provider.inspect(result)
        base.write_json(DEST / f"{prefix}_result.json", {
            "pid": os.getpid(), "status": "review_required", "seconds": timings,
            "source": describe(source_face, original), "corrected": describe(output_face, result),
            "sface_diagnostic": provider.similarity(source_face, output_face),
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "sampled_device_peak_mib": peak[0] / 2**20,
            "total_seconds": perf_counter() - start,
            **({"resolution_audit": {**resolution_audit, "output_size": corrected.size}}
               if resolution_audit is not None else {}),
            "restricted_modules": sorted(set(sys.modules) & {"insightface", "fashn_human_parser", "pipelines"}),
        })
    finally:
        stop.set()
        watcher.join()
        pynvml.nvmlShutdown()
        dlls.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("preflight", "smoke", "pose"))
    cli.add_argument("--experiment", choices=("A", "B", "C", "lighting", "blue_uniform", "professional_uniform",
                                               "phase1_direct", "professional_refinement", "badge_free_resolution"), default="A")
    cli.add_argument("--case", choices=("boy", "braids", "fashn_failure", "earrings"))
    cli.add_argument("--resolution", choices=("a", "b", "c"), default="a")
    args = cli.parse_args()
    if args.mode == "preflight":
        print(validate_artifacts())
    else:
        enter()
        run(only_smoke=args.mode == "smoke", experiment=args.experiment, case=args.case, resolution=args.resolution)
