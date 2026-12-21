"""Shared Qwen streaming and CPU VAE routines for the original and isolated loaders."""

from math import prod
import os
import time

import torch
from PIL import Image
from diffusers import AutoencoderKLQwenImage
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import retrieve_latents


def _snapshot_module_cpu_state(module: torch.nn.Module):
    """Capture original CPU parameter and buffer references for a module tree."""
    return [
        (sub, dict(sub._parameters), dict(sub._buffers))
        for sub in module.modules()
    ]


def _mount_module_on_device(snapshot, dev: torch.device) -> None:
    """Create temporary device copies of CPU parameters/buffers without mutating CPU masters."""
    for sub, params, buffers in snapshot:
        for key, param in params.items():
            if param is not None and param.device != dev:
                sub._parameters[key] = param.to(dev)
        for key, buf in buffers.items():
            if buf is not None and buf.device != dev:
                sub._buffers[key] = buf.to(dev)


def _restore_module_cpu_state(snapshot) -> None:
    """Restore original CPU parameter and buffer references without D2H weight transfers."""
    for sub, params, buffers in snapshot:
        for key, param in params.items():
            sub._parameters[key] = param
        for key, buf in buffers.items():
            sub._buffers[key] = buf


def _chunked_transformer_forward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    encoder_hidden_states_mask: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_shapes: list[tuple[int, int, int]] | None = None,
    guidance: torch.Tensor = None,
    attention_kwargs: dict = None,
    controlnet_block_samples = None,
    additional_t_cond = None,
    return_dict: bool = True,
):
    """
    Stream DiT transformer blocks in VRAM-sized groups. Keeping a 15-block
    half-model on an 8 GB Windows GPU causes WDDM paging; three 10-block groups
    use the same weights and latent canvas without changing generation quality.
    """
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def check_stream_deadline() -> None:
        deadline = getattr(self, "_qwen_deadline", None)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Qwen edit timed out while streaming a transformer block")

    # Ensure stem modules are on CUDA
    self.img_in.to(dev)
    self.txt_norm.to(dev)
    self.txt_in.to(dev)
    self.time_text_embed.to(dev)
    self.pos_embed.to(dev)
    self.norm_out.to(dev)
    self.proj_out.to(dev)

    model_dtype = getattr(self.img_in, "compute_dtype", getattr(self, "dtype", torch.bfloat16))
    if model_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    hidden_states = hidden_states.to(device=dev, dtype=model_dtype)
    hidden_states = self.img_in(hidden_states)
    timestep = timestep.to(device=dev, dtype=hidden_states.dtype)

    if self.zero_cond_t:
        timestep = torch.cat([timestep, timestep * 0], dim=0)
        modulate_index = torch.tensor(
            [[0] * prod(sample[0]) + [1] * sum([prod(s) for s in sample[1:]]) for sample in img_shapes],
            device=timestep.device,
            dtype=torch.int,
        )
    else:
        modulate_index = None

    encoder_hidden_states = encoder_hidden_states.to(device=dev, dtype=model_dtype)
    encoder_hidden_states = self.txt_norm(encoder_hidden_states)
    encoder_hidden_states = self.txt_in(encoder_hidden_states)

    if encoder_hidden_states_mask is not None:
        encoder_hidden_states_mask = encoder_hidden_states_mask.to(dev)

    text_seq_len, _, encoder_hidden_states_mask = compute_text_seq_len_from_mask(
        encoder_hidden_states, encoder_hidden_states_mask
    )

    if guidance is not None:
        guidance = guidance.to(device=dev, dtype=hidden_states.dtype) * 1000

    temb = (
        self.time_text_embed(timestep, hidden_states, additional_t_cond)
        if guidance is None
        else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond)
    )

    image_rotary_emb = self.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=dev)

    total_blocks = len(self.transformer_blocks)
    gpu_memory_gib = (
        torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
        if torch.cuda.is_available() else 0.0
    )
    chunk_count = 3 if gpu_memory_gib and gpu_memory_gib <= 10.0 else 2
    chunk_size = max(1, (total_blocks + chunk_count - 1) // chunk_count)
    experimental_blocks = getattr(self, "_qwen_experimental_blocks", None)
    if experimental_blocks is not None:
        chunk_size = min(chunk_size, experimental_blocks)
    profile = getattr(self, "_qwen_generation_profile", None)
    if profile is not None:
        from pipelines.uniform_swap.generation_protection import event

    _streaming_env = os.environ.get("VSOUL_QWEN_IMMUTABLE_CPU_STREAMING", "1").strip().lower()
    immutable_cpu_streaming = bool(
        getattr(self, "_qwen_immutable_cpu_streaming", _streaming_env not in {"0", "false", "no", "off"})
    )

    for start in range(0, total_blocks, chunk_size):
        check_stream_deadline()
        stamp = time.perf_counter()
        blocks = self.transformer_blocks[start:min(total_blocks, start + chunk_size)]
        cpu_snapshots = [_snapshot_module_cpu_state(block) for block in blocks] if immutable_cpu_streaming else None
        if immutable_cpu_streaming:
            for snap in cpu_snapshots:
                _mount_module_on_device(snap, dev)
        else:
            for block in blocks:
                block.to(dev)

        if profile is not None:
            event(profile, f"block_upload_{start}", stamp)
        stamp = time.perf_counter()
        try:
            for block in blocks:
                check_stream_deadline()
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=attention_kwargs,
                    modulate_index=modulate_index,
                )
        finally:
            if immutable_cpu_streaming and cpu_snapshots is not None:
                dl_stamp = time.perf_counter()
                for snap in cpu_snapshots:
                    _restore_module_cpu_state(snap)
                if profile is not None:
                    event(profile, f"block_release_{start}", dl_stamp)

        if profile is not None:
            event(profile, f"block_forward_submit_{start}", stamp)
            sync_start = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            event(profile, f"block_forward_wait_{start}", sync_start)
        if not immutable_cpu_streaming:
            stamp = time.perf_counter()
            for block in blocks:
                block.to("cpu")
            if profile is not None:
                event(profile, f"block_download_{start}", stamp)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if self.zero_cond_t:
        temb = temb.chunk(2, dim=0)[0]
    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)

    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def _vae_phase(vae, tensor, operation):
    """Optionally borrow the current GPU for one FP32 phase. Keep scheduler tensors on CPU."""
    if os.getenv("VSOUL_QWEN_GPU_VAE") != "1" or not torch.cuda.is_available():
        return operation(vae, tensor)
    import logging
    log = logging.getLogger(__name__)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info(device)[0] < 6500 * 1024**2:
        log.info("VAE stays on CPU due to limited free VRAM")
        return operation(vae, tensor)
    started = time.perf_counter()
    try:
        vae.to(device)
        output = operation(vae, tensor.to(device)).cpu()
        log.info("VAE CUDA phase %s completed in %.3fs", tuple(tensor.shape), time.perf_counter() - started)
        return output
    except (torch.cuda.OutOfMemoryError, NotImplementedError):
        log.warning("GPU VAE unavailable for this input, retrying phase on CPU")
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
    return operation(vae, tensor)


def _cpu_encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
    """Encode conditioning on CPU by default, with optional transient CUDA compute."""
    image_cpu = image.to(device="cpu", dtype=torch.float32)
    if image_cpu.ndim == 4:
        image_cpu = image_cpu.unsqueeze(2)
    image_latents = _vae_phase(
        self.vae, image_cpu,
        lambda m, x: retrieve_latents(m.encode(x), generator=generator, sample_mode="argmax"),
    )
    latents_mean = (
        torch.tensor(self.vae.config.latents_mean)
        .view(1, self.latent_channels, 1, 1, 1)
        .to(image_latents.device, image_latents.dtype)
    )
    latents_std = (
        torch.tensor(self.vae.config.latents_std)
        .view(1, self.latent_channels, 1, 1, 1)
        .to(image_latents.device, image_latents.dtype)
    )
    image_latents = (image_latents - latents_mean) / latents_std
    # Keep encoded image latents with the CPU scheduler until latent
    # preparation is complete.  The pipeline-specific prepare_latents wrapper
    # moves the finished tuple to CUDA. Moving only image latents here causes
    # Qwen inpaint's CPU noise mixing to fail with a cross-device operation.
    return image_latents.to(device="cpu", dtype=torch.float32)


def _decode_cpu_latents(vae: AutoencoderKLQwenImage, output_latents: torch.Tensor, height: int, width: int) -> Image.Image:
    """Decodes unpacked diffusion output latents using AutoencoderKLQwenImage with exact official diffusers unpack & scaling."""
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline

    img_processor = VaeImageProcessor(vae_scale_factor=16)
    vae_scale_factor = 8

    # Official diffusers _unpack_latents
    latents_unpacked = QwenImageEditPlusPipeline._unpack_latents(output_latents, height, width, vae_scale_factor)
    latents_unpacked = latents_unpacked.to(device="cpu", dtype=torch.float32)

    latents_mean = (
        torch.tensor(vae.config.latents_mean)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to(latents_unpacked.device, latents_unpacked.dtype)
    )
    latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
        latents_unpacked.device, latents_unpacked.dtype
    )
    latents_denorm = latents_unpacked / latents_std + latents_mean

    with torch.no_grad():
        decoded_sample = _vae_phase(
            vae, latents_denorm, lambda m, x: m.decode(x, return_dict=False)[0][:, :, 0]
        )
        pil_img = img_processor.postprocess(decoded_sample, output_type="pil")[0]
    return pil_img
