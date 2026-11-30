"""Capture diagnostic boundaries without changing conditioning or sampling."""

import hashlib
import json

import numpy as np
from PIL import Image


def hooks(output, pipeline, torch, timed, orientation):
    detector, denoise = pipeline.pose_model, pipeline._sample
    state = {"source_exif_orientation": orientation}

    def pose(image):
        result = timed("pose", detector, image)
        state.update(bgr_shape=image.shape, bgr_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                     body=result["bodies"]["candidate"].tolist(), visible_body=result["bodies"]["subset"].tolist(),
                     visible_facial_points=int(np.count_nonzero(np.all(result["faces"] >= 0, axis=-1))))
        return result

    def digest(tensor):
        return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def sample(**kwargs):
        state["tensors"] = {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": digest(tensor),
                   "min": float(tensor.min()), "max": float(tensor.max()),
                   "non_background": int(torch.count_nonzero(tensor != -1))}
            for name, tensor in kwargs.items() if isinstance(tensor, torch.Tensor)
        }
        state["category"] = kwargs["garment_categories"].cpu().tolist()
        state["person_unpadding"] = pipeline.resize_pad_fn.pad_fn.padding_mem
        state["steps"] = kwargs["num_timesteps"]
        state["guidance"] = kwargs["guidance_scale"]
        state["cuda_rng"] = digest(torch.cuda.get_rng_state())
        state["cpu_rng"] = digest(torch.get_rng_state())
        for name in ("ca_images", "person_poses", "garment_images"):
            tensor = kwargs[name][0].float().cpu().permute(1, 2, 0).numpy()
            display = np.rint((tensor + 1) * 127.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(display.squeeze()).save(output / f"conditioning_{name}.png")
        images = timed("denoise", denoise, **kwargs)
        images[0].save(output / "decoded_before_unpadding.png")
        (output / "conditioning_trace.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        return images

    return pose, sample
