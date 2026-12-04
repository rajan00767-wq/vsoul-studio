"""Local-only BiRefNet adapter and export for an approved V13.3.24 photograph."""

import importlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

if __package__:
    from .commercial_model_admission import Artifact, admit
    from .v13_3_23_face import FaceProvider
    from .v13_3_23_geometry import assess, export_portrait
else:
    from commercial_model_admission import Artifact, admit
    from v13_3_23_face import FaceProvider
    from v13_3_23_geometry import assess, export_portrait


ARTIFACTS = {
    "birefnet_code": "birefnet.py",
    "birefnet_config_code": "BiRefNet_config.py",
    "birefnet_config": "config.json",
    "birefnet_weights": "model.safetensors",
}


def metadata_only_access(event, args, site: Path) -> bool:
    """Allow package discovery to read text metadata without importing the parser."""
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return False
    path = Path(os.fsdecode(args[0]))
    if path.parent.name != "fashn_human_parser-0.1.1.dist-info":
        return False
    if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        return False
    return path.name in {"top_level.txt", "RECORD", "METADATA"} and (
        path.resolve() == site.resolve() / "fashn_human_parser-0.1.1.dist-info" / path.name
    )


class LocalMatte:
    def __init__(self, root: Path, reviewed: dict[str, Artifact], device):
        paths = admit(root, tuple(ARTIFACTS), reviewed)
        for artifact, name in ARTIFACTS.items():
            if paths[artifact] != root.resolve() / name:
                raise ValueError(f"Unexpected local matte artifact path: {name}")
        from safetensors.torch import load_file
        import torch

        parent = "_vsoul_local_birefnet"
        module = ModuleType(parent)
        module.__path__ = [str(root.resolve())]
        sys.modules[parent] = module
        code = importlib.import_module(f"{parent}.birefnet")
        config = code.BiRefNetConfig(**json.loads(paths["birefnet_config"].read_bytes()))
        self.model = code.BiRefNet(bb_pretrained=False, config=config)
        self.model.load_state_dict(load_file(str(paths["birefnet_weights"]), device="cpu"), strict=True)
        self.model.to(device).eval()
        self.torch = torch
        self.device = device

    def __call__(self, rgb):
        import numpy as np
        from PIL import Image

        torch = self.torch
        resized = Image.fromarray(rgb).resize((1024, 1024), Image.Resampling.BILINEAR)
        with torch.inference_mode():
            tensor = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float().div_(255).to(self.device)
            mean = tensor.new_tensor([.485, .456, .406])[:, None, None]
            std = tensor.new_tensor([.229, .224, .225])[:, None, None]
            logits = self.model(((tensor - mean) / std).unsqueeze(0))[-1]
            alpha = torch.nn.functional.interpolate(logits.sigmoid(), size=rgb.shape[:2],
                                                     mode="bilinear", align_corners=False)
        return alpha[0, 0].float().cpu().numpy()


def export_white(source, fresh_raw, destination, provider: FaceProvider, matte):
    import numpy as np
    from PIL import Image

    with Image.open(source) as image:
        source_rgb = np.array(image.convert("RGB"))
    with Image.open(fresh_raw) as image:
        rgb = np.array(image.convert("RGB"))
    face = provider.inspect(rgb[..., ::-1].copy())
    if face.status != "observed":
        raise ValueError(f"Fresh portrait face abstention: {face.status}")
    alpha = matte(rgb)
    if alpha.shape != rgb.shape[:2] or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
        raise ValueError("Invalid registered opacity map")
    y, x = alpha.shape
    px, py = np.rint(face.landmarks).astype(int).T
    if np.any(alpha[np.clip(py, 0, y - 1), np.clip(px, 0, x - 1)] < .9):
        raise ValueError("Matte fails face coverage at a detected landmark")
    _, labels = provider.cv.connectedComponents((alpha >= .9).astype(np.uint8), connectivity=8)
    label = labels[np.clip(py[2], 0, y - 1), np.clip(px[2], 0, x - 1)]
    crown = int(np.nonzero(labels == label)[0].min()) if label else None
    Image.fromarray(np.rint(alpha * 65535).astype(np.uint16)).save(destination / "foreground_alpha.png")
    a = alpha[..., None]
    white = np.rint(rgb * a + 255 * (1 - a)).astype(np.uint8)
    Image.fromarray(white).save(destination / "white_master.png", dpi=(300, 300))
    passport = export_portrait(rgb, alpha, face.landmarks, face.box,
                               destination / "passport_35x45.png", allow_top_padding=True)
    source_face = provider.inspect(source_rgb[..., ::-1].copy())
    final_face = provider.inspect(white[..., ::-1].copy())
    return {"crop": passport, "master_size": [x, y], "geometry": assess((x, y), face.landmarks, crown_y=crown),
            "sface_source_vs_raw_diagnostic": provider.similarity(source_face, face),
            "sface_source_vs_white_diagnostic": provider.similarity(source_face, final_face),
            "identity_acceptance": "unqualified"}
