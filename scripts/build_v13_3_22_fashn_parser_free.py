"""Materialize the isolated, maskless fork from immutable upstream Git objects."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REVISION = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"
PREFIX = "src/fashn_vton"


def git(upstream, *args):
    return subprocess.check_output(["git", "-C", str(upstream), *args])


def upstream_file(upstream, path):
    return git(upstream, "show", f"{REVISION}:{path}").decode("utf-8")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected pinned source layout: {old}")
    return source.replace(old, new, 1)


def replace_block(source, start, end, replacement):
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f"Unexpected pinned source layout: {start}")
    first = source.index(start)
    last = source.index(end, first)
    return source[:first] + replacement + source[last:]


def patch_pipeline(source):
    source = replace_once(source, "from fashn_human_parser import CATEGORY_TO_BODY_COVERAGE, FashnHumanParser\n", "")
    source = replace_block(source, "from .preprocessing import (", "from .tryon_mmdit",
                           "from .preprocessing.transforms import AspectPreserveResize, ResizePad\n")
    source = replace_once(source, "from dataclasses import dataclass\n",
                          "from dataclasses import dataclass\nfrom pathlib import Path\n")
    source = replace_once(source, "from .dwpose import", "from .admission import Artifact, admit_fashn_package\nfrom .dwpose import")
    source = replace_once(source, '        pipeline = TryOnPipeline(weights_dir="./weights")',
                          '        pipeline = TryOnPipeline(weights_dir="./weights", reviewed=release_manifest)')
    source = replace_once(source, '        result = pipeline(person_image, garment_image, category="tops")',
                          '        result = pipeline(person_image, garment_image, category="tops", garment_photo_type="flat-lay")')
    source = replace_once(source, "        self.weights_dir = os.path.abspath(weights_dir)",
                          "        self.weights_dir = str(admit_fashn_package(Path(weights_dir), reviewed))")
    source = replace_once(source, "        logger: Optional[logging.Logger] = None,\n    ):",
                          "        logger: Optional[logging.Logger] = None,\n"
                          "        *,\n        reviewed: dict[str, Artifact],\n    ):")
    source = replace_once(source, "        self._setup_hp_model()\n", "")
    source = replace_block(source, "    def _setup_hp_model(", "    @torch.inference_mode()\n    def _sample(", "")
    source = replace_block(source, "        # Human parsing", "        # Resize/pad for model input",
                           "        ca_image = person_image_np.copy()\n"
                           "        garment_image_processed = garment_image_np\n\n")
    source = replace_once(source, "        # Set seed",
                          '        if segmentation_free is not True or garment_photo_type != "flat-lay" or category != "tops":\n'
                          '            raise ValueError("This fork requires segmentation_free=True, flat-lay, and tops")\n\n'
                          "        # Set seed")
    source = replace_once(source, '                + f"\\n\\nPlease run:\\n  python scripts/download_weights.py --weights-dir {self.weights_dir}"\n', "")
    return "# Modified by VSoul Studio for local maskless flat-lay tops.\n" + source


def local_checkpoint_loader():
    header = '"""Local safetensors loading for the VSoul Studio maskless fork."""\n\n'
    imports = "from pathlib import Path\n\nfrom safetensors.torch import load_file\n\n\n"
    function = (
        'def load_checkpoint(checkpoint_path: str, device: str = "cpu") -> dict:\n'
        "    path = Path(checkpoint_path)\n"
        '    if path.suffix != ".safetensors" or not path.is_file():\n'
        '        raise FileNotFoundError(f"Local safetensors checkpoint required: {path}")\n'
        "    return load_file(str(path), device=device)\n"
    )
    return "# Modified by VSoul Studio to remove remote and pickle loaders.\n" + header + imports + function


def build(upstream, destination):
    paths = git(upstream, "ls-tree", "-r", "--name-only", REVISION, PREFIX).decode().splitlines()
    files = {}
    for path in paths:
        if not path.endswith(".py") or path.endswith(("/agnostic.py", "/masks.py")):
            continue
        source = upstream_file(upstream, path)
        if path == f"{PREFIX}/pipeline.py":
            source = patch_pipeline(source)
        elif path.endswith("/preprocessing/__init__.py"):
            source = "# Modified by VSoul Studio to expose geometric transforms only.\nfrom .transforms import AspectPreserveResize, ResizePad\n"
        elif path.endswith("/utils/checkpoint.py"):
            source = local_checkpoint_loader()
        files[path] = source.encode("utf-8")
    files["LICENSE"] = git(upstream, "show", f"{REVISION}:LICENSE")
    files[f"{PREFIX}/admission.py"] = Path(__file__).with_name("commercial_model_admission.py").read_bytes()
    pyproject = upstream_file(upstream, "pyproject.toml")
    for dep in ('    "huggingface_hub>=0.20.0",\n', '    "fashn-human-parser>=0.1.1",\n'):
        pyproject = replace_once(pyproject, dep, "")
    files["pyproject.toml"] = (
        "# Modified by VSoul Studio for experimental local use.\n"
        + replace_once(pyproject, 'name = "fashn-vton"', 'name = "vsoul-fashn-maskless-experiment"')
    ).encode("utf-8")
    manifest = {"upstream_revision": REVISION, "sha256": {
        path: hashlib.sha256(content).hexdigest() for path, content in files.items()
    }}
    destination.mkdir(parents=True, exist_ok=False)
    for path, content in files.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (destination / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.upstream, args.destination)
