"""Measure pose and identity on authorized archived VSoul controls."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pipelines.photo_restoration import _get_insight_app
from pipelines.uniform_swap.experimental_tryon_pose import Pose, choose_route, prepare_portrait, verify_tryon_pose

root = Path("outputs/production_acceptance")
out = root/"v13_3_20"
out.mkdir(parents=True, exist_ok=True)
paths = {
    "source": root/"v13_3_19/source.png",
    "qwen_unprotected": root/"v13_3_17/A/08_raw_qwen_output.png",
    "qwen_conservative": root/"v13_3_18/D/08_raw_qwen_output.png",
    "pixel_space_preview": root/"v13_3_19/rejected_preview.png",
}
app = _get_insight_app()


def observe(image):
    faces = app.get(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if len(faces) != 1:
        return Pose(None,None,None,None,None,None), None, None
    face = faces[0]
    direction = getattr(face, "pose", None)
    pitch, yaw = (None, None) if direction is None else map(float, direction[:2])
    diff = face.kps[1]-face.kps[0]
    roll = float(np.degrees(np.arctan2(diff[1], diff[0])))
    kps = face.kps.astype(float)
    kps = (kps-kps[:2].mean(axis=0))/np.linalg.norm(diff)
    return Pose(yaw,pitch,roll,None,None,None), face.normed_embedding, kps


def main():
    generated = out/"raw/fashn_cold_raw.png"
    if generated.exists():
        paths["fashn_direct"] = generated
    alternate = out/"raw_masked/fashn_cold_raw.png"
    if alternate.exists():
        paths["fashn_masked"] = alternate
    frames = {name: Image.open(path).convert("RGB") for name,path in paths.items()}
    start = perf_counter()
    observations = {key: observe(image) for key,image in frames.items()}
    baseline, embed, kps = observations["source"]
    metadata = {}
    for name,(pose, vector, points) in observations.items():
        _, drift = verify_tryon_pose(baseline, pose)
        metadata[name] = dict(pose=vars(pose), route=choose_route(pose), drift=drift,
            arcface=None if embed is None or vector is None else float(embed @ vector),
            landmark_rmse_interocular_units=None if kps is None or points is None
                else float(np.sqrt(np.mean((points-kps)**2))))
    def verify_identity(original, candidate):
        _, left, _ = observe(original)
        _, right, _ = observe(candidate)
        return left is not None and right is not None and float(left @ right) >= .90

    image, _, route = prepare_portrait(frames["source"], lambda value: observe(value)[0], verify_identity)
    image.save(out/"adaptive_pose_input.png")
    metadata["adaptive_route"] = route
    source = np.asarray(frames["source"], dtype=np.int16)
    cached = root/"v13_3_15/3ae415e/foreground"
    face = np.asarray(Image.open(cached/"source_face.png").convert("L")) > 0
    hair = np.asarray(Image.open(cached/"source_hair.png").convert("L")) > 0
    for name, frame in frames.items():
        observed = np.asarray(frame.resize(frames["source"].size, Image.Resampling.LANCZOS), dtype=np.int16)
        error = np.abs(source-observed)
        metadata[name]["source_coordinate_rgb_mae"] = {
            "face": float(error[face].mean()), "hair": float(error[hair].mean()),
        }
    for name, region in {"face_hair_comparison": (110,0,690,665),
                         "neck_collar_comparison": (175,490,640,930)}.items():
        width, height = region[2]-region[0], region[3]-region[1]
        sheet = Image.new("RGB", (width*len(frames), height+22), "white")
        draw = ImageDraw.Draw(sheet)
        for index,(label,frame) in enumerate(frames.items()):
            sheet.paste(frame.resize(frames["source"].size,Image.Resampling.LANCZOS).crop(region),
                        (width*index,22))
            draw.text((width*index+7,5),label,fill="black")
        sheet.save(out/f"{name}.png")
    metadata["pose_evaluation_seconds"] = perf_counter()-start
    (out/"pose_metrics.json").write_text(json.dumps(metadata,indent=2))


if __name__ == "__main__":
    main()
