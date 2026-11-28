import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image
from pipelines.uniform_swap.semantic_parser import semantic_parser

DEBUG_DIR = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC_PATH = DEBUG_DIR / "02_normalized_source.png"
src_rgb = np.array(Image.open(SRC_PATH).convert("RGB"))
h, w = src_rgb.shape[:2]

parse_res = semantic_parser.parse_source(src_rgb, job_id="audit_v13_3_8")
src_bisenet = parse_res["bisenet_res"]["parsing"]
src_schp = parse_res["schp_labels"]
src_alpha = parse_res["birefnet_alpha"]

# Let's inspect columns x: 550..750, rows y: 550..1024 (the entire braid region!)
braid_roi_rgb = src_rgb[550:1024, 550:750]
braid_roi_bisenet = src_bisenet[550:1024, 550:750]
braid_roi_schp = src_schp[550:1024, 550:750]
braid_roi_alpha = src_alpha[550:1024, 550:750]

print("Braid ROI shape:", braid_roi_rgb.shape)
print("BiSeNet hair in braid ROI:", np.sum(braid_roi_bisenet == 17))
print("SCHP hair in braid ROI:", np.sum(braid_roi_schp == 2))
print("Union of BiSeNet & SCHP hair in braid ROI:", np.sum((braid_roi_bisenet == 17) | (braid_roi_schp == 2)))
print("BiRefNet FG in braid ROI (>35):", np.sum(braid_roi_alpha > 35))

# What is in BiRefNet FG that is NEITHER BiSeNet hair NOR SCHP hair in this ROI?
non_hair_fg = (braid_roi_alpha > 35) & (braid_roi_bisenet != 17) & (braid_roi_schp != 2)
print("Non-hair FG in braid ROI:", np.sum(non_hair_fg))
# What are the classes of non_hair_fg?
print("BiSeNet classes in non_hair_fg:")
bv, bc = np.unique(braid_roi_bisenet[non_hair_fg], return_counts=True)
for v, c in zip(bv, bc):
    print(f"  BiSeNet {v}: {c} px")
print("SCHP classes in non_hair_fg:")
sv, sc = np.unique(braid_roi_schp[non_hair_fg], return_counts=True)
for v, c in zip(sv, sc):
    print(f"  SCHP {v}: {c} px")

# Look at HSV of non_hair_fg
hsv = cv2.cvtColor(braid_roi_rgb, cv2.COLOR_RGB2HSV)
sub_h = hsv[:, :, 0][non_hair_fg]
sub_s = hsv[:, :, 1][non_hair_fg]
sub_v = hsv[:, :, 2][non_hair_fg]
print(f"Non-hair FG Hue: mean={np.mean(sub_h):.1f}, min={np.min(sub_h)}, max={np.max(sub_h)}")
print(f"Non-hair FG Sat: mean={np.mean(sub_s):.1f}, min={np.min(sub_s)}, max={np.max(sub_s)}")
print(f"Non-hair FG Val: mean={np.mean(sub_v):.1f}, min={np.min(sub_v)}, max={np.max(sub_v)}")
