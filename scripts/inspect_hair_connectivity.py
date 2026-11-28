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

# Braid crop y: 500..1024, x: 500..750
crop_rgb = src_rgb[500:1024, 500:750]
crop_bisenet = src_bisenet[500:1024, 500:750]
crop_schp = src_schp[500:1024, 500:750]
crop_alpha = src_alpha[500:1024, 500:750]

Image.fromarray(crop_rgb).save(DEBUG_DIR / "braid_rgb_crop.png")

# Let's inspect hair detection:
# Hair candidates: BiSeNet == 17 | SCHP == 2
hair_candidates = (src_bisenet == 17) | (src_schp == 2)
print("Total hair candidates (BiSeNet | SCHP):", np.sum(hair_candidates))

# What is on the scalp?
# Scalp hair: hair_candidates in upper head region
scalp_hair = hair_candidates & (np.arange(h)[:, None] <= 628)
print("Scalp hair px:", np.sum(scalp_hair))

# Braid hair: hair_candidates below chin_y connected along the braid
braid_hair = hair_candidates & (np.arange(h)[:, None] > 628) & (np.arange(w)[None, :] >= 520)
print("Braid hair px:", np.sum(braid_hair))

# Check connectivity of braid hair:
num_c, labels, stats, centroids = cv2.connectedComponentsWithStats(braid_hair.astype(np.uint8))
print("Connected components in braid hair:", num_c - 1)
for i in range(1, num_c):
    print(f"  Comp {i}: area={stats[i, cv2.CC_STAT_AREA]}, y_range=[{stats[i, cv2.CC_STAT_TOP]}, {stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]}], x_range=[{stats[i, cv2.CC_STAT_LEFT]}, {stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]}]")
