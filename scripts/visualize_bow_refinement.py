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

chin_y = 628
fh = 487

# Hair
hair_candidates = ((src_bisenet == 17) | (src_schp == 2)) & (src_alpha > 20)
scalp_hair = hair_candidates & (np.arange(h)[:, None] <= chin_y + int(0.10 * fh))
braid_hair = hair_candidates & (np.arange(h)[:, None] > chin_y + int(0.10 * fh))

# Bow extraction:
braid_dil = cv2.dilate(braid_hair.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
hsv = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2HSV)
sat = hsv[:, :, 1]
val = hsv[:, :, 2]
hue = hsv[:, :, 0]

# Bow anchor: y in [730, 920], x in [565, 725]
bow_corridor = (
    braid_dil
    & (np.arange(h)[:, None] >= 730)
    & (np.arange(h)[:, None] <= 920)
    & (np.arange(w)[None, :] >= 565)
    & (np.arange(w)[None, :] <= 725)
    & ~braid_hair
    & (src_alpha > 35)
)

# In PA_04, bow petals/ribbon:
# Chroma: sat >= 20, val in [30, 245]
bow_mask = bow_corridor & (sat >= 20) & (val >= 30) & (val <= 245)
# Filter small specks
num_b, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(bow_mask.astype(np.uint8))
clean_bow = np.zeros((h, w), dtype=bool)
for i in range(1, num_b):
    if b_stats[i, cv2.CC_STAT_AREA] >= 20:
        clean_bow |= (b_labels == i)

k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
clean_bow = cv2.morphologyEx(clean_bow.astype(np.uint8), cv2.MORPH_CLOSE, k_close).astype(bool)
clean_bow &= ~braid_hair

print(f"Refined bow area: {np.sum(clean_bow)} px")

# Create visualization of bow on source
vis = src_rgb.copy()
vis[clean_bow] = [255, 0, 128]
Image.fromarray(vis[700:950, 550:750]).save(DEBUG_DIR / "recovered_bow_crop_vis.png")
Image.fromarray(src_rgb[700:950, 550:750]).save(DEBUG_DIR / "original_bow_crop_rgb.png")
