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

# Continuous hair mask
hair_mask = (src_bisenet == 17) | (src_schp == 2)

# Braid hair
braid_hair = hair_mask & (np.arange(h)[:, None] > 628) & (np.arange(w)[None, :] >= 520)

# The floral bow is attached to the braid.
# Let's inspect BiRefNet foreground alpha > 35 in the vicinity of the braid:
# Dilation of braid_hair by 25 px
braid_dil = cv2.dilate(braid_hair.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
braid_fg = (src_alpha > 35) & braid_dil & ~braid_hair

# What are the pixels in braid_fg between y in [720, 930]?
bow_zone = braid_fg & (np.arange(h)[:, None] >= 720) & (np.arange(h)[:, None] <= 930) & (np.arange(w)[None, :] >= 570)
print("Potential bow pixels in braid_fg (y:720..930):", np.sum(bow_zone))

# Let's check color/texture in bow_zone
hsv = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2HSV)
sat = hsv[:, :, 1]
val = hsv[:, :, 2]
hue = hsv[:, :, 0]

# Save a diagnostic visual of the braid + adjacent zone
overlay = src_rgb.copy()
overlay[braid_hair] = [0, 100, 255]  # Blue for hair
overlay[bow_zone] = [255, 0, 128]    # Magenta for bow zone
Image.fromarray(overlay[550:1024, 500:750]).save(DEBUG_DIR / "braid_and_bow_zone_overlay.png")

# Inspect colors in bow_zone
bz_s = sat[bow_zone]
bz_v = val[bow_zone]
bz_h = hue[bow_zone]
print(f"Bow zone: Sat mean={np.mean(bz_s):.1f}, min={np.min(bz_s)}, max={np.max(bz_s)}")
print(f"Bow zone: Val mean={np.mean(bz_v):.1f}, min={np.min(bz_v)}, max={np.max(bz_v)}")
print(f"Bow zone: Hue mean={np.mean(bz_h):.1f}, min={np.min(bz_h)}, max={np.max(bz_h)}")

# Look at dress pixels further left (x in [300, 500], y in [750, 900])
dress_zone = (src_schp == 5) & (np.arange(h)[:, None] >= 750) & (np.arange(h)[:, None] <= 900) & (np.arange(w)[None, :] >= 350) & (np.arange(w)[None, :] <= 500)
dz_s = sat[dress_zone]
dz_v = val[dress_zone]
dz_h = hue[dress_zone]
print(f"Dress zone: Sat mean={np.mean(dz_s):.1f}, Val mean={np.mean(dz_v):.1f}, Hue mean={np.mean(dz_h):.1f}")
