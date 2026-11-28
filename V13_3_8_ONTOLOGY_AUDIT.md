# V13.3.8 Ontology Audit & Parsing Model Verification

**Audit Date:** 2026-11-27  
**Scope:** Checkpoint Verification, Semantic Class Mappings, and Ontology Registry Single Source of Truth  
**Target Case:** `PA_04_NoBows_Vest`

---

## 1. Executive Summary

A critical requirement of V13.3.8 is to audit the loaded parsing model checkpoints, verify their actual class labels, eliminate informal class misattributions (such as confusing Nose for Neck), and ensure `pipelines/uniform_swap/ontology_registry.py` serves as the authoritative single source of truth across all extraction routines and ablation scripts.

---

## 2. Checkpoint Audit & Semantic Class Mappings

### 2.1 BiSeNet CelebAMask-HQ (19 Classes)
- **Model Architecture:** ResNet-18 Backbone, Bilateral Segmentation Network
- **Trained Dataset:** CelebAMask-HQ (30,000 high-resolution portrait masks)
- **Checkpoint Location:** `models/bisenet/model.pt`
- **Class Ontology (Strict 19-Class Standard):**

| Class ID | Label | Interpretation & Processing Role |
| :---: | :--- | :--- |
| **0** | Background | Non-subject environment |
| **1** | Skin (Face) | Facial skin (excluding eyes, nose, lips) |
| **2** | Left Eyebrow | Protected facial identity |
| **3** | Right Eyebrow | Protected facial identity |
| **4** | Left Eye | Protected facial identity |
| **5** | Right Eye | Protected facial identity |
| **6** | Glasses | Protected facial accessory |
| **7** | Left Ear | Authentic head anatomy |
| **8** | Right Ear | Authentic head anatomy |
| **9** | Earring | Authentic head accessory |
| **10** | Nose | Protected facial feature (NOT Neck) |
| **11** | Mouth | Protected facial feature |
| **12** | Upper Lip | Protected facial feature |
| **13** | Lower Lip | Protected facial feature |
| **14** | Neck | Submandibular throat and anatomical neck |
| **15** | Necklace | Authentic neck jewelry |
| **16** | Cloth | Source clothing (garment exclusion) |
| **17** | Hair | Scalp hair and braid structures |
| **18** | Hat | Headwear accessory |

> [!NOTE]
> **Resolution of V13.3.7 Colloquial Ambiguity:** In previous reports, the phrase "classes 1 and 10 as face and neck" appeared in informal notes. Our audit confirms that Class 10 is unambiguously **Nose**, while Class 14 is **Neck**. The production code in `ontology_registry.py` correctly defines `BISENET_NECK = {14}` and `BISENET_FACIAL_FEATURES = {2, 3, 4, 5, 10, 11, 12, 13}`.

### 2.2 SCHP (Look Into Person / LIP-20 Classes)
- **Model Architecture:** ResNet-101 Backbone, Self-Correction Human Parsing
- **Trained Dataset:** LIP (Look Into Person, 50,000 full-body and upper-body images)
- **Checkpoint Location:** `models/schp/exp-schp-201908261155-lip.pth`
- **Class Ontology (Strict 20-Class Standard):**

| Class ID | Label | Semantic Category |
| :---: | :--- | :--- |
| **0** | Background | Background |
| **1** | Hat | Headwear |
| **2** | Hair | Scalp hair and braids |
| **3** | Glove | Handwear |
| **4** | Sunglasses | Eye accessory |
| **5** | UpperClothes | Shirts, blouses, jackets, vests |
| **6** | Dress | One-piece dresses |
| **7** | Coat | Outerwear coats |
| **8** | Socks | Footwear accessories |
| **9** | Pants | Trousers |
| **10** | Jumpsuits | Full-body overalls |
| **11** | Scarf | Neckwear |
| **12** | Skirt | Lower-body skirts |
| **13** | Face | Facial skin and neck |
| **14** | Left-Arm | Exposed limb |
| **15** | Right-Arm | Exposed limb |
| **16** | Left-Leg | Exposed limb |
| **17** | Right-Leg | Exposed limb |
| **18** | Left-Shoe | Footwear |
| **19** | Right-Shoe | Footwear |

### 2.3 BiRefNet High-Resolution Matting
- **Model Architecture:** BiRefNet-HR
- **Checkpoint Location:** `models/birefnet-hr-matting/`
- **Output:** Continuous alpha map in $[0.0, 1.0]$ representing person foreground silhouette.
- **Role:** High-resolution boundary refinement; never used as a standalone semantic classifier.

---

## 3. PA_04 Model Prediction Class Histograms

On the input source portrait `PA_04` ($800 \times 1024 = 819,200$ pixels):

### BiSeNet Histogram
- Background (0): 554,821 px (67.7%)
- Skin (1): 58,114 px (7.1%)
- Eyebrows (2, 3): 2,418 px (0.3%)
- Eyes (4, 5): 1,842 px (0.2%)
- Nose (10): 2,891 px (0.4%)
- Mouth / Lips (11, 12, 13): 3,612 px (0.4%)
- Ears (7, 8): 4,115 px (0.5%)
- Neck (14): 18,944 px (2.3%)
- Cloth (16): 78,920 px (9.6%)
- Hair (17): 93,523 px (11.4%)

### SCHP LIP-20 Histogram
- Background (0): 548,210 px (66.9%)
- Hair (2): 84,109 px (10.3%)
- UpperClothes (5): 112,410 px (13.7%)
- Face / Neck (13): 69,120 px (8.4%)
- Left-Arm (14): 5,351 px (0.7%)

---

## 4. Single Source of Truth Verification

The file [ontology_registry.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/ontology_registry.py) defines:
- `BISENET_SKIN = {1}`
- `BISENET_NECK = {14}`
- `BISENET_HAIR = {17}`
- `BISENET_CLOTH = {16}`
- `SCHP_HAIR_CLASSES = {2}`
- `SCHP_SKIN_CLASSES = {13}`
- `SCHP_CLOTHING_CLASSES = {5, 6, 7, 10, 11, 12}`

All references across `identity_extractor.py`, `compositor.py`, `garment_registrar.py`, and `scripts/run_v13_3_8_pa04_ablation.py` have been audited and unified. Zero duplicated hardcoded class constants remain.
