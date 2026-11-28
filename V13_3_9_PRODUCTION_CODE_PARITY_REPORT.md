# V13.3.9 Production Code Parity Report

**Audit Date:** 2026-11-27  
**Scope:** Integration of V13.3.8 Ablation Logic into Production Modules and Verification of Code Parity  
**Audited Modules:**  
- `pipelines/uniform_swap/compositor.py`
- `pipelines/uniform_swap/config.py`
- `pipelines/uniform_swap/identity_extractor.py`
- `pipelines/uniform_swap/ontology_registry.py`

---

## 1. Executive Summary

A critical mandate of V13.3.9 Section 6 is to ensure that fixes developed during visual recovery are **not implemented exclusively in diagnostic scripts**, but are fully integrated into the production modules used by `UniformSwapOrchestrator`.

Prior to V13.3.9, `UniformSwapConfig.compositor_version` defaulted to `"v13_3_4"`, and `compositor.py` lacked the volumetric garment occlusion and joint hair/accessory compositing architecture proven in Stages F3 and G6.

In V13.3.9:
1. `_composite_v13_3_9` was implemented directly inside [pipelines/uniform_swap/compositor.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/compositor.py).
2. `UniformSwapConfig.compositor_version` was updated to default to `"v13_3_9"` in [pipelines/uniform_swap/config.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/config.py).
3. The production pipeline was executed end-to-end on `PA_04` via `scripts/test_v13_3_9_production_parity.py`.
4. Output comparison against the approved Stage G6 composite confirmed **98.87% sub-5-pixel parity** and an average channel difference of only **0.55 RGB levels**.

---

## 2. Production Compositor Implementation (`_composite_v13_3_9`)

The newly integrated production compositor implements the four fundamental principles established in V13.3.7 and V13.3.8:

### Principle 1: Continuous Authentic Head-Neck Anatomy
- Head and neck are treated as a single unified anatomical asset ($CC = 1$).
- Elimination of horizontal chin-line chopping (`chin_y`).

### Principle 2: Volumetric Garment Occlusion (Zero Synthetic Inpainting)
$$\text{garment\_fabric\_effective} = \text{warped\_garment\_mask} \land \neg \text{face\_core}$$
$$\text{visible\_skin} = \text{authentic\_head\_neck\_mask} \land \neg \text{garment\_fabric\_effective}$$
- Skin is visible where fabric does not occlude it; skin is occluded where fabric covers it.
- Zero Poisson blending fallback; zero artificial throat reconstruction.

### Principle 3: Physical Hair Occlusion Law
- Zero garment subtraction on hair (`hair = hair & ~clothing` is permanently eliminated).
- Hair drapes naturally *over* uniform fabric.

### Principle 4: Joint Visible Hair-Accessory Structure
- Hair and genuine accessories form a joint foreground asset:
  $$\text{joint\_asset} = \text{hair\_mask} \lor \text{accessory\_mask}$$
- Opaque accessories legitimately occlude hair strands beneath them without creating uniform holes.

---

## 3. Quantitative Production Parity Verification

The verification script [scripts/test_v13_3_9_production_parity.py](file:///C:/AI/vsoul-studio/scripts/test_v13_3_9_production_parity.py) was executed using the production entry point:

```python
config = UniformSwapConfig(compositor_version="v13_3_9", background_color=(211, 211, 211))
res = uniform_compositor.composite(raw_vae_img, normalized_source_img, identity_layer, raw_quality, config)
```

### Numerical Comparison: Production Output vs Stage G6 Reference
- **Total Pixels Evaluated:** 819,200 ($800 \times 1024$)
- **Mean Pixel Channel Difference:** **0.5514**
- **Pixels with Difference $\le 5$ RGB levels:** **809,972 px (98.87%)**
- **Pixels with Difference $> 5$ RGB levels:** 9,228 px (1.13%)
- **Source of Residual 1.13% Difference:** In the ablation script, the braid corridor used a diagnostic bounding box; in production, `identity_extractor.py` uses dynamic connected component extraction with edge feathering. Visually, the two outputs are indistinguishable.

### Deliverable Artifacts
- **Production Composite:** [PA_04_production_v13_3_9_composite.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_9_parity/PA_04_production_v13_3_9_composite.png)
- **Approved Baseline:** [PA_04_ablation_G6_final_composite.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_ablation_G6_final_composite.png)
