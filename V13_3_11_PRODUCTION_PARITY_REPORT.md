# V13.3.11 Production Parity & Checksum Resolution Report

**Pipeline Entry Point**: [pipelines/uniform_swap/orchestrator.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/orchestrator.py)  
**Target Class**: `UniformSwapOrchestrator`  
**Execution Context**: Local Offline CUDA Hardware Inference

---

## 1. Production Orchestrator Parity Verification

In V13.3.11, the execution path was audited to ensure 100% parity between regression test suites and the authoritative production entry point: `UniformSwapOrchestrator.run()`.

### True Production Call Signature
In [pipelines/uniform_swap/orchestrator.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/orchestrator.py) lines 116–136:

```python
def run(
    self,
    person_image_input: Union[str, Path, Image.Image],
    uniform_template_input: Union[str, Path, Image.Image],
    config: Optional[UniformSwapConfig] = None,
    job_id: str = "uniform_swap",
    output_dir: Optional[Union[str, Path]] = None,
    debug_dir: Optional[Union[str, Path]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cached_raw_candidate: Optional[Union[str, Path, Image.Image]] = None,
) -> Path:
```

### Trace of Authoritative Execution Stages
```mermaid
sequenceDiagram
    participant User as Caller
    participant Orch as UniformSwapOrchestrator
    participant Norm as ImageNormalizer
    participant Parse as SemanticParser
    participant Extr as IdentityExtractor
    participant Reg as GarmentRegistrar
    participant Val as QualityValidator
    participant Comp as UniformCompositor

    User->>Orch: run(src, uniform, cached_raw_candidate)
    Orch->>Norm: normalize_portrait_aspect_ratio()
    Orch->>Parse: parse_source() [SCHP + BiSeNet + BiRefNet]
    Orch->>Extr: extract() [Multi-cue constrained ownership]
    Orch->>Reg: register_target_uniform() [Umeyama landmark alignment]
    Note over Orch: Injects cached_raw_candidate (bypassing redundant diffusion)
    Orch->>Val: validate_candidate(uniform_path, cues)
    Orch->>Comp: composite(raw_vae_img, identity_layer, config)
    Comp-->>Orch: composite_img & diagnostic outputs
    Orch-->>User: Exported Path
```

- When `cached_raw_candidate` is provided, the orchestrator validates candidate dimensions, injects the candidate VAE tensor, and executes the exact production parsing, identity extraction, garment registration, biometric validation, and compositing pipeline without modifying mathematical logic.

---

## 2. SCHP Checksum Discrepancy Resolution

An earlier technical report noted a discrepancy regarding the SHA-256 hash of the SCHP model checkpoint:
- Reported hash: `24fa3254ceeb74c8435458994a64b522fb439a3635b7b86ff470457e0413da00`
- Physical file hash: `1323ecd792bc01263b81267be5430eff2b515d6159eb0e6aae36b59f8b72601a`

### Audit & Root Cause Analysis
1. A recursive hash search of the entire workspace repository was conducted.
2. The hash `24fa3254ceeb74c8435458994a64b522fb439a3635b7b86ff470457e0413da00` was traced to:
   `models/catvton/.cache/huggingface/trees/2969fcf85fe62f2036605716f0b56f0b81d01d79.json`
   This is the Git LFS tree pointer for CatVTON weights in HuggingFace cache.
3. The actual, authoritative model safetensors binary loaded by [pipelines/schp_service.py](file:///C:/AI/vsoul-studio/pipelines/schp_service.py) is:
   `models/schp-lip-20/model.safetensors`
   - File Size: **101,234,440 bytes**
   - Exact SHA-256 Checksum:
     `1323ecd792bc01263b81267be5430eff2b515d6159eb0e6aae36b59f8b72601a`

### Model Checksum Ledger

| Component | Model Checkpoint Path | Architecture | Checksum (SHA-256) |
|---|---|---|---|
| **SCHP Parsing** | `models/schp-lip-20/model.safetensors` | ResNet-101 LIP-20 | `1323ecd792bc01263b81267be5430eff2b515d6159eb0e6aae36b59f8b72601a` |
| **BiRefNet** | `models/birefnet-hr-matting/model.safetensors` | BiRefNet-HR | `542289f81adfb0421aa6c466986cf16ea1cf007b8b4ea1743a41e9742ae2a08a` |
| **InsightFace** | `models/buffalo_l/w600k_r50.onnx` | ResNet-50 ArcFace | `9a7566085a6cfc07cc7284b80b2a5efc3ee839f80a37367fc3d640236a0d2be0` |
| **InsightFace Det**| `models/buffalo_l/det_10g.onnx` | SCRFD-10G | `0e386348c66a0d7831f4ff68ad7bc7e651e44ea3a2faab6d091a1a67a0a5bb86` |

The discrepancy is fully resolved: the previous report erroneously quoted the CatVTON HuggingFace tree metadata hash rather than the physical SCHP safetensors binary hash.
