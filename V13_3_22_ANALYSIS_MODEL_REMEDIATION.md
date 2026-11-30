# V13.3.22 Analysis model remediation

`uniform_vl_analyzer` loads Qwen2.5-VL-3B-Instruct in subprocess workers for person/template analysis, portrait-only analysis and analysis boards. The Qwen edit dynamic route invokes person/template analysis, and its optional post-output review invokes a separate worker in `uniform_review.py`. Gradio exposes all three analyzer entry points. Analyzer caches can contain results from the restricted model and need a fresh namespace with evidence provenance in a compliant route. The publisher's Qwen Research License precludes this commercial assembly. [Exact Qwen 3B terms](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)

| Responsibility | Replacement design |
|---|---|
| Garment palette, pattern and supplied template geometry | Measure color, texture periodicity and edges inside the usable garment region. Record crop, confidence and measured properties. Leave unsupported garment or badge semantics unknown. |
| Person pose, occlusions and prompt routing | Use measured pose, image geometry and cleared foreground evidence. BiRefNet opacity supports boundaries only. Missing evidence triggers review or recapture. |
| Hair and accessory description | Preserve source evidence where ownership is established. Abstain from semantic accessory identification when evidence is insufficient. |
| Portrait repair plan and badge handling | Keep deterministic repair-plan and inpaint helpers separate from model workers. The caller must supply measured evidence for each action. |
| Output review | Check registered garment appearance, foreground geometry, pose and calibrated identity independently. An unavailable validation field remains unverified. |

The local dormant `Qwen_Qwen2.5-VL-7B-Instruct-Q2_K.gguf` matches bartowski’s publisher SHA-256 `3953245837a33a424e9afc176b3a78d0450f9935f665f217b92448ac6f67dba2`. The original 7B model and quantizer card list Apache-2.0. No active Python loader reference to this filename was found. The needed visual projector and loader assembly have no verified local hash and notice chain. Hold the assembly and keep it out of the minimum route. [Original 7B publisher](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) [Quantizer](https://huggingface.co/bartowski/Qwen_Qwen2.5-VL-7B-Instruct-GGUF) [Exact GGUF](https://huggingface.co/bartowski/Qwen_Qwen2.5-VL-7B-Instruct-GGUF/blob/main/Qwen_Qwen2.5-VL-7B-Instruct-Q2_K.gguf)
