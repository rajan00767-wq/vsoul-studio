# V13.3.13 training and deployment cost estimate

The recorded lab setup is Windows, RTX 5050 Laptop GPU with 8,151 MiB VRAM, driver 592.82 and PyTorch 2.8.0+cu128. Measured Tiny capability inference took 64 ms median and 423 ms maximum with supplied prompts. B4's automatic stage took 1.110 s median including proposals and prior recovery. These are different measurement boundaries. The dedicated model remains unmeasured. [Frozen runtime results](V13_3_13_MODEL_RUNTIME_MEMORY_REPORT.md) · [B4 timings](V13_3_13_INSTANCE_DISCOVERY_REPORT.md)

| Item | Unmeasured planning estimate |
| --- | --- |
| Resolution | 512×512 aspect-preserving padded scene pass, then up to three 640×640 native-scale tiles. Test 768×768 only if initial tiles lose tail width. Map overlaps back to source and retain full visible ends. |
| Batch and precision | Start physical batch 2 at 512/640, batch 1 at 768. BF16 autocast with FP32 reductions and optimizer state. Use FP16 with loss scaling if required and stable. Accumulate four steps at batch 2 or eight at batch 1 for effective batch 8. |
| GPU memory | Estimate 3–6 GiB allocated and 4–7 GiB reserved for 512/640 at batch 2. Start with at least 1 GiB headroom and Qwen unloaded. Test actual activation memory before increasing crop size. |
| Training | 240 images × 1–2 crops × 40 epochs at batch 2 yields 4,800–9,600 microsteps. At an assumed 0.12–0.45 s per step, expect about 10–72 min step time. Budget 1–3 GPU hours per proof-of-concept run including input pipeline and validation, 3–9 GPU hours for three runs. At 1,200 training images, budget roughly 4–15 GPU hours per comparable run pending measurement. |
| Model size | Estimate 2–5M parameters, 8–20 MB FP32 or 4–10 MB FP16 weight-only. Resume checkpoints may be 25–90 MB with optimizer state. Exported graphs and runtime engines add overhead. |
| Complete warm stage | Estimate 30–110 ms for a coarse GPU pass and 35–160 ms per local tile. Budget about 120–700 ms for the coarse pass, up to three tiles, transfers, instance grouping and ownership. Crowded cases and optional SAM can exceed the one-second limit. |
| Labor | 50–130 person-hours for proof-of-concept annotation and review. At an illustrative 25 currency units per hour, that is 1,250–3,250 units, excluding acquisition and plate preparation. Multiply measured GPU hours by the approved compute rate. |

For an approved run, first profile one forward/backward step and 100 warm microsteps. Measure per-step time, allocated and reserved GPU peak, driver memory, process working set, crop counts and throughput. Keep Windows worker count conservative until measured. Then report cold load and warm p50, p95 and maximum across no-bow and crowded cases, including preprocess, every crop, coordinate lifting, ownership and optional refinement. Check numerical stability at thin borders.

Use PyTorch as the parity reference. Export a fixed tile shape with the dynamo ONNX exporter and ordinary convolution, resize and elementwise operations first. Check ONNX Runtime CUDA provider selection, matching CUDA/cuDNN and CPU fallback. Compare mask and coordinate parity on thin tails, negatives and transforms. Consider TensorRT FP16 after parity, building for the intended Windows, driver and GPU target. Treat INT8 as a later experiment only after confirming edge and negative accuracy. [PyTorch ONNX export](https://docs.pytorch.org/docs/stable/onnx_export.html) · [ONNX Runtime CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [TensorRT Windows and CUDA compatibility](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)

No implementation, dependency installation, export or training was performed.
