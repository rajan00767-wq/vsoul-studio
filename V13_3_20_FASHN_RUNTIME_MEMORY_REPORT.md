# V13.3.20 FASHN runtime and memory

The existing local compatibility probe used Python 3.12.10, PyTorch 2.8.0+cu128 and CUDA 12.8 on compute capability 12.0. A BF16 SDPA CUDA smoke test passed. This small tensor does not establish FASHN memory fit, kernel selection, or ONNX CUDA provider health. The publisher's H100 throughput is not an RTX 5050 measurement. [Publisher benchmarks](https://huggingface.co/fashn-ai/fashn-vton-1.5#performance)

Use an isolated Python 3.12 environment and the pinned upstream revision. Install torch 2.8.0 and torchvision 0.23.0 from the cu128 wheel index, install the pinned upstream package, and use the official downloader with HF_HOME set inside the lab. The benchmark runner requires the cross-process GPU lock and a quiet GPU, then runs with Hub access disabled. Use the verified source and target archived paths. The optional warm repeat uses identical settings and is separate from a variant.

The isolated runtime completed the official maskless configuration with no OOM or native fault. Model load took 7.54 seconds, cold inference 62.75 seconds and warm inference 62.44 seconds. Denoising occupied 61.63 and 61.95 seconds. DWPose took 0.706 and 0.050 seconds. The two human parses totaled 0.176 and 0.122 seconds. The unpadded raw output was 576×737 and cold/warm PNGs were byte-identical.

Peak PyTorch allocated and reserved memory were 3,728 MiB and 5,206 MiB. The separate device sampling reached 6,358 MiB. Process RSS sampled at stage boundaries reached 3,077 MiB. Installed checkpoint storage was 2,550,960,249 bytes excluding configuration files. Both ONNX sessions registered CUDA and CPU providers. These results establish fit on this portrait with the standard settings and controlled GPU admission. They do not establish a hardware minimum or multi-job memory safety.

The standalone CUDA-wheel install was superseded by a private copy of the already validated local packages into the isolated runtime. FASHN was rebuilt from the pinned clone in that runtime. The benchmark used pre-existing local model checkpoints and an explicit local parser path. The VSoul environment stayed untouched. The local inventory records version, license metadata and top-level dependency requirements. Missing metadata or bundled dependencies still require release review.

Reproduce from the project root with the isolated runtime, the shared lock and the exact archive pair:

    outputs/production_acceptance/v13_3_20_lab/runtime/Scripts/python.exe -B scripts/benchmark_v13_3_20_fashn.py --lab outputs/production_acceptance/v13_3_20_lab --weights external/fashn-vton-1.5/weights --person outputs/production_acceptance/v13_3_19/source.png --garment outputs/production_acceptance/v13_3_17/A/02_target_uniform.png --output outputs/production_acceptance/v13_3_20_new --warm


The parser-masked alternative took 7.57 seconds to load and 64.30 seconds for cold inference, including 63.32 seconds of denoising. Peak allocated and reserved CUDA memory were 3,728 and 5,206 MiB, matching the baseline. Stage-boundary device memory reached 6,348 MiB. No OOM or native fault was observed. The standard configuration fit without reducing steps or resolution.
