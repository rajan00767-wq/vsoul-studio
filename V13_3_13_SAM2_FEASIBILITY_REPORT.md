# V13.3.13 SAM 2.1 Tiny feasibility

Meta's official SAM 2 repository was cloned at
`2b90b9f5ceec907a1c18123530e92e794ad901a4`. The official Tiny checkpoint is
156,008,466 bytes (148.78 MiB), with SHA-256
`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.
The source and checkpoints are Apache 2.0 licensed. Meta lists Python 3.10+,
PyTorch 2.5.1+, and matching torchvision 0.20.1+ and recommends WSL on
Windows. The optional CUDA extension was skipped and the predictor was
loaded with optional postprocessing disabled. [Official repository and checkpoint](https://github.com/facebookresearch/sam2) · [Official installation notes](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md)

The benchmark ran natively on Windows using Python 3.12.10,
PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128 and NVIDIA RTX 5050 Laptop GPU
(compute capability 12.0). Hydra and iopath plus their dependencies were
installed in an ignored benchmark-only target directory. The benchmark
imports that directory and the official source checkout at runtime.
The shared Python package environment and application startup were untouched.
Only Tiny was downloaded. The benchmark reused one model across pictures.

| PA_04 stage, six regions | Cold | Warm median of three |
|---|---:|---:|
| Model load and transfer, after imports | 567 ms | reused |
| Automatic localization and prompt generation | 86 ms | 83 ms |
| Image encoding including crop preprocessing | 438 ms | 255 ms |
| Image encoder GPU module | 351 ms | 220 ms |
| S2 predict including prompt, decoder and projection | 158 ms | 40 ms |
| S2 mask decoder GPU module | 104 ms | 26 ms |
| S3 predict / mask decoder GPU module | 32 / 20 ms | 30 / 18 ms |
| S4 predict / mask decoder GPU module | 31 / 19 ms | 29 / 18 ms |
| S4 automatic selection | 7 ms | 6 ms |
| S2 stage sum | 682 ms | 379 ms |
| S3 stage sum | 556 ms | 369 ms |
| S4 stage sum | 562 ms | 375 ms |

Cold columns follow benchmark execution order. S3 and S4 reuse the already
encoded image and run after S2 on each region, so their cold entries include
less first-use overhead. Stage sums share each once-measured encoder across
the benchmark configurations. GPU module timings are CUDA events. Prediction
timings are synchronized wall clock and include host-side work. In the warm
S2 photo replay, segmentation plus alpha preparation took 384 ms. The same
replay including frozen CPU compositor blending took 1,046 ms.
Alpha preparation alone took 5.3 ms. Warm S2 segmentation and ownership meet
their separate targets on PA_04.

The process peak working set was 1.84 GiB. PyTorch peaked at 559 MiB allocated
and 648 MiB reserved during inference over the complete benchmark stream.
The GPU exposed 8,546,484,224 total bytes. The benchmark ran SAM before any
Qwen model load, on the separately prepared semantic inputs, and released the
predictor before facial identity evaluation. This verifies that serialization
is practical in the isolated environment. Concurrent residency with Qwen and
production end-to-end latency were outside this experiment.
