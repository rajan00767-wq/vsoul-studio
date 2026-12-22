# Restricted Qwen Uniform Swap qualification

## Status and release layers

**Internal execution remains blocked. Fresh Qwen calls: 0.** The historical public gate combines a runtime decision with qualification findings about yaw, pitch, and identity. Applying that gate to evidence-gathering generation creates a circular dependency. Public Uniform Swap still uses the existing release gate. The internal Redis job has a separate admission contract that can be satisfied without a new photograph, while still requiring verified local usage rights and an admitted qualification runtime.

| Layer | Decision |
| --- | --- |
| Exact artifacts and commercial use | Reused the seven matching weight records from V13.3.41. Source and release rights for every consumed runtime artifact still require binding to the complete local package. |
| Local qualification runtime | Held. No current admitted runtime record, verified browser/worker OS-denied cold start, or missing-artifact run of that deployed combination. |
| Internal photographic qualification | One checksum-bound, expiring operator authorization can be consumed once, after local runtime admission. No authorization was created or consumed in this work. |
| Controlled pilot | Unchanged. An internal candidate stays outside normal delivery and never promotes the pilot. |
| Production and redistribution | Held. Distribution approval and photographic acceptance are independent of the internal execution decision. |

The local operator queues an already admitted job with `python -m scripts.queue_qwen_uniform_qualification <uuid>`. The worker rereads the authorization and checks the runtime receipt, host, interpreter, browser/worker source digests, and source/reference hashes. It claims the authorization by exclusively creating a consumed marker. The worker scope uses a local directory under `scratch/uniform_qualification`, outside the app's static mounts, and ends in `qualification_review` with blank delivery paths. No website form field can request this experiment. The filesystem containing qualification approvals and artifacts is an operator trust boundary.

## Runtime evidence

The installed inventory records SHA-256 of 20 tokenizer, processor, scheduler and model-configuration files, versions and notice hashes for 18 directly reviewed installed distributions, and direct and delay imports for 133 Windows native binaries. The active processor tokenizer matches the previously pinned publisher LFS hash. The active 64-channel transformer configuration retains the V13.3.26 semantic comparison to the publisher and GGUF input shape. The remaining config hashes identify exact installed bytes. No companion checkpoint was enabled.

The tagged tokenizers 0.22.2 source publishes Apache-2.0 even though the installed wheel metadata and notice directory are incomplete. Its source license alone does not establish provenance and all bundled Rust/native notices for the exact installed extension. The wheel inventory records the actual on-disk notices where present. Package-level licenses, transitive native dependencies and redistribution obligations remain separate. The CUDA build in use is the existing PyTorch CUDA 12.8 build. NVIDIA's versioned agreement and redistributable component terms govern any bundled CUDA files. Static PE imports are inventory evidence. They do not establish the full dependency closure of a cold-loaded host, including dynamically loaded driver libraries, or grant redistribution rights.

- [Tokenizers 0.22.2 upstream license](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE)
- [bitsandbytes 0.50.1 upstream license](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.50.1/LICENSE)
- [NVIDIA CUDA 12.8 license and supplement](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html)

The elevated tool context reported a nonadministrator Windows token and active firewall profiles with default outbound action Allow. No firewall change or temporary removal of an admitted artifact took place. Python offline flags were enabled for the actual loopback smoke. They are distinct from OS-level egress denial. The historic dedicated-executable WFP evidence has a different scope. The current environment therefore cannot certify the OS-denied application cold start, required-artifact removal check, or complete absence of restricted loads during generation.

## Experimental conditioning and evidence capture

The internal preset takes the original portrait directly to an aspect-preserving 384×512 box without enlarging smaller inputs. Garment conditioning retains 192×256. Diffusion still uses 432×576, four steps, effective CFG 1.0, the prior GGUF and adapter, and the exact Mandarin prompt. Public defaults and backdrop, framing and DPI code paths are unchanged. The experiment disables encoder retry and records the actual wrapped prompt and processor tensor layout on a fresh encoder pass, with no use of the embeddings cache. The same private directory holds source pixels, exact encoder and diffusion conditioning PNGs, untouched VAE RGB, normalized foreground, school-ID preview, stage timing and memory samples.

A CPU wiring probe called the implemented input helper and installed local processor on cached evidence. It measured 349×512 and 192×256 prepared images, image grids `[1,36,24]` and `[1,18,14]`, 216 and 63 visual tokens, and a `[1116,1176]` pixel tensor. This confirms the new preparation and processor wiring on those files. It supplies no generated-face quality conclusion.

## Application and operator checks

Edge posted one actual public browser job to FastAPI. The real Redis worker returned `COMMERCIAL_RELEASE_BLOCKED`. A separate internal test job was rejected by the same worker because it had no local qualification directory or authorization. No image or timing from a generated run exists. Browser preview still hides the delivery control for unapproved candidates. The existing checklist and checksum operator approval now has a local CLI entry point gated on public release. Tests exercise preview exclusion from delivery/ZIP, checksum-bound approval, cancellation, and internal one-shot rejection. Field-verification of a real eligible preview and live approval remains blocked. The qualification route deliberately offers no customer-facing preview or approval for its private artifacts.

Evidence is under `outputs/production_acceptance/qwen_internal_qualification`. A live candidate, registered generated face crops and stage timing are still required. Any eventual single-candidate review would establish that candidate's photographic acceptability, with a controlled causal comparison requiring a matched baseline.

## Regression

The full suite finished with 779 passed, 134 failed, and 6 skipped. All 134 failing IDs matched the previous checkpoint. The focused suite passed 19 tests, including compilation of the generated encoder worker with the subprocess launch intercepted. The final host and application binding change passed all four qualification tests separately.
