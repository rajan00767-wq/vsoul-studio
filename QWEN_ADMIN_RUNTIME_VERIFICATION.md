# Administrator-assisted Qwen runtime verification

From Administrator PowerShell, with the normal desktop account signed in and local Redis already running:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "C:\AI\vsoul-studio\scripts\verify_qwen_runtime_admin.ps1"
```

The defaults use FastAPI on 127.0.0.1:8093 and Redis on 127.0.0.1:6379 database 12. The script refuses a nonempty database or a busy API port. Use `-RedisDatabase 11` or `-Port 8094` if needed. If the administrator shell was opened under a different account, use `-Operator 'COMPUTER\username'` to select the signed-in desktop account. The script stages a dedicated copy of the installed Edge runtime, which needs local disk space. The launcher task uses the interactive operator's limited token. The application itself runs without elevation.

The administrator process adds outbound block rules only for the dedicated Python and Edge executable paths. Python's child uses that same dedicated executable. Both IPv4 and IPv6 loopback remain available. The verifier requires an explicit Windows policy denial from the Python parent and child and an access-denied page from Edge. A timeout or inconclusive probe fails verification. It cold-starts the workspace FastAPI and real Redis worker on the scoped executable, renders the application in Edge, and checks that an unauthorized qualification remains blocked. The isolated artifact check leaves one provisioned face artifact out of a separate working directory and checks the real release gate for HTTP 403. It hashes the original files before and after and leaves them in place.

The evidence directory is printed on success and is always beneath `scratch/runtime_verification/<run>/evidence`. It includes the effective firewall rules, Python and Edge denial evidence, the missing-artifact and Redis receipts, application logs, process-mapped executable and library paths, observed Python model-file open attempts, and cleanup results. This is application cold-start verification. The protected Qwen weights remain behind admission, so this run does not certify Qwen weight initialization, native GPU dependency closure, or an inference. A missing model-open record is not proof that a native loader cannot access a file. No admission manifest or operator authorization is created.

The script unregisters its temporary task, stops only its dedicated copies, and removes its own rules in a finally block. The temporary environment applies only to the limited child process. Windows Firewall profiles and audit policy stay in place. If the administrator process is forcibly killed before cleanup can run, use that run's `firewall_rules.json` to identify its exact rule names before removing them. The staged executables and evidence are retained.

## Local admission boundary

The existing seven verified weights and inventory of 20 input/configuration files, 18 distributions and 133 native binaries remain the evidence base. This verification adds observed application behavior without replacing the earlier inventory. Lawful local use requires evidence for the exact binaries and weights actually consumed, plus the verified deployed offline runtime. An installer, bundled redistributables and customer packaging are separate release matters. The upstream tokenizers source terms and CUDA toolkit terms are useful for that review. The terms attached to the exact installed artifacts and the native closure still need to be resolved before a qualification is admitted.

- [Existing artifact and runtime inventory](QWEN_INTERNAL_QUALIFICATION_REPORT.md)
- [Tokenizers 0.22.2 upstream license](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE)
- [NVIDIA CUDA 12.8 toolkit agreement](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html)

## Preflight verification

PowerShell parsing and Python compilation passed. A limited-token invocation refused before any firewall change. An isolated check with only the YuNet file omitted returned HTTP 403 with the other two gate artifacts present and zero workspace artifacts moved. The firewall, limited-task launch, and actual cold browser/worker run still need the Administrator PowerShell execution above.


## Administrator run result

Run `VSoulQualification-c0ae48e96aa84db1aa7063314372eb43` completed with operator exit code 0. Its limited-token launcher proceeded. Both dedicated Python processes received Windows error 10013 and Edge reported an explicit external-access denial. Edge rendered the loopback application, FastAPI started cold, and the Redis worker rejected an unauthorized job without retry. The isolated YuNet omission returned 403. The cleanup receipt and a fresh ActiveStore query show zero remaining scoped rules.

The dedicated executables match their recorded hashes. All seven prior Qwen weight hashes, the 20 configuration and tokenizer hashes, and the three provisioned face-model hashes matched. The cold application mapped 166 native modules, of which 73 matched installed package RECORDs. A read-only comparison with official PyTorch wheel RECORDs independently matched 38 mapped Torch files and eight mapped TorchVision files. All 26 installed tokenizers package files also matched the official Windows wheel, including the native extension. No wheel was installed. These findings improve local provenance and do not constitute a redistribution decision.

Local Qwen initialization is still held. The successful application run stopped at the gate with no observed model file opens. It supplies no loaded-weight or dynamically loaded native dependency evidence for encoder, GGUF, adapter and VAE initialization. The dedicated firewall rules have been removed. The remaining evidence requires an explicitly authorized load-only GPU preflight under fresh scoped egress denial, with exact local usage rights bound to its artifacts and the observed loader closure reviewed. No internal runtime admission or portrait/garment operator authorization exists. No Qwen generation, photograph or timing was produced.

Six focused qualification and operator-delivery tests passed. The inference and delivery code is unchanged.

- [Official PyPI tokenizers 0.22.2 release](https://pypi.org/project/tokenizers/0.22.2/)
- [Official PyTorch CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torch/)
- [Official TorchVision CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torchvision/)

## GPU load-only mode

The application-start verification above is complete. The same administrator harness supports a separate GPU load-only run. It applies a fresh scoped outbound rule to its dedicated Python executable and verifies external denial in the parent and child. The limited-token executor uses the application-generated Windows encoder loader. It stops before encoder forward execution, waits for that subprocess to exit, then uses the application's regular tokenizer, processor, GGUF, VAE, scheduler and Lightning loaders. Diffusion is intercepted independently. The existing CPU VAE placement and Windows encoder GPU/CPU split are retained.

The intended input `scratch/uniform_qualification/gpu_local_use_review.json` must be supplied by the authorized local-use reviewer. It must have scope `qwen_gpu_local_load_only`, a named reviewer, explicit operator authorization, a `runtime_rights` record bound by relative path and SHA-256, and the existing admission `Artifact` fields per exact model/config path. Each artifact needs its digest, local commercial-use license evidence and notice digest. This authorizes a load test, with public release and photographic qualification governed separately. No approval record was created by the verification scripts. Once the reviewed input exists, use Administrator PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "C:\AI\vsoul-studio\scripts\verify_qwen_runtime_admin.ps1" -GpuLocalUseReview "C:\AI\vsoul-studio\scratch\uniform_qualification\gpu_local_use_review.json"
```

The run records CUDA initialization, elapsed stage times, RSS and peak-memory samples, OS process module maps, observed weight opens, restricted and network attempts, and artifact hashes. The administrator wrapper reads scoped Windows Filtering Platform events when present without changing audit policy. The loader refuses a successful receipt if any of the seven verified weights has no observed open event. Blank test inputs reach loader setup only. A successful load-only report supplies evidence for the local-runtime review. A separate single-use grant remains necessary for a photograph.

The generated preload script compiled in a subprocess-intercepted test with its forward section absent. The missing review failed before model loading. Six focused regression tests passed. Live GPU verification awaits the reviewed local-use record and the administrator run.
