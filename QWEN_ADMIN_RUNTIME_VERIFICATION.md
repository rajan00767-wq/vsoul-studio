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
