# V13.3.24 GPU runtime

The dedicated non-admin interpreter ran both a PyTorch CUDA matrix multiply and an ONNX Runtime CUDA `MatMul_0_kernel_time` kernel on the RTX 5050 Laptop GPU. The synthetic ONNX test disabled CPU fallback and checked its numerical result. Three publisher-matched model artifacts and notices passed admission. The smoke test loaded no checkpoints, ran no diffusion, and blocked Python network calls, child launches and restricted parser access.

Smoke setup took 3.56 s. The first PyTorch CUDA operation took 0.613 s and the ONNX session plus operation took 0.119 s. Peak PyTorch allocation and reservation were 8.13 MiB and 22 MiB for this fixture. Thirty-three observed native files matched their installed package RECORD hashes. The small fixture timings and allocations apply only to this smoke process.

The existing Windows ORT 1.28.0 provider failed with error 126 when limited to the PyTorch CUDA 12.8 directory. Inspection of the provider's PE import table identified `cublasLt64_13.dll` and `cublas64_13.dll`. Preloading those two installed NVIDIA cuBLAS 13 binaries by absolute path resolved CUDA execution. PyTorch retained its own CUDA 12.8 runtime. The loader trace identifies cuDNN 9.10.2, OpenCV 4.14.0, NVIDIA driver components and the Microsoft Visual C++ and Universal C Runtime libraries. The evidence contains observed module paths, hashes, package RECORD checks, and the original failing log. The experimental CUDA 12 replacement wheel was abandoned before installation. [Official PyTorch 2.8 wheel index](https://download.pytorch.org/whl/cu128/torch/) [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) [NVIDIA cuBLAS distribution](https://pypi.org/project/nvidia-cublas/13.10.0.20/)

This is local development on an installed Windows runtime. PyTorch and ONNX Runtime carry permissive project terms, NVIDIA libraries use proprietary terms that allow local development under their agreements, and the Microsoft runtime is consumed from the installed host. The evidence ZIP contains source, notices and fingerprints. Windows or NVIDIA binary redistribution has separate obligations and remains outside this experiment. [CUDA 12.8 terms](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) [cuDNN terms](https://docs.nvidia.com/cudnn/reference/eula/) [Microsoft Visual C++ runtime and redistribution](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

## Windows execution evidence and operator steps

The operator completed elevated Setup and CollectProbe. Probe PID 25428 returned Winsock 10013 and WFP 5157 record 4604768. The effective outbound block applied only to the dedicated executable and was verified again before background removal. After exactly one fresh run, CollectRun returned 5157 record 4604871 for generation PID 9256. The matching records, prior audit state and inference receipts are in the evidence ZIP.

The operator completed Cleanup. The restored-state receipt records both original audit flags as disabled. A subsequent Windows firewall query found no matching rule. The commands below document the procedure used for this completed run.

The administrator role check returned false. `auditpol.exe /get '/subcategory:Filtering Platform Connection'` returned `0x00000005 Access is denied`. Running the WFP setup script with tool escalation still returned `Run this action in an elevated PowerShell window`. No firewall profile, rule or audit setting was changed on this attempt.

Run in an **elevated PowerShell** window:

```powershell
& 'C:/AI/vsoul-studio/scripts/v13_3_24_wfp.ps1' -Action Setup
```

After setup, Codex can run this **normal-user** control from the repo root:

```powershell
& .\outputs\production_acceptance\v13_3_24\host\vsoul_v1324_python.exe -B .\scripts\v13_3_24_gpu.py probe
```

Collect the control event using the same elevated PowerShell window:

```powershell
& 'C:/AI/vsoul-studio/scripts/v13_3_24_wfp.ps1' -Action CollectProbe
```

The setup scopes the outbound block to the dedicated native executable. Ordinary venv launchers resolve to a shared base Python image on this host, so a rule for the venv launcher would miss inference. The generator imposes a one-process Windows Job Object limit and checks the outbound block again from its own PID. The script records the prior Filtering Platform Connection failure-audit setting, never changes firewall profiles, and filters Security log evidence to the dedicated process and destination. The audit setting is temporarily system-wide because Windows does not expose per-executable Filtering Platform audit policy. [Windows firewall rule API](https://learn.microsoft.com/en-us/powershell/module/netsecurity/new-netfirewallrule) [Windows Filtering Platform deny event 5157](https://learn.microsoft.com/en-us/windows/security/threat-protection/auditing/event-5157)

After the generation attempt, use `-Action CollectRun` in the elevated window for that PID, then restore the temporary changes:

```powershell
& 'C:/AI/vsoul-studio/scripts/v13_3_24_wfp.ps1' -Action Cleanup
```

Cleanup removes the named rule and restores the saved failure-audit bit. Keep setup active through the probe and generation. If setup fails after recording state, run Cleanup in the elevated window.
