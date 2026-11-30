"""Dedicated Windows GPU smoke test and single-image FASHN runner."""

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import platform
import socket
import sys
from threading import Event, Thread
from time import perf_counter

from audit_v13_3_23_runtime import WEIGHTS, fingerprint
from commercial_model_admission import Artifact, admit_fashn_package, checked_file, offline_environment
from v13_3_23_minimal import restricted_access

ROOT = Path(__file__).resolve().parents[1]
ACCEPT = ROOT / "outputs/production_acceptance"
EVIDENCE = ACCEPT / "v13_3_24"
EXECUTABLE = EVIDENCE / "host/vsoul_v1324_python.exe"
FORK = ACCEPT / "v13_3_22/isolated_fork"
SITE = ACCEPT / "v13_3_20_lab/runtime/Lib/site-packages"
WEIGHT_ROOT = EVIDENCE / "weights"
SOURCE = ACCEPT / "v13_3_19/source.png"
GARMENT = ACCEPT / "v13_3_17/A/02_target_uniform.png"
PROBE_TARGET = ("1.1.1.1", 443)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def process_image():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    full = ctypes.create_unicode_buffer(32768)
    if not kernel.GetModuleFileNameW(None, full, len(full)):
        raise ctypes.WinError(ctypes.get_last_error())
    return Path(full.value).resolve()


def native_modules():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetModuleFileNameW.argtypes = (wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD)
    psapi.EnumProcessModules.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    )
    process = kernel.GetCurrentProcess()
    modules = (wintypes.HMODULE * 2048)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcessModules(process, modules, ctypes.sizeof(modules), ctypes.byref(needed)):
        raise ctypes.WinError(ctypes.get_last_error())
    if needed.value > ctypes.sizeof(modules):
        raise RuntimeError("Native module list exceeds the capture buffer")
    results = []
    for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        path = ctypes.create_unicode_buffer(32768)
        if not kernel.GetModuleFileNameW(wintypes.HMODULE(module), path, len(path)):
            raise ctypes.WinError(ctypes.get_last_error())
        file = Path(path.value)
        results.append(str(file))
    return sorted(results, key=str.lower)


def audit_guard(event, args):
    restricted_access(event, args)
    if event in {"subprocess.Popen", "os.system", "os.spawn", "os.startfile"}:
        raise RuntimeError(f"Child launch denied: {event}")


def load_reviewed():
    manifest = json.loads((EVIDENCE / "checkpoint_admission.json").read_bytes())
    records = {name: Artifact(**entry) for name, entry in manifest["artifacts"].items()}
    if set(records) != set(WEIGHTS):
        raise RuntimeError("Unexpected checkpoint inventory")
    for name, (path, digest) in WEIGHTS.items():
        if (records[name].path, records[name].sha256) != (path, digest):
            raise RuntimeError(f"Publisher checkpoint lock mismatch: {name}")
    admit_fashn_package(WEIGHT_ROOT, records)
    return records


def restrict_to_one_process():
    """Apply a Windows job active-process limit before honoring the scoped rule."""
    class Limits(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
            ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    handle = kernel.CreateJobObjectW(None, None)
    limits = Limits(flags=0x8, active_processes=1)  # JOB_OBJECT_LIMIT_ACTIVE_PROCESS
    if not handle or not kernel.SetInformationJobObject(handle, 2, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    # A native handle remains open until the interpreter exits.
    return handle


def os_probe():
    if process_image() != EXECUTABLE.resolve():
        raise RuntimeError("The OS firewall must target the dedicated native executable")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(3)
        try:
            code = connection.connect_ex(PROBE_TARGET)
        except TimeoutError:
            code = 10060
    report = {"pid": os.getpid(), "process_image": str(process_image()),
              "target": list(PROBE_TARGET), "winsock_code": code}
    write_json(EVIDENCE / "os_probe.json", report)
    if code != 10013:
        raise RuntimeError(f"Expected explicit Winsock access denial (10013), observed {code}")


def gpu_runtime():
    os.environ.update(offline_environment())
    os.environ["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    dll_dir = SITE / "torch/lib"
    handle = os.add_dll_directory(str(dll_dir))
    # Supply platform information from Windows APIs without launching cmd.exe.
    version = sys.getwindowsversion()
    native_version = f"{version.major}.{version.minor}.{version.build}"
    platform._uname_cache = platform.uname_result(
        "Windows", socket.gethostname(), str(version.major), native_version, os.environ["PROCESSOR_ARCHITECTURE"],
    )
    import torch
    import onnxruntime as ort

    if not torch.cuda.is_available() or torch.version.cuda != "12.8":
        raise RuntimeError("Expected the reviewed CUDA 12.8 PyTorch runtime")
    # ORT 1.28's provider imports cuBLAS 13 explicitly. Keep its two
    # companion binaries separate from PyTorch's CUDA 12.8 runtime.
    if ort.__version__ != "1.28.0":
        raise RuntimeError("Expected the reviewed Windows ORT 1.28 provider")
    ort_blas = SITE / "nvidia/cu13/bin/x86_64"
    for name in ("cublasLt64_13.dll", "cublas64_13.dll"):
        ctypes.WinDLL(str(ort_blas / name))
    return torch, ort, handle


def smoke():
    reviewed = load_reviewed()
    start = perf_counter()
    torch, ort, dll_directory = gpu_runtime()
    import cv2
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    torch.cuda.reset_peak_memory_stats()
    setup_seconds = perf_counter() - start
    start = perf_counter()
    tensors = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
    values = tensors @ tensors
    torch.cuda.synchronize()
    torch_seconds = perf_counter() - start
    np.testing.assert_allclose(values.cpu().numpy(), [[7., 10.], [15., 22.]])
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 2]) for name in ("a", "b")]
    result = helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 2])
    graph = helper.make_graph([helper.make_node("MatMul", ["a", "b"], ["c"])], "cuda_smoke", inputs, [result])
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(EVIDENCE / "ort_cuda")
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    start = perf_counter()
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CUDAExecutionProvider"])
    matrix = tensors.cpu().numpy()
    np.testing.assert_allclose(session.run(None, {"a": matrix, "b": matrix})[0], values.cpu().numpy())
    ort_seconds = perf_counter() - start
    trace_file = Path(session.end_profiling())
    events = json.loads(trace_file.read_bytes())
    executed = [node for node in events if node.get("args", {}).get("provider") == "CUDAExecutionProvider"]
    if session.get_providers()[0] != "CUDAExecutionProvider" or not executed:
        raise RuntimeError("ONNX CUDA execution was not observed")
    files = native_modules()
    relevant = [
        Path(path) for path in files
        if Path(path).name.lower().startswith(("torch", "c10", "cuda", "cublas", "cudnn", "cufft", "curand",
                                              "cusparse", "nv", "onnxruntime", "cv2", "vcruntime", "msvcp", "ucrtbase"))
    ]
    report = {"native_process": str(process_image()), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "onnxruntime": ort.__version__, "opencv": cv2.__version__, "cuda": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(), "providers": session.get_providers(),
              "cuda_nodes": [node["name"] for node in executed],
              "setup_seconds": setup_seconds, "torch_op_seconds": torch_seconds,
              "ort_session_and_op_seconds": ort_seconds,
              "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "admitted_checkpoints": {name: record.sha256 for name, record in reviewed.items()},
              "loaded_checkpoints": [], "restricted_parser_imported": False, "pid": os.getpid(),
              "smoke_native_modules": files, "relevant_module_hashes": {str(p): fingerprint(p) for p in relevant}}
    write_json(EVIDENCE / "gpu_smoke.json", report)
    dll_directory.close()


def pose_diagnostics():
    load_reviewed()
    torch, _, dll_directory = gpu_runtime()
    sys.path.insert(0, str(FORK / "src"))
    from fashn_vton.dwpose.wholebody import Wholebody
    from v13_3_23_geometry import line_angle
    from v13_3_23_minimal import read_bgr
    import numpy as np

    try:
        pose = Wholebody(str(WEIGHT_ROOT / "dwpose"), device="cuda:0")
        providers = [session.get_providers() for session in (pose.session_det, pose.session_pose)]
        if any(p[0] != "CUDAExecutionProvider" for p in providers):
            raise RuntimeError("DWPose CUDA provider unavailable")
        reports = {}
        for name, path in (("authorized_source", SOURCE), ("archived_f0", ACCEPT / "v13_3_20/raw/fashn_cold_raw.png")):
            image = read_bgr(path)
            start = perf_counter()
            coordinates, scores = pose(image)
            torch.cuda.synchronize()
            row = {"people": len(coordinates), "seconds": perf_counter() - start,
                   "shoulder_tilt_degrees": None, "yaw": None, "pitch": None, "gaze": None}
            if len(coordinates) == 1:
                points = coordinates[0]
                inside = ((points >= 0) & (points < image.shape[1::-1])).all(axis=1)
                visible = inside & (scores[0] > .3)
                row["facial_keypoints_supported"] = int(np.count_nonzero(visible[24:92]))
                row["shoulder_confidences"] = [float(scores[0][2]), float(scores[0][5])]
                if visible[2] and visible[5]:
                    row["shoulder_tilt_degrees"] = line_angle(points[[2, 5]])
            reports[name] = row
        write_json(EVIDENCE / "dwpose_diagnostics.json", {
            "views": reports, "providers": providers,
            "limits": "2D coordinates and detector confidences. Review required for yaw, pitch and gaze.",
        })
    finally:
        dll_directory.close()


def save_comparisons(archived, fresh, archived_face):
    from PIL import Image

    directory = EVIDENCE / "fresh_comparisons"
    directory.mkdir(exist_ok=False)
    width, height = fresh.size
    regions = {"full": (0, 0, width, height)}
    if archived_face.status == "observed":
        x, y, w, h = map(float, archived_face.box)
        regions.update({
            "face": (x, y, x+w, y+h),
            "hair": (x-.4*w, y-.5*h, x+1.4*w, y+1.3*h),
            "neck": (x-.1*w, y+.85*h, x+1.1*w, y+1.55*h),
            "collar": (x-.65*w, y+1.0*h, x+1.65*w, y+2.10*h),
            "placket": (x+.1*w, y+1.50*h, x+.9*w, y+2.55*h),
            "checked_uniform": (x-.7*w, y+1.70*h, x+1.7*w, y+2.65*h),
        })
    for name, (x0, y0, x1, y1) in regions.items():
        crop = (max(0, round(x0)), max(0, round(y0)), min(width, round(x1)), min(height, round(y1)))
        crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
        if min(crop_width, crop_height) <= 0:
            continue
        scale = 1 if name == "full" else 2
        panel = Image.new("RGB", (2 * scale * crop_width, scale * crop_height))
        for index, photo in enumerate((archived, fresh)):
            region = photo.crop(crop).resize((crop_width * scale, crop_height * scale), Image.Resampling.LANCZOS)
            panel.paste(region, (index * crop_width * scale, 0))
        panel.save(directory / f"{name}_archive_left_fresh_right.png")


def generate():
    restrict_to_one_process()
    if not (EVIDENCE / "gpu_smoke.json").is_file() or not (EVIDENCE / "dwpose_diagnostics.json").is_file():
        raise RuntimeError("Complete and review the dedicated smoke and DWPose diagnostics before generation")
    # An ordinary-user smoke run does not substitute for an administrator-observed WFP block.
    network_record = EVIDENCE / "wfp_probe_events.json"
    if not network_record.is_file() or not (EVIDENCE / "wfp_temporary_state.json").is_file():
        raise RuntimeError("Missing WFP probe evidence. Run the scoped administrator setup and CollectProbe.")
    evidence = json.loads(network_record.read_bytes())
    if not isinstance(evidence, list):
        evidence = [evidence]
    probe = json.loads((EVIDENCE / "os_probe.json").read_bytes())
    if probe["winsock_code"] != 10013 or not any(
        str(event["process_id"]) == str(probe["pid"]) and event["event_id"] == 5157
        and event["application"].lower().endswith("\\vsoul_v1324_python.exe")
        and event["destination"] == PROBE_TARGET[0] and str(event["port"]) == str(PROBE_TARGET[1])
        for event in evidence
    ):
        raise RuntimeError("No matching WFP 5157 event for the dedicated host probe")
    os_probe()
    sys.addaudithook(audit_guard)
    reviewed = load_reviewed()
    source_hash = "2cfe1a0b0bb43cdafdfd7e4ed0ce204b8a54fe27db5b5da3b8d4a08bbb2a2d99"
    garment_hash = "f15d4a4b48da2b67c14c9e54bfe7098601e2e244bdd0d9cad39901cbced783e9"
    for file, expected in ((SOURCE, source_hash), (GARMENT, garment_hash)):
        checked_file(ACCEPT, file.relative_to(ACCEPT).as_posix(), expected)
    pinned_fork = json.loads((FORK / "build_manifest.json").read_bytes())
    for name, digest in pinned_fork["sha256"].items():
        checked_file(FORK, name, digest)
    torch, _, dll_directory = gpu_runtime()
    sys.path.insert(0, str(FORK / "src"))
    from fashn_vton import TryOnPipeline
    from PIL import Image
    import pynvml

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    if pynvml.nvmlDeviceGetMemoryInfo(gpu).used > 700 * 2**20:
        raise RuntimeError("GPU is occupied. No generation attempted.")
    peak = [0]
    stopped = Event()

    def monitor():
        while not stopped.is_set():
            peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
            stopped.wait(.15)

    spans = {}

    def timed(name, function, *args, **kwargs):
        start = perf_counter()
        result = function(*args, **kwargs)
        torch.cuda.synchronize()
        spans[name] = perf_counter() - start
        return result

    torch.cuda.reset_peak_memory_stats()
    watcher = Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        pipe = timed("load", TryOnPipeline, weights_dir=str(WEIGHT_ROOT), device="cuda", reviewed=reviewed)
        dwpose, sample = pipe.pose_model, pipe._sample
        sessions = [dwpose.pose_estimation.session_det, dwpose.pose_estimation.session_pose]
        if any(session.get_providers()[0] != "CUDAExecutionProvider" for session in sessions):
            raise RuntimeError("FASHN pose sessions must use the CUDA provider")
        pipe.pose_model = lambda *a, **k: timed("pose", dwpose, *a, **k)
        pipe._sample = lambda *a, **k: timed("denoise", sample, *a, **k)
        with Image.open(SOURCE) as image:
            person = image.convert("RGB")
        with Image.open(GARMENT) as image:
            garment = image.convert("RGB")
        with (EVIDENCE / "fresh_generation_claim.json").open("x", encoding="utf-8") as claim:
            json.dump({"pid": os.getpid(), "seed": 42, "steps": 30}, claim)
        result = timed("tryon", pipe, person, garment, category="tops", garment_photo_type="flat-lay",
                       segmentation_free=True, seed=42, num_timesteps=30, guidance_scale=1.5).images[0]
        if result.size != (576, 737):
            raise RuntimeError(f"Unexpected F0 geometry: {result.size}")
        result.save(EVIDENCE / "fresh_raw.png")
        with Image.open(ACCEPT / "v13_3_20/raw/fashn_cold_raw.png") as reference:
            import numpy as np

            archived = reference.convert("RGB")
            delta = np.abs(np.asarray(result).astype(np.int16) - np.asarray(archived).astype(np.int16))
        from v13_3_23_face import FaceProvider
        from v13_3_23_minimal import read_bgr

        cpu_face = ACCEPT / "v13_3_23"
        face_entries = json.loads((cpu_face / "face_admission_manifest.json").read_bytes())["artifacts"]
        face_provider = FaceProvider(cpu_face / "provisioned", {k: Artifact(**v) for k, v in face_entries.items()})
        source_face = face_provider.inspect(read_bgr(SOURCE, source_hash))
        output_face = face_provider.inspect(np.asarray(result)[..., ::-1].copy())
        archived_face = face_provider.inspect(np.asarray(archived)[..., ::-1].copy(), embed=False)
        save_comparisons(archived, result, archived_face)
        write_json(EVIDENCE / "fresh_fashn_metrics.json", {
            "output_size": result.size, "mean_absolute_rgb_delta": float(delta.mean()),
            "fraction_pixels_changed": float((delta != 0).any(axis=-1).mean()),
            "output_sha256": fingerprint(EVIDENCE / "fresh_raw.png")["sha256"],
            "sface_cosine_diagnostic": face_provider.similarity(source_face, output_face),
            "identity_acceptance": "unqualified",
            "seconds": spans, "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "peak_device_sample_mib": peak[0] / 2**20, "process_id": os.getpid(),
            "checkpoint_sha256": {name: item.sha256 for name, item in reviewed.items()},
            "native_modules": native_modules(),
        })
    finally:
        stopped.set()
        watcher.join()
        pynvml.nvmlShutdown()
        dll_directory.close()


def matte_exports():
    fresh = EVIDENCE / "fresh_raw.png"
    receipt = EVIDENCE / "fresh_fashn_metrics.json"
    if not fresh.is_file() or not receipt.is_file():
        raise RuntimeError("Matte export requires the fresh admitted FASHN photograph")
    wfp_path = EVIDENCE / "wfp_generation_events.json"
    if not wfp_path.is_file() or not (EVIDENCE / "wfp_temporary_state.json").is_file():
        raise RuntimeError("Collect the generation process's WFP evidence before matte export")
    metrics = json.loads(receipt.read_bytes())
    events = json.loads(wfp_path.read_bytes())
    if not isinstance(events, list):
        events = [events]
    if not any(e["event_id"] == 5157 and int(e["process_id"]) == metrics["process_id"]
               and e["application"].lower().endswith("\\vsoul_v1324_python.exe")
               and e["destination"] == PROBE_TARGET[0] and str(e["port"]) == str(PROBE_TARGET[1])
               for e in events):
        raise RuntimeError("Generation WFP record does not match the fresh photograph's process")
    checked_file(EVIDENCE, fresh.name, metrics["output_sha256"])
    from commercial_model_admission import admit
    from v13_3_24_matte import ARTIFACTS, LocalMatte, export_white
    from v13_3_23_face import FaceProvider

    offline_manifest = EVIDENCE / "birefnet_admission.json"
    if not offline_manifest.is_file():
        raise RuntimeError("BiRefNet native and Python runtime admission is pending")
    entries = json.loads(offline_manifest.read_bytes())["artifacts"]
    trials = {k: Artifact(**v) for k, v in entries.items()}
    local = EVIDENCE / "birefnet_package"
    admit(local, tuple(ARTIFACTS), trials)
    restrict_to_one_process()
    os.environ.update(offline_environment())
    torch, _, dll_directory = gpu_runtime()
    try:
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        matting = LocalMatte(local, trials, torch.device("cuda"))
        cpu_face = ACCEPT / "v13_3_23"
        faces = json.loads((cpu_face / "face_admission_manifest.json").read_bytes())["artifacts"]
        provider = FaceProvider(cpu_face / "provisioned", {k: Artifact(**v) for k, v in faces.items()})
        output = export_white(SOURCE, fresh, EVIDENCE, provider, matting)
        torch.cuda.synchronize()
        output.update(elapsed_seconds=perf_counter() - started,
                      cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        write_json(EVIDENCE / "passport_metrics.json", output)
    finally:
        dll_directory.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pose", "probe", "generate", "matte"))
    mode = parser.parse_args().mode
    if process_image() != EXECUTABLE.resolve():
        raise RuntimeError("Use the isolated native Windows host executable")
    if mode == "smoke":
        sys.addaudithook(audit_guard)
        smoke()
    elif mode == "pose":
        sys.addaudithook(audit_guard)
        pose_diagnostics()
    elif mode == "probe":
        os_probe()
    elif mode == "generate":
        generate()
    else:
        from v13_3_24_matte import metadata_only_access

        def matte_audit(event, args):
            if not metadata_only_access(event, args, SITE):
                audit_guard(event, args)

        sys.addaudithook(matte_audit)
        matte_exports()


if __name__ == "__main__":
    main()
