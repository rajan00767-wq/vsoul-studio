"""Shared WFP-backed startup for the dedicated V13.3.28 process."""

import json
import os
from pathlib import Path
import socket
import sys

import v13_3_24_gpu as base
from v13_3_24_matte import metadata_only_access

VERSION = {"1": "29", "30": "30", "32": "32", "33": "33", "34": "34", "35": "35",
           "36": "36", "37": "37", "38": "38", "39": "39", "40": "40",
           "41": "41"}.get(os.getenv("VSOUL_SCHOOL_ID_RUNTIME"), "28")
DEST = base.ACCEPT / f"v13_3_{VERSION}"
HOST = DEST / f"host/vsoul_v13{VERSION}_python.exe"
RULE = f"VSoul-V13-3-{VERSION}-Isolated-Host-Outbound"


def require_gpu_available(nvml, device):
    memory = nvml.nvmlDeviceGetMemoryInfo(device)
    competing = [p.pid for p in nvml.nvmlDeviceGetComputeRunningProcesses(device) if p.pid != os.getpid()]
    if competing or memory.free < 6656 * 2**20:
        raise RuntimeError(f"GPU unavailable: {memory.free // 2**20} MiB free, compute PIDs {competing}")


def enter(probe_only=False):
    state = json.loads((DEST / "wfp_temporary_state.json").read_bytes())
    if base.process_image() != HOST.resolve() or Path(state["program"]).resolve() != HOST.resolve() or state["rule"] != RULE:
        raise RuntimeError("Wrong isolated host or firewall scope")
    if not probe_only:
        control = json.loads((DEST / "control_probe.json").read_bytes())
        events = json.loads((DEST / "wfp_probe_events.json").read_bytes())
        if control["winsock_code"] != 10013 or not any(
            e["event_id"] == 5157 and int(e["process_id"]) == control["pid"]
            and e["application"].lower().endswith("\\" + HOST.name)
            and e["destination"] == base.PROBE_TARGET[0] and str(e["port"]) == "443"
            for e in events
        ):
            raise RuntimeError("Missing matching WFP control event")
    base.restrict_to_one_process()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(3)
        code = connection.connect_ex(base.PROBE_TARGET)
    if code != 10013:
        raise RuntimeError(f"The dedicated host did not return Winsock denial 10013: {code}")
    receipt = {"pid": os.getpid(), "process_image": str(HOST.resolve()), "target": list(base.PROBE_TARGET),
               "winsock_code": code}
    base.write_json(DEST / "os_probe.json", receipt)
    if probe_only:
        base.write_json(DEST / "control_probe.json", receipt)
        return

    def audit(event, args):
        # PEFT enumerates distribution entry-point text; parser code stays blocked.
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            entry_points = base.SITE.resolve() / "fashn_human_parser-0.1.1.dist-info/entry_points.txt"
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if path.name == "entry_points.txt" and not args[2] & write_flags and path.resolve() == entry_points:
                return
        if not metadata_only_access(event, args, base.SITE):
            base.audit_guard(event, args)

    sys.addaudithook(audit)
