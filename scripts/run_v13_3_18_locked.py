"""Launch one V13.3.18 replay under the shared cross-worktree GPU lock."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("D", "E"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lock-module", type=Path,
                        default=Path("C:/AI/vsoul-perf/services/gpu_lock.py"))
    args = parser.parse_args()

    # The lock module comes from the performance checkout. Suppress .pyc writes.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("vsoul_shared_gpu_lock", args.lock_module)
    if spec is None or spec.loader is None:
        parser.error("The shared GPU lock module is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with module.require_gpu(f"v13_3_18_{args.phase}", timeout_s=180) as guard:
        if not guard.acquired:
            raise SystemExit("GPU lock was not acquired")
        usage = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=8,
        )
        memory, utilization = map(int, usage.strip().split(","))
        if memory >= 700 or utilization >= 8:
            raise SystemExit(f"Device remains active while holding the shared lock ({usage.strip()})")
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        if args.phase == "D":
            arguments = ["scripts/replay_v13_3_17_generation.py", str(args.root / "D"), "--conservative"]
            limit = 720
        else:
            arguments = ["scripts/replay_v13_3_18_native_boundary.py", str(args.root / "D"), str(args.root / "E")]
            limit = 180
        subprocess.run([sys.executable, *arguments], env=environment, check=True, timeout=limit)


if __name__ == "__main__":
    main()
