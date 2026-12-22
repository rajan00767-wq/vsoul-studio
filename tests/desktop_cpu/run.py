"""Run offline desktop checks without starting the GPU desktop or HTTP server."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_routes(home, main):
    # desk.py launches CUDA, Valkey and uvicorn at module level. Load only the
    # real ASGI routes, imports and validators, leaving startup entirely out.
    tree = ast.parse((home / "desk.py").read_text(encoding="utf8"))
    routes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module != "local_policy":
            routes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "lab" for t in node.targets
        ):
            routes.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in ("busy", "stop"):
            routes.append(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if ast.unparse(node.value).startswith(("lab.post(", "lab.get(")):
                routes.append(node)
    ctx = dict(main=main, home=home, host="127.0.0.1", port=18715,
               url="http://127.0.0.1:18715", os=os, hashlib=hashlib, Path=Path,
               io=io)
    exec(compile(ast.Module(routes, []), str(home / "desk.py"), "exec"), ctx)
    return ctx["lab"]


@contextlib.contextmanager
def broker(folder, home):
    import redis
    inventory = json.loads((home / "config/desktop_valkey.json").read_bytes())
    for name, digest in inventory["files"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Valkey file {name}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret = secrets.token_hex(32)
    url = f"redis://:{secret}@127.0.0.1:{port}/0"
    os.environ["VSOUL_VALKEY_URL"] = url
    (home / "test.conf").write_text(
        f'bind 127.0.0.1\nprotected-mode yes\nport {port}\nrequirepass {secret}\nsave ""\nappendonly no\n'
    )
    proc = subprocess.Popen([str(folder / "valkey-server.exe"), "test.conf"],
                            cwd=home, stdout=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        with redis.Redis.from_url(url, socket_timeout=1) as client:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("Test broker exited")
                try:
                    if client.ping() and client.dbsize() == 0:
                        break
                except redis.ConnectionError:
                    time.sleep(.05)
            else:
                raise RuntimeError("No isolated broker")
        yield
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def run():
    if not sys.flags.isolated or not sys.flags.no_site or not __debug__:
        raise SystemExit("Run with python -I -S -B tests/desktop_cpu/run.py")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=ROOT.parent)
    parser.add_argument("--replay", type=Path, help="Optional private workspace.zip")
    parser.add_argument("--adapters", type=Path, help="Optional provisioned desktop root")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    archive = args.replay.resolve(strict=True) if args.replay else None
    adapters = args.adapters.resolve(strict=True) if args.adapters else None
    for key in list(os.environ):
        if key.startswith("VSOUL_"):
            del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENCV_OPENCL_RUNTIME="disabled",
                      USE_HUB_KERNELS="NO", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      VSOUL_LOCAL_DESKTOP="1", VSOUL_CLIENT_POST_REVIEW="0")
    with tempfile.TemporaryDirectory(prefix="vsoul_cpu_") as temp, contextlib.chdir(temp):
        home = Path(temp)
        os.environ["HF_HOME"] = str(home / "offline")
        manifest = json.loads((ROOT / "local.json").read_bytes())
        for name in ["local.json", *manifest["sources"]]:
            (home / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, home / name)
        sys.path[:0] = [str(home), str(HERE), str(runtime / "clearance/site"),
                        str(runtime / "rc3/addon")]
        print('Loading isolated CPU dependencies')
        import torch
        from local_policy import verify_local
        verify_local()
        with (contextlib.ExitStack() as cleanup,
              patch.object(torch.cuda, "is_available", lambda: False),
              patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CUDA forbidden")) as cuda,
              broker(runtime / "rc2_full/broker", home)):
            cleanup.callback(logging.shutdown)
            print('Test broker ready')
            import main
            print('Loading desktop checks')
            import checks
            assert main._js.REDIS_URL == os.environ["VSOUL_VALKEY_URL"]
            checks.app = load_routes(home, main)
            checks.archive, checks.adapters = archive, adapters
            suite = unittest.defaultTestLoader.loadTestsFromModule(checks)
            if not suite.countTestCases():
                raise RuntimeError("No checks found")
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            cuda.assert_not_called()
            assert not torch.cuda.is_initialized()
            print("CUDA initialization calls: 0")
            return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(run())
