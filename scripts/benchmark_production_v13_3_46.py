"""Executable production GPU benchmark script for VSoul Studio (V13.3.46)."""

from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.request
import uuid


def _post_multipart(url: str, files: dict[str, pathlib.Path], fields: dict[str, str]) -> dict:
    b = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, path in files.items():
        parts.append(
            (
                f"--{b}\r\n"
                f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'
                f"Content-Type: image/png\r\n\r\n"
            ).encode()
            + path.read_bytes()
            + b"\r\n"
        )
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body = b"".join(parts) + f"--{b}--\r\n".encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())


def main() -> None:
    parser = argparse.ArgumentParser(description="VSoul Studio Production GPU Benchmark")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=["enhance", "uniform_swap"], default="enhance")
    parser.add_argument("--image", required=True, help="Path to authorized test photograph")
    parser.add_argument("--uniform", default=None, help="Path to uniform template (required for uniform_swap)")
    parser.add_argument("--bg-color", default="255,255,255")
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out-json", default="V13_3_46_END_TO_END_TIMINGS.json")
    args = parser.parse_args()

    img_p = pathlib.Path(args.image)
    results: list[dict] = []
    for i in range(args.runs):
        t0 = time.perf_counter()
        if args.mode == "uniform_swap":
            if not args.uniform:
                raise ValueError("--uniform is required for uniform_swap mode")
            resp = _post_multipart(
                f"{args.api_url}/api/qwen/uniform-swap",
                files={"file": img_p, "uniform_template": pathlib.Path(args.uniform)},
                fields={"bg_color": args.bg_color, "width": str(args.width), "height": str(args.height)},
            )
        else:
            resp = _post_multipart(f"{args.api_url}/api/upload", files={"file": img_p}, fields={})

        jid = resp["job_id"]
        while True:
            st = json.loads(urllib.request.urlopen(f"{args.api_url}/api/job/{jid}", timeout=5).read().decode())
            if st.get("status") in ("done", "failed", "needs_review"):
                elapsed = time.perf_counter() - t0
                results.append({"job_id": jid, "status": st.get("status"), "elapsed_s": round(elapsed, 2)})
                print(f"Run {i+1}/{args.runs} ({args.mode}): job={jid} status={st.get('status')} elapsed={elapsed:.2f}s")
                break
            time.sleep(1.0)

    pathlib.Path(args.out_json).write_text(json.dumps({"mode": args.mode, "runs": args.runs, "results": results}, indent=2))


if __name__ == "__main__":
    main()
