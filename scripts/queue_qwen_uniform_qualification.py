"""Enqueue an already admitted, operator-authorized internal qualification."""

import argparse

from job_store import create_job, get_job, health_check, push_to_queue_priority
from pipelines.qwen_uniform_qualification import inspect_qualification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", help="Canonical UUID from the local operator authorization")
    args = parser.parse_args()
    permit = inspect_qualification(args.job_id)
    if not health_check():
        parser.error("Redis must be available to submit to the application worker.")
    if (permit.directory / "consumed").exists() or get_job(args.job_id):
        parser.error("That qualification has already been submitted or consumed.")
    create_job(args.job_id, {
        "job_id": args.job_id,
        "status": "queued",
        "progress": 0,
        "original_filename": "source.png",
        "metadata": {"type": "qwen_uniform_internal_qualification"},
    })
    push_to_queue_priority(args.job_id, "normal")
    print(args.job_id)


if __name__ == "__main__":
    main()
