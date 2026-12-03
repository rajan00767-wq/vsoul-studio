"""Approve a public Qwen school-ID preview from the local operator machine."""

import argparse
import json
from pathlib import Path

import job_store
from api.school_id_review import approve_reviewed_job
from pipelines.qwen_studio_admission import require_studio_uniform_admission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("checklist", type=Path)
    parser.add_argument("reviewed_sha256")
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args()
    job = job_store.get_job(args.job_id) or {}
    if str(job.get("school_id_operator_review", "")).lower() not in {"true", "1"}:
        parser.error("The job is not a public school-uniform review candidate.")
    require_studio_uniform_admission()
    approve_reviewed_job(
        job_store, args.job_id, checklist=json.loads(args.checklist.read_bytes()),
        reviewed_sha256=args.reviewed_sha256, operator_approval=args.approve,
    )


if __name__ == "__main__":
    main()
