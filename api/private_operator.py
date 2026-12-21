"""Scoped, expiring operator authority for the private review workflow.

The photographic permit in scratch/uniform_qualification/<job>/authorization.json
grants exactly one inference and is consumed on use. It deliberately is not
reused here: a spent execution credential must not become a standing approval
credential. Review authority is a separate, separately-issued grant.

Distinct scopes, never implied by one another:

    execute  -- submit exactly one pre-authorized photographic inference
    view     -- read a private candidate's pixels
    approve  -- transition an eligible candidate to approved
    reject   -- record an explicit rejection with a reason
    download -- retrieve an already-approved private result
    semantic_resume -- consume reviewed masks for one saved decoder

A grant is a random 256-bit secret issued offline by the operator, stored as
a salted hash, bound to one job id and exactly one scope, with an expiry. Each
scope receives a distinct secret. It is presented as a bearer header. Nothing in an ordinary public
request can mint one: issuing writes a file only reachable from the local
filesystem, and the secret is never returned by any route.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from uuid import UUID

_ROOT = Path(__file__).resolve().parents[1]
_GRANTS = _ROOT / "scratch" / "uniform_qualification" / "operator_grants"

SCOPES = frozenset({"execute", "view", "approve", "reject", "download", "semantic_resume"})
ONE_SHOT_SCOPES = frozenset({"execute", "approve", "reject", "semantic_resume"})
DEFAULT_TTL_SECONDS = 1800
_MAX_TTL_SECONDS = 7200


class OperatorAuthorityError(Exception):
    """Authority is absent, malformed, expired, out of scope or replayed."""


def _canonical_job(job_id: str) -> str:
    """Reject anything that is not a canonical UUID.

    This is the path-traversal guard. Every private path is built from this
    return value, so '../../etc/passwd' or 'a/b' cannot reach the filesystem:
    UUID() rejects them before any path is joined.
    """
    try:
        canonical = str(UUID(str(job_id)))
    except (ValueError, AttributeError, TypeError) as error:
        raise OperatorAuthorityError("A canonical job identifier is required") from error
    if canonical != str(job_id):
        raise OperatorAuthorityError("A canonical job identifier is required")
    return canonical


def _grant_path(job_id: str, scope: str) -> Path:
    if scope not in SCOPES:
        raise OperatorAuthorityError("Unknown operator scope")
    path = _GRANTS / f"{_canonical_job(job_id)}.{scope}.json"
    # Belt and braces: the resolved path must still sit inside the grant
    # directory even if _GRANTS is itself a link.
    if path.resolve().parent != _GRANTS.resolve():
        raise OperatorAuthorityError("Invalid grant location")
    return path


def _digest(secret: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{secret}".encode()).hexdigest()


def issue_grant(job_id: str, scopes, *, operator: str,
                ttl_seconds: int = DEFAULT_TTL_SECONDS) -> str:
    """Mint one scoped grant for one job and return its secret once.

    Only a local caller can reach this; no HTTP route exposes it. The secret
    is returned here and never stored, so it cannot be recovered from disk.
    """
    job_id = _canonical_job(job_id)
    scopes = frozenset(scopes)
    if len(scopes) != 1 or not scopes <= SCOPES:
        raise OperatorAuthorityError(f"Issue exactly one scope per grant: {sorted(SCOPES)}")
    scope = next(iter(scopes))
    if not operator or not str(operator).strip():
        raise OperatorAuthorityError("An operator identity is required")
    if not isinstance(ttl_seconds, int) or not 0 < ttl_seconds <= _MAX_TTL_SECONDS:
        raise OperatorAuthorityError(f"TTL must be 1..{_MAX_TTL_SECONDS} seconds")

    secret = secrets.token_urlsafe(32)
    salt = secrets.token_hex(16)
    _GRANTS.mkdir(parents=True, exist_ok=True)
    record = {
        "job_id": job_id, "scopes": sorted(scopes), "operator": str(operator).strip(),
        "salt": salt, "secret_sha256": _digest(secret, salt),
        "issued_at": time.time(), "expires_at": time.time() + ttl_seconds,
        "used_scopes": [],
    }
    path = _grant_path(job_id, scope)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return secret


def _load(job_id: str, scope: str) -> dict:
    path = _grant_path(job_id, scope)
    if not path.is_file():
        raise OperatorAuthorityError("No operator authority for this job")
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError, TypeError) as error:
        raise OperatorAuthorityError("Operator authority record is unavailable") from error


def authorize(job_id: str, scope: str, presented: str | None) -> dict:
    """Verify a bearer secret for one job and one scope. Returns the grant.

    Cross-job access is impossible because the grant is looked up by the job
    being acted on: a secret minted for job A hashes against A's salt only,
    so presenting it on job B fails the comparison.
    """
    if scope not in SCOPES:
        raise OperatorAuthorityError("Unknown scope")
    if not presented or not isinstance(presented, str):
        raise OperatorAuthorityError("Operator authority is required")
    grant = _load(job_id, scope)
    if time.time() >= grant.get("expires_at", 0):
        raise OperatorAuthorityError("Operator authority has expired")
    if scope not in grant.get("scopes", ()):
        raise OperatorAuthorityError(f"Operator authority does not cover '{scope}'")
    if scope in ONE_SHOT_SCOPES and scope in grant.get("used_scopes", ()):
        raise OperatorAuthorityError(f"Operator authority for '{scope}' was already used")
    # Constant-time comparison: a timing oracle would let a secret be guessed
    # byte by byte.
    if not hmac.compare_digest(_digest(presented, grant["salt"]), grant["secret_sha256"]):
        raise OperatorAuthorityError("Operator authority is not valid for this job")
    return grant


def consume_once(job_id: str, scope: str, presented: str | None) -> dict:
    """Authorize a scope that may be exercised only once.

    Approval and rejection are terminal decisions. Replaying a captured
    approve request must not re-approve, and must not let a rejected job be
    flipped by resending an older capture.
    """
    path = _grant_path(job_id, scope)
    lock = path.with_suffix(".lock")
    deadline = time.monotonic() + 5
    while True:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise OperatorAuthorityError("Operator authority is busy; retry the decision once")
            time.sleep(0.01)
    try:
        grant = authorize(job_id, scope, presented)
        if scope in grant.get("used_scopes", ()):
            raise OperatorAuthorityError(f"Operator authority for '{scope}' was already used")
        grant["used_scopes"] = sorted({*grant.get("used_scopes", ()), scope})
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(grant, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return grant
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)


def revoke(job_id: str) -> bool:
    job_id = _canonical_job(job_id)
    removed = False
    for scope in SCOPES:
        path = _grant_path(job_id, scope)
        if path.is_file():
            os.remove(path)
            removed = True
    return removed


def private_candidate_path(job: dict, job_id: str) -> Path:
    """Resolve a candidate path from the job record, safely.

    The stored path is data, so it is treated as untrusted: it must resolve
    inside a directory the application writes candidates to, and must be a
    real file. Otherwise a tampered job record could read any file on disk.
    """
    _canonical_job(job_id)
    raw = job.get("diagnostic_path") or job.get("output_path")
    if not raw:
        raise OperatorAuthorityError("This job has no candidate photograph")
    path = Path(raw)
    if not path.is_absolute():
        path = _ROOT / path
    path = path.resolve()
    qualification_root = (_ROOT / "scratch" / "uniform_qualification").resolve()
    job_root = (qualification_root / _canonical_job(job_id)).resolve()
    review_root = (qualification_root / "review_candidates").resolve()
    job_bound = (path == job_root or job_root in path.parents
                 or (path.parent == review_root and path.name.startswith(f"{_canonical_job(job_id)}.")))
    if not job_bound:
        raise OperatorAuthorityError("The candidate is not bound to this job's private directory")
    if not path.is_file():
        raise OperatorAuthorityError("The candidate photograph is unavailable")
    return path
