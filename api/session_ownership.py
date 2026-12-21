"""Opaque, server-validated browser-session ownership for the normal
customer-facing Studio uniform-swap job-access endpoints.

Mirrors api/private_operator.py's salted-hash credential pattern (random
secret, salt, hashlib.sha256(f"{salt}:{secret}")) but solves a different
problem: that module grants an operator one-shot authority over a job they
already know the ID of; this binds a browser session to every normal
Studio job IT creates, so possession of a job_id alone is never enough.
Duplicated rather than imported -- different credential lifetime and
scope, and private_operator's digest helper is private to that module.

Design, chosen deliberately minimal (Session 36):
- The credential is an HttpOnly cookie, not a per-job token in
  localStorage: it survives reloads, JS (and so a stray XSS) can't read
  it, and with SameSite=Lax it is never attached to a cross-site
  state-changing request -- the CSRF protection this relies on, instead
  of a separate CSRF token.
- No central session registry. The cookie carries its own issued_at
  timestamp (plaintext, not a credential) so server-side expiry can be
  checked without one; only a salted hash of the token is ever stored,
  per job, never the raw token, never logged.
- Each job gets its own fresh salt even when it reuses the same session
  token, so two jobs owned by the same session never store matching hash
  values -- a job-store leak can't be used to correlate which jobs belong
  to the same browser.
- A job missing owner_session_hash/owner_session_salt entirely (an
  "ownerless" job -- any record that predates this change, or any job
  type this mechanism doesn't apply to) can never match any cookie: the
  falsy check in owns_job short-circuits before any comparison runs. That
  is what makes "existing ownerless jobs fail closed" true by
  construction, not a special case.
- Scope is deliberately narrow: only normal (non-pilot) uniform_swap
  jobs are covered (is_normal_studio_job). Enhance/Bulk/legacy-
  orchestrator jobs, and existing test fixtures that never set
  metadata.type, fall through require_ownership() untouched -- this is
  what keeps the change backward compatible with the 747-test baseline
  without editing a single existing test.
- Session 36 shipped the cookie as "{token}.{issued_at}", with issued_at
  as unsigned plaintext. The token itself can't be forged (ownership
  needs it to match a per-job salted hash, so a wrong token just fails
  everywhere), but issued_at alone wasn't bound to anything -- a holder
  of a genuine cookie could edit issued_at upward in their own browser
  and keep a copy of it valid past SESSION_MAX_AGE_SECONDS forever, which
  defeats the point of an expiry if that cookie is later stolen (XSS,
  a log, a shared machine). Session 37 adds an HMAC-SHA256 signature
  over "{token}.{issued_at}" so the two can't be separated or re-dated
  without the signing key: parse_session_cookie now rejects any cookie
  whose signature doesn't verify before it even looks at issued_at. The
  key is generated once per process (secrets.token_bytes(32)) and never
  persisted -- a restart invalidates every outstanding cookie, which is
  an acceptable cost given there is still no central session registry to
  store a persistent key in, consistent with this module's existing
  minimalism.
"""
import hashlib
import hmac
import json
import secrets
import time

COOKIE_NAME = "vsoul_session"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 3600  # 30 days

# Per-process signing key (Session 37). Binds token+issued_at together so
# neither can be edited independently in a presented cookie -- see module
# docstring. Not persisted: a server restart invalidates outstanding
# cookies, which is the accepted cost of having no session registry.
_SIGNING_KEY = secrets.token_bytes(32)


def hash_token(token: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{token}".encode()).hexdigest()


def _sign(token: str, issued_at: int) -> str:
    return hmac.new(_SIGNING_KEY, f"{token}.{issued_at}".encode(), hashlib.sha256).hexdigest()


def issue_cookie_value(token: str, issued_at: int) -> str:
    return f"{token}.{issued_at}.{_sign(token, issued_at)}"


def parse_session_cookie(cookie_value):
    """(token, issued_at) from a presented cookie, or None if missing,
    malformed, signature-invalid, or past SESSION_MAX_AGE_SECONDS. Never
    raises on untrusted input."""
    if not cookie_value or cookie_value.count(".") != 2:
        return None
    token, stamp, signature = cookie_value.split(".")
    if not token or not stamp.isdigit() or not signature:
        return None
    issued_at = int(stamp)
    if not hmac.compare_digest(_sign(token, issued_at), signature):
        return None
    if time.time() - issued_at > SESSION_MAX_AGE_SECONDS:
        return None
    return token, issued_at


def mint_or_reuse_token(existing_cookie_value):
    """(token, is_new). Reuses the presented cookie's token when it parses,
    verifies, and hasn't expired; mints a fresh secrets.token_urlsafe(32)
    otherwise."""
    parsed = parse_session_cookie(existing_cookie_value)
    if parsed is not None:
        return parsed[0], False
    return secrets.token_urlsafe(32), True


def job_metadata(job: dict) -> dict:
    metadata = job.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = {}
    return metadata if isinstance(metadata, dict) else {}


def is_normal_studio_job(job: dict) -> bool:
    return job_metadata(job).get("type") in ("uniform_swap", "local_enhance") and not job.get("private_qualification")


def owns_job(cookie_value, job: dict) -> bool:
    owner_hash = job.get("owner_session_hash")
    owner_salt = job.get("owner_session_salt")
    if not owner_hash or not owner_salt:
        return False
    parsed = parse_session_cookie(cookie_value)
    if parsed is None:
        return False
    token, _ = parsed
    return secrets.compare_digest(hash_token(token, owner_salt), owner_hash)


def require_ownership(cookie_value, job: dict) -> bool:
    """Single entry point every job-access endpoint should call. True means
    "allowed" -- either this job is out of this mechanism's scope (not a
    normal uniform_swap job), or the presented cookie owns it."""
    if not is_normal_studio_job(job):
        return True
    return owns_job(cookie_value, job)


def approved_sha256(job: dict):
    """The SHA-256 recorded at approval time by school_id_review.
    approve_reviewed_job, or None if the job was never approved. Reused,
    not recomputed, as the integrity record for delivery."""
    review = job.get("school_id_review") or {}
    if isinstance(review, str):
        try:
            review = json.loads(review)
        except ValueError:
            review = {}
    if not isinstance(review, dict):
        return None
    return review.get("candidate_sha256")

def visible_to(request, job):
    """Shared audience check for polling, lists, streams and exports."""
    if job.get("private_qualification") or job_metadata(job).get("type") == "qwen_uniform_internal_qualification":
        return False
    return require_ownership(request.cookies.get(COOKIE_NAME), job)


def public_status(job, job_id):
    hidden = {"owner_session_salt", "owner_session_hash", "input_path", "output_path",
              "output_jpg_path", "diagnostic_path", "school_id_review", "metadata"}
    result = {k: v for k, v in job.items() if not k.startswith("_") and k not in hidden}
    if job.get("status") == "done" and job.get("output_path"):
        result["result_url"] = f"/api/download/{job_id}"
    return result
