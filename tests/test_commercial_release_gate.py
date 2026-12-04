from pathlib import Path

import pytest
from fastapi import HTTPException

from api import commercial_release


def test_public_release_remains_held_without_explicit_enable(monkeypatch):
    monkeypatch.delenv("VSOUL_PUBLIC_RELEASE_ENABLED", raising=False)
    with pytest.raises(HTTPException) as exc:
        commercial_release.require_model_workflow_release().send(None)
    assert exc.value.status_code == 403
    assert "COMMERCIAL_RELEASE_BLOCKED" in exc.value.detail


def test_public_release_enable_does_not_replace_artifact_clearance(monkeypatch):
    monkeypatch.setenv("VSOUL_PUBLIC_RELEASE_ENABLED", "1")
    monkeypatch.setattr(commercial_release, "_REQUIRED_OFFLINE_ARTIFACTS", (Path("missing-clearance"),))
    with pytest.raises(HTTPException) as exc:
        commercial_release.require_model_workflow_release().send(None)
    assert exc.value.status_code == 403
