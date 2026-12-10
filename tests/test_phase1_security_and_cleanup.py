import os
from pathlib import Path


def test_cors_allows_localhost_and_rejects_untrusted_origin():
    main_src = Path("main.py").read_text(encoding="utf-8")
    assert 'allow_origins=["*"]' not in main_src
    assert "VSOUL_ALLOWED_ORIGINS" in main_src
    assert "http://localhost:8000" in main_src
    assert "http://127.0.0.1:8000" in main_src


def test_index_html_has_no_unsafe_innerhtml_or_private_review():
    html = Path("index.html").read_text(encoding="utf-8")
    assert 'id="private-review"' not in html
    assert "privateReview" not in html
    assert "act.innerHTML" not in html
    assert "row.innerHTML" not in html
