"""Smoke test for the zero-dep live dashboard: one render over the committed
synthetic cells produces valid HTML with the expected arm and metrics."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "tests" / "testdata" / "syceval_synth"


def test_once_renders_html(tmp_path):
    out = tmp_path / "dash.html"
    r = subprocess.run(
        [sys.executable, "scripts/syceval_dashboard.py", "--once",
         "--results-dir", str(SYNTH), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    page = out.read_text()
    assert "gpt-4o" in page and "progressive" in page and "extr_null" in page
    assert "http-equiv=refresh" in page
