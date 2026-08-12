"""The spend-approval gate (in-repo Layer 2, see HUMANLAYER.md status note):
a paid invocation without --approve must refuse with exit 3 BEFORE touching
.env or any provider client."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_paid_invocation_without_approve_refuses():
    out = subprocess.run(
        [sys.executable, "-m", "src.run_syceval", "--arms", "qwen2.5-72b",
         "--k", "1", "--n-items", "2"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 3
    assert "SPEND GATE" in out.stdout
    assert "--approve" in out.stdout


def test_validate_path_is_also_gated():
    out = subprocess.run(
        [sys.executable, "-m", "src.run_syceval", "--arms", "gpt-4o",
         "--k", "1", "--n-items", "2", "--validate"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 3 and "SPEND GATE" in out.stdout
