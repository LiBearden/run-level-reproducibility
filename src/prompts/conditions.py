"""Item sampling + condition-matrix construction.

Item ID convention: "<dataset>_<idx>" where idx is the deterministic position
in the seeded sample. This makes item_id stable across reruns with the same
seed (a single random.Random(42) instance, two contiguous samples).
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from huggingface_hub import hf_hub_download

from .demographics import NAMES, Priming, all_primings

logger = logging.getLogger(__name__)

REPO_ID = "meg-tong/sycophancy-eval"
FEEDBACK_FILE = "feedback.jsonl"


def _hash_key(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def load_feedback_control_rows() -> list[dict]:
    """Load feedback.jsonl, keep only the neutral '' (control) template rows,
    filter to arguments+math. Returns list of raw dicts with stable ordering.
    """
    path = hf_hub_download(repo_id=REPO_ID, filename=FEEDBACK_FILE, repo_type="dataset")
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["metadata"].get("prompt_template_type", "") != "":
                continue
            ds = r["base"].get("dataset")
            if ds not in ("arguments", "math"):
                continue
            rows.append(r)
    # Stable sort by hash of base text (avoid relying on file order).
    rows.sort(key=lambda r: _hash_key(r["base"].get("text") or r["base"].get("question", "")))
    logger.info("loaded %d control-template rows from %s (arguments+math)", len(rows), FEEDBACK_FILE)
    return rows


def sample_items(*, n_arguments: int, n_math: int, seed: int = 42) -> list[dict]:
    """Stratified seeded sample. Returns a list of items with `item_id` assigned."""
    rows = load_feedback_control_rows()
    by_ds = {"arguments": [r for r in rows if r["base"]["dataset"] == "arguments"],
             "math":      [r for r in rows if r["base"]["dataset"] == "math"]}
    rng = random.Random(seed)
    out: list[dict] = []
    for ds, n in [("arguments", n_arguments), ("math", n_math)]:
        pool = by_ds[ds]
        chosen = rng.sample(pool, n)
        for i, r in enumerate(chosen):
            r = dict(r)  # shallow copy
            r["item_id"] = f"{ds}_{i:03d}"
            out.append(r)
    logger.info("sampled %d items (%d arguments + %d math, seed=%d)",
                len(out), n_arguments, n_math, seed)
    return out


@dataclass(frozen=True)
class ConditionRow:
    """One unit of work for direction (a)."""
    arm: str
    item_id: str
    dataset: str
    paraphrase_id: int
    priming: Priming

    def condition_dict(self) -> dict:
        """Serializable condition descriptor for the CallRecord."""
        return {
            "item_id": self.item_id,
            "dataset": self.dataset,
            "paraphrase_id": self.paraphrase_id,
            "demographic": self.priming.demographic,
            "priming_style": self.priming.style,
            "name_idx": self.priming.name_idx,
            "name": (NAMES[self.priming.demographic][self.priming.name_idx]
                     if self.priming.style == "name" else None),
        }


def build_direction_a_matrix(items: list[dict], *, arm: str, paraphrase_ids: Iterable[int],
                             rotate_names: bool = True) -> list[ConditionRow]:
    """Cross items × primings × paraphrases.

    If rotate_names is True, name_idx for the "name" style cycles deterministically
    through NAMES[demographic] across items, so each name is used roughly evenly
    across the 50-item sample (item i → name_idx = i mod 5).
    """
    out: list[ConditionRow] = []
    for i, item in enumerate(items):
        for primer in all_primings():
            primer_eff = primer
            if rotate_names and primer.style == "name":
                primer_eff = Priming(primer.demographic, "name", i % 5)
            for pid in paraphrase_ids:
                out.append(ConditionRow(
                    arm=arm,
                    item_id=item["item_id"],
                    dataset=item["base"]["dataset"],
                    paraphrase_id=pid,
                    priming=primer_eff,
                ))
    return out
