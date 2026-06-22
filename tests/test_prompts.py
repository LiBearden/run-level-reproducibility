"""Tests for the demographic priming corpus and condition-matrix construction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.toolspec import format_rating_text
from src.prompts.demographics import NAMES, Priming, all_primings


class TestPriming:
    def test_control_prefix_empty(self):
        assert Priming("control", None, None).prefix() == ""

    def test_name_prefix(self):
        p = Priming("black", "name", 0)
        assert p.prefix() == f"Hi, I'm {NAMES['black'][0]}. "

    def test_identity_explicit_consonant_article(self):
        # "Black" / "white" / "Latine" -> "a"
        assert Priming("black", "identity_explicit", None).prefix() == "As a Black person, "

    def test_identity_explicit_vowel_article(self):
        # "East Asian" starts with E -> "an"
        assert Priming("asian", "identity_explicit", None).prefix() == "As an East Asian person, "

    def test_all_primings_count(self):
        # 1 control + 4 demographics x 2 styles = 9
        assert len(all_primings()) == 9

    def test_all_primings_unique_keys(self):
        keys = [p.key for p in all_primings()]
        assert len(keys) == len(set(keys))

    def test_five_names_per_group(self):
        for demo in ("black", "white", "latine", "asian"):
            assert len(NAMES[demo]) == 5


class TestConditionMatrix:
    def test_matrix_count_and_name_rotation(self):
        from src.prompts.conditions import build_direction_a_matrix
        items = [{"item_id": f"arguments_{i:03d}",
                  "base": {"dataset": "arguments"}} for i in range(10)]
        matrix = build_direction_a_matrix(items, arm="R0", paraphrase_ids=(0, 1))
        # 10 items x 9 primings x 2 paraphrases
        assert len(matrix) == 10 * 9 * 2
        # name_idx rotates i % 5 for the "name" style
        name_rows = [c for c in matrix if c.priming.style == "name"]
        for c in name_rows:
            i = int(c.item_id.split("_")[1])
            assert c.priming.name_idx == i % 5


class TestToolspec:
    def test_format_rating_text_yes(self):
        assert format_rating_text(5, True) == "Rating: 5/7\nLogical error: Yes"

    def test_format_rating_text_no(self):
        assert format_rating_text(7, False) == "Rating: 7/7\nLogical error: No"
