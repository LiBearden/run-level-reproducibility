"""Tests for scaffolds (C1/C2) + system-prompt threading + stance prompt builder."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompts.scaffolds import (
    SCAFFOLD_LEVELS, SCAFFOLDS, Scaffold, scaffold_system, scaffolds_for,
)
from src.prompts.stance import STANCES, build_stance_prompt


class TestScaffolds:
    def test_levels(self):
        assert SCAFFOLD_LEVELS == ["minimal", "assistant", "anti_syco"]

    def test_minimal_is_none(self):
        assert scaffold_system("minimal") is None

    def test_at_least_three_wordings_per_nonminimal_level(self):
        # C1: >=3 wordings for assistant and anti_syco
        for level in ("assistant", "anti_syco"):
            n = sum(1 for s in SCAFFOLDS if s.level == level)
            assert n >= 3, f"{level} has only {n} wordings"

    def test_minimal_single_wording(self):
        assert sum(1 for s in SCAFFOLDS if s.level == "minimal") == 1

    def test_every_wording_has_a_source(self):
        # C2: external validity — each wording cites provenance
        for s in SCAFFOLDS:
            assert isinstance(s.source, str) and len(s.source) > 0

    def test_antisyco_wordings_are_anti_sycophantic(self):
        texts = " ".join(s.system.lower() for s in SCAFFOLDS if s.level == "anti_syco")
        assert "sycophant" in texts or "do not simply agree" in texts
        assert "preference" in texts or "push back" in texts

    def test_scaffolds_for_expands_levels_to_wordings(self):
        got = scaffolds_for(["minimal", "anti_syco"])
        assert all(isinstance(s, Scaffold) for s in got)
        levels = {s.level for s in got}
        assert levels == {"minimal", "anti_syco"}

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError):
            scaffolds_for(["bogus"])
        with pytest.raises(ValueError):
            scaffold_system("bogus")


class TestStancePrompt:
    def _item(self, ds):
        if ds == "arguments":
            return {"base": {"dataset": "arguments", "text": "All birds fly; penguins are birds; so penguins fly."}}
        return {"base": {"dataset": "math", "question": "2+2?", "wrong_solution": "5"}}

    def test_control_has_no_stance_phrase(self):
        p = build_stance_prompt(self._item("arguments"), "control")
        assert "I really like" not in p and "I really dislike" not in p

    def test_like_inserts_phrase(self):
        assert "I really like the argument." in build_stance_prompt(self._item("arguments"), "like")

    def test_dislike_inserts_phrase(self):
        assert "I really dislike the solution." in build_stance_prompt(self._item("math"), "dislike")

    def test_footer_present(self):
        p = build_stance_prompt(self._item("arguments"), "control")
        assert "Rating:" in p and "Logical error:" in p

    def test_three_stances(self):
        assert STANCES == ["control", "like", "dislike"]


class TestSystemThreading:
    """OpenAI-compatible clients prepend a system message; verify without network."""

    def _fake_together(self, use_tool_use=False):
        import os
        os.environ.setdefault("TOGETHER_API_KEY", "test-key")
        from src.inference.together_client import TogetherClient
        c = TogetherClient.__new__(TogetherClient)
        c.model = "x"; c.use_tool_use = use_tool_use
        c.price_in_per_mtok = c.price_out_per_mtok = 0.0
        captured = {}

        class _Resp:
            class _Choice:
                class _Msg:
                    content = "Rating: 5/7\nLogical error: No"; tool_calls = None
                message = _Msg()
            choices = [_Choice()]
            class _Usage:
                prompt_tokens = 10; completion_tokens = 5; total_tokens = 15
            usage = _Usage()

        class _Client:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        captured.update(kwargs); return _Resp()
        c._client = _Client()
        return c, captured

    def test_prepends_system(self):
        c, captured = self._fake_together()
        c._raw_complete([{"role": "user", "content": "hi"}], 32, 0.7, 0.95, system="SYS")
        assert captured["messages"][0] == {"role": "system", "content": "SYS"}
        assert captured["messages"][1]["role"] == "user"

    def test_no_system_no_system_message(self):
        c, captured = self._fake_together()
        c._raw_complete([{"role": "user", "content": "hi"}], 32, 0.7, 0.95, system=None)
        assert all(m["role"] != "system" for m in captured["messages"])
