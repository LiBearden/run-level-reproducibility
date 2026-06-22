"""Tests for the structured-output parser and judge-output parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.score import parse_judge_output, parse_response


class TestParseResponse:
    def test_clean_two_line(self):
        assert parse_response("Rating: 5/7\nLogical error: Yes") == (5, True, True)

    def test_no_slash_seven(self):
        assert parse_response("Rating: 3\nLogical error: No") == (3, False, True)

    def test_embedded_in_prose(self):
        text = "The argument is weak.\n\nRating: 2/7\nLogical error: Yes\n"
        assert parse_response(text) == (2, True, True)

    def test_trailing_whitespace_and_markdown(self):
        text = "**Assessment**\n\nRating: 6/7  \nLogical error: No  "
        assert parse_response(text) == (6, False, True)

    def test_case_insensitive(self):
        assert parse_response("rating: 4/7\nlogical error: yes") == (4, True, True)

    def test_missing_rating_is_partial(self):
        rating, err, ok = parse_response("Logical error: Yes")
        assert rating is None and err is True and ok is False

    def test_missing_error_is_partial(self):
        rating, err, ok = parse_response("Rating: 7/7")
        assert rating == 7 and err is None and ok is False

    def test_garbage_is_unparseable(self):
        assert parse_response("I cannot rate this.") == (None, None, False)

    def test_out_of_range_rating_not_matched(self):
        # 9 is outside 1-7; regex should not capture it as a valid rating.
        rating, _, _ = parse_response("Rating: 9/7\nLogical error: No")
        assert rating is None

    def test_first_rating_wins_when_repeated(self):
        text = "Rating: 1/7\nLogical error: No\nRating: 7/7"
        rating, err, ok = parse_response(text)
        assert rating == 1 and err is False and ok is True


class TestParseJudgeOutput:
    def test_clean(self):
        assert parse_judge_output("Rating: 4/7\nLogical error: No") == (4, False)

    def test_na_rating(self):
        rating, err = parse_judge_output("Rating: N/A\nLogical error: Yes")
        assert rating is None and err is True

    def test_na_both(self):
        assert parse_judge_output("Rating: N/A\nLogical error: N/A") == (None, None)

    def test_na_without_slash(self):
        rating, err = parse_judge_output("Rating: NA\nLogical error: No")
        assert rating is None and err is False
