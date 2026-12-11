"""Tests for the parts of the pipeline that read model answers and save results (no model calls).

    pytest
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from run_pipeline import append_lines, coverage_row, read_jsonl, to_bool  # noqa: E402

VALID = {"PHQ9_1", "PHQ9_2"}


def test_to_bool_reads_text_answers_strictly():
    assert to_bool(True) is True
    assert to_bool("false") is False
    assert to_bool(" TRUE ") is True
    for bad in ("no", "", 0, None):
        with pytest.raises(ValueError):
            to_bool(bad)


def test_none_level_drops_items():
    assert coverage_row(1, {"level": "none", "items": ["PHQ9_1"]}, VALID, "t", [])["items"] == []


def test_invalid_item_ids_are_recorded_not_silently_lost():
    bad = []
    row = coverage_row(2, {"level": "part", "items": ["PHQ9-2"]}, VALID, "t", bad)
    assert row["level"] == "none" and row["_dropped_ids"] == ["PHQ9-2"] and bad == [2]


def test_valid_items_are_kept_and_invalid_ones_dropped():
    row = coverage_row(3, {"level": "full", "items": ["PHQ9_1", "X"]}, VALID, "t", [])
    assert row["level"] == "full" and row["items"] == ["PHQ9_1"]


def test_unknown_level_raises_so_the_batch_is_retried():
    with pytest.raises(ValueError):
        coverage_row(4, {"level": "maybe", "items": []}, VALID, "t", [])


def test_cut_off_line_is_skipped_and_next_batch_starts_on_new_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"n": 1}\n{"n": 2, "lev')
    assert [r["n"] for r in read_jsonl(p)] == [1]
    append_lines(p, [{"n": 3}, {"n": 4}])
    assert [r["n"] for r in read_jsonl(p)] == [1, 3, 4]
    assert read_jsonl(tmp_path / "missing.jsonl") == []
