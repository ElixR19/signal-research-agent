import pytest

from research_agent.knowledge import KnowledgeBase, parse_text
from research_agent.knowledge.parser import (
    FieldRecord,
    parse_coverage,
    parse_signature,
)
from tests.conftest import PRIVATE_KNOWLEDGE


def test_fields_and_datasets(kb):
    assert kb.has_field("close")
    assert kb.get_field("adv20").dataset == "pvx"
    assert kb.get_field("vwap").dataset == "pvx"  # ### sub-heading keeps the dataset
    assert kb.get_field("anl_example_value").dataset == "anx"
    assert kb.get_field("sharesout").dataset == "pvy"  # bold "**3.1 ... (pvy)**" heading
    assert not kb.has_field("Not A Field")
    assert not kb.has_field("field id")


def test_priority_and_coverage(kb):
    adv = kb.get_field("adv20")
    assert adv.priority is True
    assert adv.coverage == 1.0
    assert kb.get_field("vwap").coverage == 0.99


def test_merge_keeps_richest_record(kb):
    close = kb.get_field("close")
    assert close.dataset == "pvx"  # first non-null wins
    assert close.coverage == 1.0
    assert close.description == "Closing price, adjusted for splits"  # longer wins


def test_merge_ors_priority():
    a = FieldRecord("x", priority=False, coverage=None)
    b = FieldRecord("x", priority=True, coverage=0.5)
    m = a.merge(b)
    assert m.priority and m.coverage == 0.5


def test_operators_and_forbidden(kb):
    assert kb.operators["ts_rank"].approved
    custom = kb.operators["custom_op"]
    assert custom.approved and custom.min_arity == 3
    assert "ts_min" in kb.forbidden
    assert kb.forbidden["old_op"].startswith("Use new_op")
    assert "?" not in kb.forbidden
    # all base operators are known, but not all are offered to the generator
    assert kb.operators["ts_zscore"].approved and not kb.operators["ts_zscore"].offered
    assert kb.operators["ts_rank"].offered and custom.offered
    assert "delta" in kb.forbidden


def test_header_and_separator_rows_skipped():
    res = parse_text("| Field ID | Description |\n|---|---|\n| abc | thing |\n")
    assert list(res.fields) == ["abc"]


def test_helpers():
    assert parse_coverage("97%") == 0.97
    assert parse_coverage("91-97%") == 0.91
    assert parse_coverage("—") is None
    assert parse_signature("ts_corr(x, y, d)") == ("ts_corr", 3)
    assert parse_signature("rank(x)") == ("rank", 1)


def test_empty_kb_from_missing_dir(tmp_path):
    kb = KnowledgeBase(tmp_path / "nope").load()
    assert kb.is_empty
    assert "rank" in kb.operators


def test_datasets_summary(kb):
    summary = kb.datasets()
    assert summary["pvx"] == 4
    assert summary["anx"] == 1


@pytest.mark.skipif(not PRIVATE_KNOWLEDGE.is_dir(), reason="private knowledge files not present")
def test_private_knowledge_loads():
    kb = KnowledgeBase(PRIVATE_KNOWLEDGE).load()
    if kb.is_empty:
        pytest.skip("private knowledge folder has no parsable files")
    assert kb.has_field("close")
