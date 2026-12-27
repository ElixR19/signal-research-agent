"""Fields that really worked on BRAIN, and data the notes list under a blocked dataset."""

import json
from collections import Counter

import pytest

from research_agent.generate import Memory, build_prompt, plan_round, select_fields
from research_agent.hurdles import Hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.availability import Unavailable
from research_agent.knowledge.confirmed import add_confirmed
from research_agent.knowledge.labels import ATTENTION, label_of
from research_agent.knowledge.parser import FieldRecord, parse_text
from research_agent.lint import lint
from research_agent.results import SimResult
from research_agent.store import Store
from research_agent.themes import load_themes

CODE = "group_neutralize(rank({}), sector)"


@pytest.fixture
def kb() -> KnowledgeBase:
    kb = KnowledgeBase(unavailable=Unavailable(("mdl_x_",), frozenset({"model_x"})))
    for name, dataset, text in (
        ("volume", "pv_base", "Daily volume"),
        ("returns", "pv_base", "Daily returns"),
        ("scl_mood", "socialmedia_a", "Made-up sentiment"),
        ("no_prefix", "model_x", "Made-up ratio"),
        ("link_ret_x", "pv_links", "Made-up return of linked companies"),
        ("link_num_x", "pv_links", "Made-up number of linked companies"),
    ):
        kb.fields[name] = FieldRecord(name, dataset=dataset, description=text)
    return kb


@pytest.fixture
def store(tmp_path) -> Store:
    return Store.in_dir(tmp_path / "log")


def add(store, core, tested=True):
    code = CODE.format(core)
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=code)
    if tested:
        store.add_result(alpha.id, SimResult(sharpe=0.4), "FAIL")


def codes(core, kb):
    return lint(CODE.format(core), kb).codes()


def test_a_field_listed_under_a_blocked_dataset_is_an_error(kb):
    (error,) = lint(CODE.format("no_prefix"), kb).errors
    assert error.code == "E015" and "('model_x')" in error.message
    assert not kb.can_offer("no_prefix")
    kb.unavailable = Unavailable()
    assert lint(CODE.format("no_prefix"), kb).ok


def test_a_table_of_mixed_fields_can_name_the_dataset():
    text = (
        "## MORE FIELDS\n| Field ID | Description | Dataset | Coverage |\n|---|---|---|---|\n"
        "| some_ratio | A ratio | model_x | 100% |\n| other_one | Another | n/a? | 50% |\n"
    )
    fields = parse_text(text).fields
    assert fields["some_ratio"].dataset == "model_x" and fields["other_one"].dataset is None


def test_fields_that_never_ran_are_marked(kb, store):
    assert "W113" not in codes("link_ret_x", kb)  # not looked up
    assert "W113" not in codes("link_ret_x", add_confirmed(kb, store))  # nothing has run yet
    add(store, "ts_mean(volume, 20)")
    add(store, "ts_mean(returns, 20)", tested=False)
    add_confirmed(kb, store)
    assert codes("ts_mean(volume, 5)", kb) == []
    result = lint(CODE.format("ts_delta(link_ret_x, 5) * returns / volume"), kb)
    (warning,) = [w for w in result.warnings if w.code == "W113"]
    assert result.ok and warning.message == "Not yet confirmed on BRAIN: link_ret_x, returns"
    assert "Data page" in warning.fix
    assert codes("no_prefix", kb) == ["E015"]


def test_fields_seen_on_the_data_page_count_as_confirmed(kb, store, tmp_path):
    kb.knowledge_dir = tmp_path
    path = tmp_path / "confirmed_fields.json"
    path.write_text(
        '{"link_ret_x": {}, "pcr_x": {"dataset": "option_b", "description": "Put-to-call ratio"}}',
        encoding="utf-8",
    )
    add_confirmed(kb, store)
    assert codes("ts_mean(link_ret_x, 20)", kb) == [] and codes("pcr_x", kb) == []
    assert select_fields(kb, Counter())["option_b"] == ["pcr_x: option trading ratio"]
    assert select_fields(kb, Counter())["pv_links"][0].startswith("link_ret_x")  # known ones first
    kb.rejected["pcr_x"] = "Invalid data field"
    assert codes("pcr_x", kb) == ["E014"]  # what BRAIN answers counts more
    for bad in ("[1]", "{"):
        path.write_text(bad, encoding="utf-8")
        assert add_confirmed(kb, store).confirmed == set()


def test_group_fields_and_fields_that_are_no_signal(kb, store, tmp_path):
    kb.knowledge_dir = tmp_path
    seen = {
        "volume": {},
        "pv_links_group": {"type": "group"},
        "pv_links_zip": {"dataset": "pv_links", "offer": False},
    }
    (tmp_path / "confirmed_fields.json").write_text(json.dumps(seen), encoding="utf-8")
    add_confirmed(kb, store)
    assert lint("group_neutralize(rank(volume), pv_links_group)", kb).codes() == []
    assert lint("group_neutralize(rank(group_rank(volume, pv_links_group)), sector)", kb).ok
    for core in ("pv_links_group", "group_rank(pv_links_group, sector)", "volume * pv_links_group"):
        assert codes(core, kb) == ["E016"]
    assert codes("pv_links_zip", kb) == []
    offered = select_fields(kb, Counter())["pv_links"]
    assert not any("pv_links_" in line for line in offered)
    memory = Memory([])
    plan = plan_round(memory, 1, datasets=["pv_links"])
    prompt = "".join(build_prompt(kb, Hurdles(), memory, plan, Counter()))
    assert "pv_links_group" not in prompt and "pv_links_zip" not in prompt


def test_a_field_that_worked_but_is_not_in_the_notes_can_be_used(kb, store, tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "idea_themes.md").write_text(
        "- [ ] Fading buzz: attention fades. (fields: scl_x_buzz)\n", encoding="utf-8"
    )
    (theme,) = load_themes(tmp_path, store, kb)
    assert theme.missing and not theme.tried
    add(store, "-ts_mean(vec_sum(scl_x_buzzvec), 5)")
    add(store, "ts_mean(strange_field, 5)")
    add_confirmed(kb, store)
    assert label_of(kb.fields["scl_x_buzzvec"]) == ATTENTION
    assert codes("ts_mean(vec_avg(scl_x_buzzvec), 20)", kb) == []
    assert "W111" in codes("ts_mean(scl_x_buzzvec, 20)", kb)
    assert "strange_field" not in kb.fields and codes("ts_mean(strange_field, 5)", kb) == []
    (line,) = [x for x in select_fields(kb, Counter())["socialmedia_a"] if "buzz" in x]
    assert line == ("scl_x_buzzvec (vector: write vec_avg(scl_x_buzzvec)): " + ATTENTION)
    (theme,) = load_themes(tmp_path, store, kb)
    assert not theme.missing and theme.tried


def test_connected_companies(kb, store, tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "idea_themes.md").write_text(
        "- [ ] Linked firms: news travels slowly. (fields: link_ret, link_num)\n", encoding="utf-8"
    )
    (theme,) = load_themes(tmp_path, store, kb)
    assert not theme.missing and not theme.tried
    assert select_fields(kb, Counter())["pv_links"] == [
        "link_num_x: number of connected companies",
        "link_ret_x: past return of connected companies",
    ]
