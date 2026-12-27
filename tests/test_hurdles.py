import math
from pathlib import Path

import pytest

from research_agent.evaluate import evaluate
from research_agent.hurdles import EXAMPLE_NAME, Hurdles, load_hurdles, read_hurdles_file
from research_agent.results import SimResult

ROOT = Path(__file__).resolve().parents[1]


def test_example_file_matches_defaults():
    assert read_hurdles_file(ROOT / EXAMPLE_NAME) == Hurdles()


def test_defaults():
    h = Hurdles()
    assert (h.sharpe_min, h.fitness_min, h.turnover_min, h.turnover_max) == (1.25, 1.0, 0.01, 0.7)
    assert (h.max_weight_max, h.self_correlation_max, h.self_corr_sharpe_ratio) == (0.1, 0.7, 1.1)
    assert h.delay == 1 and h.max_version == 5 and h.max_same_fail == 3


def test_sub_universe_threshold_formula():
    h = Hurdles()
    assert h.sub_universe_threshold(1.5) == pytest.approx(0.75 * math.sqrt(1 / 3) * 1.5, abs=1e-4)
    assert Hurdles(sub_universe_coef=0.5).sub_universe_threshold(1.5) == pytest.approx(
        0.5 * math.sqrt(1 / 3) * 1.5, abs=1e-4
    )
    assert h.sub_universe_threshold(None) is None


def test_load_creates_private_copy_from_example(tmp_path):
    (tmp_path / EXAMPLE_NAME).write_text("[hurdles]\nsharpe_min = 1.4\n", encoding="utf-8")
    h = load_hurdles(tmp_path)
    assert h.sharpe_min == 1.4
    private = tmp_path / "private" / "hurdles.toml"
    assert private.is_file()
    private.write_text("[hurdles]\nsharpe_min = 1.6\n[repair]\nmax_version = 4\n", encoding="utf-8")
    h = load_hurdles(tmp_path)
    assert h.sharpe_min == 1.6 and h.max_version == 4


def test_load_falls_back_to_defaults(tmp_path):
    assert load_hurdles(tmp_path) == Hurdles()
    assert not (tmp_path / "private").exists()


def test_broken_private_file_falls_back(tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "hurdles.toml").write_text("not = = toml", encoding="utf-8")
    assert load_hurdles(tmp_path) == Hurdles()


def test_sub_universe_scales_with_sharpe():
    base = {"fitness": 1.2, "turnover": 0.25}
    # threshold at sharpe 1.5 is ~0.65
    assert evaluate(SimResult(sharpe=1.5, sub_universe_sharpe=0.66, **base)).grade == "PASS"
    ev = evaluate(SimResult(sharpe=1.5, sub_universe_sharpe=0.6, **base))
    assert ev.by_name("sub_universe_sharpe").status == "fail"
    # a lower Sharpe needs less from the sub-universe
    ev = evaluate(SimResult(sharpe=1.3, sub_universe_sharpe=0.6, **base))
    assert ev.by_name("sub_universe_sharpe").status == "pass"
