import pytest

from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.defaults import (
    BASE,
    DEFAULT_FORBIDDEN,
    OperatorSpec,
    default_operators,
)
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint, parse
from research_agent.lint.grammar import BinOp, Call, Num, Program, Ternary, Unary, Var

GOOD = "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 10)), sector)"


@pytest.fixture(scope="module")
def kbx() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name in ("close", "volume", "vwap", "returns", "adv20", "anl_example_value", "raw_x"):
        kb.fields[name] = FieldRecord(name)
    return kb


def codes(expr, kb):
    return lint(expr, kb).codes()


# ---- parser -------------------------------------------------------------------------
def test_parse_call_and_precedence():
    prog = parse("rank(close - 2 * volume)")
    assert isinstance(prog, Program)
    call = prog.statements[0]
    assert isinstance(call, Call) and call.name == "rank"
    expr = call.args[0]
    assert isinstance(expr, BinOp) and expr.op == "-"
    assert isinstance(expr.right, BinOp) and expr.right.op == "*"


def test_parse_named_args_unary_and_compare():
    call = parse("hump(-x, hump=0.01)").statements[0]
    assert isinstance(call.args[0], Unary)
    assert call.kwargs == (("hump", Num(0.01)),)
    cmp = parse("a >= b && c != d").statements[0]
    assert cmp.op == "&&" and cmp.left.op == ">=" and cmp.right.op == "!="


def test_parse_ternary_and_statements():
    assert isinstance(parse("a > b ? 1 : -1").statements[0], Ternary)
    prog = parse("a = rank(close); a")
    assert len(prog.statements) == 2


def test_parse_string_kwarg():
    call = parse('f(x, mode="fast")').statements[0]
    assert call.kwargs[0][0] == "mode"


def test_good_expression_is_clean(kbx):
    r = lint(GOOD, kbx)
    assert r.ok and r.warnings == [] and r.ast_hash


def test_hash_ignores_whitespace_and_number_format(kbx):
    a = lint(GOOD, kbx).ast_hash
    b = lint(GOOD.replace(" ", "").replace("5)", "5.0)"), kbx).ast_hash
    assert a == b
    assert a != lint(GOOD.replace("10", "20"), kbx).ast_hash


# ---- errors -------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("expr", "fix_part"),
    [
        ("rank(ts_min(close, 10))", "ts_arg_min"),
        ("rank(ts_max(close, 10))", "ts_arg_max"),
        ("rank(delta(close, 5))", "ts_delta"),
        ("rank(decay_linear(close, 5))", "ts_decay_linear"),
        ("rank(close / adv(20))", "ts_mean(volume"),
        ("rank(indneutralize(close, sector))", "group_neutralize"),
        ("rank(stddev(close, 20))", "ts_std_dev"),
        ("rank(correlation(close, volume, 20))", "ts_corr"),
        ("rank(ts_argmin(close, 20))", "ts_arg_min"),
        ("rank(ts_argmax(close, 20))", "ts_arg_max"),
    ],
)
def test_e001_forbidden(kbx, expr, fix_part):
    r = lint(expr, kbx)
    e001 = [i for i in r.errors if i.code == "E001"]
    assert e001 and fix_part in e001[0].fix


def test_e001_from_kb_forbidden_list(kb):
    assert "E001" in codes("rank(old_op(close))", kb)


def test_e002_ternary(kbx):
    r = lint("close > vwap ? 1 : -1", kbx)
    assert "E002" in r.codes()
    assert "if_else" in next(i for i in r.errors if i.code == "E002").fix


def test_e003_only_in_strict_mode(kbx):
    for expr in (
        "a = rank(close); a",
        "rank(close); rank(vwap)",
        "rank(\nclose)",
        "# c\nrank(close)",
    ):
        default = lint(expr, kbx).codes()
        assert "W108" in default and "E003" not in default
        strict = lint(expr, kbx, strict=True).codes()
        assert "E003" in strict and "W108" not in strict
    assert "W108" not in codes(GOOD, kbx)


def test_an_unknown_field_is_only_a_warning(kbx):
    c = codes("group_neutralize(rank(not_a_real_field), sector)", kbx)
    assert "W004" in c and "E004" not in c


def test_w004_when_kb_empty():
    r = lint("group_neutralize(rank(some_field), sector)", KnowledgeBase.empty())
    assert "W004" in r.codes() and "E004" not in r.codes() and r.ok


def test_e005_blacklisted_suffixes(kbx):
    for name in ("anl_x_ups", "anl_x_downs", "anl_x_votes"):
        c = codes(f"rank({name})", kbx)
        assert "E005" in c and "E004" not in c


def test_e006_reserved(kbx):
    assert "E006" in codes("rank(alpha)", kbx)
    assert "E006" in codes("filter = close; rank(filter)", kbx)


def test_e007_arity_and_lookback(kbx):
    assert "E007" in codes("rank(close, volume)", kbx)
    assert "E007" in codes("rank(ts_mean(close))", kbx)
    assert "E007" in codes("rank(ts_mean(close, 2.5))", kbx)
    assert "E007" in codes("rank(ts_mean(close, volume))", kbx)
    assert "E007" in codes("rank(ts_corr(close, volume, 2.5))", kbx)


def test_e008_parse_errors(kbx):
    assert codes("", kbx) == ["E008"]
    assert codes("   ", kbx) == ["E008"]
    assert codes("rank(close", kbx) == ["E008"]
    r = lint("rank(close $ 2)", kbx)
    assert r.codes() == ["E008"] and "column" in r.errors[0].message


def test_e009_unknown_operator(kbx):
    assert "E009" in codes("rank(made_up_op(close))", kbx)


# ---- one-sided book (E013) ------------------------------------------------------------
@pytest.mark.parametrize(
    "expr",
    [
        "rank(close)",
        "ts_rank(close, 20)",
        "group_rank(close, sector)",
        "rank(group_neutralize(close, sector))",  # neutralize inside, rank last
        "rank(ts_decay_linear(ts_delta(close, 5), 15))",
        "ts_decay_linear(rank(close), 5)",
        "rank(close) * rank(adv20)",
        "0.6 * rank(close) + 0.4 * ts_rank(volume, 20)",
        "scale(rank(close))",
        "if_else(close > vwap, rank(close), 0)",
        "sigmoid(close)",
        "abs(ts_delta(close, 5))",
        "close > vwap",
        "rank(close) + 1",
        "x = ts_delta(close, 5);\ny = x / close;\nrank(ts_decay_linear(y, 15))",
    ],
)
def test_e013_long_only(expr, kbx):
    r = lint(expr, kbx)
    assert "E013" in r.codes() and not r.ok
    e013 = next(i for i in r.errors if i.code == "E013")
    assert "long-only" in e013.message and "group_neutralize(rank(x)" in e013.fix


@pytest.mark.parametrize("expr", ["-rank(close)", "-1 * rank(close)", "-(rank(close) + 1)"])
def test_e013_short_only(expr, kbx):
    r = lint(expr, kbx)
    assert any(i.code == "E013" and "short-only" in i.message for i in r.errors)


@pytest.mark.parametrize(
    "expr",
    [
        "group_neutralize(rank(close), subindustry)",
        "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 15)), sector)",
        "rank(close) - 0.5",
        "0.5 - rank(close)",
        "zscore(close)",
        "rank(close) - rank(vwap)",
        "-1 * (rank(close) - 0.5)",
        "ts_delta(close, 5)",  # sign unknown: never flagged
        "scale(ts_delta(close, 5))",
        "rank(close) * ts_delta(close, 5)",
        "if_else(close > vwap, rank(close), -rank(vwap))",
    ],
)
def test_e013_not_raised_for_centered_or_unknown(expr, kbx):
    assert "E013" not in codes(expr, kbx)


# ---- unused variables (E012) -----------------------------------------------------------
def test_e012_unused_variables_like_brain_reports_them(kbx):
    # part_score is never used, so part_chg/part_base feed nothing either
    code = (
        "part_chg = ts_delta(close, 60);\n"
        "part_base = abs(ts_mean(close, 60)) + 0.001;\n"
        "part_score = part_chg / part_base;\n"
        "eps_chg = ts_delta(vwap, 60);"
    )
    r = lint(code, kbx)
    e012 = next(i for i in r.errors if i.code == "E012")
    for name in ("part_chg", "part_base", "part_score"):
        assert f"'{name}'" in e012.message
    assert "'eps_chg'" not in e012.message
    assert "E010" in r.codes()  # ends on an assignment


def test_e012_not_raised_when_every_variable_feeds_the_output(kbx):
    code = "a = ts_delta(close, 5);\nb = a / close;\ngroup_neutralize(rank(b), sector)"
    assert "E012" not in codes(code, kbx)
    assert "E012" in codes("a = close;\nb = vwap;\ngroup_neutralize(rank(b), sector)", kbx)
    # a reassigned name keeps both definitions alive
    assert "E012" not in codes("a = close; a = a - vwap; group_neutralize(rank(a), sector)", kbx)


# ---- warnings -----------------------------------------------------------------------
def test_w101_outermost_not_normalizer(kbx):
    assert "W101" in codes("group_neutralize(close, sector)", kbx)
    assert "W101" in codes("ts_decay_linear(rank(close), 5)", kbx)
    # centered final forms are accepted
    assert "W101" not in codes("group_neutralize(ts_rank(close, 20), sector)", kbx)
    assert "W101" not in codes("group_neutralize(rank(close), subindustry)", kbx)
    assert "W101" not in codes("rank(close) - 0.5", kbx)
    for outer in ("rank", "zscore", "scale"):
        assert "W101" not in codes(f"{outer}(group_neutralize(close, sector))", kbx)
    assert "W101" not in codes("group_rank(group_neutralize(close, sector), industry)", kbx)


def test_w102_no_group_neutralize(kbx):
    assert "W102" in codes("rank(ts_delta(close, 5))", kbx)
    assert "W102" not in codes(GOOD, kbx)


def test_w103_raw_anl_arithmetic(kbx):
    assert "W103" in codes("group_neutralize(rank(anl_example_value / close), sector)", kbx)
    assert "W103" in codes(
        "group_neutralize(rank(ts_mean(anl_example_value, 20) - close), sector)", kbx
    )
    assert "W103" not in codes(
        "group_neutralize(rank(rank(anl_example_value) - rank(close)), sector)", kbx
    )
    assert "W103" not in codes("group_neutralize(rank(anl_example_value), sector)", kbx)


def test_w104_unverified_prefix(kbx):
    assert "W104" in codes("group_neutralize(rank(raw_x), sector)", kbx)
    c = codes("group_neutralize(rank(nws_anything), sector)", kbx)
    assert "W104" in c and "E004" not in c


def test_w105_lookback_grid(kbx):
    assert "W105" in codes("group_neutralize(rank(ts_mean(close, 7)), sector)", kbx)
    assert "W105" not in codes("group_neutralize(rank(ts_mean(close, 20)), sector)", kbx)


def test_w106_unverified_operator(kbx):
    kb = KnowledgeBase.empty()
    kb.operators["odd_op"] = OperatorSpec("odd_op", 1, 1)
    assert "W106" in codes("group_neutralize(rank(odd_op(close)), sector)", kb)
    assert "W106" not in codes(GOOD, kbx)


def test_every_base_operator_is_known():
    specs = default_operators()
    assert not BASE - set(specs)
    assert all(specs[name].approved for name in BASE)
    assert not BASE & set(DEFAULT_FORBIDDEN)


@pytest.mark.parametrize(
    "core",
    [
        "0.6 * rank(close) + 0.4 * if_else(is_nan(volume), 0.5, rank(-ts_decay_linear(volume, 10)))",
        "ts_backfill(close, 60)",
        "ts_backfill(close, lookback=60, k=1)",
        "add(rank(close), rank(volume), filter=true)",
        "kth_element(close, 20, 1)",
        "group_backfill(close, sector, 20)",
        'group_mean(close, 1, bucket(rank(volume), range="0, 1, 0.1"))',
        "if_else(or(is_nan(close), not(volume > 5)), 0, ts_delay(close, 5))",
        "winsorize(close, std=4)",
    ],
)
def test_base_operators_pass(kbx, core):
    result = lint(f"group_neutralize(rank({core}), sector)", kbx)
    assert result.ok and "W106" not in result.codes()


def test_w107_double_decay(kbx):
    expr = "group_neutralize(rank(ts_decay_linear(ts_decay_linear(close, 5), 10)), sector)"
    assert "W107" in codes(expr, kbx)
    assert "W107" not in codes(GOOD, kbx)


def test_operator_name_as_field_is_error(kbx):
    assert "E004" in codes("group_neutralize(rank(rank), sector)", kbx)


def test_kwarg_identifier_not_checked_as_field(kbx):
    c = codes("group_neutralize(rank(hump(close, mode=fast)), sector)", kbx)
    assert "E004" not in c


def test_var_ast_type():
    assert parse("close").statements[0] == Var("close")


# ---- W109: valuation sign ------------------------------------------------------------
@pytest.fixture(scope="module")
def kbv() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name, desc in {
        "x_pe": "Trailing P/E",
        "x_past": "Price-to-tangible assets",
        "x_evebitda": "Enterprise value / EBITDA",
        "x_flipped": "Inverse of price-to-book",
        # named like price ratios, described the other way up (high = cheap)
        "x_pfcmtt": "Forward cash flow-to-price",
        "x_pfcomtt": "Trailing free cash flow-to-price",
        "x_pb": "Sales-to-market ratio",
        "x_saleev": "Forward sales-to-enterprise value",
        "x_mins": "Minutes until the price is up 2%",
        "x_mom": "Rank of 9-month price momentum, made up",
        "x_nodesc": None,
        "adv20": "Average daily volume",
    }.items():
        kb.fields[name] = FieldRecord(name, description=desc)
    return kb


@pytest.mark.parametrize(
    "expr",
    [
        "group_neutralize(rank(x_pe), sector)",
        "group_neutralize(rank(ts_decay_linear(x_past, 20)), sector)",
        "group_neutralize(rank(x_evebitda) * rank(adv20), sector)",
        "group_neutralize(rank(0.7 * rank(x_pe) + 0.3 * rank(adv20)), sector)",
        "-group_neutralize(rank(-x_pe), sector)",
    ],
)
def test_price_over_fundamental_without_a_minus_is_flagged(expr, kbv):
    assert "W109" in codes(expr, kbv)


@pytest.mark.parametrize(
    "expr",
    [
        "group_neutralize(rank(-x_pe), sector)",
        "group_neutralize(-rank(ts_decay_linear(x_past, 20)), sector)",
        "group_neutralize(rank(1 / rank(x_pe)), sector)",
        "group_neutralize(1 - rank(x_pe), sector)",
        "group_neutralize(rank(reverse(x_pe)), sector)",
        "group_neutralize(rank(ts_delta(x_pe, 20)), sector)",  # re-rating, not a level
    ],
)
def test_flipped_or_uncertain_direction_is_not_flagged(expr, kbv):
    assert "W109" not in codes(expr, kbv)


@pytest.mark.parametrize(
    "name",
    ["x_flipped", "x_pfcmtt", "x_pfcomtt", "x_pb", "x_saleev", "x_mins", "x_mom", "x_nodesc"],
)
def test_the_description_decides_not_the_field_name(name, kbv):
    assert "W109" not in codes(f"group_neutralize(rank({name}), sector)", kbv)


# ---- raw prices and vector fields -----------------------------------------------------------
@pytest.fixture(scope="module")
def kb_units() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name, desc in {
        "close": "Made-up closing price",
        "volume": "Daily volume",
        "cap": "Market capitalization",
        "x_last": "Price when the story broke",
        "x_high": "Top price before the story",
        "x_even": "Call breakeven price, made-up expiry",
        "x_eps": "EPS estimate, made up",
        "x_book": "Book value per share, made-up estimate",
        "x_ocfp": "Trailing free cash flow-to-price",
        "x_surp": "Made-up surprise scaled by price",
        "x_mom": "9-month price return, made up",
        "x_pct": "% price change after the story",
        "x_oil": "Copper price sensitivity",
        "x_vec": "Mood vector, made up",
    }.items():
        kb.fields[name] = FieldRecord(name, description=desc)
    return kb


@pytest.mark.parametrize(
    "signal",
    [
        "close",
        "ts_decay_linear(x_high + x_last, 10)",  # read as "news tone" by the generator
        "-ts_mean(x_even, 20)",
        "1 / close",
        "2 * close",
        "close / volume",
        "if_else(volume > 5, x_last, 0)",
        "divide(x_last, volume)",
    ],
)
def test_w110_raw_price_level(kb_units, signal):
    expr = f"group_neutralize(rank(0.5 * rank({signal}) + 0.5 * rank(x_ocfp)), sector)"
    assert "W110" in codes(expr, kb_units)


@pytest.mark.parametrize(
    "signal",
    [
        "ts_decay_linear(x_even / close, 10)",
        "x_book / close",
        "close / x_eps",
        "close / ts_mean(close, 20)",
        "close - ts_mean(close, 20)",
        "ts_delta(close, 5)",
        "ts_rank(x_last, 20)",
        "divide(x_last, close)",
        "close * volume",
        "x_ocfp",
        "x_surp",
        "x_mom",
        "x_pct",
        "x_oil",
        "cap",
    ],
)
def test_w110_leaves_ratios_and_changes_alone(kb_units, signal):
    assert "W110" not in codes(f"group_neutralize(rank({signal}), sector)", kb_units)


def test_w110_allows_groups_by_price(kb_units):
    expr = 'group_neutralize(rank(x_ocfp), bucket(rank(close), range="0, 1, 0.1"))'
    assert "W110" not in codes(expr, kb_units)


@pytest.fixture
def kb_mixed(kb_units):
    for name, dataset, desc in (
        ("cap", "pv_base", "Market capitalization, made up"),
        ("close", "pv_base", "Closing price, made up"),
        ("x_eps", "analyst_a", "EPS estimate, made up"),
        ("x_ebit", "analyst_a", "EBIT estimate, made up"),
        ("x_stock", "fundamental_b", "Inventories, made up"),
        ("x_epsx", "fundamental_b", "Made-up earnings per share"),
        ("x_share", "fundamental_b", "Inventories / total assets, made up"),
        ("x_count", "analyst_a", "EBIT number of made-up estimates"),
        ("x_mystery", "model_x", "Nobody knows"),
    ):
        kb_units.fields[name] = FieldRecord(name, dataset=dataset, description=desc)
    return kb_units


@pytest.mark.parametrize(
    ("signal", "word"),
    [
        ("x_eps / cap", "is"),
        ("ts_decay_linear(ts_backfill(x_eps, 60) / cap, 20)", "is"),
        ("x_stock / close", "is"),
        ("x_ebit * close", "is"),
        ("divide(x_eps, x_stock)", "is"),
        ("x_eps / (abs(ts_mean(x_ebit, 60)) + 0.01)", "is"),
        ("-ts_delta(close / x_stock, 60)", "is"),
        ("x_epsx / cap", "looks like"),
    ],
)
def test_w114_per_share_and_company_amounts_do_not_mix(kb_mixed, signal, word):
    res = lint(f"group_neutralize(rank({signal}), sector)", kb_mixed)
    (found,) = [w for w in res.warnings if w.code == "W114"]
    assert f"{word} an amount per share" in found.message
    assert "W114" not in {e.code for e in res.errors}


@pytest.mark.parametrize(
    ("signal", "warned"),
    [
        ("(x_eps - x_count) / close", True),
        ("ts_mean(x_count, 20) + x_ebit", True),
        ("subtract(x_ebit, 2 * x_count)", True),
        ("x_count + 1", False),
        ("x_ebit / (x_count + 1)", False),
        ("ts_mean(x_count, 20) - ts_mean(x_count, 120)", False),
        ("rank(x_eps / close) - rank(x_count)", False),
    ],
)
def test_w114_a_number_of_estimates_is_not_added_to_money(kb_mixed, signal, warned):
    assert ("W114" in codes(f"group_neutralize(rank({signal}), sector)", kb_mixed)) is warned


@pytest.mark.parametrize(
    "signal",
    [
        "x_eps / close",
        "x_ebit / cap",
        "x_stock / x_ebit",
        "x_share / close",
        "x_count / cap",
        "x_mystery / cap",
        "close * volume",
        "ts_rank(x_eps / cap, 126)",  # a stock against its own past
        "(x_eps / cap) / (x_eps / cap)",
        "0.5 * rank(x_eps / close) + 0.5 * rank(x_ebit / cap)",
    ],
)
def test_w114_leaves_matching_and_unclear_units_alone(kb_mixed, signal):
    assert "W114" not in codes(f"group_neutralize(rank({signal}), sector)", kb_mixed)


def test_w111_vector_field_needs_a_vec_operator(kb_units):
    bare = "group_neutralize(rank(ts_decay_linear({}, 20)), sector)"
    assert "W111" in codes(bare.format("x_vec"), kb_units)
    assert "W111" not in codes(bare.format("vec_avg(x_vec)"), kb_units)
    assert "W111" not in codes(bare.format("vec_sum(x_vec)"), kb_units)
    assert "W111" not in codes(bare.format("x_ocfp"), kb_units)
