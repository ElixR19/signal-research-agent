"""Checks of a generated idea that need more than the linter: does the code do what the idea
says, is it a repeat of something that failed, is its data that of a submitted alpha.

Every check is conservative: when it is not sure, it says nothing.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Collection, Iterable
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path

from lark.exceptions import LarkError

from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import (
    ATTENTION,
    BAD_MOOD,
    FEW_MENTIONS,
    PRICE_MOVES,
    SHARE_PRICE,
    label_of,
)
from research_agent.lint.grammar import BinOp, Call, Node, Num, Unary, Var, children, parse
from research_agent.lint.inliner import resolve, to_source
from research_agent.lint.linter import MONOTONIC_OPS, sign_of
from research_agent.store import Store

FAMILIES_PATH = Path("private") / "data_families.toml"
NO_FAMILIES = (
    f"No related fields are listed in {FAMILIES_PATH.as_posix()} (missing, empty or unreadable), so"
    " only ideas with the very same fields as your submitted alphas are caught. Copy"
    " data_families.example.toml there and fill in your own fields."
)
Families = dict[str, list[str]]
PRICES = frozenset({SHARE_PRICE, "market value"})


def _families_in(text: str) -> Families:
    found = tomllib.loads(text).get("families", {})
    return {
        str(name): [p for p in patterns if isinstance(p, str)]
        for name, patterns in found.items()
        if isinstance(patterns, list)
    }


def load_families(root: Path) -> Families:
    """Fields that count as the same data, from private/data_families.toml. Field names are
    private, so nothing is built in: without the file there are no families (NO_FAMILIES)."""
    try:
        return _families_in((root / FAMILIES_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return {}


def load_used_up(root: Path) -> Families:
    """Families of ``used_up_yields`` in the same file: these amounts over a share price or
    market value are left alone, unless the user switches that off on the page."""
    try:
        text = (root / FAMILIES_PATH).read_text(encoding="utf-8")
        names = tomllib.loads(text).get("used_up_yields", [])
        families = _families_in(text)
    except (OSError, ValueError, AttributeError):
        return {}
    return {n: families[n] for n in names if isinstance(n, str) and n in families}


def load_same_measure(root: Path) -> Families:
    """Families of ``same_measure`` in the same file: their fields hold one and the same measure,
    over other windows or in another format, so testing two of them teaches nothing new."""
    try:
        text = (root / FAMILIES_PATH).read_text(encoding="utf-8")
        names = tomllib.loads(text).get("same_measure", [])
        families = _families_in(text)
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(names, list):
        return {}
    return {n: families[n] for n in names if isinstance(n, str) and n in families}


def yields_to_avoid(root: Path, store: Store) -> Families:
    """The used-up families, without those the user allowed again."""
    allowed = store.allowed_yields()
    return {n: fields for n, fields in load_used_up(root).items() if n not in allowed}


def used_up_yield(node: Node, used_up: Families, kb: KnowledgeBase) -> str | None:
    """The used-up family this signal divides by a price or market value, if any."""

    def priced(side: Node) -> bool:
        return any(label_of(kb.fields[f]) in PRICES for f in names_in(side) if f in kb.fields)

    def family(side: Node) -> str | None:
        return next((n for f in names_in(side) if (n := family_name(f, used_up))), None)

    if not used_up:
        return None
    if isinstance(node, BinOp) and node.op == "/":
        for one, other in ((node.left, node.right), (node.right, node.left)):
            if (name := family(one)) and priced(other):
                return name
    parts = node.args if isinstance(node, Call) else children(node)
    return next((n for p in parts if (n := used_up_yield(p, used_up, kb))), None)


def family_name(field: str, families: Families) -> str | None:
    return next(
        (n for n, patterns in families.items() if any(fnmatchcase(field, p) for p in patterns)),
        None,
    )


def relatives(taken: Collection[str], kb: KnowledgeBase, families: Families) -> dict[str, str]:
    """{field: family} for every field related to the data in ``taken``, those left out."""
    used = {family_name(f, families) for f in taken} - {None}
    return {
        f: name for f in kb.fields if f not in taken and (name := family_name(f, families)) in used
    }


# ---- the shape of a signal -----------------------------------------------------------------
def names_in(node: Node) -> set[str]:
    if isinstance(node, Var):
        return {node.name}
    out: set[str] = set()
    for c in node.args if isinstance(node, Call) else children(node):
        out |= names_in(c)
    return out


def _core(node: Node) -> Node:
    """Without the closing group_neutralize(...) and rank(...)."""
    for name in ("group_neutralize", "rank"):
        if isinstance(node, Call) and node.name == name and node.args:
            node = node.args[0]
    return node


def _signals(core: Node) -> list[Node]:
    """The single signals added up in a blend of ranked signals, else the signal itself."""
    if isinstance(core, BinOp) and core.op == "+":
        out = []
        for side in (core.left, core.right):
            if isinstance(side, BinOp) and side.op == "*" and isinstance(side.left, Num):
                side = side.right
            if isinstance(side, BinOp) and side.op == "+":
                out += _signals(side)
            elif isinstance(side, Call) and side.name == "rank" and side.args:
                out += _signals(side.args[0])
            else:
                return [core]
        return out
    return [core]


def _shape(node: Node, kb: KnowledgeBase, families: Families | None = None) -> str:
    """The code without lookbacks and groups; with ``families`` related fields look the same.
    The median of the forecasts says what their mean says, so those look the same too."""

    def strip(n: Node) -> Node:
        match n:
            case Var() if n.name in kb.groups:
                return Var("group")
            case Var() if families and (family := family_name(n.name, families)):
                return Var(re.sub(r"\W+", "_", family))
            case Var():
                return Var(re.sub(r"(?<![a-z])median(?![a-z])", "mean", n.name))
            case Unary():
                return Unary(n.op, strip(n.operand))
            case BinOp():
                return BinOp(n.op, strip(n.left), strip(n.right))
            case Call():
                spec = kb.operators.get(n.name)
                at = spec.lookback if spec else None
                args = [
                    Num(0) if i == at and isinstance(a, Num) else strip(a)
                    for i, a in enumerate(n.args)
                ]
                return Call(n.name, tuple(args))
        return n

    return to_source(strip(node))


def shapes(codes: Iterable[str], kb: KnowledgeBase, families: Families | None = None) -> set[str]:
    """The shapes of every single signal in these alphas."""
    out = set()
    for code in codes:
        try:
            node, _ = resolve(parse(code))
        except (LarkError, ValueError):
            continue
        if node is not None:
            out |= {_shape(s, kb, families) for s in _signals(_core(node))}
    return out


def shape_of(node: Node, kb: KnowledgeBase, families: Families | None = None) -> str:
    return _shape(_core(node), kb, families)


def either_way(node: Node, kb: KnowledgeBase) -> str:
    """The shape without its sign and without the way it is ranked at the end."""
    for names in ({"group_neutralize"}, {"rank", "group_rank", "zscore", "scale"}):
        if isinstance(node, Call) and node.name in names and node.args:
            node = node.args[0]
    if isinstance(node, Unary):
        node = node.operand
    if isinstance(node, BinOp) and node.op == "-":
        return " against ".join(sorted(_shape(n, kb) for n in (node.left, node.right)))
    return _shape(node, kb)


# ---- direction -----------------------------------------------------------------------------
_FOLLOWS = MONOTONIC_OPS | {"ts_delta", "ts_av_diff", "vec_avg", "vec_sum"}


def _signs(node: Node, name: str) -> set[int]:
    """Which way the value goes when ``name`` rises: +1, -1, or 0 for not sure."""
    if name not in names_in(node):
        return set()
    match node:
        case Var():
            return {1}
        case Unary(op="-"):
            return {-s for s in _signs(node.operand, name)}
        case Unary(op="+"):
            return _signs(node.operand, name)
        case Call() if node.name == "reverse" and node.args:
            return {-s for s in _signs(node.args[0], name)}
        case Call() if node.name in _FOLLOWS and node.args:
            rest = any(name in names_in(a) for a in node.args[1:])
            return {0} if rest else _signs(node.args[0], name)
        case BinOp(op="+"):
            return _signs(node.left, name) | _signs(node.right, name)
        case BinOp(op="-"):
            return _signs(node.left, name) | {-s for s in _signs(node.right, name)}
        case BinOp(op="*") | BinOp(op="/"):
            top = name in names_in(node.left)
            if top and name in names_in(node.right):
                return {0}
            inner, other = (node.left, node.right) if top else (node.right, node.left)
            sign = {"+": 1, "-": -1}.get(sign_of(other), 0)
            if node.op == "/" and top and not sign:
                sign = 1  # what a ratio is divided by is normally above zero
            if node.op == "/" and not top:
                sign = -sign
            return {s * sign for s in _signs(inner, name)}
    return {0}


def direction(node: Node, name: str) -> int | None:
    """+1 when high (or rising) values of the field are bought, -1 when they are shorted."""
    found = _signs(node, name)
    return next(iter(found)) if found in ({1}, {-1}) else None


_UP = re.compile(
    r"\b(?:high(?:er|est)?|increas\w*|rising|rises?|strong(?:er)?|large[r]?|positive|growing"
    r"|surge\w*|spikes?)\b",
    re.IGNORECASE,
)
_DOWN = re.compile(
    r"\b(?:low(?:er|est)?|decreas\w*|declin\w*|falling|falls?|weak(?:er)?|small(?:er)?|negative"
    r"|shrinking|drops?)\b",
    re.IGNORECASE,
)
# The same for a field that holds the negative of its measure, whose name says nothing about it.
_MORE = re.compile(r"\b(?:many|more|most|heavy|good|better|happy|optimis\w*)\b", re.IGNORECASE)
_LESS = re.compile(
    r"\b(?:few(?:er)?|less|least|little|bad|worse|poor|pessimis\w*)\b", re.IGNORECASE
)
_COMMON = {"value", "mean", "median", "high", "alltype", "ratio", "total", "rank", "score", "fast"}


def _told(clause: str) -> int:
    up, down = bool(_UP.search(clause)), bool(_DOWN.search(clause))
    return up - down


def stated_direction(position: str, field: str) -> int | None:
    """What a line "Buys stocks with ...; shorts stocks with ..." says about a field that both
    halves name, with one plain up word and one plain down word."""
    halves = re.split(r";|\band shorts\b|\. ", position, maxsplit=1)
    words = [w for w in re.findall(r"[a-z]{4,}", field.lower()) if w not in _COMMON]
    if len(halves) != 2 or not re.match(r"\s*buys\b", halves[0], re.IGNORECASE):
        return None
    if not any(all(re.search(rf"\b{w}\b", h, re.IGNORECASE) for h in halves) for w in words):
        return None
    bought, shorted = map(_told, halves)
    return bought if bought and bought == -shorted else None


def reversed_direction(position: str, label: str) -> int | None:
    """The same for a field whose sign is turned: +1 when the line buys what high values of the
    field stand for, which is few mentions or a bad mood."""
    halves = re.split(r";|\band shorts\b|\. ", position, maxsplit=1)
    talk = _TALKS_ATTENTION if label == FEW_MENTIONS else _TALKS_SENTIMENT
    if len(halves) != 2 or not all(talk.search(h) for h in halves):
        return None

    def told(clause: str) -> int:
        up = bool(_UP.search(clause) or _MORE.search(clause))
        return up - bool(_DOWN.search(clause) or _LESS.search(clause))

    bought, shorted = map(told, halves)
    return -bought if bought and bought == -shorted else None


# What an idea calls good or bad for the stock price
_GOOD = re.compile(
    r"\bfavou?r(?:s|ing)?\b|\brewarding\b|\boutperform\w*|\bearns? (?:more|(?:a )?higher)\b"
    r"|\b(?:is|are) (?:good|positive)\b|\btends? to do better\b",
    re.IGNORECASE,
)
_BAD = re.compile(
    r"\bunderperform\w*|\bdisappoint\w*|\b(?:is|are) (?:bad|negative)\b|\btends? to do worse\b"
    r"|\bearns? (?:less|(?:a )?lower)\b",
    re.IGNORECASE,
)
_TURNS = re.compile(r"\b(?:not|never|rather than|instead of|unlike)\b", re.IGNORECASE)
# Different words for the same thing
_SAME_THING = (
    frozenset({"beta", "correlation", "systematic"}),
    frozenset({"unsystematic", "idiosyncratic", "company-specific"}),
)
_NO_MEASURE = frozenset(
    [
        "stock",
        "stocks",
        "short",
        "shorts",
        "their",
        "there",
        "these",
        "those",
        "which",
        "where",
        "while",
        "with",
        "from",
        "that",
        "than",
        "over",
        "price",
        "prices",
        "market",
        "value",
        "values",
        "company",
        "companies",
        "return",
        "returns",
        "relative",
        "compared",
        "peers",
        "history",
        "industry",
        "sector",
        "level",
        "levels",
        "below",
        "above",
        "other",
        "others",
        "long",
        "term",
        "days",
        "window",
        "size",
        "scaled",
        "high",
        "higher",
        "highest",
        "increasing",
        "rising",
        "strong",
        "stronger",
        "large",
        "larger",
        "positive",
        "growing",
        "lower",
        "lowest",
        "decreasing",
        "declining",
        "falling",
        "weak",
        "weaker",
        "small",
        "smaller",
        "negative",
        "shrinking",
        "risk",
        "risks",
        "share",
        "shares",
        "ratio",
        "ratios",
        "score",
    ]
)


def _measures(text: str) -> set[str]:
    """The words of a text that may name what is measured, one word for words that mean the same."""
    found = set(re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower()))
    same = {min(group) for group in _SAME_THING if found & group}
    return same | {
        w for w in found - _NO_MEASURE if len(w) > 3 and not any(w in g for g in _SAME_THING)
    }


def reason_against_position(reason: str, position: str) -> str | None:
    """An idea whose reason calls low values of something good while it buys the high ones, or
    the reverse. Only a plain case counts: both halves of the position name the same measure as
    the reason, and every sentence of the reason that judges it says the same."""
    halves = re.split(r";|\band shorts\b|\. ", position, maxsplit=1)
    if len(halves) != 2 or not re.match(r"\s*buys\b", halves[0], re.IGNORECASE):
        return None
    bought, shorted = map(_told, halves)
    if not bought or bought != -shorted:
        return None
    named = _measures(halves[0]) & _measures(halves[1])
    says: set[int] = set()
    for sentence in re.split(r"[.;]\s", reason):
        judged = bool(_GOOD.search(sentence)) - bool(_BAD.search(sentence))
        if not judged or _TURNS.search(sentence):
            continue
        words = re.findall(r"[a-z]+(?:-[a-z]+)*", sentence.lower())
        for i, word in enumerate(words):
            level = _told(word)
            if level and _measures(" ".join(words[i + 1 : i + 3])) & named:
                says.add(level * judged)
    if says != {-bought}:
        return None
    good, buys = ("low", "high") if bought > 0 else ("high", "low")
    return f"its reason calls {good} values good, but it says it buys {buys} ones"


_AGAINST = re.compile(
    r"\b(?:relative to|compared (?:to|with)|versus|against|scaled|divided|over|per|minus)\b",
    re.IGNORECASE,
)
# What a line may say about a measure that is not the measure itself, or is the reverse of it
_NOT_ITSELF = frozenset(
    [
        "volatility",
        "variability",
        "variance",
        "stability",
        "certainty",
        "uncertainty",
        "consistency",
        "agreement",
    ]
)
_SPREAD = frozenset({"spread", "dispersion", "disagreement"})


def told_about(position: str, field: str, label: str) -> int | None:
    """What the line plainly says about this field: +1 when it buys high values, -1 for low ones.
    None unless both halves name the field, or what its label calls it, in opposite ways."""
    halves = re.split(r";|\band shorts\b|\. ", position, maxsplit=1)
    if len(halves) != 2 or not re.match(r"\s*buys\b", halves[0], re.IGNORECASE):
        return None
    names = _measures(f"{field.replace('_', ' ')} {label}") - {"after", "between"}
    if names & _SPREAD:
        names |= _SPREAD
    bought, shorted = map(_told, halves)
    if not bought or bought != -shorted:
        return None
    for half in halves:
        said = _measures(_AGAINST.split(half)[0])
        if not said & names or said & (_NOT_ITSELF - names):
            return None
    return bought


def turned_round(node: Node) -> str | None:
    """The same formula for the opposite stocks: a minus sign inside the closing rank()."""
    match node:
        case Call(name="group_neutralize", args=(Call(name="rank", args=(x,)) as inner, *rest)):
            back = x.operand if isinstance(x, Unary) and x.op == "-" else Unary("-", x)
            return to_source(replace(node, args=(replace(inner, args=(back,)), *rest)))
    return None


_OVER_TIME = re.compile(
    r"\b(?:ris(?:es?|ing|en)|rais\w*|cut\w*|increas\w*|decreas\w*|declin\w*|fall(?:s|ing|en)?"
    r"|grow\w*|improv\w*|deteriorat\w*|shrink\w*|accumulat\w*|build\w*|drop\w*|surg\w*|spik\w*"
    r"|chang\w*|momentum|trends?|faster|slower|accelerat\w*|reduc\w*|expand\w*|widen\w*|narrowing"
    r"|recent\w*|short-term|long-term|past|history|averages?|baseline|gain\w*|los(?:e|es|ing)"
    r"|turn(?:s|ing)|becom\w*|getting|up|down|more than|less than|revis\w*)\b",
    re.IGNORECASE,
)


def level_for_change(position: str) -> str | None:
    """For code that buys rising or falling values: a position that only talks of high and low."""
    if _told(position.split(";")[0]) and not _OVER_TIME.search(position):
        return "it says it buys high or low values, but the code buys rising or falling ones"
    return None


# ---- words ---------------------------------------------------------------------------------
_TALKS_ATTENTION = re.compile(r"\b(?:buzz|attention|mentions|chatter)\b", re.IGNORECASE)
_TALKS_SENTIMENT = re.compile(
    r"\b(?:sentiment|mood|tone|optimis\w+|pessimis\w+|bullish\w*|bearish\w*|opinions?)\b",
    re.IGNORECASE,
)


def wrong_words(text: str, fields: Collection[str], kb: KnowledgeBase) -> str | None:
    """An idea about attention built on sentiment data, or the reverse."""
    labels = {label_of(kb.fields[f]) for f in fields if f in kb.fields}
    attention = bool({ATTENTION, FEW_MENTIONS} & labels)
    sentiment = bool({"sentiment", BAD_MOOD} & labels)
    if attention == sentiment:
        return None
    says_attention = bool(_TALKS_ATTENTION.search(text))
    says_sentiment = bool(_TALKS_SENTIMENT.search(text))
    if sentiment and says_attention and not says_sentiment:
        return "the text is about attention, but the field measures sentiment"
    if attention and says_sentiment and not says_attention:
        return "the text is about sentiment, but the field measures attention"
    return None


_MOOD = r"tone|sentiment|mood|buzz|attention|mentions|chatter"
_CALLS_IT_MOOD = re.compile(rf"\b(?:{_MOOD})\b", re.IGNORECASE)
_NEWS_MOOD = re.compile(r"\bnews (?:tone|sentiment|mood)\b", re.IGNORECASE)


def price_called_mood(
    text: str, position: str, fields: Collection[str], kb: KnowledgeBase
) -> str | None:
    """An idea that takes a price for news tone, sentiment or attention. Only what it says it
    buys and shorts counts, or the words "news tone": a story about slow attention is fine."""
    labels = {label_of(kb.fields[f]) for f in fields if f in kb.fields} - {"market value"}
    if not labels or not labels <= PRICE_MOVES:
        return None
    if _CALLS_IT_MOOD.search(position) or _NEWS_MOOD.search(text):
        return "the text is about tone, sentiment or attention, but the data is only a share price"
    return None
