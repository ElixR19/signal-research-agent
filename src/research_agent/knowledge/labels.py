"""Short plain labels for data fields: the only thing about a field, besides its name, that is
sent to the idea generator.

The labels are a fixed list written for this project. They are worked out locally from the
field's description in the user's notes; no text from the notes is ever part of a label.
"""

from __future__ import annotations

import re

from research_agent.knowledge.parser import FieldRecord

UNKNOWN = "unknown"
SHARE_PRICE = "share price"
NEWS_PRICE = "share price when news came out (a price, not the tone)"
PRICE_BEFORE_NEWS = "share price ahead of news (a price, not the tone)"
PRICE_AFTER_NEWS = "share price later on the news day (a price, not the tone)"
OPTION_PRICE = "option-implied price"
ATTENTION = "social media attention"
# Fields that hold the negative of what they measure
FEW_MENTIONS = "social media attention with the sign turned (high means few mentions)"
BAD_MOOD = "sentiment with the sign turned (high means a bad mood)"
REVERSED = frozenset({FEW_MENTIONS, BAD_MOOD})
# How positive the news is, for notes that start with these words
NEWS_TONES = tuple(
    f"tone of {what} (high is good news)"
    for what in (
        "all news",
        "company news",
        "market news",
    )
)
BETA = "beta to the market"
ESTIMATE_COUNT = "count of analyst estimates"
NEWS_PRICES = frozenset({NEWS_PRICE, PRICE_BEFORE_NEWS, PRICE_AFTER_NEWS})
DOLLAR_PRICES = NEWS_PRICES | {SHARE_PRICE, OPTION_PRICE}
PER_SHARE = DOLLAR_PRICES | {"reported amount per share", "analyst estimate per share"}
COMPANY_TOTALS = frozenset(
    {"market value", "reported income or cost", "cash flow item", "balance-sheet item"}
    | {"reported company total", "analyst estimate of a company total"}
)
# Data on how the share price moved: it says nothing about tone, mood or attention.
PRICE_MOVES = NEWS_PRICES | {
    SHARE_PRICE,
    "return after news",
    "dollar price move after news",
    "minutes until a price move after news",
}

# First match wins, on the description. (dataset prefix or "", pattern, label)
_RULES: tuple[tuple[str, str, str], ...] = (
    # nothing to rank, or not clear what it is
    ("", r"identification|forecast type|flag\b|adjustment factor|current vol\b", UNKNOWN),
    ("", r"comp awards|non-?vested|unvested|\boptions? (?:can|exercis)|non-option", UNKNOWN),
    ("", r"exercised options|expiration for options", UNKNOWN),
    ("social", r"^few mentions\b", FEW_MENTIONS),
    ("social", r"^bad mood\b", BAD_MOOD),
    *(("news", rf"^{tone.split(' (')[0]}\b", tone) for tone in NEWS_TONES),
    ("model_risk", r"^beta\b", BETA),
    ("model_risk", r"\b(?:market|company)\b", "how closely its price follows the market"),
    ("news", r"^number of\b", "number of news items"),
    ("news", r"^\s*%", "return after news"),
    ("news", r"\bminutes\b", "minutes until a price move after news"),
    ("news", r"\bminus\b", "dollar price move after news"),
    ("news", r"\beps\b", "reported amount per share"),
    ("social", r"\bbuzz|\bmentions\b|\b(?:message|post) (?:count|volume)\b", ATTENTION),
    ("pv_links", r"\breturn\b", "past return of connected companies"),
    ("pv_links", r"\bnumber of\b", "number of connected companies"),
    ("", r"\bsentiment\b", "sentiment"),
    (
        "",
        (
            r"\b(?:short(?:-| )?(?:interest|positions?|concentration)|sold short|days to cover)\b"
            r"|\b(?:lend|lending|lendable|on-loan|borrow|demand value)\b"
        ),
        "short selling and lending",
    ),
    ("", r"\bsensitivity\b|\bsales exposure\b", "exposure to an outside factor"),
    ("", r"\bput-to-call ratio\b", "option trading ratio"),
    (
        "option",
        r"\bskew\b",
        "skew in option prices (high means protection is expensive)",
    ),
    ("option", r"^historical volatility\b", "past volatility of the share price"),
    ("", r"\biv\b|implied volatility|volatility spread", "option-implied volatility"),
    ("", r"\bbeta\b|std dev of monthly returns", "market risk"),
    (
        "",
        r"\baverage daily dollar volume\b|trading volume|avg volume|volume trend|bid-ask",
        "trading volume or liquidity",
    ),
    ("", r"market capitali[sz]ation", "market value"),
    # analysts
    ("", r"recommendations|\brating\b", "analyst rating"),
    ("", r"\brevisions?\b", "revision of analyst estimates"),
    (
        "",
        r"surprise|forecast error|minus consensus|earnings shortfall",
        "earnings or sales surprise",
    ),
    ("", r"std dev .*estimates", "spread between analyst estimates"),
    ("analyst", r"standard deviation", "spread between analyst estimates"),
    ("analyst", r"number of|\bcount\b", ESTIMATE_COUNT),
    ("analyst", r"guidance", "company guidance"),
    (
        "analyst",
        r"(?:eps|per share|dividend).*(?:actual|announced)|actual (?:eps|dividend|cash flow)",
        "reported amount per share",
    ),
    ("analyst", r"actual|announced", "reported company total"),
    ("analyst", r"\b(?:eps|per share|dividend)\b", "analyst estimate per share"),
    (
        "analyst",
        r"\b(?:ebit|ebitda|capex|sales|income|net profit|cash flow|assets|equity)\b",
        "analyst estimate of a company total",
    ),
    ("analyst", r"estimation|consensus", "analyst estimate of an unnamed item"),
    # model scores and ratios
    ("", r"\bstability\b|\bcv\b", "company ratio"),
    (
        "",
        (
            r"composite|\brank\b|subscore|\bmodule\b|\bmodel\b|z-score|residual|capital effectiveness"
            r"|probability"
        ),
        "model rank or score",
    ),
    (
        "",
        (
            r"(?:growth|\bpct change|^change|\bchange in|yoy change|\b(?:12m|1y) change|unexpected"
            r"|divergence|\bvs\.?\b)"
        ),
        "growth or change in fundamentals",
    ),
    ("", r"\baccruals?\b", "accruals"),
    (
        "",
        r"(?:to[ -](?:price|market|enterprise)|earnings yield|/ enterprise value|book-to-market)",
        "valuation ratio, high means cheap",
    ),
    ("", r"acquisition multiple|price-to", "valuation ratio, high means expensive"),
    ("", r"\breturns?\b(?! on)", "past stock return"),
    (
        "",
        (
            r"leverage|debt-to|debt ratio|external financing|cash-to|current ratio|flow ratio|coverage"
            r"|current liab"
        ),
        "debt or liquidity ratio",
    ),
    ("model", r"margin|return on|turnover|/|-to-|to assets", "profitability or efficiency ratio"),
    # company accounts
    ("fundamental", r"\bnumber of\b", "count"),
    ("fundamental", r"\bdeferred revenue\b", "balance-sheet item"),
    (
        "fundamental",
        r"\b(?:income|revenue|earnings|charges|provision)\b(?!.*deferred)",
        "reported income or cost",
    ),
    ("fundamental", r"capital (?:expenditures?|spending)|cash flow", "cash flow item"),
    (
        "fundamental",
        (
            r"\b(?:debt|notes|goodwill|intangibles?|investments?|capital"
            r"|depreciation|deferred|inventor(?:y|ies)|assets?|arrears)\b"
        ),
        "balance-sheet item",
    ),
    ("pv", r"\breturns?\b", "past stock return"),
    ("pv", r"\bvolume\b", "trading volume or liquidity"),
    ("pv", r"^dividend", "reported amount per share"),
)
_COMPILED = tuple((ds, re.compile(p, re.IGNORECASE), label) for ds, p, label in _RULES)
LABELS = frozenset({label for _, _, label in _RULES} | DOLLAR_PRICES | {UNKNOWN})


def label_of(rec: FieldRecord) -> str:
    """One of LABELS. 'unknown' when the notes do not say clearly what the field is."""
    from research_agent.lint.linter import is_price_level  # the linter imports this package

    text, dataset = " ".join((rec.description or "").split()), (rec.dataset or "").lower()
    if is_price_level(rec.id, text):
        if "breakeven" in text.lower() or dataset.startswith("option"):
            return OPTION_PRICE
        if not dataset.startswith("news"):
            return SHARE_PRICE
        if re.search(r"\b(?:before|prior)\b", text, re.IGNORECASE):
            return PRICE_BEFORE_NEWS
        after = re.search(r"\bafter\b|\bto (?:the )?(?:end|close)\b", text, re.IGNORECASE)
        return PRICE_AFTER_NEWS if after else NEWS_PRICE
    if text:
        for prefix, pattern, label in _COMPILED:
            if dataset.startswith(prefix) and pattern.search(text):
                return label
    return UNKNOWN
