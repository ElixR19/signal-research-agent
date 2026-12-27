"""What the rules need to know about single datasets, in one place.

The names here are invented. BRAIN's own dataset and field names are not part of this repository.
The rules mostly go by the start of a name (analyst, fundamental, news, ...), so for real data only
the lists below have to name the datasets of an account.
"""

from __future__ import annotations

# Datasets to favour, with how many field names of each to send (least used first).
DATASET_QUOTA: dict[str, int] = {
    "analyst_a": 40,
    "fundamental_b": 30,
    "fundamental_a": 15,
    "model_x": 40,
    "model_b": 30,
    "news_a": 20,
    "news_tone": 10,
    "socialmedia_a": 15,
    "model_a": 5,
    "pv_base": 10,
    "pv_links": 10,
    "model_risk": 15,
    "option_a": 20,
    "option_b": 5,
}
PREFERRED_DATASETS = (
    "analyst_a",
    "fundamental_b",
    "fundamental_a",
    "model_x",
    "model_b",
    "news_a",
    "news_tone",
    "socialmedia_a",
)
PRICE_VOLUME_DATASETS = frozenset({"pv_base"})
# Data with a known direction only for its level (and in how steady something else is): what a change
# in it means is not known, so such ideas are held back.
LEVEL_ONLY = frozenset({"model_risk"})
# News tone that is good or improving is good; how steady it is says nothing we know of.
TONE_DATA = frozenset({"news_tone"})

# Slow company data, which the fixer smooths and blends in another way than prices.
FUNDAMENTAL_DATASETS = frozenset(
    {"fundamental_b", "fundamental_a", "analyst_a", "model_x", "model_b", "model_a"}
)
FUNDAMENTAL_PREFIXES = ("fnd", "anl_", "mdl", "actual_", "forecast_")
# Where the fixer looks for a second signal, in this order.
SECONDARY_DATASETS = ("analyst_a", "model_x", "model_b", "fundamental_b", "news_a")

# Kinds of field, by name.
ANALYST_PREFIX = "anl_"
BLACKLIST_SUFFIXES = ("_ups", "_downs", "_votes")  # events, which no operator can rank
UNVERIFIED_PREFIXES = ("raw_", "nws_")
