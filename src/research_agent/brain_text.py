"""Clean up message text that comes from BRAIN before it is stored or shown."""

from __future__ import annotations

import re

# BRAIN's website turns <linkToSomething>text</linkToSomething> into a help link; seen on
# "Invalid data field x. <linkToCommonErrorMessages>Learn more</linkToCommonErrorMessages>".
_LEARN_MORE = re.compile(r"\s*<(linkTo\w*)>\s*learn more\.?\s*</\1>", re.IGNORECASE)
_LINK_TAG = re.compile(r"</?linkTo\w*\s*/?>", re.IGNORECASE)


def clean_brain_text(text: str | None) -> str:
    """The message without BRAIN's link tags. A bare "Learn more" link goes entirely (it
    points nowhere outside the website); any other link keeps its text."""
    return _LINK_TAG.sub("", _LEARN_MORE.sub("", text or "")).strip()
