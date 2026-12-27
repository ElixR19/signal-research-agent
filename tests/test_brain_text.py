"""BRAIN's message text: help-link tags are removed, the message is kept."""

import json

from research_agent.brain import SimulationFailed
from research_agent.brain_text import clean_brain_text
from research_agent.knowledge.rejected import load_rejected

RAW = (
    "Invalid data field mdl_example_x. "
    "<linkToCommonErrorMessages>Learn more</linkToCommonErrorMessages>"
)


def test_learn_more_link_goes_and_the_message_stays():
    assert clean_brain_text(RAW) == "Invalid data field mdl_example_x."
    assert SimulationFailed(RAW).message == "Invalid data field mdl_example_x."


def test_other_links_keep_their_text_and_plain_text_is_untouched():
    assert clean_brain_text("See <linkToOperators>ts_mean</linkToOperators>.") == "See ts_mean."
    for text in ("a < b and c > d", "bad [red] input[0]", ""):
        assert clean_brain_text(text) == text
    assert clean_brain_text(None) == ""


def test_messages_saved_before_the_fix_are_cleaned_on_load(tmp_path):
    (tmp_path / "rejected_fields.json").write_text(json.dumps({"mdl_example_x": {"message": RAW}}))
    assert load_rejected(tmp_path) == {"mdl_example_x": "Invalid data field mdl_example_x."}
