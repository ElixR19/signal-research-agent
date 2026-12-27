"""Simulation settings with the project's session constants as defaults.

Decay and neutralization stay at 0 / NONE in the panel because both are embedded in the
expression itself (ts_decay_linear / group_neutralize).

Field names are camelCase, as the /simulations endpoint expects.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SimulationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instrumentType: Literal["EQUITY"] = "EQUITY"
    region: str = "USA"
    universe: str = "TOP3000"
    delay: Literal[0, 1] = 1
    decay: int = Field(default=0, ge=0)
    neutralization: str = "NONE"
    truncation: float = Field(default=0.08, ge=0, le=1)
    pasteurization: Literal["ON", "OFF"] = "ON"
    unitHandling: Literal["VERIFY"] = "VERIFY"
    nanHandling: Literal["ON", "OFF"] = "ON"
    language: Literal["FASTEXPR"] = "FASTEXPR"
    visualization: bool = False
    testPeriod: str = "P0Y0M"

    def to_payload(self, expression: str) -> dict:
        return {"type": "REGULAR", "settings": self.model_dump(), "regular": expression}


# Settings panel for every idea (Decay and Neutralization live in the code).
IDEA_SETTINGS = (
    ("Region", "USA"),
    ("Universe", "TOP3000"),
    ("Truncation", "0.08"),
    ("Delay", "1"),
    ("Pasteurization", "On"),
    ("NaN Handling", "On"),
    ("Unit Handling", "Verify"),
    ("Decay", "0"),
    ("Neutralization", "None"),
    ("Test Period", "0"),
)
