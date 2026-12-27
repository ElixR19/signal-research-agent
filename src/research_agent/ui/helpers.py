"""Plain helpers behind the control panel API (no web framework import: unit-testable)."""

from __future__ import annotations

import re
import shutil
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from research_agent.config import AppConfig
from research_agent.evaluate import HURDLE_LABELS, Evaluation, evaluate, fmt_metric
from research_agent.fixer import FixPlan
from research_agent.generate import Memory, Streak, by_family
from research_agent.hurdles import EXAMPLE_NAME, PRIVATE_PATH, Hurdles, _flatten
from research_agent.results import SimResult
from research_agent.store import Store

UK = ZoneInfo("Europe/London")


# ---- models ------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelChoice:
    tier: str  # lite / strong / second / fallback
    model: str
    daily_budget: int
    rpm: int

    @property
    def label(self) -> str:
        return f"{self.tier}: {self.model}"


def model_choices(cfg: AppConfig) -> list[ModelChoice]:
    """Configured models, everyday (lite) first. Never includes API keys."""
    out = []
    if cfg.llm_model:
        out.append(ModelChoice("lite", cfg.llm_model, cfg.llm_daily_budget, cfg.llm_rpm))
    if cfg.llm_model_strong:
        out.append(
            ModelChoice(
                "strong", cfg.llm_model_strong, cfg.llm_strong_daily_budget, cfg.llm_strong_rpm
            )
        )
    if cfg.second_model:
        out.append(
            ModelChoice("second", cfg.second_model, cfg.llm_second_daily_budget, cfg.llm_strong_rpm)
        )
    if cfg.llm_model_fallback:
        out.append(
            ModelChoice(
                "fallback", cfg.llm_model_fallback, cfg.llm_fallback_daily_budget, cfg.llm_rpm
            )
        )
    return out


def mask_email(email: str | None) -> str | None:
    """a***@example.com: enough to recognise the account, not to copy it."""
    if not email:
        return None
    user, _, domain = email.partition("@")
    return f"{user[:1]}***@{domain}" if domain else f"{user[:1]}***"


def key_status(cfg: AppConfig) -> dict[str, str]:
    """'set' / 'not set'; the value itself never leaves the config."""
    return {"gemini_api_key": "set" if cfg.gemini_api_key is not None else "not set"}


# ---- hurdles file ------------------------------------------------------------------------
def hurdles_path(root: Path) -> Path:
    return root / PRIVATE_PATH


def read_hurdles_text(root: Path) -> str:
    """Text of private/hurdles.toml, created from the example when missing."""
    path = hurdles_path(root)
    if not path.is_file():
        example = root / EXAMPLE_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if example.is_file():
            shutil.copyfile(example, path)
        else:
            return ""
    return path.read_text(encoding="utf-8")


def validate_hurdles_text(text: str) -> tuple[Hurdles | None, list[str]]:
    """Parse TOML and check it the way load_hurdles would, but strictly.

    Returns (hurdles, problems). Unknown keys are reported (the loader would silently
    ignore them), as are values that make no sense.
    """
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return None, [f"TOML syntax: {exc}"]
    flat = _flatten(data)
    problems = [f"unknown key '{k}'" for k in flat if k not in Hurdles.model_fields]
    try:
        h = Hurdles(**flat)
    except ValueError as exc:  # pydantic ValidationError
        return None, [*problems, *(str(exc).splitlines()[1:] or [str(exc)])]
    lo, hi = h.turnover_preferred
    checks = [
        (0 < h.turnover_min < h.turnover_max <= 1, "need 0 < turnover_min < turnover_max <= 1"),
        (
            h.turnover_min <= lo <= hi <= h.turnover_max,
            "turnover_preferred must sit inside min/max",
        ),
        (0 < h.max_weight_max <= 1, "max_weight_max must be between 0 and 1"),
        (0 < h.self_correlation_max <= 1, "self_correlation_max must be between 0 and 1"),
        (h.sharpe_min > 0 and h.fitness_min > 0, "sharpe_min and fitness_min must be positive"),
        (0 < h.sub_universe_size <= h.universe_size, "sub_universe_size must be <= universe_size"),
        (h.max_version >= 1 and h.max_same_fail >= 1, "repair limits must be at least 1"),
        (
            h.drop_sharpe >= 0 and h.reverse_sharpe <= -h.drop_sharpe,
            "need drop_sharpe >= 0 and reverse_sharpe <= -drop_sharpe",
        ),
        (h.delay in (0, 1), "delay must be 0 or 1"),
    ]
    problems += [msg for ok, msg in checks if not ok]
    return (None if problems else h), problems


def save_hurdles_text(root: Path, text: str) -> tuple[Hurdles | None, list[str]]:
    """Validate, then write private/hurdles.toml (old file kept as hurdles.toml.bak)."""
    h, problems = validate_hurdles_text(text)
    if h is None:
        return None, problems
    path = hurdles_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        shutil.copyfile(path, path.with_suffix(".toml.bak"))
    path.write_text(text, encoding="utf-8")
    return h, []


# ---- history -----------------------------------------------------------------------------
def history_rows(store: Store, memory: Memory | None = None) -> list[dict]:
    """One row per alpha with its latest result and the family/dataset of its lineage.
    ``memory`` adds the inferred family of pasted alphas."""
    meta = _lineage_meta(store, memory)
    submitted, ready = store.submitted(), store.ready()
    rows = []
    for r in store.history():
        a = r.alpha
        m = meta.get(a.lineage_id, {})
        rows.append(
            {
                "id": a.id,
                "lineage": a.lineage_id,
                "parent": a.parent_id,
                "version": f"v{a.version}",
                "family": m.get("family"),
                "dataset": m.get("dataset"),
                "grade": r.grade,
                "sharpe": r.sharpe,
                "fitness": r.fitness,
                "turnover": r.turnover,
                "code": a.code_inline,
                "change": a.change_note,
                "created": a.created_at,
                "submitted": a.id in submitted,
                "ready": a.id in ready,
                "verdict": r.verdict,
            }
        )
    return rows


def lineage_rows(rows: list[dict], lineage_id: int) -> list[dict]:
    return sorted(
        (r for r in rows if r["lineage"] == lineage_id), key=lambda r: int(r["version"][1:])
    )


# ---- quota -------------------------------------------------------------------------------
def reset_times(reset: datetime) -> tuple[str, str]:
    """(UK time, US Pacific time) of the daily quota reset, as text."""
    return (
        reset.astimezone(UK).strftime("%a %d %b %H:%M %Z"),
        reset.strftime("%a %d %b %H:%M %Z"),
    )


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


# ---- hurdles form ------------------------------------------------------------------------
# (key, label, group, kind). kind: "num" plain number, "pct" fraction shown as a percent,
# "int", "pair" two fractions, "delay" 0 or 1.
HURDLE_FIELDS: tuple[tuple[str, str, str, str], ...] = (
    ("sharpe_min", "Sharpe above", "Performance", "num"),
    ("fitness_min", "Fitness above", "Performance", "num"),
    ("turnover_min", "Turnover above", "Turnover", "pct"),
    ("turnover_max", "Turnover below (hard limit)", "Turnover", "pct"),
    ("turnover_preferred", "Preferred turnover band", "Turnover", "pair"),
    ("sub_universe_coef", "Sub-universe coefficient", "Sub-universe", "num"),
    ("sub_universe_size", "Sub-universe size", "Sub-universe", "int"),
    ("universe_size", "Universe size", "Sub-universe", "int"),
    ("max_weight_max", "Max single-stock weight below", "Risk", "pct"),
    ("self_correlation_max", "Self-correlation below", "Risk", "num"),
    ("self_corr_sharpe_ratio", "Sharpe ratio that overrides correlation", "Risk", "num"),
    ("max_version", "Stop a lineage at version", "Repair limits", "int"),
    ("max_same_fail", "Stop after the same failure", "Repair limits", "int"),
    ("reverse_sharpe", "Reverse the signal at Sharpe", "Repair limits", "num"),
    ("drop_sharpe", "Drop the idea when |Sharpe| is below", "Repair limits", "num"),
    ("delay", "Delay", "Repair limits", "delay"),
)


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, float):
        return repr(round(value, 6))
    if isinstance(value, int):
        return str(value)
    raise ValueError(f"unsupported value {value!r}")


def update_hurdles_text(text: str, values: dict[str, object]) -> str:
    """Set ``key = value`` lines in hurdles TOML text, keeping comments and layout.

    Keys that are not in the text yet are appended at the end. Unknown keys raise.
    """
    known = set(Hurdles.model_fields)
    out = text if text.endswith("\n") or not text else text + "\n"
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"unknown key '{key}'")
        line = f"{key} = {_toml_value(value)}"
        pattern = re.compile(
            rf"^(?P<indent>[ \t]*){re.escape(key)}[ \t]*=[ \t]*(?P<value>\[[^\]\n]*\]|[^#\n]*?)"
            r"(?P<pad>[ \t]*)(?P<comment>#[^\n]*)?$",
            re.MULTILINE,
        )
        m = pattern.search(out)
        if m is None:
            out += line + "\n"
            continue
        comment = m.group("comment") or ""
        pad = m.group("pad") or (" " if comment else "")
        if comment:
            # keep the comment column where it was, when there is room
            width = len(m.group(0)) - len(comment) - len(m.group("indent"))
            pad = " " * max(width - len(line), 1)
        out = out[: m.start()] + m.group("indent") + line + pad + comment + out[m.end() :]
    return out


def hurdles_values(h: Hurdles) -> dict[str, object]:
    return {key: getattr(h, key) for key, *_ in HURDLE_FIELDS}


# ---- results views -----------------------------------------------------------------------
def evaluation_dict(ev: Evaluation) -> dict:
    rows = []
    for hr in ev.hurdles:
        near = hr.status == "fail" and hr.relative_miss <= 0.25
        rows.append(
            {
                "name": hr.name,
                "label": HURDLE_LABELS.get(hr.name, hr.name),
                "threshold": hr.threshold,
                "value": hr.value,
                "value_text": fmt_metric(hr.metric, hr.value),
                "target_text": f"{hr.op} {fmt_metric(hr.metric, hr.threshold)}",
                "status": "near" if near else hr.status,
            }
        )
    return {
        "grade": ev.grade,
        "hurdles": rows,
        "notes": [*ev.notes, *ev.stability.notes],
    }


def next_action(
    ev: Evaluation, plan: FixPlan | None, *, passed: bool = False, submitted: bool = False
) -> dict:
    """The one thing to do after a run: kind (done / pass / check / drop / reverse / fix / none),
    title, why. ``passed``: BRAIN's own submission check was recorded as passed."""
    if submitted:
        return {
            "kind": "done",
            "title": "Submitted",
            "text": "Nothing more to do here. New ideas and blends stay away from it.",
        }
    if passed:
        return {
            "kind": "pass",
            "title": "Submit it on BRAIN",
            "text": "It passed BRAIN's submission check. Press Submit Alpha on the BRAIN website,"
            " then mark it as submitted on its result page. Until then, new ideas and blends stay"
            " away from it already, because a close one could block it.",
        }
    if ev.grade == "CHECK":
        return {
            "kind": "check",
            "title": "Check on BRAIN",
            "text": "Everything passed except one point that only BRAIN can settle: it is close to"
            " alphas BRAIN compared it with. Run Check Submission on the BRAIN website, then record"
            " what it said below.",
        }
    if ev.grade == "PASS":
        return {
            "kind": "pass",
            "title": "Run BRAIN's submission check",
            "text": "Every hurdle passed here. Run Check Submission on the BRAIN website, and"
            " submit it there yourself if that is green too.",
        }
    if plan is None:
        return {
            "kind": "drop",
            "title": "Can't be improved as it is",
            "text": "The stored code no longer passes the code check, so no fix is suggested.",
        }
    if plan.refused:
        return {
            "kind": "drop",
            "title": "Drop this idea",
            "text": plan.refused[0].upper() + plan.refused[1:] + ".",
        }
    if not plan.candidates:
        return {
            "kind": "none",
            "title": "No automatic fix",
            "text": "No repair rule applies here. Write your own next version, or move on.",
        }
    if plan.candidates[0].rung == "reverse":
        return {
            "kind": "reverse",
            "title": "Reverse the signal",
            "text": "The Sharpe is clearly negative, so the opposite direction is worth one run."
            " Do it only if the reversed idea still makes economic sense.",
        }
    c = plan.candidates[0]
    return {
        "kind": "fix",
        "title": f"Try {c.label}",
        "text": f"It targets {HURDLE_LABELS.get(c.target, c.target)}: {c.change_note}.",
    }


def next_move(
    rows: list[dict],
    ready: list[int],
    missing: int,
    blends: dict | None,
    researching: bool = False,
    due: int | None = None,
) -> dict:
    """The one next step of the research loop, for the Overview page. ``due``: the alpha that the
    plan of submissions has for today. ``ready``: untested ideas of the newest round; ``missing``: profit histories to download; ``blends``: the report."""

    def step(text: str, button: str, href: str) -> dict:
        return {"text": text, "button": button, "href": href}

    if researching:
        return step("A research round is running.", "Watch it", "#/generate")
    best = sorted((r for r in rows if r["sharpe"] is not None), key=lambda r: -r["sharpe"])
    results = "#/results?alpha="
    if due is not None:
        text = f"Submit alpha #{due} on BRAIN today, then mark it here as submitted."
        return step(text, "See the plan", "#/submit")
    for r in best:
        if r["grade"] in {"PASS", "CHECK"} and r["verdict"] is None and not r["submitted"]:
            text = f"Run BRAIN's submission check on alpha #{r['id']} and record what it says."
            return step(text, f"Open #{r['id']}", f"{results}{r['id']}")
    if ready:
        n = len(ready)
        text = f"Test the {n} new signal{'s' if n > 1 else ''} of your last round, each alone."
        return step(text, "Go to the queue", "#/brain")
    if blends and blends["blends"]:
        return step(
            "Some of your tested signals may work well together.",
            "See the blends",
            "#/generate?tab=blend",
        )
    if missing and sum(1 for r in best) >= 2:
        text = "Get the profit history of your tested alphas to see which signals to blend."
        return step(text, "Blend signals", "#/generate?tab=blend")
    return step("Find new signals to test.", "Find signals", "#/generate")


def correlated_rows(result: SimResult, h: Hurdles) -> list[dict]:
    """The alphas BRAIN compared this one with, and the Sharpe needed against each."""
    return [
        {
            **c.model_dump(),
            "over": c.correlation >= h.self_correlation_max,
            "needed": None if c.sharpe is None else round(h.self_corr_sharpe_ratio * c.sharpe, 4),
        }
        for c in result.correlated
    ]


def yearly_rows(result: SimResult) -> list[dict]:
    return [
        {"year": y.year, "sharpe": y.sharpe, "returns": y.returns, "turnover": y.turnover}
        for y in sorted(result.yearly, key=lambda y: y.year)
    ]


def _status(ev: Evaluation, *names: str) -> str:
    rows = [ev.by_name(n) for n in names]
    if any(r.status == "unknown" for r in rows):
        return "unknown"
    failed = [r for r in rows if r.status == "fail"]
    if not failed:
        return "pass"
    return "near" if all(r.relative_miss <= 0.25 for r in failed) else "fail"


def turnover_band(result: SimResult, h: Hurdles) -> dict:
    """Turnover against its allowed range and the range to aim for."""
    return {
        "value": result.turnover,
        "value_text": fmt_metric("turnover", result.turnover),
        "min": h.turnover_min,
        "max": h.turnover_max,
        "preferred": list(h.turnover_preferred),
        "status": _status(evaluate(result, h), "turnover_min", "turnover_max"),
    }


def _lineage_meta(store: Store, memory: Memory | None = None) -> dict[int, dict]:
    """Family / dataset / horizon of each lineage, from its saved (or inferred) idea."""
    if memory is not None:
        return {
            o.lineage_id: {
                "family": o.idea.family,
                "dataset": o.idea.dataset,
                "horizon": o.idea.horizon,
            }
            for o in memory.outcomes
            if o.idea
        }
    alphas = {a.id: a for a in store.alphas()}
    out: dict[int, dict] = {}
    for idea in store.ideas():
        alpha = alphas.get(idea.alpha_id)
        if alpha is not None:  # the family chosen last
            out[alpha.lineage_id] = {
                "family": idea.family,
                "dataset": idea.dataset,
                "horizon": idea.horizon,
            }
    return out


def overview(
    store: Store,
    h: Hurdles,
    families: tuple[str, ...],
    dead_after: int,
    memory: Memory | None = None,
) -> dict:
    """Everything the Overview page shows, from the local results log."""
    memory = memory or Memory(store.lineage_outcomes(), abs(h.reverse_sharpe))
    # the last result of an alpha counts
    latest = {r.alpha_id: store.grade_of(r, store.read(r)) for r in store.results()}
    grades = Counter(latest.values())

    fams = []
    outcomes, streaks = memory.outcomes, memory.streaks(by_family)
    for fam in families:
        mine = [o for o in outcomes if o.idea and o.idea.family == fam]
        sharpes = [o.best_sharpe for o in mine if o.best_sharpe is not None]
        streak = streaks.get(fam, Streak())
        fams.append(
            {
                "family": fam,
                "ideas": len(mine),
                "tested": sum(1 for o in mine if o.tested),
                "dead": len(streak.dead),
                "dead_limit": dead_after,
                "exhausted": streak.closed,
                "best_sharpe": max(sharpes) if sharpes else None,
            }
        )

    return {
        "kpis": {
            "alphas": len(store.alphas()),
            "tested": len(latest),
            "passing": grades["PASS"],
            "to_check": grades["CHECK"],
        },
        "sharpe_min": h.sharpe_min,
        "families": fams,
    }
