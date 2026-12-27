"""Local control panel: a small JSON API over the existing modules, plus a static frontend.

Start it with ``research-agent ui`` (binds to 127.0.0.1 only). Network calls: Gemini when you
press Generate with dry run off, and BRAIN only when you press "Simulate on BRAIN" (queued,
one simulation at a time, daily cap, never a submission; see :mod:`research_agent.brain`).
"Start research round" does both, once per click, with at most 10 simulations
(:mod:`research_agent.research`).

Every write endpoint needs a JSON body and, when the browser names one, this page's own
Origin; every request must name the local host. So a web page open in another tab cannot drive
the panel (no CORS, no DNS rebinding).

The BRAIN password typed on the sign-in form goes to BRAIN and to the operating system's
credential store, nowhere else: never logged, echoed in an error or written to the project.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from research_agent.adapt import load_evidence, plan_mix, well_covered, wide_fields
from research_agent.blends import find_blends, is_single, report_stamp
from research_agent.brain import (
    AuthError,
    BiometricsRequired,
    BrainClient,
    BrainError,
    CredentialStore,
    Ledger,
    Pace,
    RoundOver,
    load_limits,
    session_path,
)
from research_agent.brain import client_from_config as brain_client_from_config
from research_agent.brain.client import read_session_expiry
from research_agent.brain.credentials import TypedCredentials
from research_agent.brain.limits import MAX_ROUND_SIMULATIONS
from research_agent.brain.runner import LintRefused, simulate_alpha
from research_agent.brain.worker import SimulationQueue
from research_agent.config import AppConfig, load_config
from research_agent.coverage import add_learned
from research_agent.evaluate import evaluate
from research_agent.fixer import FixPlan, fix_note
from research_agent.followups import find_follow_ups, outcome
from research_agent.generate import (
    CANDIDATES,
    EXHAUSTED_AFTER,
    FAMILIES,
    MAX_IDEAS,
    Memory,
    describe_code,
    generate_round,
    run_once,
    similar_alpha,
    was_outranked,
)
from research_agent.hurdles import load_hurdles
from research_agent.idea_checks import (
    load_families,
    load_same_measure,
    load_used_up,
    yields_to_avoid,
)
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.availability import load_unavailable
from research_agent.knowledge.confirmed import add_confirmed
from research_agent.lint import LintResult, lint
from research_agent.llm import (
    ROUND,
    LLMError,
    QuotaExceeded,
    client_from_config,
    quota_from_config,
    who_answered,
)
from research_agent.llm.quota import next_reset
from research_agent.luck import luck_levels
from research_agent.planner import MOST_A_DAY, brain_day, due_today, submission_plan
from research_agent.profit import MIN_SPACING, HistoryDownload, ProfitCache, brain_ids
from research_agent.ranking import kind_of
from research_agent.research import STEPS, Budget, Research, RoundRefused, Tools
from research_agent.results import parse_results, result_from_values
from research_agent.settings import IDEA_SETTINGS
from research_agent.singles import BLOCKED, WAITS, save_tests, single_tests
from research_agent.stock import ENOUGH, Preparation, fitting, prepare, shelf
from research_agent.store import PASTED, Store
from research_agent.themes import ONLY_EXAMPLES, load_themes, only_examples
from research_agent.themes import PATH as THEMES_PATH
from research_agent.track_record import track_record
from research_agent.ui import helpers as h
from research_agent.workflow import diagnose, record_result, save_pasted

STATIC = Path(__file__).parent / "static"
ALPHA_PAGE = "https://platform.worldquantbrain.com/alpha/"  # opened by the user, never by us
NO_LOGIN = "Not signed in to BRAIN. Open the BRAIN page and sign in first."
PREPARING = "Ideas are being prepared. Start when that has finished."
LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]

ClientFactory = Callable[[AppConfig], Any]
BrainFactory = Callable[[AppConfig], BrainClient]  # non-interactive BRAIN client


# ---- request bodies ------------------------------------------------------------------------
class GenerateIn(BaseModel):
    tier: str | None = None  # lite / strong / second / fallback
    n: int = Field(default=5, ge=1, le=MAX_IDEAS)
    family: str | None = None  # None or "auto" = let the planner pick
    dry_run: bool = True


class Metrics(BaseModel):
    sharpe: float | None = None
    fitness: float | None = None
    turnover: float | None = None  # percent (24) or fraction (0.24)
    sub_universe_sharpe: float | None = None
    self_correlation: float | None = None
    max_weight: float | None = None
    correlated_sharpe: float | None = None


class ResultIn(BaseModel):
    alpha_id: int
    text: str | None = None
    metrics: Metrics | None = None
    save: bool = True


class SubmissionIn(BaseModel):
    outcome: Literal["passed", "failed"]
    test: Literal["self_correlation"] | None = None  # None: another test
    reason: str = Field(default="", max_length=500)


class SubmissionOrderIn(BaseModel):
    order: list[int] = Field(max_length=500)
    per_day: int = Field(1, ge=1, le=MOST_A_DAY)


class ScoreIn(BaseModel):
    day: date
    score: float | None = Field(None, ge=0, le=1e9)


class SubmittedIn(BaseModel):
    submitted: bool = True


class BlendUseIn(BaseModel):
    use: bool


class YieldIn(BaseModel):
    family: str = Field(max_length=100)
    avoid: bool


class ChildIn(BaseModel):
    code: str
    change_note: str | None = None


class SimulateIn(BaseModel):
    alpha_id: int


class ResearchIn(BaseModel):
    max_runs: int = Field(ge=1, le=MAX_ROUND_SIMULATIONS)  # what the page showed


class CodeIn(BaseModel):
    code: str = Field(max_length=20_000)
    family: str | None = None  # None or "auto" = infer it from the datasets
    parent_id: int | None = None
    change_note: str | None = Field(default=None, max_length=500)


class LoginIn(BaseModel):
    """Both empty = sign in with the saved login."""

    email: str = Field(default="", max_length=200)
    password: SecretStr = Field(default=SecretStr(""), max_length=500)


class HurdlesTextIn(BaseModel):
    text: str


class HurdlesValuesIn(BaseModel):
    values: dict[str, Any]


# ---- serializers ---------------------------------------------------------------------------
def lint_dict(lr: LintResult) -> dict:
    def issue(i, level: str) -> dict:
        return {"code": i.code, "message": i.message, "fix": i.fix, "level": level}

    return {
        "ok": lr.ok,
        "inlined": lr.inlined,
        "issues": [issue(i, "error") for i in lr.errors]
        + [issue(i, "warning") for i in lr.warnings],
    }


def plan_dict(plan: FixPlan) -> dict:
    return {
        "order": plan.order,
        "refused": plan.refused,
        "notes": plan.notes,
        "candidates": [
            {
                "label": c.label,
                "code": c.code,
                "target": c.target,
                "rung": c.rung,
                "change_note": c.change_note,
                "saved_note": fix_note(c.rung, c.target, c.change_note),
                "correlation_note": c.correlation_note,
                "warnings": c.warnings,
            }
            for c in plan.candidates
        ],
    }


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def settings_rows() -> list[dict]:
    return [{"name": k, "value": v} for k, v in IDEA_SETTINGS]


# ---- app -----------------------------------------------------------------------------------
def create_app(
    root: Path | None = None,
    *,
    client_factory: ClientFactory | None = None,
    credentials: CredentialStore | None = None,
    brain_factory: BrainFactory | None = None,
    autostart: bool = True,
    config: AppConfig | None = None,
    demo: bool = False,
):
    """The control panel app. ``client_factory(cfg)`` builds the LLM client,
    ``brain_factory(cfg)`` the BRAIN client and ``credentials`` the keyring wrapper (tests
    swap all three; ``autostart=False`` keeps simulations off the background thread).
    ``config`` replaces everything read from the project's files and the environment, and
    ``demo`` labels the pages, turns the sign-in off and leaves out links to BRAIN."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        research.close()
        if cache.get("store") is not None:
            cache["store"].engine.dispose()  # let go of the log file

    app = FastAPI(
        title="BRAIN alpha agent",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    make_client = client_factory or client_from_config
    cache: dict[str, Any] = {}
    creds = credentials or CredentialStore()
    pace = Pace()  # one for every BRAIN client here, so their requests keep their distance

    def make_brain(c: AppConfig) -> BrainClient:
        client = (
            brain_factory(c) if brain_factory else brain_client_from_config(c, credentials=creds)
        )
        client.pace = pace
        return client

    @app.middleware("http")
    async def json_writes_only(request: Request, call_next):
        if demo and request.url.path.startswith(("/api/brain/login", "/api/brain/logout")):
            # so that nobody types a real password into the demo
            return JSONResponse({"detail": "The demo has no sign-in."}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            ctype = request.headers.get("content-type", "")
            if not ctype.startswith("application/json"):
                return JSONResponse({"detail": "send JSON"}, status_code=415)
            origin = request.headers.get("origin")
            if origin is not None and (
                urlsplit(origin).scheme != "http"
                or urlsplit(origin).netloc != request.headers.get("host")
            ):
                return JSONResponse({"detail": "request from another site"}, status_code=403)
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_body(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # the default answer repeats the input, which could be a password
        where = sorted({str(e["loc"][-1]) for e in exc.errors()})
        return JSONResponse({"detail": f"invalid request: {', '.join(where)}"}, status_code=422)

    def cfg() -> AppConfig:
        return config or load_config(root)

    def store() -> Store:
        path = cfg().data_dir
        if cache.get("store_path") != path:
            cache["store"], cache["store_path"] = Store.in_dir(path), path
        cache["store"].hurdles = load_hurdles(cfg().root)
        return cache["store"]

    def kb() -> KnowledgeBase:
        folder, unavailable = cfg().knowledge_dir, load_unavailable(cfg().root)
        universe = load_hurdles(cfg().root).universe_size
        stamp = (
            folder,
            unavailable,
            universe,
            max((p.stat().st_mtime for p in folder.rglob("*") if p.is_file()), default=0.0)
            if folder.is_dir()
            else 0.0,
            store().last_result(),
        )
        if cache.get("kb_stamp") != stamp:
            known = add_confirmed(KnowledgeBase(folder, unavailable=unavailable).load(), store())
            cache["kb"] = add_learned(known, store(), universe)
            cache["kb_stamp"] = stamp
        return cache["kb"]

    def alpha_page(brain_id: str | None) -> str | None:
        return None if demo or not brain_id else ALPHA_PAGE + quote(brain_id, safe="")

    def memory(judged: bool = False) -> Memory:
        """``judged``: also with which failed ideas a blend can use, for counting the dead."""
        usable = evidence().usable if judged else ()
        return Memory.load(store(), kb(), load_hurdles(cfg().root), usable)

    def bad(status: int, message: str):
        raise HTTPException(status_code=status, detail=message)

    # ---- meta ------------------------------------------------------------------------
    @app.get("/api/meta")
    def meta() -> dict:
        c = cfg()
        knowledge = kb()
        return {
            "models": [
                {"tier": m.tier, "model": m.model, "daily_budget": m.daily_budget, "rpm": m.rpm}
                for m in h.model_choices(c)
            ],
            "keys": h.key_status(c),
            "demo": demo,
            "families": list(FAMILIES),
            "max_ideas": MAX_IDEAS,
            "candidates": CANDIDATES,
            "settings": settings_rows(),
            "kb_fields": len(knowledge.fields),
        }

    # ---- overview --------------------------------------------------------------------
    @app.get("/api/overview")
    def overview() -> dict:
        c = cfg()
        data = h.overview(store(), load_hurdles(c.root), FAMILIES, EXHAUSTED_AFTER, memory(True))
        found = rounds()["rounds"]
        missing = profits_status()["missing"]
        s = store()
        # rounds from before single signals were asked for hold blends: not the next thing to test
        ready = [i for i in (found[0]["ready"] if found else []) if is_single(s.get(i).code_inline)]
        last = research.snapshot()
        busy = last is not None and last["status"] == "running"
        due = due_today(planned()) if s.ready() else None
        data["next"] = h.next_move(
            h.history_rows(s), ready, missing, blend_report().to_dict(), busy, due
        )
        return data

    # ---- generate --------------------------------------------------------------------
    def idea_rules(ahead: bool = False) -> dict:
        """What every round of ideas is planned and checked with."""
        c, s = cfg(), store()
        return {
            "themes": load_themes(c.root, s, kb()),
            "families": load_families(c.root),
            "used_up": yields_to_avoid(c.root, s),
            "same": load_same_measure(c.root),
            "one_tests": () if ahead else load_hurdles(c.root).one_tests,
            "usable": evidence().usable,
            "mix": partial(mix_slots, ahead=ahead) if load_hurdles(c.root).adjust_plan else None,
        }

    def new_ideas(
        client, n: int, family: str | None, model: str | None, dry_run: bool = False, **stock
    ):
        return generate_round(
            client,
            kb(),
            store(),
            load_hurdles(cfg().root),
            n=n,
            family=family,
            model=model,
            dry_run=dry_run,
            **idea_rules(),
            **stock,
        )

    def mix_slots(plan, datasets: list[str], ahead: bool = False):
        found = evidence()
        hurdles = load_hurdles(cfg().root)
        wide = well_covered(datasets, kb(), hurdles, found)
        plan.reopened = wide_fields(plan.reopened, kb(), hurdles, found)
        return plan_mix(found, wide, plan, past=store().mixes(ahead))

    @app.get("/api/plan")
    def next_plan() -> dict:
        """What the next round of ideas would ask for, and why. Asks nobody anything."""
        plan = new_ideas(None, Budget.of(MAX_ROUND_SIMULATIONS).ideas, None, None, True)[0].plan
        mix = plan.mix.to_dict() if plan.mix else None
        closing = [{"label": kind_of(d), "name": d, "why": w} for d, w in plan.closing.items()]
        learned = [
            {"field": f, "share": x.share, "noted": x.noted, "alpha": x.alpha}
            for f, x in sorted(kb().learned.items())
        ]
        return {
            "mix": mix,
            "closed_themes": plan.closed_themes,
            "closing": closing,
            "coverage": learned,
        }

    @app.post("/api/generate")
    def generate(body: GenerateIn):
        c = cfg()
        family = None if body.family in (None, "", "auto") else body.family
        if family is not None and family not in FAMILIES:
            bad(422, f"unknown family '{family}'")
        choices = {m.tier: m for m in h.model_choices(c)}
        choice = choices.get(body.tier) if body.tier else next(iter(choices.values()), None)
        if body.tier and choice is None:
            bad(422, f"no model configured for tier '{body.tier}'")
        if kb().is_empty:
            bad(409, "The knowledge base is empty: add your field lists to private/knowledge/.")
        try:
            client = None if body.dry_run else make_client(c)
            result, system, prompt = new_ideas(
                client, body.n, family, choice.model if choice else None, body.dry_run
            )
        except QuotaExceeded as exc:
            bad(429, str(exc))
        except LLMError as exc:
            technical = str(exc) if exc.plain else None
            return JSONResponse(
                {"detail": exc.plain or str(exc), "technical": technical}, status_code=502
            )
        except ValueError as exc:
            bad(422, str(exc))
        plan = result.plan
        asked = choice.model if choice else None
        return {
            "round_id": result.round_id,
            "dry_run": body.dry_run,
            "model": result.model or asked,
            "answered": who_answered(c, asked, result.model) if result.model else None,
            "attempts": result.attempts,
            "plan": {
                "slots": [
                    {"family": s.family, "dataset": s.dataset, "horizon": s.horizon}
                    for s in plan.slots
                ],
                "notes": plan.notes,
            },
            "system": system if body.dry_run else None,
            "prompt": prompt if body.dry_run else None,
            "ideas": [
                {
                    "kept": idea.kept,
                    "version": idea.version,
                    "alpha_id": idea.alpha_id,
                    "duplicate_of": idea.duplicate_of,
                    "family": idea.family,
                    "dataset": idea.dataset,
                    "horizon": idea.horizon,
                    "fields": idea.fields,
                    "expression": idea.lint.inlined or idea.idea.expression,
                    "intuition": idea.idea.economic_intuition,
                    "position": idea.idea.position,
                    "theme": idea.theme,
                    "notes": idea.notes,
                    "why": idea.why,
                    "against": idea.against,
                    "outranked": idea.outranked,
                    "problems": idea.problems,
                    "lint": lint_dict(idea.lint),
                }
                for idea in result.ideas
            ],
            "settings": settings_rows(),
        }

    # ---- stock of ideas --------------------------------------------------------------
    preparation = Preparation(background=autostart)

    def why_no_preparation() -> str | None:
        c = cfg()
        strong = next((m for m in h.model_choices(c) if m.tier == "strong"), None)
        if strong is None:
            return "No strong model is set up. Set LLM_MODEL_STRONG in credentials.env."
        if kb().is_empty:
            return "The knowledge base is empty."
        if research.active():
            return "A research round is running. Prepare ideas when it has finished."
        return None

    @app.get("/api/stock")
    def stock() -> dict:
        """The ideas that wait for a round, and how the last request for more went."""
        return {
            "ideas": shelf(store(), kb()),
            "enough": ENOUGH * Budget.of(MAX_ROUND_SIMULATIONS).ideas,
            "why_not": why_no_preparation(),
            "model": cfg().llm_model_strong,
            **preparation.status(),
        }

    @app.post("/api/stock/prepare")
    def prepare_ideas() -> dict:
        """The user's click: one set of ideas from a strong model, stored and not simulated."""
        if why := why_no_preparation():
            bad(409, why)

        def work(tell) -> dict:
            c = cfg()
            client = make_client(c)
            client.on_wait = tell
            hurdles = load_hurdles(c.root)
            return prepare(
                client, kb(), store(), hurdles, model=c.llm_model_strong, **idea_rules(ahead=True)
            )

        if not preparation.start(work):
            bad(409, "Ideas are being prepared already.")
        return stock()

    # ---- single tests ----------------------------------------------------------------
    singles_lock = threading.Lock()

    def listed_tests():
        rules = idea_rules()
        kept = {k: rules[k] for k in ("themes", "families", "used_up", "same")}
        return single_tests(kb(), store(), load_hurdles(cfg().root), **kept)

    def why_no_single_test() -> str | None:
        st, last = brain_status(), research.snapshot()
        if last and last["status"] == "running":
            return "A research round is running. Test these when it has finished."
        if preparation.busy:
            return PREPARING
        if not st["logged_in"]:
            return NO_LOGIN
        if st["queued"] or profits.busy() or Ledger.in_dir(cfg().data_dir).running():
            return "A simulation is still running. Start when it has finished."
        return None if st["remaining"] else "No simulations left today (UTC)."

    @app.get("/api/single-tests")
    def single_tests_status() -> dict:
        """The user's list of single tests: which wait, and what came of the others."""
        tests, s = listed_tests(), store()
        busy = queue.active_alphas()
        running = {j["alpha_id"] for j in queue.snapshot() if j["status"] == "running"}
        used = evidence().usable if any(t.grade for t in tests) else ()
        have, ids = ProfitCache(cfg().data_dir), brain_ids(s)
        rows = []
        for t in tests:
            state, useful = t.state, None
            if t.alpha_id in busy:
                state = "running" if t.alpha_id in running else "queued"
            elif t.grade and t.alpha_id in ids and have.has(t.alpha_id, ids[t.alpha_id]):
                useful = s.get(t.alpha_id).lineage_id in used
            rows.append(
                {
                    "name": t.name,
                    "reason": t.reason,
                    "code": t.code,
                    "state": state,
                    "why": t.why if state == BLOCKED else "",
                    "alpha_id": t.alpha_id,
                    "sharpe": t.sharpe,
                    "fitness": t.fitness,
                    "grade": t.grade,
                    "useful": useful,  # None: not known without its daily profits
                }
            )
        waiting = sum(r["state"] == WAITS for r in rows)
        return {
            "tests": rows,
            "waiting": waiting,
            "next": min(MAX_ROUND_SIMULATIONS, runs_free(), waiting),
            "why_not": why_no_single_test(),
            "busy": any(r["state"] in ("running", "queued") for r in rows),
        }

    @app.post("/api/single-tests/run")
    def single_tests_run(body: ResearchIn) -> dict:
        """The user's click: the next tests of the list, never more than the page showed."""
        with singles_lock:
            if why := why_no_single_test():
                bad(409, why)
            n = min(body.max_runs, MAX_ROUND_SIMULATIONS, runs_free())
            picked = save_tests(listed_tests(), n, store())
            if not picked:
                bad(409, "No single test waits.")
            for alpha_id in picked:
                queue.enqueue(alpha_id)
        return single_tests_status()

    @app.get("/api/used-up")
    def used_up() -> list[dict]:
        """Yields that count as used up, and whether the user stays away from them."""
        avoided = yields_to_avoid(cfg().root, store())
        return [{"family": n, "avoid": n in avoided} for n in load_used_up(cfg().root)]

    @app.post("/api/used-up")
    def set_used_up(body: YieldIn) -> list[dict]:
        if body.family not in load_used_up(cfg().root):
            bad(404, f"'{body.family}' is not listed as used up")
        store().avoid_yield(body.family, body.avoid)
        return used_up()

    @app.get("/api/themes")
    def themes() -> dict:
        found, once = load_themes(cfg().root, store(), kb()), load_hurdles(cfg().root).one_tests
        ran = {n.casefold() for n in run_once(store(), kb(), once).values()}
        listed = {n.casefold() for n, _ in once}
        return {
            "path": THEMES_PATH.as_posix(),
            "note": ONLY_EXAMPLES if only_examples(cfg().root) else None,
            "themes": [
                {
                    "name": t.name,
                    "text": t.text,
                    "tried": t.tried or t.name.casefold() in ran,
                    "single": t.name.casefold() in listed,
                    "missing": t.missing,
                    "evidence": t.evidence,
                    "alphas": t.alphas,
                }
                for t in found
            ],
        }

    @app.get("/api/dropped")
    def dropped() -> list[dict]:
        """Generated ideas that were not saved, and why."""
        return [
            {
                "round_id": d.round_id,
                "created": d.created_at.isoformat(),
                "family": d.family,
                "dataset": d.dataset,
                "expression": d.expression,
                "intuition": d.intuition,
                "reasons": d.reasons,
                "outranked": was_outranked(d.reasons),
            }
            for d in store().dropped()
        ]

    # ---- alphas & results ------------------------------------------------------------
    @app.get("/api/alphas")
    def alphas() -> list[dict]:
        rows = {r["id"]: r for r in h.history_rows(store(), memory())}
        return [
            {
                "id": a.id,
                "version": a.version,
                "lineage": a.lineage_id,
                "code": a.code_inline,
                "family": rows.get(a.id, {}).get("family"),
                "grade": rows.get(a.id, {}).get("grade"),
                "sharpe": rows.get(a.id, {}).get("sharpe"),
                "ready": rows.get(a.id, {}).get("grade") is None and lint(a.code_inline, kb()).ok,
            }
            for a in sorted(store().alphas(), key=lambda a: -a.id)
        ]

    def next_version(parent_id: int | None) -> int:
        if parent_id is None:
            return 1
        parent = store().get(parent_id)
        if parent is None:
            bad(404, f"alpha #{parent_id} not found")
        cap = load_hurdles(cfg().root).max_version
        if parent.version >= cap:
            bad(
                422,
                f"Alpha #{parent_id} is already v{parent.version}, the last version allowed"
                f" (v{cap}). Save this as a new idea instead.",
            )
        return parent.version + 1

    @app.post("/api/check")
    def check(body: CodeIn) -> dict:
        """Lint any code while it is being typed. Saves nothing."""
        lr = lint(body.code, kb())
        info = describe_code(lr.inlined, kb()) if lr.inlined else None
        same = store().find_by_hash(lr.ast_hash) if lr.ast_hash else None
        near = None
        if lr.ok and same is None:
            cap = load_hurdles(cfg().root).max_version
            open_ = [a for a in store().alphas() if a.version < cap]
            near = similar_alpha(lr.inlined, open_, kb())
        return {
            "lint": lint_dict(lr),
            "info": info,
            "similar": {"id": near.id, "version": near.version} if near else None,
            "existing": {"id": same.id, "version": same.version} if same else None,
        }

    @app.post("/api/alphas")
    def add_alpha(body: CodeIn) -> dict:
        family = None if body.family in (None, "", "auto") else body.family
        if family is not None and family not in FAMILIES:
            bad(422, f"unknown family '{family}'")
        lr = lint(body.code, kb())
        if not lr.ok:
            bad(422, "; ".join(f"{i.code}: {i.message}" for i in lr.errors))
        next_version(body.parent_id)
        alpha, existed = save_pasted(
            store(),
            kb(),
            body.code,
            lr,
            family=family,
            parent_id=body.parent_id,
            change_note=body.change_note or None,
        )
        return {"id": alpha.id, "version": alpha.version, "existed": existed}

    @app.post("/api/results")
    def results(body: ResultIn) -> dict:
        s = store()
        alpha = s.get(body.alpha_id)
        if alpha is None:
            bad(404, f"alpha #{body.alpha_id} not found")
        if body.text and body.text.strip():
            result, raw = parse_results(body.text), body.text
        elif body.metrics is not None:
            result, raw = result_from_values(**body.metrics.model_dump()), None
        else:
            bad(422, "paste a results block or enter some metrics")
        if result.is_empty():
            bad(422, "No metrics found in what you gave.")
        hurdles = load_hurdles(cfg().root)
        rec = record_result(s, body.alpha_id, result, hurdles, raw_text=raw, save=body.save)
        return result_payload(alpha, result, rec.evaluation, saved=rec.saved)

    def result_payload(alpha, result, evaluation, *, saved: bool, source: str = "paste") -> dict:
        s = store()
        hurdles = load_hurdles(cfg().root)
        lr = lint(alpha.code_inline, kb())
        submitted = alpha.id in s.submitted()
        fix_plan = None
        if lr.ok:
            _, fix_plan = diagnose(s, kb(), lr, evaluation, hurdles)
        return {
            "alpha": {"id": alpha.id, "version": alpha.version, "code": alpha.code_inline},
            "saved": saved,
            "source": source,
            "warnings": result.warnings,
            "evaluation": h.evaluation_dict(evaluation),
            "gauges": {"turnover": h.turnover_band(result, hurdles)},
            "plan": plan_dict(fix_plan) if fix_plan else None,
            "next": h.next_action(
                evaluation,
                fix_plan,
                passed=bool(result.verdict and result.verdict.outcome == "passed"),
                submitted=submitted,
            ),
            "yearly": h.yearly_rows(result),
            "correlated": [
                {**c, "url": alpha_page(c["id"])} for c in h.correlated_rows(result, hurdles)
            ],
            "self_correlation": result.self_correlation,
            "verdict": result.verdict.model_dump() if result.verdict else None,
            "submitted": submitted,
            "ready": alpha.id in s.ready(),
            "tried": [
                {"id": r["id"], "version": r["version"], "sharpe": r["sharpe"]}
                for r in h.history_rows(s)
                if r["parent"] == alpha.id and r["grade"] is not None
            ],
            "lint": lint_dict(lr),
            "settings": settings_rows(),
        }

    @app.get("/api/alphas/{alpha_id}/latest")
    def latest_result(alpha_id: int) -> dict:
        s = store()
        alpha = s.get(alpha_id)
        if alpha is None:
            bad(404, f"alpha #{alpha_id} not found")
        rows = s.results_for(alpha_id)
        if not rows:
            return {"alpha": {"id": alpha.id, "version": alpha.version}, "evaluation": None}
        last = rows[-1]
        result = s.read(last)
        source = "brain" if (last.raw_text or "").startswith('{"source":"BRAIN API"') else "paste"
        out = result_payload(
            alpha, result, evaluate(result, load_hurdles(cfg().root)), saved=True, source=source
        )
        out["recorded"] = _iso(last.created_at)
        brain_id = json.loads(last.raw_text).get("brain_alpha_id") if source == "brain" else None
        out["brain_url"] = alpha_page(brain_id)
        return out

    @app.post("/api/alphas/{alpha_id}/submission")
    def record_submission(alpha_id: int, body: SubmissionIn) -> dict:
        """What the user read on the BRAIN website; nothing is sent there."""
        s = store()
        if s.get(alpha_id) is None:
            bad(404, f"alpha #{alpha_id} not found")
        try:
            s.add_submission(alpha_id, body.outcome, test=body.test, reason=body.reason)
        except ValueError as exc:
            bad(422, str(exc))
        return latest_result(alpha_id)

    # ---- plan of submissions: only notes, nothing is sent to BRAIN ---------------------
    def planned() -> dict:
        c, s, now = cfg(), store(), datetime.now(UTC)
        history, hurdles = ProfitCache(c.data_dir), load_hurdles(c.root)
        stamp = (report_stamp(s, history), hurdles.model_dump_json(), brain_day(now))
        if cache.get("planned_stamp") != stamp:
            cache["planned"], cache["planned_stamp"] = (
                submission_plan(s, history, hurdles, now),
                stamp,
            )
        return cache["planned"]

    @app.get("/api/submissions")
    def submissions() -> dict:
        out = planned()
        for row in out["rows"]:
            row["url"] = alpha_page(row["brain_id"])
        return out

    @app.post("/api/submissions/order")
    def order_submissions(body: SubmissionOrderIn) -> dict:
        """The user's own order. An empty list goes back to the suggested one."""
        s = store()
        if len(set(body.order)) != len(body.order) or not set(body.order) <= s.ready():
            bad(422, "The order may hold each waiting alpha once. Reload the page.")
        s.plan_submissions(body.order, body.per_day)
        return submissions()

    @app.post("/api/submissions/score")
    def note_score(body: ScoreIn) -> dict:
        store().note_score(body.day, body.score)
        return submissions()

    @app.post("/api/alphas/{alpha_id}/submitted")
    def mark_submitted(alpha_id: int, body: SubmittedIn) -> dict:
        """The user's own note that they submitted it on the website. Nothing is sent there."""
        s = store()
        if s.get(alpha_id) is None:
            bad(404, f"alpha #{alpha_id} not found")
        try:
            s.mark_submitted(alpha_id, body.submitted)
        except ValueError as exc:
            bad(422, str(exc))
        return latest_result(alpha_id)

    @app.post("/api/alphas/{alpha_id}/blend-use")
    def blend_use(alpha_id: int, body: BlendUseIn) -> dict:
        """Keep a signal out of blend suggestions, or use it again."""
        s = store()
        if s.get(alpha_id) is None:
            bad(404, f"alpha #{alpha_id} not found")
        s.use_in_blends(alpha_id, body.use)
        return blends()

    @app.post("/api/alphas/{alpha_id}/children")
    def add_child(alpha_id: int, body: ChildIn) -> dict:
        s = store()
        if s.get(alpha_id) is None:
            bad(404, f"alpha #{alpha_id} not found")
        lr = lint(body.code, kb())
        if not lr.ok:
            bad(422, "; ".join(f"{i.code}: {i.message}" for i in lr.errors))
        alpha, existed = s.add_alpha(
            code_original=body.code,
            code_inline=lr.inlined,
            ast_hash=lr.ast_hash,
            parent_id=alpha_id,
            change_note=body.change_note,
        )
        return {"id": alpha.id, "version": alpha.version, "existed": existed}

    # ---- history ---------------------------------------------------------------------
    @app.get("/api/history")
    def history() -> dict:
        rows = h.history_rows(store(), memory())
        for r in rows:
            r["created"] = _iso(r["created"])
        return {
            "rows": rows,
            "families": sorted({r["family"] or "unknown" for r in rows}),
            "datasets": sorted({r["dataset"] or "unknown" for r in rows}),
            "grades": sorted({r["grade"] or "untested" for r in rows}),
        }

    @app.get("/api/lineage/{lineage_id}")
    def lineage(lineage_id: int) -> dict:
        s = store()
        rows = h.lineage_rows(h.history_rows(s, memory()), lineage_id)
        if not rows:
            bad(404, f"lineage {lineage_id} not found")
        out = []
        for r in rows:
            alpha = s.get(r["id"])
            res = s.results_for(r["id"])
            out.append(
                {
                    **r,
                    "created": _iso(r["created"]),
                    "intuition": alpha.intuition if alpha else None,
                    "results": len(res),
                }
            )
        return {"lineage": lineage_id, "versions": out}

    # ---- hurdles ---------------------------------------------------------------------
    @app.get("/api/hurdles")
    def hurdles_get() -> dict:
        c = cfg()
        text = h.read_hurdles_text(c.root)
        parsed, problems = h.validate_hurdles_text(text)
        current = parsed or load_hurdles(c.root)
        return {
            "path": h.hurdles_path(c.root).relative_to(c.root).as_posix(),
            "text": text,
            "values": h.hurdles_values(current),
            "fields": [
                {"key": k, "label": label, "group": group, "kind": kind}
                for k, label, group, kind in h.HURDLE_FIELDS
            ],
            "problems": problems,
            "summary": current.summary(),
        }

    @app.post("/api/hurdles/validate")
    def hurdles_validate(body: HurdlesTextIn) -> dict:
        parsed, problems = h.validate_hurdles_text(body.text)
        return {"ok": not problems, "problems": problems, "summary": parsed and parsed.summary()}

    def _save(text: str) -> dict:
        saved, problems = h.save_hurdles_text(cfg().root, text)
        if problems:
            return JSONResponse({"ok": False, "problems": problems}, status_code=422)
        return {"ok": True, "values": h.hurdles_values(saved), "summary": saved.summary()}

    @app.put("/api/hurdles")
    def hurdles_put(body: HurdlesTextIn):
        return _save(body.text)

    @app.put("/api/hurdles/values")
    def hurdles_put_values(body: HurdlesValuesIn):
        c = cfg()
        try:
            text = h.update_hurdles_text(h.read_hurdles_text(c.root), body.values)
        except ValueError as exc:
            return JSONResponse({"ok": False, "problems": [str(exc)]}, status_code=422)
        return _save(text)

    # ---- quota -----------------------------------------------------------------------
    @app.get("/api/quota")
    def quota() -> dict:
        tracker = quota_from_config(cfg())
        tiers = {m.model: m.tier for m in h.model_choices(cfg())}
        reset = next_reset(tracker.clock())
        uk, pacific = h.reset_times(reset)
        return {
            "models": [
                {
                    "model": r.model,
                    "tier": tiers.get(r.model),
                    "used": r.used,
                    "budget": r.budget,
                    "remaining": r.remaining,
                    "last_minute": r.last_minute,
                    "rpm": r.rpm,
                    "errors": r.errors,
                    "skipped": r.skipped,
                }
                for r in tracker.summary()
            ],
            "calls": [
                {
                    "model": c["model"],
                    "at": datetime.fromtimestamp(c["ts"], h.UK).strftime("%H:%M:%S"),
                    "seconds": None if c["ended"] is None else round(c["ended"] - c["ts"]),
                    "status": c["status"],
                    "ok": bool(c["ok"]),
                    "error": c["error"],
                }
                for c in tracker.latest()
            ],
            "reset_uk": uk,
            "reset_pacific": pacific,
            "reset_iso": reset.isoformat(),
        }

    # ---- BRAIN ----------------------------------------------------------------------
    state: dict[str, Any] = {"client": None}
    login_lock = threading.Lock()

    brain_lock = threading.Lock()  # a simulation and a profit download never overlap
    profits = HistoryDownload(
        make_client=lambda: make_brain(cfg()),
        busy=lambda: Ledger.in_dir(cfg().data_dir).running() is not None,
        lock=brain_lock,
    )
    app.state.profits = profits

    def run_job(job, progress):
        progress("waiting for the profit download" if brain_lock.locked() else "starting", 0)
        with brain_lock:
            if job.round_id is not None and research.stopping():
                raise RoundOver("the research round was stopped")
            return run_simulation(job, progress)

    def run_simulation(job, progress):
        """Runs on the queue's single thread: one BRAIN client, reused between jobs."""
        c = cfg()
        if state["client"] is None:
            state["client"] = make_brain(c)
        limits = load_limits(c.root)
        knowledge = kb()
        return simulate_alpha(
            client=state["client"],
            ledger=Ledger.in_dir(c.data_dir),
            store=store(),
            kb=knowledge,
            hurdles=load_hurdles(c.root),
            alpha_id=job.alpha_id,
            cap=limits.daily_cap,
            knowledge_dir=c.knowledge_dir,
            round_id=job.round_id,
            on_progress=progress,
        )

    queue = SimulationQueue(
        run_job, autostart=autostart, stop_after=load_limits(cfg().root).max_consecutive_errors
    )
    app.state.brain_queue = queue

    def brain_status() -> dict:
        c = cfg()
        limits = load_limits(c.root)
        ledger = Ledger.in_dir(c.data_dir)
        used = ledger.used_today()
        expires = read_session_expiry(session_path(c))
        now = datetime.now().timestamp()
        email = creds.email()
        return {
            "logged_in": bool(email) and creds.has_credentials(),
            "email": h.mask_email(email),
            "session_active": expires is not None and expires > now + 120,
            "session_expires": datetime.fromtimestamp(expires).isoformat() if expires else None,
            "used_today": used,
            "cap": limits.daily_cap,
            "remaining": max(limits.daily_cap - used, 0),
            "queued": queue.pending(),
            "reset_iso": ledger.next_reset().isoformat(),
            "limits": {
                "in_flight": limits.in_flight,
                "poll_seconds": limits.poll_seconds,
                "max_retries": limits.max_retries,
                "max_consecutive_errors": limits.max_consecutive_errors,
            },
        }

    @app.get("/api/brain")
    def brain() -> dict:
        data = brain_status()
        data["jobs"] = queue.snapshot()
        return data

    @app.post("/api/brain/simulate")
    def brain_simulate(body: SimulateIn) -> dict:
        s = store()
        alpha = s.get(body.alpha_id)
        if alpha is None:
            bad(404, f"alpha #{body.alpha_id} not found")
        lr = lint(alpha.code_inline, kb())
        if not lr.ok:
            bad(422, str(LintRefused(lr)))
        st = brain_status()
        if not st["logged_in"]:
            bad(409, NO_LOGIN)
        job, created = queue.enqueue(body.alpha_id)
        if created and st["used_today"] + queue.waiting() > st["cap"]:
            queue.cancel(job.id)
            bad(429, f"Daily cap: {st['used_today']} of {st['cap']} simulations used today (UTC).")
        return {"job": job.to_dict(datetime.now().timestamp()), "created": created}

    @app.post("/api/brain/jobs/{job_id}/cancel")
    def brain_cancel(job_id: int) -> dict:
        if not queue.cancel(job_id):
            bad(409, "Only a job that is still waiting can be cancelled.")
        return {"ok": True}

    @app.post("/api/brain/cancel-waiting")
    def brain_cancel_waiting() -> dict:
        return {"cancelled": queue.cancel_waiting()}

    # ---- profit history --------------------------------------------------------------
    @app.get("/api/profits")
    def profits_status() -> dict:
        c, s = cfg(), store()
        cache_, own = ProfitCache(c.data_dir), brain_ids(s)
        missing = len(profits.missing(s, cache_))
        gap = max(MIN_SPACING, load_limits(c.root).poll_seconds)
        return {
            **profits.snapshot(),
            "have": len(own) - missing,
            "own": len(own),
            "missing": missing,  # one request each
            "seconds": round(max(missing - 1, 0) * gap),
            "gap": gap,
        }

    @app.post("/api/profits/fetch")
    def profits_fetch() -> dict:
        """The user's click: read the missing histories of their own alphas, politely."""
        c, s = cfg(), store()
        if not brain_status()["logged_in"]:
            bad(409, NO_LOGIN)
        if queue.pending() or profits.busy():
            bad(409, "A simulation is running. Try again when it has finished.")
        if not profits.missing(s, ProfitCache(c.data_dir)):
            bad(409, "Every profit history is already saved.")
        if not profits.begin(s, ProfitCache(c.data_dir), background=autostart):
            bad(409, "A download is already running.")
        return profits_status()

    @app.post("/api/profits/stop")
    def profits_stop() -> dict:
        profits.stop()
        return profits_status()

    def blend_report():
        """The finder's report, worked out again only when the log or the settings changed."""
        c, s = cfg(), store()
        history, hurdles = ProfitCache(c.data_dir), load_hurdles(c.root)
        avoided = yields_to_avoid(c.root, s)
        stamp = (report_stamp(s, history), hurdles.model_dump_json(), id(kb()), str(avoided))
        if cache.get("blends_stamp") != stamp:
            cache["blends"] = find_blends(s, kb(), hurdles, history, used_up=avoided)
            cache["blends_stamp"] = stamp
        return cache["blends"]

    def luck_now():
        """Only the blend page shows it, and it takes a second or two."""
        report = blend_report()
        if cache.get("luck_of") is not report:
            c = cfg()
            history, hurdles = ProfitCache(c.data_dir), load_hurdles(c.root)
            cache["luck"], cache["luck_of"] = luck_levels(store(), history, hurdles), report
        return cache["luck"]

    def evidence():
        """What every tested signal adds to the submitted and ready alphas (adapt.py)."""
        c, s = cfg(), store()
        history, hurdles = ProfitCache(c.data_dir), load_hurdles(c.root)
        stamp = (report_stamp(s, history), hurdles.model_dump_json(), id(kb()))
        if cache.get("evidence_stamp") != stamp:
            cache["evidence"] = load_evidence(s, kb(), hurdles, history)
            cache["evidence_stamp"] = stamp
        return cache["evidence"]

    @app.get("/api/blends")
    def blends() -> dict:
        """Blends of tested signals, estimated from the saved profit histories."""
        data, luck = blend_report().to_dict(), luck_now()
        for b in data["blends"] if luck else ():
            b["luck"] = luck["blend"].to_dict(b["estimate"]["sharpe"])
        data["luck"] = luck and {
            **luck,
            "single": luck["single"].to_dict(luck["best_sharpe"]),
            "blend": luck["blend"].to_dict(),
        }
        return data

    @app.get("/api/track-record")
    def record() -> dict:
        """What came of all ideas and blends so far, in numbers."""
        data = track_record(store(), blend_report().check, evidence())
        return {**data, "sharpe_min": load_hurdles(cfg().root).sharpe_min}

    # ---- whole rounds ----------------------------------------------------------------
    def round_state(round_id: str, ideas: list) -> dict:
        """What a whole-round run would do: which ideas are ready, and which are left out."""
        s, active = store(), queue.active_alphas()
        ready, tested, blocked, queued = [], [], [], []
        for alpha_id in dict.fromkeys(i.alpha_id for i in ideas):
            alpha = s.get(alpha_id)
            if alpha is None:
                continue
            if s.results_for(alpha_id):
                tested.append(alpha_id)
            elif alpha_id in active:
                queued.append(alpha_id)
            elif not lint(alpha.code_inline, kb()).ok:
                blocked.append(alpha_id)
            else:
                ready.append(alpha_id)
        return {
            "round_id": round_id,
            "created": _iso(ideas[0].created_at),
            "ready": ready,
            "tested": tested,
            "blocked": blocked,
            "queued": queued,
        }

    def rounds_by_id() -> dict[str, list]:
        out: dict[str, list] = {}
        for idea in store().ideas():
            if idea.round_id != PASTED:
                out.setdefault(idea.round_id, []).append(idea)
        return out

    def runs_free() -> int:
        st = brain_status()
        return max(st["cap"] - st["used_today"] - queue.waiting(), 0)

    @app.get("/api/rounds")
    def rounds() -> dict:
        """Generated rounds, newest first, with what is still to simulate."""
        found = [round_state(rid, ideas) for rid, ideas in rounds_by_id().items()]
        return {"rounds": found[::-1], "runs_free": runs_free()}

    @app.post("/api/rounds/{round_id}/simulate")
    def simulate_round(round_id: str) -> dict:
        ideas = rounds_by_id().get(round_id)
        if not ideas:
            bad(404, f"round {round_id} not found")
        if not brain_status()["logged_in"]:
            bad(409, NO_LOGIN)
        ready = round_state(round_id, ideas)["ready"]
        if not ready:
            bad(409, "Nothing left to simulate in this round.")
        free = runs_free()
        if not free:
            bad(429, "No simulations left today (UTC).")
        for alpha_id in ready[:free]:
            queue.enqueue(alpha_id)
        return {"queued": ready[:free], "left_out": ready[free:]}

    # ---- research round --------------------------------------------------------------
    def round_blends(also_avoid: dict[int, dict[int, float]], repair: int | None = None):
        c, s = cfg(), store()
        return find_blends(
            s,
            kb(),
            load_hurdles(c.root),
            ProfitCache(c.data_dir),
            used_up=yields_to_avoid(c.root, s),
            also_avoid=also_avoid,
            repair=repair,
        )

    def save_blend(blend) -> int | None:
        lr = lint(blend.code, kb())
        if not lr.ok:
            return None
        alpha, _ = save_pasted(store(), kb(), blend.code, lr, change_note=blend.change_note)
        return alpha.id

    def round_follow_ups(n: int):
        c, s = cfg(), store()
        avoided = yields_to_avoid(c.root, s)
        return find_follow_ups(s, kb(), load_hurdles(c.root), evidence(), n, avoided)

    def save_follow_up(new) -> int:
        """The next version of its parent, with the reason written down before the run."""
        s = store()
        alpha, _ = s.add_alpha(
            code_original=new.lint.inlined,
            code_inline=new.lint.inlined,
            ast_hash=new.lint.ast_hash,
            intuition=s.get(new.parent).intuition,
            parent_id=new.parent,
            change_note=new.note,
        )
        s.add_follow_up(alpha.id, new.parent, new.trigger, new.change)
        return alpha.id

    def compare(alpha_id: int, new) -> str:
        return outcome(
            alpha_id, new.parent, new.trigger, evidence(), store(), load_hurdles(cfg().root)
        )

    def round_ideas(n: int):
        c = cfg()
        # a round asks the strong model first; the client goes on to lite, then the fallback
        asked = c.llm_model_strong or c.llm_model
        client = make_client(c)
        client.pace, client.on_wait = ROUND, research.tell
        hurdles = load_hurdles(c.root)
        result = new_ideas(
            client, n, None, asked, stock=lambda desk: fitting(desk, hurdles), enough=ENOUGH * n
        )[0]
        if result.model:
            result.wrote = who_answered(c, asked, result.model)
        return result

    research = Research(
        Tools(
            ledger=lambda: Ledger.in_dir(cfg().data_dir),
            store=store,
            hurdles=lambda: load_hurdles(cfg().root),
            cache=lambda: ProfitCache(cfg().data_dir),
            queue=queue,
            profits=profits,
            ideas=round_ideas,
            find=round_blends,
            repair=lambda alpha_id, avoid: round_blends(avoid, alpha_id),
            save_blend=save_blend,
            follow_ups=round_follow_ups,
            save_follow_up=save_follow_up,
            compare=compare,
            remaining=lambda: brain_status()["remaining"],
        ),
        background=autostart,
    )
    app.state.research = research

    @app.get("/api/research")
    def research_status() -> dict:
        """What a click would start, and how far the newest round is."""
        st, last = brain_status(), research.snapshot()
        why_not = None
        if last and last["status"] == "running":
            why_not = "A research round is already running."
        elif preparation.busy:
            why_not = PREPARING
        elif not st["logged_in"]:
            why_not = NO_LOGIN
        elif kb().is_empty:
            why_not = "The knowledge base is empty."
        elif st["queued"] or profits.busy():
            why_not = "A simulation is still running. Start when it has finished."
        elif not st["remaining"]:
            why_not = "No simulations left today (UTC)."
        return {
            "plan": {
                "max_runs": research.allowance(),
                "round_cap": MAX_ROUND_SIMULATIONS,
                "remaining": st["remaining"],
                "cap": st["cap"],
                **asdict(Budget.of(research.allowance())),
                "steps": [title for _, title in STEPS],
            },
            "why_not": why_not,
            "round": last,
        }

    @app.post("/api/research/start")
    def research_start(body: ResearchIn) -> dict:
        """The user's click: one round, never more runs than the page showed."""
        if preparation.busy:
            bad(409, PREPARING)
        if not brain_status()["logged_in"]:
            bad(409, NO_LOGIN)
        if kb().is_empty:
            bad(409, "The knowledge base is empty.")
        try:
            research.start(body.max_runs)
        except RoundRefused as exc:
            bad(409, str(exc))
        return research_status()

    @app.post("/api/research/stop")
    def research_stop() -> dict:
        if not research.stop():
            bad(409, "No research round is running here.")
        return research_status()

    # ---- sign-in ---------------------------------------------------------------------
    def close_waiting() -> None:
        pending = state.pop("waiting", None)
        if pending is not None:
            pending[0].close()

    def session_changed() -> None:
        state["client"] = None  # the next job starts from the newly saved session

    @app.post("/api/brain/login")
    def brain_login(body: LoginIn) -> dict:
        """Try a login on BRAIN and, only if BRAIN accepts it, save it in the OS keyring."""
        email, password = body.email.strip(), body.password.get_secret_value()
        typed = bool(email or password)
        if typed and not (email and password):
            bad(422, "Type both your email and your password.")
        if not typed and not creds.has_credentials():
            bad(422, "No login is saved yet: type your email and password.")
        if not login_lock.acquire(blocking=False):
            bad(409, "A sign-in is already running.")
        client = None
        try:
            close_waiting()
            client = make_brain(cfg())
            client.prompt = None  # the page shows the link instead
            if typed:
                client.credentials = TypedCredentials(email, password)
            try:
                client.authenticate()
            except BiometricsRequired as exc:  # the login itself was accepted
                if typed:
                    creds.save(email, password)
                    client.credentials = creds
                state["waiting"], client = (client, exc.url), None
                return {"status": "verify", "url": exc.url}
            if typed:
                creds.save(email, password)
            session_changed()
            return {"status": "ok"}
        except AuthError as exc:
            rejected = "rejected the email or password" in str(exc)
            bad(
                422,
                "BRAIN did not accept this email and password. Nothing was saved."
                if rejected and typed
                else "BRAIN did not accept the saved login. Type it again."
                if rejected
                else str(exc),
            )
        except BrainError as exc:
            bad(502, str(exc))
        finally:
            if client is not None:
                client.close()
            login_lock.release()

    @app.post("/api/brain/login/confirm")
    def brain_login_confirm() -> dict:
        """After the user finished BRAIN's extra check in their browser."""
        if not login_lock.acquire(blocking=False):
            bad(409, "A sign-in is already running.")
        try:
            pending = state.get("waiting")
            if pending is None:
                bad(409, "No check is waiting. Sign in again.")
            client, url = pending
            if not client.confirm_biometrics(url):
                return {"status": "verify", "url": url}
            close_waiting()
            session_changed()
            return {"status": "ok"}
        except BrainError as exc:
            bad(502, str(exc))
        finally:
            login_lock.release()

    @app.post("/api/brain/logout")
    def brain_logout() -> dict:
        """Remove the saved login and session from this computer."""
        if queue.pending() or profits.status == "running" or research.active():
            bad(409, "Wait for the queue to finish, or cancel it, before signing out.")
        close_waiting()
        client = make_brain(cfg())
        client.forget_session()
        client.close()
        session_changed()
        return {"removed": creds.delete()}

    # ---- frontend --------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
