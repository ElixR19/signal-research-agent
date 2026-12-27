"""One research round from one click: ideas, single tests, follow-ups, blends, summary.

The user starts it, one round at a time, and nothing here ever starts another one. It uses at
most MAX_ROUND_SIMULATIONS runs and never more than are left today. Those limits, one simulation
at a time and the spacing between requests live in the code that sends requests (brain/ledger.py
and brain/client.py), so this module cannot get past them. It never submits an alpha.

How far a round is gets saved after every change. When the dashboard closes in the middle, the
round counts as cut off; the page shows where it was, and only a new click starts a new one.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from research_agent.blends import Blend, Report
from research_agent.brain.ledger import Busy, Ledger
from research_agent.brain.limits import MAX_ROUND_SIMULATIONS
from research_agent.brain.worker import ACTIVE, Job, SimulationQueue
from research_agent.evaluate import HURDLE_LABELS, evaluate, fmt_metric
from research_agent.followups import FollowUp
from research_agent.generate import TURNED, GeneratedIdea, RoundResult
from research_agent.hurdles import Hurdles
from research_agent.llm import LLMError, QuotaExceeded
from research_agent.profit import HistoryDownload, ProfitCache, brain_ids
from research_agent.store import Store

IDEAS = 5  # tested alone, at most
FOLLOW_UPS = 2  # new versions of promising signals, at most
BLEND_SHARE = 0.3  # of the runs are kept for blends
MAX_ERRORS = 2  # BRAIN errors in a row
BEAT_SECONDS = 5.0
WAIT_SECONDS = 0.5
NEAR_MISS = 0.25

STEPS = (
    ("ideas", "Get ideas and keep the best"),
    ("test", "Test each one alone"),
    ("histories", "Download the profit histories"),
    ("follow_ups", "Improve the most promising signals"),
    ("new_histories", "Download their profit histories"),
    ("blends", "Find blends and test the best"),
)
CHECK_IT = "Open it on BRAIN and click Check Submission."


class RoundRefused(RuntimeError):
    """The round cannot start now; the message says why."""


class Halt(Exception):
    """Ends the round early, with a reason for the user."""

    def __init__(self, kind: str, reason: str) -> None:
        super().__init__(reason)
        self.kind, self.reason = kind, reason


@dataclass
class Budget:
    """How a round shares its runs. What an early step leaves over goes to the blends."""

    ideas: int
    follow_ups: int
    blends: int

    @classmethod
    def of(cls, runs: int) -> Budget:
        blends = round(BLEND_SHARE * runs)
        follow_ups = 0 if runs < 3 else 1 if runs < 8 else FOLLOW_UPS
        return cls(max(min(IDEAS, runs - blends - follow_ups), 0), follow_ups, blends)


@dataclass
class Tools:
    """What a round works with; the dashboard passes its own, tests pass fakes."""

    ledger: Callable[[], Ledger]
    store: Callable[[], Store]
    hurdles: Callable[[], Hurdles]
    cache: Callable[[], ProfitCache]
    queue: SimulationQueue
    profits: HistoryDownload
    ideas: Callable[[int], RoundResult]
    find: Callable[[dict[int, dict[int, float]]], Report]
    repair: Callable[[int, dict[int, dict[int, float]]], Report]  # one part changed or added
    save_blend: Callable[[Blend], int | None]  # None: the code check refused it
    follow_ups: Callable[[int], list[FollowUp]]
    save_follow_up: Callable[[FollowUp], int]
    compare: Callable[[int, FollowUp], str]  # what a new version showed, in words
    remaining: Callable[[], int]  # runs left today
    sleep: Callable[[float], None] = time.sleep


def _ids(ids) -> str:
    return ", ".join(f"#{i}" for i in ids)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _new_state(round_id: str, max_runs: int) -> dict:
    return {
        "round_id": round_id,
        "started": datetime.now(UTC).isoformat(),
        "finished": None,
        "max_runs": max_runs,
        "steps": [
            {"key": k, "title": t, "status": "waiting", "note": "", "lines": []} for k, t in STEPS
        ],
        "results": [],
        "untested": [],
        "blocked": [],
        "stop": None,  # {"kind", "reason"} when it ended early
        "no_blend": None,  # why no blend was tested
    }


@dataclass
class Research:
    tools: Tools
    background: bool = True
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _stop_kind: str = "user"
    _state: dict | None = None  # of the round this process is running
    _now: str = ""
    _errors: int = 0

    # ---- for the page ----------------------------------------------------------------
    def tell(self, text: str) -> None:
        """What the round is waiting for right now."""
        self._now = text

    def active(self) -> bool:
        """This dashboard is running a round."""
        return self._state is not None

    def stopping(self) -> bool:
        return self._stop.is_set()

    def allowance(self) -> int:
        return max(min(MAX_ROUND_SIMULATIONS, self.tools.remaining()), 0)

    def snapshot(self) -> dict | None:
        """The newest round: running, done, stopped or interrupted."""
        ledger = self.tools.ledger()
        last = ledger.last_round()
        if last is None:
            return None
        round_id, status, text = last
        state = json.loads(text)
        mine = self._state is not None and self._state["round_id"] == round_id
        if status == "interrupted":
            state["stop"] = {
                "kind": "closed",
                "reason": "The dashboard was closed during this round, so it ended there."
                " It does not continue by itself.",
            }
            for step in state["steps"]:
                if step["status"] == "running":
                    step["status"] = "stopped"
        return {
            **state,
            "status": status,
            "runs_used": ledger.round_used(round_id),
            "stopping": mine and status == "running" and self.stopping(),
            "now": self._now if mine else "",
            "summary": summary(state, status),
        }

    # ---- start and stop --------------------------------------------------------------
    def start(self, max_runs: int = MAX_ROUND_SIMULATIONS) -> str:
        """Start the one round of this click. ``max_runs``: what the page showed the user."""
        t = self.tools
        with self._lock:
            if self.active():
                raise RoundRefused("A research round is already running.")
            if t.queue.pending() or t.ledger().running() is not None:
                raise RoundRefused("A simulation is still running. Start when it has finished.")
            allowed = min(max_runs, self.allowance())
            if allowed < 1:
                raise RoundRefused("No simulations left today (UTC).")
            round_id = uuid.uuid4().hex[:8]
            state = _new_state(round_id, allowed)
            try:
                t.ledger().begin_round(round_id, allowed, json.dumps(state))
            except Busy as exc:
                raise RoundRefused(
                    "A research round is already running, or was cut off a moment ago."
                    " Try again in half a minute."
                ) from exc
            self._stop.clear()
            self._stop_kind, self._now, self._errors = "user", "", 0
            self._state = state
        if self.background:
            self._thread = threading.Thread(target=self._run, name="research", daemon=True)
            self._thread.start()
        else:
            self._run()
        return round_id

    def stop(self, kind: str = "user") -> bool:
        """Start nothing new. A run that BRAIN is already working on is left to finish."""
        if not self.active():
            return False
        self._stop_kind = kind
        self._stop.set()
        self.tools.profits.stop()
        return True

    def close(self) -> None:
        """The dashboard is closing: end the round now, so no later run can belong to it."""
        state = self._state
        if state is not None and self.stop("closed"):
            self.tools.ledger().save_round(state["round_id"], json.dumps(state), "interrupted")

    # ---- the round -------------------------------------------------------------------
    def _run(self) -> None:
        state, ended = self._state, threading.Event()
        round_id = state["round_id"]

        def beat() -> None:
            while not ended.wait(BEAT_SECONDS):
                self.tools.ledger().beat_round(round_id)

        if self.background:
            threading.Thread(target=beat, name="research-beat", daemon=True).start()
        status = "done"
        try:
            self._ideas()
            self._test()
            self._histories("histories")
            self._follow_ups()
            self._histories("new_histories")
            self._blends()
        except Halt as halt:
            status, state["stop"] = "stopped", {"kind": halt.kind, "reason": halt.reason}
        except Exception as exc:  # noqa: BLE001  keep what is saved, and say so
            why = f"Something unexpected went wrong ({type(exc).__name__})."
            status, state["stop"] = "stopped", {"kind": "other", "reason": why}
        for step in state["steps"]:
            if step["status"] == "running":
                step["status"] = "stopped"
        state["finished"] = datetime.now(UTC).isoformat()
        ended.set()
        try:
            self.tools.ledger().save_round(round_id, json.dumps(state), status)
        finally:
            self._now, self._state = "", None

    def _save(self) -> None:
        kept = self.tools.ledger().save_round(self._state["round_id"], json.dumps(self._state))
        if not kept:
            raise Halt("closed", "Another dashboard took over, so this round ended.")

    def _step(self, key: str, status: str, note: str = "") -> dict:
        step = next(s for s in self._state["steps"] if s["key"] == key)
        step["status"] = status
        step["note"] = note or step["note"]
        self._save()
        return step

    def _line(self, step: dict, tone: str, text: str, why=(), alpha: int | None = None) -> None:
        """tone: kept / dropped / result / info."""
        step["lines"].append({"tone": tone, "text": text, "why": list(why), "id": alpha})
        self._save()

    def _go_on(self) -> None:
        if self._stop.is_set():
            if self._stop_kind == "closed":
                raise Halt("closed", "The dashboard was closed during this round.")
            raise Halt("user", "You stopped it.")

    def _left(self) -> int:
        used = self.tools.ledger().round_used(self._state["round_id"])
        return max(min(self._state["max_runs"] - used, self.tools.remaining()), 0)

    def _brain_error(self, text: str) -> None:
        self._errors += 1
        if self._errors >= MAX_ERRORS:
            raise Halt("brain", f"BRAIN gave {MAX_ERRORS} errors in a row. The last one: {text}")

    # ---- 1 ideas ---------------------------------------------------------------------
    def _ideas(self) -> None:
        step = self._step("ideas", "running")
        self._now = "Getting ideas."
        want = Budget.of(self._state["max_runs"]).ideas
        try:
            result = self.tools.ideas(want)
        except QuotaExceeded as exc:
            raise Halt("gemini", f"The Gemini budget for today is used up: {exc}") from exc
        except LLMError as exc:
            raise Halt("gemini_error", f"Gemini gave no ideas: {exc.plain or exc}") from exc
        new = [i for i in result.ideas if i.kept and i.alpha_id and not i.duplicate_of]
        writers = sorted({i.wrote for i in new if i.wrote}) or [result.model]
        by = " and ".join(w for w in writers if w)
        self._state["ideas_round"], self._state["model"] = result.round_id, by or None
        if result.from_stock:
            fit = "idea of the stock fits" if result.from_stock == 1 else "ideas of the stock fit"
            self._line(step, "info", f"{result.from_stock} {fit} this round.")
        if left := result.left_in_stock:
            text = "1 stored idea has" if left == 1 else f"{left} stored ideas have"
            self._line(step, "info", f"{text} no place in this round's plan and will wait.")
        if result.no_answer:
            self._line(step, "info", f"No new ideas were added: {result.no_answer}")
        if result.wrote:
            self._line(step, "info", result.wrote)
        self._state["untested"] = [i.alpha_id for i in new]
        for idea in new:
            doubts = [f"but {why}" for why in idea.against]
            turned = [TURNED] if idea.turned_from else []
            self._line(step, "kept", _about(idea), [*idea.why, *doubts, *turned], idea.alpha_id)
        for idea in result.ideas:
            if idea.duplicate_of:
                text = f"{_about(idea)}: the same as #{idea.duplicate_of}"
                self._line(step, "dropped", text, alpha=idea.duplicate_of)
            elif not idea.kept:
                self._line(step, "dropped", _about(idea), idea.problems)
        if not new:
            raise Halt("no_ideas", "None of the ideas passed the checks, so nothing was run.")
        n = len([i for i in result.ideas if not i.stock_id]) + result.from_stock
        by = f", written by {by}" if by else ""
        self._step("ideas", "done", f"{len(new)} of {n} ideas kept{by}")

    # ---- 2 single tests --------------------------------------------------------------
    def _test(self) -> None:
        self._go_on()
        step = self._step("test", "running")
        todo = list(self._state["untested"])
        for n, alpha_id in enumerate(todo, 1):
            self._go_on()
            if not self._left():
                self._line(step, "info", "No runs left, so the rest was not tested.")
                break
            self._simulate(step, alpha_id, "idea", f"{n} of {len(todo)}")
        good = sum(1 for r in self._state["results"] if r["what"] == "idea")
        self._step("test", "done", f"{good} of {len(todo)} tested")

    def _simulate(self, step: dict, alpha_id: int, what: str, place: str, made=None) -> bool:
        """One run through the queue. True when it gave a result. ``made``: the Blend or FollowUp."""
        t, round_id = self.tools, self._state["round_id"]
        job, _ = t.queue.enqueue(alpha_id, round_id)
        if not t.queue.autostart:
            t.queue.run_pending()
        while job.status in ACTIVE:
            self._now = f"Testing #{alpha_id} ({place}): {job.phase}"
            if self._stop.is_set():
                t.queue.cancel(job.id)  # only when BRAIN has not got it yet
            t.sleep(WAIT_SECONDS)
        self._now = ""
        untested = self._state["untested"]
        if job.status != "cancelled" and (job.phase != "not sent" or job.problem == "refused"):
            untested.remove(alpha_id)
        if job.status == "done":
            self._errors = 0
            self._result(step, alpha_id, what, made)
        elif job.rejected_fields:
            self._errors = 0
            fields = ", ".join(job.rejected_fields)
            self._state["blocked"] += job.rejected_fields
            text = f"BRAIN does not know {fields}. It is on the blocked list now."
            self._line(step, "dropped", text, alpha=alpha_id)
        elif job.status == "error" and job.phase != "not sent":
            self._line(step, "dropped", f"The run failed: {job.error}", alpha=alpha_id)
        elif job.problem == "refused":
            text = f"Not sent, no run used: {job.error}"
            self._line(step, "dropped", text, alpha=alpha_id)
        self._judge(job)
        return job.status == "done"

    def _not_for_blends(self, left_out: list[dict]) -> None:
        """The finder can refuse a signal of this round that scored well: say so."""
        thin = {x["id"]: x for x in left_out if x.get("thin")}
        for row in self._state["results"]:
            x = thin.get(row["id"], {})
            if row["what"] == "idea" and x.get("scores_well"):
                row["learned"] = f"Not used in blends: {x['why']}."
                row["filled"] = x["filled"]

    def _judge(self, job: Job) -> None:
        """Does this run end the round?"""
        if job.problem == "auth":
            raise Halt("auth", f"BRAIN needs a new sign-in: {job.error}")
        if job.problem == "rate":
            raise Halt("rate", "BRAIN asked for a pause that did not end in time.")
        self._go_on()
        if job.status == "cancelled":
            raise Halt("user", "Its run was cancelled on the BRAIN page.")
        if job.problem == "limit":
            raise Halt("limit", f"No runs left: {job.error}.")
        if job.problem == "busy":
            raise Halt("busy", "Another simulation is running outside this round.")
        if job.problem == "other":
            raise Halt("other", f"Something unexpected went wrong: {job.error}")
        if job.problem == "brain":
            self._brain_error(job.error or "no details")

    def _result(self, step: dict, alpha_id: int, what: str, made) -> None:
        t, blend = self.tools, made if what == "blend" else None
        result, hurdles = t.store().latest_result(alpha_id), t.hurdles()
        ev = evaluate(result, hurdles)
        missed = [
            f"{HURDLE_LABELS.get(r.name, r.name)} {fmt_metric(r.metric, r.value)}"
            f" (needs {r.op} {fmt_metric(r.metric, r.threshold)})"
            for r in ev.failed()
        ]
        row = {
            "id": alpha_id,
            "what": what,
            "grade": ev.grade,
            "sharpe": result.sharpe,
            "fitness": result.fitness,
            "turnover": result.turnover,
            "missed": missed,
            "near": bool(missed) and all(r.relative_miss <= NEAR_MISS for r in ev.failed()),
            "expected": blend.estimate.expected if blend else None,
            "parts": {str(p["id"]): _signed(p) for p in blend.parts} if blend else None,
            "learned": "",
        }
        row["learned"] = t.compare(alpha_id, made) if what == "follow-up" else learned(row, hurdles)
        self._state["results"].append(row)
        text = {
            "PASS": "Passed every hurdle here",
            "CHECK": "Passed all but one point that only BRAIN can settle",
        }.get(ev.grade, f"Missed {'; '.join(missed)}")
        self._line(step, "result", text, alpha=alpha_id)

    # ---- 3 and 5 histories -----------------------------------------------------------
    def _histories(self, key: str) -> None:
        self._go_on()
        step, t = self._step(key, "running"), self.tools
        store, cache = t.store(), t.cache()
        new = {r["id"] for r in self._state["results"]}
        want = (new | store.reserved()) & set(brain_ids(store))  # the user's own alphas only
        asked = saved = 0
        while todo := {a for a, _ in t.profits.missing(store, cache)} & want:
            self._go_on()
            n = len(todo)
            self._now = f"Downloading {n} profit {'history' if n == 1 else 'histories'}"
            if not t.profits.begin(store, cache, only=todo, background=False):
                t.sleep(WAIT_SECONDS)  # another download is using the connection
                continue
            p = t.profits
            asked, saved = asked + p.done + (p.status == "error"), saved + p.done
            self._errors = 0 if p.done else self._errors
            if p.status == "done":
                continue
            self._go_on()
            if p.status == "stopped":
                raise Halt("user", "The download was stopped.")
            if p.problem == "auth":
                raise Halt("auth", f"BRAIN needs a new sign-in. {p.message}")
            if p.problem == "rate":
                raise Halt("rate", "BRAIN asked for a pause that did not end in time.")
            self._line(step, "info", p.message)
            if p.problem == "brain":
                self._brain_error(p.message)
                continue
            if p.problem == "other":
                raise Halt("other", p.message)
            want -= p.failed  # BRAIN answered, but this history cannot be read
        self._now = ""
        note = f"{saved} saved with {_plural(asked, 'request')}, no runs used" if asked else ""
        self._step(key, "done", note or "Nothing was missing")

    # ---- 4 follow-ups ----------------------------------------------------------------
    def _follow_ups(self) -> None:
        self._go_on()
        step, t = self._step("follow_ups", "running"), self.tools
        budget = Budget.of(self._state["max_runs"])
        room = min(budget.follow_ups, self._left() - budget.blends)
        self._now = "Looking for signals that one change could improve"
        found = t.follow_ups(room) if room > 0 else []
        done = 0
        for n, new in enumerate(found, 1):
            self._go_on()
            if self._left() <= budget.blends:
                break
            alpha_id = t.save_follow_up(new)
            self._state["untested"].append(alpha_id)
            self._line(step, "kept", f"new version of #{new.parent}", [new.reason], alpha_id)
            done += self._simulate(step, alpha_id, "follow-up", f"{n} of {len(found)}", new)
        self._now = ""
        if not found:
            why = (
                "No signal is worth another version now, so these runs go to blends."
                if room > 0
                else "No runs were left for this."
            )
            self._line(step, "info", why)
        self._step("follow_ups", "done", f"{done} tested")

    # ---- 6 blends --------------------------------------------------------------------
    def _blends(self) -> None:
        self._go_on()
        step, t = self._step("blends", "running"), self.tools
        # stay away from what already passed in this round, and from blends just tried
        avoid = {
            r["id"]: {r["id"]: 1.0}
            for r in self._state["results"]
            if r["grade"] in ("PASS", "CHECK")
        }
        done, told = 0, set()
        while True:
            self._go_on()
            if not self._left():
                why = f"No runs were left for {'another' if done else 'a'} blend."
                break
            self._now = "Comparing blends of your tested signals"
            report = t.find(avoid)
            if not done:
                self._not_for_blends(report.left_out)
                for name, n in (
                    ("too close to an alpha you submitted or will submit", report.too_close),
                    ("probably too close to someone else's alpha", report.too_close_outside),
                    ("already run before", report.already_run),
                ):
                    if n:
                        self._line(step, "dropped", f"{_plural(n, 'combination')} {name}")
            good = []
            for b in report.blends:
                if report.check.trusted and b.room > 0:
                    good.append(b)
                elif b.code not in told:
                    told.add(b.code)
                    proven = report.check.trusted
                    reason = b.tightest if proven else "the estimate is not proven yet"
                    self._line(step, "dropped", f"{_mix(b)}: no room, {reason}")
            if not good:
                why = " ".join(report.problems) or (
                    "No other blend had room on every hurdle."
                    if done
                    else "No blend had room on every hurdle."
                )
                break
            best = good[0]
            told.add(best.code)
            alpha_id = t.save_blend(best)
            parts = {p["id"]: _signed(p) for p in best.parts}
            if alpha_id is None:
                why = "The best blend did not pass the code check."
                break
            avoid[alpha_id] = parts
            self._state["untested"].append(alpha_id)
            reasons = [
                f"expected Sharpe {best.estimate.expected:.2f}",
                f"tightest: {best.tightest}",
            ]
            self._line(step, "kept", _mix(best), reasons, alpha_id)
            self._simulate(step, alpha_id, "blend", f"blend {done + 1}", best)
            done += 1
        fixed = self._repair(step, avoid) if done else 0
        self._now = ""
        left = self._left()
        if left and not done:
            why += f" {_plural(left, 'run')} left unused."
        if not done:
            self._state["no_blend"] = why
        self._line(step, "info", why)
        note = f"{_plural(done, 'blend')} tested"
        self._step("blends", "done", note + (" and one repaired" if fixed else ""))

    def _repair(self, step: dict, avoid: dict[int, dict[int, float]]) -> int:
        """One more try for one blend of this round that missed a single hurdle by a little, with
        runs that are left after the finder's own blends. A repair is never repaired again."""
        t, found, told = self.tools, [], []
        for row in self._state["results"]:
            if row["what"] != "blend" or not row["near"] or len(row["missed"]) != 1:
                continue
            self._go_on()
            if not self._left():
                return 0
            self._now = f"Looking for a repair for #{row['id']}"
            report = t.repair(row["id"], avoid)
            good = [b for b in report.blends if report.check.trusted and b.room > 0]
            found += [(b.room, b.estimate.expected, row["id"], b) for b in good[:1]]
            if not good:
                told.append(row["id"])
        if told:
            self._line(step, "info", f"No repair for {_ids(told)}: no part makes up for it.")
        if not found:
            return 0
        _, expected, old, best = max(found, key=lambda f: f[:2])
        alpha_id = t.save_blend(best)
        if alpha_id is None:
            return 0
        self._state["untested"].append(alpha_id)
        reasons = [f"expected Sharpe {expected:.2f}", f"tightest: {best.tightest}"]
        if len(best.parts) > 3:
            reasons.append("the fourth part still helps enough at half of what it showed")
        self._line(step, "kept", f"Repair of #{old}: {_mix(best)}", reasons, alpha_id)
        self._simulate(step, alpha_id, "blend", f"repair of #{old}", best)
        return 1


def _about(idea: GeneratedIdea) -> str:
    kind = f"{idea.family}, {idea.horizon} horizon"
    return f"{', '.join(idea.fields)} ({kind})" if idea.fields else kind


def _signed(part: dict) -> float:
    return -part["weight"] if part["reversed"] else part["weight"]


def _mix(b: Blend) -> str:
    return " + ".join(
        f"{p['weight']:.0%} #{p['id']}{' reversed' if p['reversed'] else ''}" for p in b.parts
    )


# ---- the summary ---------------------------------------------------------------------------
def learned(row: dict, hurdles: Hurdles) -> str:
    """What one result says about the idea or the estimate."""
    sharpe = row["sharpe"]
    if sharpe is None:
        return ""
    if row["what"] == "blend":
        gap = sharpe - row["expected"]
        if abs(gap) < 0.1:
            return f"It came out as expected ({row['expected']:.2f})."
        return f"It came out {abs(gap):.2f} {'above' if gap > 0 else 'below'} the expected Sharpe."
    if sharpe <= hurdles.reverse_sharpe:
        return "It works the other way round, so blends may use it reversed."
    if sharpe < hurdles.drop_sharpe:
        return "Too weak to use. New ideas will avoid this signal."
    return "Good enough to use in a blend."


def summary(state: dict, status: str) -> dict:
    """What was learned and what to do next, from the saved state alone."""
    results, stop = state["results"], state["stop"] or {}
    kind = stop.get("kind")
    lessons = [f"#{r['id']}: {r['learned']}" for r in results if r["learned"]]
    if state["blocked"]:
        names = ", ".join(dict.fromkeys(state["blocked"]))
        lessons.append(f"BRAIN does not offer {names}. It will not be used again.")
    if state["no_blend"]:
        lessons.append(state["no_blend"])
    todo = []  # {"text", "id"}
    passed = [r for r in results if r["grade"] in ("PASS", "CHECK")]
    for r in passed:
        word = "passed every hurdle here" if r["grade"] == "PASS" else "is worth a check"
        todo.append({"text": f"#{r['id']} {word}. {CHECK_IT}", "id": r["id"]})
    if status == "running":
        return {"learned": lessons, "next": todo}
    advice = {
        "auth": "Sign in again on the BRAIN page before the next round.",
        "rate": "Wait at least an hour before you use BRAIN again.",
        "brain": "BRAIN may have a problem. Try again later.",
        "gemini": "Gemini's daily budget has to reset before the next round.",
        "gemini_error": "Try again in a few minutes.",
    }.get(kind)
    if advice:
        todo.append({"text": advice, "id": None})
    if state["untested"]:
        ids = _ids(state["untested"])
        text = f"Saved but not tested: {ids}. You can run them yourself from their result pages."
        todo.append({"text": text, "id": None})
    for r in results:
        if r.get("filled"):
            text = (
                f"#{r['id']} covers too few stocks for a blend. Look for similar data on more"
                " stocks. Filling the gaps in its data helps only where values come and go."
            )
            todo.append({"text": text, "id": r["id"], "code": r["filled"]})
    if not passed:
        for r in results:
            if r["near"]:
                missed = "; ".join(r["missed"])
                text = f"#{r['id']} only just missed {missed}. See the fix on its page."
                todo.append({"text": text, "id": r["id"]})
    if not todo:
        text = "Start another round when you like. New ideas avoid what failed here."
        todo.append({"text": text, "id": None})
    return {"learned": lessons, "next": todo}
