"""Local results log: SQLite at private/results/alphas.db (gitignored)."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from dataclasses import field as dc_field
from datetime import UTC, date, datetime
from pathlib import Path

from sqlmodel import Field, Session, SQLModel, create_engine, func, select

from research_agent.evaluate import evaluate
from research_agent.hurdles import Hurdles
from research_agent.results.model import BrainVerdict, SimResult

DB_NAME = "alphas.db"
FOR_STOCK = "stock-"  # how RoundMix.round_id starts when the ideas went to the stock
PASTED = "manual"  # Idea.round_id of an alpha the user typed in


def _now() -> datetime:
    return datetime.now(UTC)


class Alpha(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    lineage_id: int | None = Field(default=None, index=True)
    version: int = 1
    parent_id: int | None = Field(default=None, foreign_key="alpha.id")
    code_original: str
    code_inline: str
    ast_hash: str = Field(unique=True, index=True)
    intuition: str | None = None
    change_note: str | None = None
    created_at: datetime = Field(default_factory=_now)


class Result(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    raw_text: str | None = None
    parsed: str  # SimResult JSON
    grade: str
    created_at: datetime = Field(default_factory=_now)


class Submission(SQLModel, table=True):
    """What BRAIN's submission check said about one result, typed in by the user. The newest
    row for a result counts; a later simulation starts without one."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    result_id: int = Field(foreign_key="result.id", index=True)
    outcome: str  # passed / failed
    test: str | None = None
    reason: str = ""
    created_at: datetime = Field(default_factory=_now)


class SubmittedMark(SQLModel, table=True):
    """Set by hand: the user submitted this alpha on the website (or took the mark back).
    Not the same as passing BRAIN's check. The newest row for an alpha counts."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    submitted: bool = True
    created_at: datetime = Field(default_factory=_now)


class SubmissionOrder(SQLModel, table=True):
    """Set by hand: the order in which ready alphas are to be submitted, and how many a day. The
    newest row counts."""

    id: int | None = Field(default=None, primary_key=True)
    order_json: str = "[]"
    per_day: int = 1
    created_at: datetime = Field(default_factory=_now)


class ScoreNote(SQLModel, table=True):
    """The user's score on BRAIN, typed in by hand. The newest row for a day counts; one without
    a score takes the day out again."""

    id: int | None = Field(default=None, primary_key=True)
    day: date
    score: float | None = None
    created_at: datetime = Field(default_factory=_now)


class BlendChoice(SQLModel, table=True):
    """Set by hand: keep this signal out of blend suggestions, or use it again. The newest row
    for an alpha counts."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    use: bool = True
    created_at: datetime = Field(default_factory=_now)


class YieldChoice(SQLModel, table=True):
    """Set by hand: stay away from this used-up yield (data_families.toml), or allow it again.
    The newest row for a name counts; without one it is avoided."""

    id: int | None = Field(default=None, primary_key=True)
    family: str
    avoid: bool = True
    created_at: datetime = Field(default_factory=_now)


class Idea(SQLModel, table=True):
    """What an alpha is about (the code itself lives in Alpha): written by the generator, or
    chosen by the user for a pasted alpha (``round_id`` = PASTED)."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    round_id: str = Field(index=True)
    family: str = Field(index=True)
    dataset: str | None = Field(default=None, index=True)
    horizon: str | None = None
    fields_json: str = "[]"  # KB fields actually used by the expression
    model: str | None = None
    created_at: datetime = Field(default_factory=_now)

    @property
    def fields(self) -> list[str]:
        return json.loads(self.fields_json)


class IdeaTheme(SQLModel, table=True):
    """The published theme a generated idea started from, by its name in idea_themes.md."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    theme: str


class IdeaSlot(SQLModel, table=True):
    """Whether a generated idea followed past results or explored (adapt.py)."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    kind: str


class RoundMix(SQLModel, table=True):
    """What a round of ideas asked for, with the scores it was based on (adapt.py)."""

    id: int | None = Field(default=None, primary_key=True)
    round_id: str = Field(index=True)
    mix_json: str
    created_at: datetime = Field(default_factory=_now)


class FollowUpNote(SQLModel, table=True):
    """Why the assistant wrote a new version of a signal, and what it changed (followups.py)."""

    id: int | None = Field(default=None, primary_key=True)
    alpha_id: int = Field(foreign_key="alpha.id", index=True)
    parent_id: int
    trigger: str
    change: str
    created_at: datetime = Field(default_factory=_now)


class Dropped(SQLModel, table=True):
    """A generated idea that was not saved as an alpha, and why."""

    id: int | None = Field(default=None, primary_key=True)
    round_id: str = Field(index=True)
    family: str | None = None
    dataset: str | None = None
    expression: str = ""
    intuition: str | None = None
    reasons_json: str = "[]"
    model: str | None = None
    created_at: datetime = Field(default_factory=_now)

    @property
    def reasons(self) -> list[str]:
        return json.loads(self.reasons_json)


class StoredIdea(SQLModel, table=True):
    """An idea written ahead of a round (stock.py): it passed every check when it was stored and
    is checked again before it is used. Only then does it become an alpha."""

    id: int | None = Field(default=None, primary_key=True)
    round_id: str = Field(index=True)
    raw_json: str  # what the model wrote
    fields_json: str = "[]"
    model: str
    theme: str | None = None
    status: str = Field(default="waiting", index=True)  # waiting / used / aside
    alpha_id: int | None = None
    reason: str = ""  # why it was set aside
    created_at: datetime = Field(default_factory=_now)
    closed_at: datetime | None = None

    @property
    def fields(self) -> list[str]:
        return json.loads(self.fields_json)


@dataclass
class LineageOutcome:
    """Recorded results of one lineage, for the what-works / what-fails memory."""

    lineage_id: int
    idea: Idea | None
    grades: list[str]  # every recorded grade, oldest first
    best_sharpe: float | None
    failed_hurdles: list[str]  # names, from the latest result
    versions: int
    strongest_sharpe: float | None = None  # furthest from zero, in either direction
    strongest_alpha_id: int | None = None  # the version that had it
    # filled in by generate.annotate, which knows the fields: everything the idea uses
    families: list[str] = dc_field(default_factory=list)
    datasets: list[str] = dc_field(default_factory=list)
    one_sided: bool = False  # long-only or short-only: mostly measures the market
    first_result: int = 0  # its number in the log: the order in which ideas were tested

    @property
    def tested(self) -> bool:
        return bool(self.grades)

    @property
    def dead(self) -> bool:
        """Tested, and nothing better than FAIL so far."""
        return self.tested and all(g == "FAIL" for g in self.grades)

    @property
    def worked(self) -> bool:
        return any(g in {"PASS", "CHECK", "NEAR_MISS"} for g in self.grades)


@dataclass
class HistoryRow:
    alpha: Alpha
    grade: str | None
    sharpe: float | None
    fitness: float | None
    turnover: float | None
    verdict: str | None = None  # what BRAIN's submission check said: passed / failed


_CREATE = threading.Lock()  # the panel's first page load opens a new log from two threads


class Store:
    def __init__(self, path: Path, hurdles: Hurdles | None = None) -> None:
        self.path = path
        self.hurdles = hurdles or Hurdles()  # for grade_of()
        self.engine = create_engine(f"sqlite:///{path}")
        with _CREATE:
            path.parent.mkdir(parents=True, exist_ok=True)
            SQLModel.metadata.create_all(self.engine)

    @classmethod
    def in_dir(cls, data_dir: Path, hurdles: Hurdles | None = None) -> Store:
        return cls(data_dir / DB_NAME, hurdles)

    def find_by_hash(self, ast_hash: str) -> Alpha | None:
        with Session(self.engine) as s:
            return s.exec(select(Alpha).where(Alpha.ast_hash == ast_hash)).first()

    def get(self, alpha_id: int) -> Alpha | None:
        with Session(self.engine) as s:
            return s.get(Alpha, alpha_id)

    def add_alpha(
        self,
        *,
        code_original: str,
        code_inline: str,
        ast_hash: str,
        intuition: str | None = None,
        parent_id: int | None = None,
        change_note: str | None = None,
    ) -> tuple[Alpha, bool]:
        """Insert an alpha; returns (alpha, already_existed). Dedupe is by ast_hash."""
        existing = self.find_by_hash(ast_hash)
        if existing:
            return existing, True
        with Session(self.engine) as s:
            version, lineage = 1, None
            if parent_id is not None:
                parent = s.get(Alpha, parent_id)
                if parent is None:
                    raise ValueError(f"parent alpha {parent_id} not found")
                version, lineage = parent.version + 1, parent.lineage_id
            alpha = Alpha(
                lineage_id=lineage,
                version=version,
                parent_id=parent_id,
                code_original=code_original,
                code_inline=code_inline,
                ast_hash=ast_hash,
                intuition=intuition,
                change_note=change_note,
            )
            s.add(alpha)
            s.commit()
            s.refresh(alpha)
            if alpha.lineage_id is None:
                alpha.lineage_id = alpha.id
                s.add(alpha)
                s.commit()
                s.refresh(alpha)
            return alpha, False

    def add_result(
        self, alpha_id: int, result: SimResult, grade: str, raw_text: str | None = None
    ) -> Result:
        with Session(self.engine) as s:
            row = Result(
                alpha_id=alpha_id, raw_text=raw_text, parsed=result.model_dump_json(), grade=grade
            )
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def add_submission(
        self, alpha_id: int, outcome: str, *, test: str | None = None, reason: str = ""
    ) -> Submission:
        """Record what BRAIN's submission check said about the latest result of an alpha."""
        rows = self.results_for(alpha_id)
        if not rows:
            raise ValueError(f"alpha #{alpha_id} has no result yet")
        with Session(self.engine) as s:
            row = Submission(
                alpha_id=alpha_id,
                result_id=rows[-1].id,
                outcome=outcome,
                test=test if outcome == "failed" else None,
                reason=reason.strip(),
            )
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def mark_submitted(self, alpha_id: int, submitted: bool = True) -> None:
        if not self.results_for(alpha_id):
            raise ValueError(f"alpha #{alpha_id} has no result yet")
        with Session(self.engine) as s:
            s.add(SubmittedMark(alpha_id=alpha_id, submitted=submitted))
            s.commit()

    def submitted(self) -> dict[int, datetime]:
        """{alpha number: when it was marked} for alphas marked as submitted."""
        with Session(self.engine) as s:
            rows = list(s.exec(select(SubmittedMark).order_by(SubmittedMark.id)))
        last = {r.alpha_id: r for r in rows}
        return {a: r.created_at for a, r in last.items() if r.submitted}

    def ready(self) -> set[int]:
        """Passed BRAIN's own check (recorded by the user) but not submitted yet."""
        done = self.submitted()
        newest = {r.alpha_id: r.id for r in self.results()}
        said = self._verdicts()
        return {
            a
            for a, result in newest.items()
            if a not in done and result in said and said[result].outcome == "passed"
        }

    def passed_at(self) -> dict[int, datetime]:
        """{alpha number: when it first passed BRAIN's own check}"""
        with Session(self.engine) as s:
            rows = list(s.exec(select(Submission).order_by(Submission.id.desc())))
        return {r.alpha_id: r.created_at for r in rows if r.outcome == "passed"}

    def reserved(self) -> set[int]:
        """What new ideas and blends stay away from: submitted alphas and those that are ready,
        because a close one would get in the way of submitting them."""
        return set(self.submitted()) | self.ready()

    def reserved_since(self) -> dict[int, datetime]:
        """{alpha: when it passed BRAIN's check or was marked as submitted}"""
        passed, sent = self.passed_at(), self.submitted()
        return {a: min(t[a] for t in (passed, sent) if a in t) for a in self.reserved()}

    def first_results(self) -> dict[int, datetime]:
        """{alpha: when its first result was saved}"""
        out: dict[int, datetime] = {}
        for r in self.results():
            out.setdefault(r.alpha_id, r.created_at)
        return out

    def _order(self) -> SubmissionOrder | None:
        with Session(self.engine) as s:
            return s.exec(select(SubmissionOrder).order_by(SubmissionOrder.id.desc())).first()

    def submission_order(self) -> list[int]:
        row = self._order()
        return json.loads(row.order_json) if row else []

    def submissions_per_day(self) -> int:
        row = self._order()
        return row.per_day if row else 1

    def plan_submissions(self, order: list[int], per_day: int) -> None:
        with Session(self.engine) as s:
            s.add(SubmissionOrder(order_json=json.dumps(order), per_day=per_day))
            s.commit()

    def note_score(self, day: date, score: float | None) -> None:
        with Session(self.engine) as s:
            s.add(ScoreNote(day=day, score=score))
            s.commit()

    def scores(self) -> dict[date, float]:
        with Session(self.engine) as s:
            rows = {r.day: r.score for r in s.exec(select(ScoreNote).order_by(ScoreNote.id))}
        return {d: x for d, x in rows.items() if x is not None}

    def use_in_blends(self, alpha_id: int, use: bool = True) -> None:
        with Session(self.engine) as s:
            s.add(BlendChoice(alpha_id=alpha_id, use=use))
            s.commit()

    def not_in_blends(self) -> set[int]:
        """Alphas the user keeps out of blend suggestions."""
        with Session(self.engine) as s:
            rows = list(s.exec(select(BlendChoice).order_by(BlendChoice.id)))
        return {a for a, use in {r.alpha_id: r.use for r in rows}.items() if not use}

    def avoid_yield(self, family: str, avoid: bool = True) -> None:
        with Session(self.engine) as s:
            s.add(YieldChoice(family=family, avoid=avoid))
            s.commit()

    def allowed_yields(self) -> set[str]:
        """Used-up yields the user allows again."""
        with Session(self.engine) as s:
            rows = list(s.exec(select(YieldChoice).order_by(YieldChoice.id)))
        return {f for f, avoid in {r.family: r.avoid for r in rows}.items() if not avoid}

    def _verdicts(self) -> dict[int, BrainVerdict]:
        with Session(self.engine) as s:
            rows = s.exec(select(Submission).order_by(Submission.id))
            return {
                r.result_id: BrainVerdict(outcome=r.outcome, test=r.test, reason=r.reason)
                for r in rows
            }

    def read(self, row: Result, verdicts: dict[int, BrainVerdict] | None = None) -> SimResult:
        """The saved numbers, with what BRAIN's submission check said if the user recorded it."""
        verdicts = self._verdicts() if verdicts is None else verdicts
        result = SimResult.model_validate_json(row.parsed)
        result.verdict = verdicts.get(row.id)
        return result

    def grade_of(self, row: Result, result: SimResult) -> str:
        """The saved grade, corrected where it is no longer true: by BRAIN's own verdict, or
        for a pass saved before self-correlation was judged against every matching alpha."""
        if result.verdict is None and row.grade != "PASS":
            return row.grade
        ev = evaluate(result, self.hurdles)
        doubtful = ev.by_name("self_correlation").status in {"check", "fail"}
        return ev.grade if result.verdict or doubtful else row.grade

    def ancestors(self, alpha_id: int) -> list[Alpha]:
        """Parents of an alpha, oldest (v1) first; the alpha itself is not included."""
        chain: list[Alpha] = []
        with Session(self.engine) as s:
            alpha = s.get(Alpha, alpha_id)
            while alpha is not None and alpha.parent_id is not None:
                alpha = s.get(Alpha, alpha.parent_id)
                if alpha is not None:
                    chain.append(alpha)
        return chain[::-1]

    def latest_result(self, alpha_id: int) -> SimResult | None:
        rows = self.results_for(alpha_id)
        return self.read(rows[-1]) if rows else None

    def add_idea(
        self,
        alpha_id: int,
        *,
        round_id: str,
        family: str,
        dataset: str | None,
        horizon: str | None,
        fields: list[str],
        model: str | None,
        theme: str | None = None,
        slot: str | None = None,
    ) -> Idea:
        with Session(self.engine) as s:
            row = Idea(
                alpha_id=alpha_id,
                round_id=round_id,
                family=family,
                dataset=dataset,
                horizon=horizon,
                fields_json=json.dumps(sorted(set(fields))),
                model=model,
            )
            s.add(row)
            if theme:
                s.add(IdeaTheme(alpha_id=alpha_id, theme=theme))
            if slot:
                s.add(IdeaSlot(alpha_id=alpha_id, kind=slot))
            s.commit()
            s.refresh(row)
            return row

    def last_result(self) -> int:
        """The number of the newest result, 0 when there is none."""
        with Session(self.engine) as s:
            return s.exec(select(func.max(Result.id))).one() or 0

    def idea_themes(self) -> dict[int, str]:
        """{alpha number: the theme its idea started from}"""
        with Session(self.engine) as s:
            return {r.alpha_id: r.theme for r in s.exec(select(IdeaTheme))}

    def idea_slots(self) -> dict[int, str]:
        """{alpha number: the kind of slot its idea filled}"""
        with Session(self.engine) as s:
            return {r.alpha_id: r.kind for r in s.exec(select(IdeaSlot))}

    def add_mix(self, round_id: str, mix: dict) -> None:
        with Session(self.engine) as s:
            s.add(RoundMix(round_id=round_id, mix_json=json.dumps(mix)))
            s.commit()

    def mixes(self, ahead: bool = False) -> list[dict]:
        """What the rounds asked for, oldest first. ``ahead``: with what was asked for the stock
        since the last round, so that a second request asks for something else. For a round those
        do not count, or the stored ideas would not fit its plan."""
        with Session(self.engine) as s:
            rows = list(s.exec(select(RoundMix).order_by(RoundMix.id)))
        done = [r for r in rows if not r.round_id.startswith(FOR_STOCK)]
        last = done[-1].id if done else 0
        waiting = [r for r in rows if r.id > last] if ahead else []
        return [json.loads(r.mix_json) for r in [*done, *waiting]]

    def add_stock(
        self, round_id: str, raw_json: str, fields: list[str], model: str, theme: str | None
    ) -> None:
        with Session(self.engine) as s:
            names = json.dumps(sorted(set(fields)))
            s.add(
                StoredIdea(
                    round_id=round_id,
                    raw_json=raw_json,
                    fields_json=names,
                    model=model,
                    theme=theme,
                )
            )
            s.commit()

    def stock(self) -> list[StoredIdea]:
        """Ideas that wait for a round, oldest first."""
        with Session(self.engine) as s:
            waiting = select(StoredIdea).where(StoredIdea.status == "waiting")
            return list(s.exec(waiting.order_by(StoredIdea.id)))

    def close_stock(self, stock_id: int, *, alpha_id: int | None = None, reason: str = "") -> None:
        """It was used as this alpha, or set aside for this reason."""
        with Session(self.engine) as s:
            row = s.get(StoredIdea, stock_id)
            row.status, row.alpha_id = "used" if alpha_id else "aside", alpha_id
            row.reason, row.closed_at = reason, _now()
            s.add(row)
            s.commit()

    def add_follow_up(self, alpha_id: int, parent_id: int, trigger: str, change: str) -> None:
        with Session(self.engine) as s:
            s.add(
                FollowUpNote(alpha_id=alpha_id, parent_id=parent_id, trigger=trigger, change=change)
            )
            s.commit()

    def follow_ups(self) -> list[FollowUpNote]:
        with Session(self.engine) as s:
            return list(s.exec(select(FollowUpNote).order_by(FollowUpNote.id)))

    def add_dropped(self, *, reasons: list[str], **values) -> None:
        with Session(self.engine) as s:
            s.add(Dropped(reasons_json=json.dumps(reasons), **values))
            s.commit()

    def dropped(self, limit: int = 100) -> list[Dropped]:
        """Generated ideas that were not saved, newest first."""
        with Session(self.engine) as s:
            return list(s.exec(select(Dropped).order_by(Dropped.id.desc()).limit(limit)))

    def ideas(self) -> list[Idea]:
        with Session(self.engine) as s:
            return list(s.exec(select(Idea).order_by(Idea.id)))

    def alphas(self) -> list[Alpha]:
        with Session(self.engine) as s:
            return list(s.exec(select(Alpha).order_by(Alpha.id)))

    def lineage_outcomes(self, evaluate_fn=None) -> list[LineageOutcome]:
        """One entry per lineage: grades of all recorded results and the latest failures.

        ``evaluate_fn(SimResult) -> Evaluation`` re-checks the latest result against the
        current hurdles; without it, failed_hurdles stays empty.
        """
        with Session(self.engine) as s:
            alphas = list(s.exec(select(Alpha).order_by(Alpha.id)))
            ideas = {i.alpha_id: i for i in s.exec(select(Idea))}
            results = list(s.exec(select(Result).order_by(Result.id)))
        verdicts = self._verdicts()
        by_alpha: dict[int, list[Result]] = {}
        for r in results:
            by_alpha.setdefault(r.alpha_id, []).append(r)
        lineages: dict[int, list[Alpha]] = {}
        for a in alphas:
            lineages.setdefault(a.lineage_id or a.id, []).append(a)
        out = []
        for lineage_id, members in lineages.items():
            members.sort(key=lambda a: (a.version, a.id))
            own = [ideas[a.id] for a in members if a.id in ideas]
            idea = max(own, key=lambda i: i.id, default=None)  # the family chosen last
            rows = sorted((r for a in members for r in by_alpha.get(a.id, [])), key=lambda r: r.id)
            parsed = [self.read(r, verdicts) for r in rows]
            sharpes = [p.sharpe for p in parsed if p.sharpe is not None]
            pairs = [(p.sharpe, r.alpha_id) for p, r in zip(parsed, rows, strict=True)]
            strongest = max(
                (x for x in pairs if x[0] is not None),
                key=lambda x: abs(x[0]),
                default=(None, None),
            )
            failed: list[str] = []
            if parsed and evaluate_fn is not None:
                failed = [h.name for h in evaluate_fn(parsed[-1]).failed()]
            out.append(
                LineageOutcome(
                    lineage_id=lineage_id,
                    idea=idea,
                    grades=[self.grade_of(r, p) for r, p in zip(rows, parsed, strict=True)],
                    best_sharpe=max(sharpes) if sharpes else None,
                    failed_hurdles=failed,
                    versions=max(a.version for a in members),
                    strongest_sharpe=strongest[0],
                    strongest_alpha_id=strongest[1],
                    first_result=rows[0].id if rows else 0,
                )
            )
        return out

    def results(self) -> list[Result]:
        """Every recorded result, oldest first."""
        with Session(self.engine) as s:
            return list(s.exec(select(Result).order_by(Result.id)))

    def results_for(self, alpha_id: int) -> list[Result]:
        with Session(self.engine) as s:
            stmt = select(Result).where(Result.alpha_id == alpha_id).order_by(Result.id)
            return list(s.exec(stmt))

    def history(self, lineage_id: int | None = None) -> list[HistoryRow]:
        verdicts = self._verdicts()
        with Session(self.engine) as s:
            stmt = select(Alpha).order_by(Alpha.lineage_id, Alpha.version, Alpha.id)
            if lineage_id is not None:
                stmt = stmt.where(Alpha.lineage_id == lineage_id)
            rows = []
            for alpha in s.exec(stmt):
                last = s.exec(
                    select(Result).where(Result.alpha_id == alpha.id).order_by(Result.id.desc())
                ).first()
                parsed = self.read(last, verdicts) if last else SimResult()
                rows.append(
                    HistoryRow(
                        alpha,
                        self.grade_of(last, parsed) if last else None,
                        parsed.sharpe,
                        parsed.fitness,
                        parsed.turnover,
                        parsed.verdict.outcome if parsed.verdict else None,
                    )
                )
            return rows
