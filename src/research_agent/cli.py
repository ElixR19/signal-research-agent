"""Command line: lint, inline, record, diagnose, history, kb, quota, generate, simulate, brain.

Network calls: the Gemini API (``generate``) and, only through ``simulate`` and
``brain login``, the BRAIN API (one simulation at a time, daily cap, no submission; see
:mod:`research_agent.brain`).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Annotated

import typer
from lark.exceptions import LarkError
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from research_agent.brain_text import clean_brain_text
from research_agent.config import load_config
from research_agent.coverage import add_learned
from research_agent.evaluate import Evaluation, evaluate
from research_agent.hurdles import Hurdles, load_hurdles
from research_agent.idea_checks import load_families, yields_to_avoid
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.availability import load_unavailable
from research_agent.knowledge.confirmed import add_confirmed
from research_agent.lint import LintResult, inline, lint
from research_agent.results import SimResult, parse_results, result_from_values
from research_agent.settings import IDEA_SETTINGS, SimulationSettings
from research_agent.store import DB_NAME, Store
from research_agent.themes import load_themes
from research_agent.workflow import diagnose

app = typer.Typer(add_completion=False, no_args_is_help=True, help="BRAIN alpha research agent.")
kb_app = typer.Typer(no_args_is_help=True, help="Knowledge base commands.")
app.add_typer(kb_app, name="kb")
brain_app = typer.Typer(no_args_is_help=True, help="BRAIN connection: login, logout, status.")
app.add_typer(brain_app, name="brain")

FileOpt = Annotated[Path | None, typer.Option("--file", "-f", help="Read the code from a file.")]


def _load_hurdles() -> Hurdles:
    return load_hurdles(load_config().root)


def _load_kb(learn: bool = True) -> KnowledgeBase:
    """``learn``: put the coverage that the user's own runs showed in the place of the notes."""
    cfg = load_config()
    kb = KnowledgeBase(cfg.knowledge_dir, unavailable=load_unavailable(cfg.root)).load()
    has_log = (cfg.data_dir / DB_NAME).is_file()  # checking code must not start a log
    if not has_log:
        return kb
    store = Store.in_dir(cfg.data_dir)
    kb = add_confirmed(kb, store)
    return add_learned(kb, store, _load_hurdles().universe_size) if learn else kb


def format_result(result: LintResult) -> str:
    lines = []
    if result.ok and not result.warnings:
        lines.append("OK - no issues")
    elif result.ok:
        lines.append(f"OK with {len(result.warnings)} warning(s)")
    else:
        lines.append(f"FAIL - {len(result.errors)} error(s), {len(result.warnings)} warning(s)")
    for issue in (*result.errors, *result.warnings):
        kind = "error" if issue.is_error else "warn "
        lines.append(f"  [{issue.code}] {kind}: {issue.message}")
        if issue.fix:
            lines.append(f"           fix: {issue.fix}")
    if result.had_variables and result.inlined:
        lines.append(f"  inlined: {result.inlined}")
    if result.ast_hash:
        lines.append(f"  hash: {result.ast_hash[:16]}")
    return "\n".join(lines)


def _read_source(expression: str | None, file: Path | None) -> str:
    if (expression is None) == (file is None):
        typer.echo("give either an expression or --file PATH (not both)", err=True)
        raise typer.Exit(code=2)
    if file is not None:
        return file.read_text(encoding="utf-8")
    return expression


@app.command("lint")
def lint_cmd(
    expression: str | None = typer.Argument(None, help="Fast Expression code to check."),
    file: FileOpt = None,
    strict: bool = typer.Option(
        False, "--strict", help="Enforce the single-line rule (E003) instead of warning W108."
    ),
) -> None:
    """Check code for forbidden operators, unknown fields and project rules."""
    source = _read_source(expression, file)
    kb = _load_kb()
    if kb.is_empty:
        typer.echo("note: knowledge base is empty, field names cannot be verified", err=True)
    result = lint(source, kb, strict=strict)
    typer.echo(format_result(result))
    raise typer.Exit(code=0 if result.ok else 1)


@app.command("inline")
def inline_cmd(
    expression: str | None = typer.Argument(None, help="Fast Expression code."),
    file: FileOpt = None,
) -> None:
    """Strip comments, substitute variables and print ONE single-line expression."""
    source = _read_source(expression, file)
    try:
        typer.echo(inline(source))
    except (ValueError, LarkError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None


@kb_app.command("stats")
def kb_stats() -> None:
    """Field count by dataset, and operator counts."""
    kb = _load_kb()
    typer.echo(f"fields: {len(kb.fields)}")
    for dataset, count in kb.datasets().items():
        typer.echo(f"  {dataset:<16} {count}")
    approved = sum(1 for op in kb.operators.values() if op.approved)
    typer.echo(
        f"operators: {len(kb.operators)} ({approved} approved,"
        f" {len(kb.operators) - approved} unverified)"
    )
    typer.echo(f"forbidden: {len(kb.forbidden)}  groups: {len(kb.groups)}")
    typer.echo(f"priority fields: {sum(1 for f in kb.fields.values() if f.priority)}")
    typer.echo(f"coverage learned from your runs: {len(kb.learned)}")
    for name, x in sorted(kb.learned.items()):
        noted = "nothing" if x.noted is None else f"{x.noted:.0%}"
        typer.echo(f"  {name}: {x.share:.0%} (#{x.alpha}), the notes say {noted}")


# ---- results: record / diagnose / history ---------------------------------------------
ResultsFileOpt = Annotated[
    Path | None, typer.Option("--results-file", "-r", help="Results pasted from BRAIN.")
]
SharpeOpt = Annotated[float | None, typer.Option("--sharpe")]
FitnessOpt = Annotated[float | None, typer.Option("--fitness")]
TurnoverOpt = Annotated[float | None, typer.Option("--turnover", help="0.24 or 24 (percent).")]
SubSharpeOpt = Annotated[float | None, typer.Option("--sub-sharpe")]
SelfCorrOpt = Annotated[float | None, typer.Option("--self-corr")]
MaxWeightOpt = Annotated[
    float | None, typer.Option("--max-weight", help="Largest stock weight: 0.08 or 8 (percent).")
]
CorrSharpeOpt = Annotated[
    float | None,
    typer.Option("--corr-sharpe", help="Sharpe of the alpha it is most correlated with."),
]

_console = Console(highlight=False)
_GRADE_STYLE = {
    "PASS": "green",
    "CHECK": "yellow",
    "NEAR_MISS": "yellow",
    "FAIL": "red",
    "INCOMPLETE": "cyan",
}


def _read_results(
    results_file: Path | None,
    flags: dict[str, float | None],
    allow_stdin: bool = True,
) -> tuple[SimResult | None, str | None]:
    if results_file is not None:
        raw = results_file.read_text(encoding="utf-8")
        return parse_results(raw), raw
    if any(v is not None for v in flags.values()):
        return result_from_values(**flags), None
    if allow_stdin and not sys.stdin.isatty():
        raw = sys.stdin.read()
        if raw.strip():
            return parse_results(raw), raw
    return None, None


def _lint_or_exit(source: str, kb: KnowledgeBase) -> LintResult:
    result = lint(source, kb)
    if not result.ok or result.inlined is None:
        typer.echo(format_result(result))
        typer.echo("fix the errors above first", err=True)
        raise typer.Exit(code=1)
    return result


def _fmt(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:.1%}" if pct else f"{value:.2f}"


def print_evaluation(ev: Evaluation, result: SimResult) -> None:
    table = Table(title="Hurdles", box=box.ASCII2, title_justify="left")
    for col in ("hurdle", "value", "target", "status", "margin"):
        table.add_column(col)
    for h in ev.hurdles:
        pct = h.metric == "turnover"
        style = {"pass": "green", "fail": "red", "unknown": "dim", "check": "yellow"}[h.status]
        margin = "-" if h.margin is None else (f"{h.margin:+.1%}" if pct else f"{h.margin:+.2f}")
        table.add_row(
            h.name,
            _fmt(h.value, pct),
            f"{h.op} {_fmt(h.threshold, pct)}",
            f"[{style}]{h.status.upper()}[/{style}]",
            margin,
        )
    _console.print(table)
    _console.print(f"grade: [bold {_GRADE_STYLE[ev.grade]}]{ev.grade}[/]")
    st = ev.stability
    if st.years:
        _console.print(
            f"stability: {st.years} years, {st.positive_share:.0%} with positive Sharpe"
            + (", DECAY flagged" if st.decay else "")
        )
    for note in [*ev.notes, *st.notes, *result.warnings]:
        _console.print(f"  note: {escape(note)}")


def print_settings_block() -> None:
    s = SimulationSettings()
    table = Table(title="Settings", box=box.ASCII2, title_justify="left")
    table.add_column("Setting")
    table.add_column("Value")
    rows = [
        ("Region", s.region),
        ("Universe", f"D{s.delay} / {s.universe}"),
        ("Truncation", f"{s.truncation:g}"),
        ("Delay", str(s.delay)),
        ("Pasteurization", s.pasteurization.title()),
        ("NaN Handling", s.nanHandling.title()),
        ("Unit Handling", s.unitHandling.title()),
        ("Decay", f"{s.decay} (embedded in code)"),
        ("Neutralization", "None (embedded in code)"),
        ("Test Period", "0"),
    ]
    for k, v in rows:
        table.add_row(k, v)
    _console.print(table)


@app.command("record")
def record_cmd(
    expression: str | None = typer.Argument(None, help="Fast Expression code."),
    file: FileOpt = None,
    intuition: Annotated[str | None, typer.Option("--intuition", "-i")] = None,
    parent: Annotated[
        int | None, typer.Option("--parent", help="Parent alpha id (for vN+1).")
    ] = None,
    change_note: Annotated[str | None, typer.Option("--change")] = None,
    results_file: ResultsFileOpt = None,
    sharpe: SharpeOpt = None,
    fitness: FitnessOpt = None,
    turnover: TurnoverOpt = None,
    sub_sharpe: SubSharpeOpt = None,
    self_corr: SelfCorrOpt = None,
    max_weight: MaxWeightOpt = None,
    corr_sharpe: CorrSharpeOpt = None,
) -> None:
    """Store an alpha (and its results, if given) in the local log."""
    source = _read_source(expression, file)
    kb = _load_kb()
    lr = _lint_or_exit(source, kb)
    store = Store.in_dir(load_config().data_dir)
    alpha, existed = store.add_alpha(
        code_original=source,
        code_inline=lr.inlined,
        ast_hash=lr.ast_hash,
        intuition=intuition,
        parent_id=parent,
        change_note=change_note,
    )
    if existed:
        _console.print(
            f"[yellow]already tested[/]: same code as alpha #{alpha.id} (v{alpha.version})"
        )
    else:
        _console.print(f"recorded alpha #{alpha.id} (lineage {alpha.lineage_id}, v{alpha.version})")
    flags = {
        "sharpe": sharpe,
        "fitness": fitness,
        "turnover": turnover,
        "sub_universe_sharpe": sub_sharpe,
        "self_correlation": self_corr,
        "max_weight": max_weight,
        "correlated_sharpe": corr_sharpe,
    }
    result, raw = _read_results(results_file, flags)
    if result is None:
        _console.print("no results given; record them later with the same command")
        return
    ev = evaluate(result, _load_hurdles())
    store.add_result(alpha.id, result, ev.grade, raw_text=raw)
    print_evaluation(ev, result)


@app.command("diagnose")
def diagnose_cmd(
    expression: str | None = typer.Argument(None, help="Fast Expression code."),
    file: FileOpt = None,
    results_file: ResultsFileOpt = None,
    sharpe: SharpeOpt = None,
    fitness: FitnessOpt = None,
    turnover: TurnoverOpt = None,
    sub_sharpe: SubSharpeOpt = None,
    self_corr: SelfCorrOpt = None,
    max_weight: MaxWeightOpt = None,
    corr_sharpe: CorrSharpeOpt = None,
    version: Annotated[
        int | None,
        typer.Option("--version", help="Version of this code (default: from log, else 1)."),
    ] = None,
) -> None:
    """Check results against the hurdles and propose v(n+1) fixes."""
    source = _read_source(expression, file)
    kb = _load_kb()
    lr = _lint_or_exit(source, kb)
    flags = {
        "sharpe": sharpe,
        "fitness": fitness,
        "turnover": turnover,
        "sub_universe_sharpe": sub_sharpe,
        "self_correlation": self_corr,
        "max_weight": max_weight,
        "correlated_sharpe": corr_sharpe,
    }
    result, _ = _read_results(results_file, flags)
    if result is None or result.is_empty():
        typer.echo(
            "no results: give --results-file, flags like --sharpe, or pipe them in", err=True
        )
        raise typer.Exit(code=2)
    store = Store.in_dir(load_config().data_dir)
    hurdles = _load_hurdles()
    ev = evaluate(result, hurdles)
    # earlier versions of this lineage decide which repair rung to start from
    version, plan = diagnose(store, kb, lr, ev, hurdles, version=version)
    _console.print(f"code (v{version}): {lr.inlined}", soft_wrap=True)
    print_evaluation(ev, result)
    if print_plan(plan):
        _console.print()
        print_settings_block()


def print_plan(plan) -> bool:
    """Print a fix plan; False when the fixer refused (nothing to try)."""
    if plan.order:
        _console.print("fix order: " + " -> ".join(plan.order))
    if plan.refused:
        _console.print(f"[red]{plan.refused}[/]")
        return False
    for note in plan.notes:
        _console.print(f"  fix note: {note}")
    if not plan.candidates:
        _console.print("no fix candidates (nothing failed that the rules can address)")
    for c in plan.candidates:
        _console.print(f"\n[bold]{c.label}[/] (targets {c.target}, rung {c.rung})")
        _console.print(c.code, soft_wrap=True)
        _console.print(f"  change: {c.change_note}")
        _console.print(f"  correlation: {c.correlation_note}")
        for w in c.warnings:
            _console.print(f"  lint: {escape(str(w))}")
    return True


@app.command("replay")
def replay_cmd() -> None:
    """Ask every rule again about the past, each time with only what was known then. Read-only."""
    from research_agent.idea_checks import load_same_measure
    from research_agent.profit import ProfitCache
    from research_agent.replay import Replay, as_it_was, report

    cfg, hurdles = load_config(), _load_hurdles()
    typer.echo("Going back through the log. This takes about half a second for every idea.")
    with as_it_was(cfg.data_dir / DB_NAME) as store:
        store.hurdles = hurdles
        replay = Replay(
            store,
            _load_kb(learn=False),  # what later runs showed was not known then
            hurdles,
            ProfitCache(cfg.data_dir),
            families=load_families(cfg.root),
            same=load_same_measure(cfg.root),
            used_up=yields_to_avoid(cfg.root, store),
        )
        for line in report(replay.blends(), replay.ideas()):
            typer.echo(line)


@app.command("history")
def history_cmd(
    lineage: Annotated[int | None, typer.Option("--lineage", help="Only this lineage id.")] = None,
) -> None:
    """List recorded alphas with their latest grade."""
    rows = Store.in_dir(load_config().data_dir, _load_hurdles()).history(lineage)
    if not rows:
        typer.echo("no alphas recorded yet")
        return
    table = Table(box=box.ASCII2)
    for col in ("id", "lineage", "ver", "grade", "sharpe", "fitness", "turnover", "code"):
        table.add_column(col)
    for r in rows:
        code = r.alpha.code_inline
        table.add_row(
            str(r.alpha.id),
            str(r.alpha.lineage_id),
            f"v{r.alpha.version}",
            r.grade or "-",
            _fmt(r.sharpe),
            _fmt(r.fitness),
            _fmt(r.turnover, pct=True),
            code if len(code) <= 60 else code[:57] + "...",
        )
    _console.print(table)


def print_idea_settings() -> None:
    table = Table(box=box.ASCII2)
    table.add_column("Setting")
    table.add_column("Value")
    for name, value in IDEA_SETTINGS:
        table.add_row(name, value)
    _console.print(table)


@app.command("generate")
def generate_cmd(
    n: Annotated[
        int, typer.Option("--n", help="Ideas to keep: the best of 12 (one Gemini call).")
    ] = 5,
    family: Annotated[
        str | None,
        typer.Option("--family", help="momentum, quality, value, sentiment or liquidity."),
    ] = None,
    strong: Annotated[bool, typer.Option("--strong", help="Use the strong model.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the prompt; do not call Gemini.")
    ] = False,
) -> None:
    """Ask Gemini for alpha ideas, lint them and save the good ones as v1."""
    from research_agent.adapt import load_evidence
    from research_agent.generate import FAMILIES, generate_round
    from research_agent.llm import LLMError, QuotaExceeded, client_from_config, who_answered
    from research_agent.profit import ProfitCache

    if family is not None and family not in FAMILIES:
        typer.echo(f"unknown family '{family}': choose from {', '.join(FAMILIES)}", err=True)
        raise typer.Exit(code=2)
    cfg = load_config()
    kb = _load_kb()
    if kb.is_empty:
        typer.echo("knowledge base is empty: add field lists first", err=True)
        raise typer.Exit(code=1)
    store = Store.in_dir(cfg.data_dir)
    hurdles = _load_hurdles()
    waiting = threading.Timer(30, typer.echo, ["Still waiting for Gemini."], {"err": True})
    waiting.daemon = True
    try:
        client = None if dry_run else client_from_config(cfg)
        waiting.start()
        model = cfg.llm_model_strong if strong else None
        result, system, prompt = generate_round(
            client,
            kb,
            store,
            hurdles,
            n=n,
            family=family,
            model=model,
            dry_run=dry_run,
            themes=load_themes(cfg.root, store, kb),
            families=load_families(cfg.root),
            used_up=yields_to_avoid(cfg.root, store),
            usable=load_evidence(store, kb, hurdles, ProfitCache(cfg.data_dir)).usable,
        )
    except LLMError as exc:
        typer.echo(f"error: {exc.plain or exc}", err=True)
        if exc.plain:
            typer.echo(f"details: {exc}", err=True)
        raise typer.Exit(code=1) from None
    except QuotaExceeded as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    finally:
        waiting.cancel()

    plan = result.plan
    _console.print(f"round {result.round_id}: {', '.join(s.family for s in plan.slots)}")
    for note in plan.notes:
        _console.print(f"  plan: {note}")
    if dry_run:
        _console.print(f"--- system ({len(system)} chars) ---", markup=False)
        _console.print(system, markup=False, soft_wrap=True)
        _console.print(f"--- prompt ({len(prompt)} chars) ---", markup=False)
        _console.print(prompt, markup=False, soft_wrap=True)
        return
    _console.print(who_answered(cfg, model, result.model), soft_wrap=True, markup=False)
    if len(result.attempts) > 1:
        _console.print(f"details: {'; '.join(result.attempts)}", soft_wrap=True, markup=False)
    kept = 0
    for i, idea in enumerate(result.ideas, 1):
        head = f"{idea.family} | {idea.dataset or '?'} | {idea.horizon}"
        if not idea.kept:
            _console.print(f"\n[red]dropped[/] idea {i} ({head})")
            _console.print(f"  {idea.idea.expression}", soft_wrap=True, markup=False)
            for p in idea.problems:
                _console.print(f"  problem: {p}", markup=False)
            continue
        kept += 1
        label = f"v{idea.version}"
        where = (
            f"same code as alpha #{idea.duplicate_of}"
            if idea.duplicate_of
            else f"saved as alpha #{idea.alpha_id}"
        )
        _console.print(f"\n[bold]{label}[/] idea {i}: {head} ({where})")
        _console.print(f"Alpha Expression:\n  {idea.lint.inlined}", soft_wrap=True, markup=False)
        _console.print(
            f"Economic Intuition:\n  {idea.idea.economic_intuition}", soft_wrap=True, markup=False
        )
        if idea.idea.position:
            _console.print(f"Position:\n  {idea.idea.position}", soft_wrap=True, markup=False)
        _console.print(f"Fields: {', '.join(idea.fields) or '-'}")
        for note in idea.notes:
            _console.print(f"  note: {note}", markup=False)
        for w in idea.lint.warnings:
            _console.print(f"  lint: {w.code}: {w.message}", markup=False)
        print_idea_settings()
    _console.print(f"\n{kept} of {len(result.ideas)} ideas kept")


@app.command("quota")
def quota_cmd() -> None:
    """LLM calls used today per model (the day resets at midnight US Pacific)."""
    from research_agent.llm import quota_from_config
    from research_agent.llm.quota import next_reset

    quota = quota_from_config(load_config())
    table = Table(title="LLM quota (today, US Pacific)", box=box.ASCII2, title_justify="left")
    for col in ("model", "used", "budget", "left", "last min", "rpm", "errors"):
        table.add_column(col)
    for r in quota.summary():
        table.add_row(
            r.model,
            str(r.used),
            str(r.budget),
            str(r.remaining),
            str(r.last_minute),
            str(r.rpm),
            str(r.errors) + (f" ({r.skipped})" if r.skipped else ""),
        )
    _console.print(table)
    _console.print(f"resets at {next_reset(quota.clock()):%Y-%m-%d %H:%M %Z}")


# ---- BRAIN: login / logout / status / simulate ------------------------------------------
def make_brain_client(cfg, *, interactive: bool):
    """The BRAIN client (tests replace this function to inject a mock transport)."""
    from research_agent.brain import client_from_config
    from research_agent.brain.client import _prompt_in_terminal

    return client_from_config(
        cfg,
        prompt=_prompt_in_terminal if interactive else None,
        log=lambda msg: _console.print(f"  {msg}", style="dim", markup=False),
    )


def make_credential_store():
    from research_agent.brain import CredentialStore

    return CredentialStore()


def _when(ts: float | None) -> str:
    from datetime import datetime

    return "-" if ts is None else datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


@brain_app.command("login")
def brain_login(
    check: Annotated[
        bool,
        typer.Option("--check/--no-check", help="Sign in once now to test the login."),
    ] = True,
) -> None:
    """Save your BRAIN email and password in Windows Credential Manager (asked here, hidden)."""
    import getpass

    from research_agent.brain import BrainError

    creds = make_credential_store()
    email = typer.prompt("BRAIN email", default=creds.email() or None)
    password = getpass.getpass("BRAIN password (hidden): ")
    if not email.strip() or not password:
        typer.echo("email and password are both needed; nothing saved", err=True)
        raise typer.Exit(code=2)
    creds.save(email, password)
    del password
    typer.echo("saved in the operating system's credential store (not in the project folder)")
    if not check:
        return
    cfg = load_config()
    client = make_brain_client(cfg, interactive=True)
    try:
        client.authenticate()
    except BrainError as exc:
        typer.echo(f"sign-in failed: {exc}", err=True)
        raise typer.Exit(code=1) from None
    finally:
        client.close()
    typer.echo(f"signed in to BRAIN; session kept until {_when(client.session_expires_at())}")


@brain_app.command("logout")
def brain_logout() -> None:
    """Delete the saved BRAIN login and session from this machine."""
    cfg = load_config()
    removed = make_credential_store().delete()
    client = make_brain_client(cfg, interactive=False)
    client.forget_session()
    client.close()
    typer.echo("BRAIN login removed" if removed else "no BRAIN login was saved; session cleared")


@brain_app.command("status")
def brain_status() -> None:
    """Logged in? Simulations used today against the cap. (No network call.)"""
    from research_agent.brain import Ledger, load_limits

    cfg = load_config()
    limits = load_limits(cfg.root)
    ledger = Ledger.in_dir(cfg.data_dir)
    email = make_credential_store().email()
    client = make_brain_client(cfg, interactive=False)
    valid, expires = client.session_valid(), client.session_expires_at()
    client.close()
    _console.print(f"login: {email if email else 'not saved (run research-agent brain login)'}")
    _console.print(
        f"session: {'active until ' + _when(expires) if valid else 'none (signs in on next run)'}"
    )
    used = ledger.used_today()
    _console.print(
        f"simulations today (UTC): {used} / {limits.daily_cap}"
        f"  ({max(limits.daily_cap - used, 0)} left; resets {ledger.next_reset():%Y-%m-%d %H:%M} UTC)"
    )
    running = ledger.running()
    if running:
        _console.print(f"running now: alpha #{running.alpha_id} since {_when(running.started)}")
    _console.print(
        f"limits: 1 at a time, poll >= {limits.poll_seconds:g} s, "
        f"{limits.max_retries} retries, stop after {limits.max_consecutive_errors} failed runs"
    )
    recent = ledger.recent(8)
    if recent:
        table = Table(title="Recent runs", box=box.ASCII2, title_justify="left")
        for col in ("run", "alpha", "started", "status", "BRAIN id", "error"):
            table.add_column(col)
        for r in recent:
            err = clean_brain_text(r.error)
            table.add_row(
                str(r.id),
                f"#{r.alpha_id}",
                _when(r.started),
                r.status,
                r.brain_alpha_id or "-",
                escape(err if len(err) <= 60 else err[:57] + "..."),
            )
        _console.print(table)


def _phase_printer():
    """on_progress callback that prints a line each time the phase changes."""
    last: list[str] = []

    def progress(phase: str, elapsed: float) -> None:
        if not last or last[-1] != phase:
            last.append(phase)
            _console.print(f"  {elapsed:5.0f} s  {phase}", markup=False)

    return progress


def _round_alpha_ids(store: Store, round_id: str, force: bool) -> list[int]:
    ids = [i.alpha_id for i in store.ideas() if i.round_id == round_id]
    if force:
        return ids
    return [a for a in ids if not store.results_for(a)]


@app.command("simulate")
def simulate_cmd(
    alpha_id: Annotated[
        int | None, typer.Argument(help="Local alpha id (see research-agent history).")
    ] = None,
    expr: Annotated[
        str | None, typer.Option("--expr", help="Fast Expression code to store and simulate.")
    ] = None,
    round_id: Annotated[
        str | None, typer.Option("--round", help="Simulate a generated round, one by one.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="With --round: also re-run alphas with results.")
    ] = False,
) -> None:
    """Simulate on BRAIN (one at a time, daily cap), then grade and diagnose the result.

    Never submits: submit passing alphas yourself on the website.
    """
    from research_agent.brain import (
        AuthError,
        Busy,
        CapReached,
        Ledger,
        NotLoggedIn,
        load_limits,
    )
    from research_agent.brain.runner import LintRefused, simulate_alpha

    if sum(x is not None for x in (alpha_id, expr, round_id)) != 1:
        typer.echo("give exactly one of: ALPHA_ID, --expr CODE, --round ROUND_ID", err=True)
        raise typer.Exit(code=2)
    cfg = load_config()
    kb = _load_kb()
    store = Store.in_dir(cfg.data_dir)
    hurdles = _load_hurdles()
    if expr is not None:
        lr = _lint_or_exit(expr, kb)
        alpha, existed = store.add_alpha(
            code_original=expr, code_inline=lr.inlined, ast_hash=lr.ast_hash
        )
        note = "already in the log as" if existed else "stored as"
        _console.print(f"{note} alpha #{alpha.id} (v{alpha.version})")
        ids = [alpha.id]
    elif round_id is not None:
        ids = _round_alpha_ids(store, round_id, force)
        if not ids:
            typer.echo(f"round {round_id}: nothing to simulate (unknown round, or all done)")
            raise typer.Exit(code=1)
        _console.print(f"round {round_id}: {len(ids)} alpha(s), one at a time")
    else:
        if store.get(alpha_id) is None:
            typer.echo(f"alpha #{alpha_id} not found", err=True)
            raise typer.Exit(code=2)
        ids = [alpha_id]

    limits = load_limits(cfg.root)
    ledger = Ledger.in_dir(cfg.data_dir)
    client = make_brain_client(cfg, interactive=True)
    failures = 0
    exit_code = 0
    try:
        for aid in ids:
            _console.print(
                f"\n[bold]alpha #{aid}[/]  ({ledger.used_today()}/{limits.daily_cap} used today)"
            )
            progress = _phase_printer()

            try:
                out = simulate_alpha(
                    client=client,
                    ledger=ledger,
                    store=store,
                    kb=kb,
                    hurdles=hurdles,
                    alpha_id=aid,
                    cap=limits.daily_cap,
                    knowledge_dir=cfg.knowledge_dir,
                    on_progress=progress,
                )
            except LintRefused as exc:
                _console.print(f"  [red]skipped[/]: {escape(str(exc))}", soft_wrap=True)
                exit_code = 1
                continue
            except (CapReached, Busy, NotLoggedIn, AuthError) as exc:
                _console.print(f"  [red]stopped[/]: {escape(str(exc))}", soft_wrap=True)
                exit_code = 1
                break
            if out.ok:
                failures = 0
                _console.print(f"  BRAIN alpha {out.brain_alpha_id} in {out.elapsed:.0f} s")
                print_evaluation(out.evaluation, out.result)
                if out.plan is not None and out.evaluation.grade not in {"PASS", "CHECK"}:
                    print_plan(out.plan)
                elif out.evaluation.grade == "CHECK":
                    _console.print("[yellow]not settled[/]: run Check Submission on the website")
                elif out.evaluation.grade == "PASS":
                    _console.print(
                        "[green]passes the local hurdles[/]: check it on the website and"
                        " submit it there yourself"
                    )
                continue
            exit_code = 1
            _console.print(f"  [red]BRAIN error[/]: {escape(out.error or '')}", soft_wrap=True)
            if out.rejected_fields:
                _console.print(
                    f"  added to rejected fields: {', '.join(out.rejected_fields)}"
                    " (the linter and generator will avoid them)"
                )
            if out.transient:
                failures += 1
                if failures >= limits.max_consecutive_errors:
                    _console.print(
                        f"[red]stopping[/]: {failures} failed runs in a row; try again later"
                    )
                    break
    finally:
        client.close()
    raise typer.Exit(code=exit_code)


UI_HOST = "127.0.0.1"  # never 0.0.0.0: the panel is for this machine only


def _serve(panel, port: int, no_browser: bool, name: str) -> None:
    import threading
    import webbrowser

    import uvicorn

    url = f"http://{UI_HOST}:{port}"
    typer.echo(f"{name}: {url}  (local only; Ctrl+C to stop)")
    if not no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(
        panel,
        host=UI_HOST,
        port=port,
        log_level="warning",
        server_header=False,
        proxy_headers=False,
    )


def _need_ui() -> None:
    import importlib.util

    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("uvicorn") is None:
        typer.echo("the UI needs the 'ui' extra: run  uv sync --extra ui", err=True)
        raise typer.Exit(code=1)


@app.command("ui")
def ui_cmd(
    port: Annotated[int, typer.Option("--port", help="Local port.")] = 8501,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not open a browser tab.")
    ] = False,
) -> None:
    """Open the local control panel on http://127.0.0.1 only. Ctrl+C stops it."""
    _need_ui()
    from research_agent.ui.server import create_app

    _serve(create_app(load_config().root), port, no_browser, "control panel")


@app.command("demo")
def demo_cmd(
    port: Annotated[int, typer.Option("--port", help="Local port.")] = 8502,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not open a browser tab.")
    ] = False,
) -> None:
    """Try the dashboard on invented data: no keys, no network, and your own log stays shut."""
    _need_ui()
    from research_agent.demo.app import run

    run(lambda panel: _serve(panel, port, no_browser, "demo on invented data"))


if __name__ == "__main__":
    app()
