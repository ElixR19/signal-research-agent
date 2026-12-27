# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

A local Python 3.12 research agent for WorldQuant BRAIN (unofficial): Gemini writes formula ideas ("alphas"), code checks and ranks them, BRAIN tests them one at a time, and daily profits show which tested signals to blend. A person makes every submission. `README.md` has the overview, `docs/guide.md` every page, command and rule, `docs/summary.md` the method and results.

## Commands

```bash
uv sync --extra ui                          # install, with the dashboard and dev tools
uv run pytest -q                            # whole suite, about 1.5 minutes, no network or keys
uv run pytest -q tests/test_blends.py       # one file
uv run pytest -q tests/test_lint.py -k name # tests matching a name
uv run ruff check src tests
uv run ruff format src tests                # CI runs this with --check
uv run research-agent demo --no-browser        # dashboard on invented data, http://127.0.0.1:8502
uv run research-agent ui                       # the real dashboard, port 8501
```

CI (`.github/workflows/tests.yml`) runs `uv sync --locked`, both ruff checks and pytest on Linux. The app itself is used on Windows, so paths and file handling must work on both. On a machine without `private/`, 3 tests skip; one of them is the leak check described below.

Use `demo` to look at a UI change. `ui` works on the user's real log, and its simulate, round and generate buttons spend real BRAIN runs and Gemini calls.

## Limits that must hold

- **Nothing may submit an alpha.** `brain/client.py` checks every request against its `ALLOWED` list, which has no submit endpoint and no dataset or field listing.
- **BRAIN load limits** are ceilings in `brain/limits.py` (1 simulation in flight, 50 per UTC day, 10 per round, polling at 5 s or slower). `private/brain.toml` can only tighten them. `brain/ledger.py` enforces them in the same SQLite transaction that starts a run, across processes. Send runs through `brain/runner.py: simulate_alpha`, never around it.
- **Nothing starts by itself.** One click is one round. After a restart a cut-off round is shown, not resumed.
- **Nothing private in git.** Field and dataset names, field descriptions, real alphas, scores and results live in `private/` and `credentials.env` (both gitignored). Code, tests, docs and examples use invented names such as `anl_example_value` and `analyst_a`; rules about single datasets go into `datasets.py`. `tests/test_nothing_private.py` compares all files with the private notes, themes, formulas and BRAIN ids, but only where those exist, so CI cannot catch a leak.
- **What Gemini may see** is listed at the top of `generate.py`: field names with labels from the fixed list in `knowledge/labels.py`, summaries and lessons. Never alpha code from the log or text from the notes.
- **No fitting to results.** A formula's sign may be turned before a test, never because of its result. Follow-ups change exactly one thing, and the reason is saved before the run. What the assistant learns may change the mix of ideas and its own estimates, never a hurdle or a limit.

## Architecture

`research.py` runs a round as fixed steps: ideas, single tests, profit histories, follow-ups, histories again, blends (with at most one repair). It gets everything it needs through the `Tools` dataclass, which `ui/server.py: create_app` fills in and tests replace with fakes.

- **Ideas:** `adapt.py` plans the 12 slots from past results, `stock.py` supplies ideas written ahead, `generate.py` asks Gemini and checks the answers (with `lint/` and `idea_checks.py`), `ranking.py` picks the best.
- **Running and grading:** `brain/runner.py` lints, claims a slot in the ledger, simulates, maps the reply (`brain/mapping.py`), then `workflow.py` grades it with `evaluate.py` and asks `fixer.py` for the next version. `workflow.py` is shared by the CLI and the dashboard.
- **Blends:** `profit.py` keeps daily profits, `blends.py` estimates two- and three-way blends and near-miss repairs from them, `outside.py` guesses closeness to other people's alphas, `luck.py` shows how much could be luck (information only).
- **Looking back:** `replay.py` asks the rules again with only what was known at the time, on temporary copies of the log. A new rule that uses today's knowledge would leak into it; learned coverage is left out for that reason.

**Formulas are ASTs.** `lint/grammar.py` parses, `lint/inliner.py` resolves variables and turns the tree back into source. `fixer.py`, `followups.py`, `blends.py` and the checks all work on that tree. Duplicates are found by `ast_hash`, not by text. The final form is always `group_neutralize(rank(core), group)`: with neutralization off in the settings, a bare `rank()` at the end is long-only (lint E013). Transforms go on the core, because a monotone one directly under `rank` changes nothing. Decay and neutralization belong in the formula; `settings.py` keeps the panel at 0 and None.

**The knowledge base has layers.** `KnowledgeBase` parses the notes in `private/knowledge`, then `add_confirmed` adds fields seen on BRAIN and `add_learned` (`coverage.py`) corrects coverage from the user's own runs. The CLI (`_load_kb`) and the server (`kb()`) each build this chain, so a new layer has to go into both.

**Three SQLite files** in `private/results`: `alphas.db` (`store.py`), `brain.db` (`brain/ledger.py`) and `llm_usage.db` (`llm/quota.py`). `alphas.db` only gets `create_all`, with no migrations, so a new column breaks the user's existing log. Put new data in a new table keyed by `alpha_id` or `round_id`, as `IdeaSlot` and `FollowUpNote` do. A version line shares a `lineage_id`. "Reserved" alphas are those submitted or passed and waiting; new ideas and blends stay away from their data.

**The dashboard** is a FastAPI JSON API plus one page of plain HTML, CSS and JavaScript in `ui/static`, with no build step. The page may load nothing from the internet (tested). Writes must be JSON from the page's own origin. Hurdles and notes are read again on each request, so editing them needs no restart. Code changes and new limits in `private/brain.toml` do.

**The demo** is the ordinary app with `demo/world.py` in place of BRAIN and Gemini. `demo/guard.py` installs an audit hook that blocks real files, logins and network calls and cannot be removed, so tests call `demo_app` directly and run the locked-down version in a subprocess.

## Conventions

- Module docstrings carry the reasoning behind the rules. Read them first, and update them when a rule changes.
- Tests never touch the network, the real keyring or `private/`: use `tests/brain_fakes.py`, the in-memory keyring in `conftest.py` (automatic) and `create_app`'s factory arguments.
- User-facing text is plain English that explains the reason, not only the outcome.
- When behaviour changes, update `docs/guide.md`; `README.md` also states the number of tests.
