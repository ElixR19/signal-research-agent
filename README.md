# Signal research agent

An agent that researches stock-return signals for
[WorldQuant BRAIN](https://platform.worldquantbrain.com). It writes short formulas ("alphas") with an
AI model, checks and ranks them, tests the best ones on BRAIN one at a time, and combines the signals
that fit together. It runs on your own computer, with a local dashboard and a command line. A person
starts every round and makes every submission.

> This is an unofficial personal project. It is not connected to or endorsed by WorldQuant.

![The overview page of the demo](docs/images/overview.png)

*All pictures show the demo, where every number, field and formula is invented.*

## Contents

- [Features](#features)
- [Try the demo](#try-the-demo)
- [How it works](#how-it-works)
- [Dashboard](#dashboard)
- [Command line](#command-line)
- [Configuration](#configuration)
- [Limits and safety](#limits-and-safety)
- [Project structure](#project-structure)
- [Development](#development)
- [Licence](#licence)

## Features

- **Research rounds:** one click gets ideas, tests them, improves the promising ones and tries blends,
  with at most 10 simulations and a Stop button.
- **Idea checks:** a parser and a set of rules catch wrong syntax, unknown fields, mixed units, repeats
  of failed signals, and formulas that do the opposite of their own explanation.
- **Blend finder:** estimates every two- and three-way blend from daily profits, without using a run.
- **Planning from results:** the next round asks for more of what worked and keeps room to explore.
- **Luck check:** replays the whole search on worthless signals, to show how good a result can look by
  luck alone.
- **Track record:** compares every estimate with the real result.
- **Demo mode:** the full dashboard on an invented market, with no account, keys or network.

## Try the demo

You need [uv](https://docs.astral.sh/uv/), which also fetches Python. In the folder of this repository:

```
uv sync --extra ui
uv run research-agent demo
```

The dashboard opens on `http://127.0.0.1:8502`. Go to **Generate** and press **Start research round** to
watch a whole round, with the waiting times shortened. Press Ctrl+C in the terminal to stop.

The demo runs in a temporary folder that is removed afterwards. It cannot open real data, keys or
logins, or connect to the internet: `demo/guard.py` blocks these for the whole program.

## How it works

```mermaid
flowchart LR
    A[Gemini writes<br/>12 ideas] --> B[Checks drop<br/>the broken ones]
    B --> C[Plain rules rank<br/>and keep the best 5]
    C --> D[BRAIN tests each<br/>signal alone]
    D --> H[Promising ones get<br/>a new version]
    H --> E[Daily profits show which<br/>signals fit together]
    E --> F[BRAIN tests<br/>the best blends]
    F --> G[A person checks<br/>and submits]
    D -. what worked and what to explore .-> A
    F -. estimate against real .-> E
```

1. **Ideas.** Gemini gets field names, the hurdles and short lessons from earlier tests, never the
   formulas themselves. It answers with single, simple signals and the reason behind each.
2. **Checks.** Every idea is parsed and checked. When only the sign of a formula contradicts its own
   reason, it is turned round; otherwise the idea is dropped. This happens before a test, never after
   a result.
3. **Tests.** Each signal is simulated alone and graded against BRAIN's hurdles: Sharpe, Fitness,
   turnover, weight, sub-universe and self-correlation.
4. **Follow-ups.** A promising signal with one clear problem gets a new version with exactly one
   change, chosen by a fixed rule. Version 3 is the last.
5. **Blends.** Signals that earn money on different days can be strong together. Estimates are reduced
   by how far earlier ones were off, and blends that come too close to existing alphas are left out. A
   blend that misses one hurdle by a little can be repaired once per round.
6. **The next plan.** Of the next 12 ideas, 8 follow what did best so far and at least 4 explore what was
   tried least. Results can change only this mix, never a hurdle or a limit.

Code decides the steps; the AI model only writes the ideas. No model is trained or fine-tuned: what the
agent learns is counts and rules in its own log.

![A research round while it runs](docs/images/round.png)

## Dashboard

| Page | What it is for |
| --- | --- |
| Overview | the next step, the best alpha against every hurdle, and all tested alphas on a map |
| Generate | research rounds, ideas written ahead, single tests and the blend finder |
| Write | check, save and test a formula of your own |
| Results | grades, hurdles, results by year and the suggested next version |
| BRAIN | sign-in, running and waiting jobs, and today's usage |
| Submit | the order in which passed alphas go in; a plan only, it cannot submit |
| History | every alpha with its versions |
| Record | what the checks caught, and estimates against real results |
| Hurdles | the thresholds, as a form or as text |
| Quota | AI model calls left today |

![The submission plan](docs/images/submit.png)

![The track record page](docs/images/record.png)

## Command line

Run these with `uv run research-agent <command>`; `--help` shows the options.

| Command | What it does |
| --- | --- |
| `demo` | the dashboard on invented data |
| `ui` | the dashboard on your own data |
| `lint "<formula>"` | checks a formula |
| `inline` | turns code with variables into a single line |
| `generate` | asks the AI model for ideas |
| `simulate` | tests a formula on BRAIN and grades it |
| `record`, `diagnose` | store or grade results typed in by hand |
| `history`, `quota`, `kb stats` | show the log, today's model calls and the known fields |
| `replay` | asks each rule again about past choices, with only what was known then |
| `brain login`, `brain status`, `brain logout` | the BRAIN sign-in |

## Configuration

The demo needs none of this. For real use the agent reads these files, all of them ignored by git:

| File | What it holds |
| --- | --- |
| `credentials.env` | the Gemini key and model names; start from `.env.example` |
| `private/knowledge/` | your notes on data fields |
| `private/hurdles.toml` | thresholds; start from `hurdles.example.toml` |
| `private/brain.toml` | stricter limits; start from `brain.example.toml` |
| `private/data_families.toml` | related fields; start from `data_families.example.toml` |
| `private/idea_themes.md` | themes to start ideas from |

BRAIN's data is not part of this repository, and the dataset and field names in the code are invented.
The names of real datasets go into `src/research_agent/datasets.py`. The [user guide](docs/guide.md)
explains the setup, every page and command, and the rules behind the checks.

## Limits and safety

- **No submissions:** the BRAIN client checks every request against a short list of allowed addresses,
  and submitting is not on it.
- **Low load:** one simulation at a time, at most 50 a day, at least 5 seconds between progress checks,
  and longer waits when the server asks for them. Settings can only make these limits stricter.
- **Nothing starts by itself:** every round needs a click.
- **Logins:** the BRAIN email and password are kept in the operating system's credential store. Only the
  session cookie is saved in `private/`, until it expires.
- **Local only:** the dashboard answers only to this computer and loads nothing from the internet.
- **Unofficial connection:** the client uses addresses known from community projects, not from official
  documentation. BRAIN's own terms decide what an account may do with a program.

All results are backtests on past data. Nothing here is investment advice, and the agent trades nothing.

## Project structure

| Path | What is in it |
| --- | --- |
| `src/research_agent/research.py`, `stock.py` | the research round, and ideas written ahead for it |
| `src/research_agent/generate.py`, `llm/` | the prompt, the AI model client and its quota |
| `src/research_agent/lint/`, `idea_checks.py`, `ranking.py` | the formula parser, the checks and the ranking |
| `src/research_agent/brain/` | the BRAIN client, its limits and the run ledger |
| `src/research_agent/evaluate.py`, `fixer.py`, `followups.py` | grading, and new versions of signals |
| `src/research_agent/profit.py`, `blends.py`, `outside.py`, `luck.py` | daily profits, blend estimates and the luck check |
| `src/research_agent/adapt.py`, `forms.py`, `planner.py` | the plan for the next round and for submissions |
| `src/research_agent/replay.py`, `track_record.py` | looking back at rules and estimates |
| `src/research_agent/ui/` | the dashboard: a FastAPI service and one page of plain HTML, CSS and JavaScript |
| `src/research_agent/demo/` | the invented market and the guard around it |
| `tests/` | 885 tests, with fake services and no network |

## Development

Python 3.12, FastAPI, SQLite through SQLModel, a Lark grammar for the formula language, and httpx.
Developed with [Claude Code](https://claude.com/claude-code).

```
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

GitHub runs the same checks after every push. The [project summary](docs/summary.md) covers the method
and the results so far.

## Licence

Copyright (c) 2026 Aditya Pronoy Roy. You are welcome to read the code and run the demo. Please ask
before you use it for anything else; see [LICENSE](LICENSE).
