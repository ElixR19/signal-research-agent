# User guide

How the assistant works from day to day, page by page and command by command. It was written for my
own use, so treat it as a description and not as an offer to set it up: to look around, use the
[demo](../README.md#try-the-demo), which needs no account and no keys.

The assistant talks to BRAIN **carefully and only when you ask it to**: one simulation at a time, at
most 50 a day, polling that honours `Retry-After`, and **no way to submit**: submitting stays
manual on the website. You can also simulate by hand and paste the results back. Other network calls
go to the Gemini API when you generate ideas.

**The BRAIN connection is unofficial.** It uses addresses known from community projects, not from
official documentation. BRAIN's own terms decide what an account may do with a program, so ask BRAIN
before you connect one.

## Connecting to BRAIN

```powershell
uv run research-agent brain login        # asks for email and password (hidden), stores them
                                      # in Windows Credential Manager, then signs in once
uv run research-agent brain status       # login, session, simulations used today / cap
uv run research-agent simulate 12        # simulate stored alpha #12, grade it, propose v(n+1)
uv run research-agent simulate --expr "group_neutralize(rank(x), sector)"
uv run research-agent simulate --round 1a2b3c4d   # a generated round, one by one
uv run research-agent brain logout       # delete the saved login and session
```

If BRAIN asks for biometric verification, `brain login` prints the link; finish the check in
your browser and press Enter. The password is never written to the project folder; the
session cookie is kept in `private/brain_session.json` until it expires.

What the client does, and nothing else (enforced by an allowlist in
`src/research_agent/brain/client.py`): sign in, start one simulation, poll it, read back that
alpha's stats, yearly table and self-correlation. It does not list or download datasets or
data fields, never reads other users' data, and identifies itself as a plain client.

Limits (`brain.example.toml`; copy to `private/brain.toml` to make them **stricter**, never
looser): 1 simulation in flight across every process on the machine, 50 per UTC day (failed
ones count), polling no faster than every 5 s, exponential backoff on 429/5xx with at most 3
retries, and a round or the panel queue stops after 3 failed runs in a row. Every run is
logged in `private/results/brain.db`.

Lint errors are never sent. When BRAIN answers "Invalid data field ...", that field goes to
`private/knowledge/rejected_fields.json`: the linter then reports it as **E014** and the
generator stops offering it.

Datasets differ per account. List the ones yours lacks under `[data]` in `private/brain.toml`
(see `brain.example.toml`): fields with a blocked prefix, or that your notes list under a
blocked dataset, are lint error **E015**, so they never use up a simulation, and the generator
stops offering them. Delete the entry to undo it.

## Install

```powershell
uv sync                # core CLI
uv sync --extra ui     # core CLI + the local control panel (FastAPI + a static page)
```

Keys and model names go in `credentials.env` (gitignored): `GEMINI_API_KEY`, `LLM_MODEL`,
`LLM_MODEL_STRONG`, `LLM_MODEL_FALLBACK`. With a strong model set, a second one is asked when it
does not answer: `gemini-3.6-flash`, or the one in `LLM_MODEL_SECOND` (`none` switches it off).
`LLM_THINKING` (`low`, `medium`, `high`, or `none` for Google's own level) is how long the strong
models think in a round; `low` unless you set it. Your own field lists, hurdles and results live
under `private/` (gitignored) and are never committed. The dataset names in the code are invented;
the few rules that need to know a dataset by name have them in `src/research_agent/datasets.py`.

## Command line

| Command | What it does |
| --- | --- |
| `research-agent lint "<code>"` | checks syntax, forbidden operators, fields and project rules |
| `research-agent inline -f code.fe` | turns multi-line code with variables into one line |
| `research-agent generate --n 5` | one Gemini call writes N ideas; good ones are saved as v1 |
| `research-agent simulate <id>` / `--expr` / `--round` | runs it on BRAIN, grades it, proposes v(n+1) |
| `research-agent brain login` / `status` / `logout` | BRAIN login (OS keyring), usage today, log out |
| `research-agent record "<code>" -r results.txt` | stores an alpha and its pasted BRAIN results |
| `research-agent diagnose "<code>" --sharpe 1.1 ...` | grades results and proposes v(n+1) |
| `research-agent history` | recorded alphas with their latest grade |
| `research-agent kb stats` | what your notes hold, and which coverage figures your own runs corrected |
| `research-agent replay` | asks every rule again about the past, each time with only what was known then, and shows which rules chose well; changes nothing |
| `research-agent quota` | today's LLM calls per model |
| `research-agent ui` | opens the local control panel |
| `research-agent demo` | the same panel on invented data, with no keys and no network |

## Local control panel

```powershell
uv sync --extra ui
uv run research-agent ui
```

It opens `http://127.0.0.1:8501` in your browser (`--port 8600` to change the port,
`--no-browser` to skip opening a tab, Ctrl+C to stop). The server binds to 127.0.0.1 only,
answers only requests addressed to the local host, and accepts writes only as JSON, so other
machines and other web pages cannot drive it. The page loads nothing from the internet: no
CDN, no fonts, no analytics. The server contacts BRAIN only when you press
**Simulate on BRAIN** or sign in.

It is a small FastAPI JSON API (`src/research_agent/ui/server.py`) over the same modules as the
CLI, plus one hand-written page (`ui/static/`: HTML, CSS and vanilla JavaScript, no build
step; charts and gauges are inline SVG). Sections, from the bar on the left:

- **Overview**: the next step, your best alpha with every hurdle against its target, all tested
  alphas as a list and on a Sharpe and turnover map, and how used up each signal family is.
- **Generate**: a research round uses the stock of ideas first. When that has too few it asks the
  strong model, for at most about 5 minutes while that does not answer, then the second strong
  model in the same way, then lite, then the fallback, and shows which one wrote its ideas. Answers
  are streamed, so the page can say whether a model is thinking or writing; when an answer breaks
  off, its complete ideas are used if there are at least 6. For ideas alone, pick
  the model (lite / strong / second strong / fallback), how many ideas to keep and a family
  (or let the planner pick). Gemini writes 12 ideas in one call; those that pass the checks are
  ranked by plain rules and the best 5 are saved. Dry run shows the prompt without calling
  Gemini. Each idea shows why it was kept, its version, family and dataset, the expression (copy button), which stocks it buys and
  shorts, the economic intuition, lint results, the BRAIN settings table and a
  **Simulate on BRAIN** button. Ideas that were set aside or dropped are listed at the bottom
  with the reason.
- **Write your own**: paste or type any expression; it is checked while you type (errors,
  warnings, datasets, family). A line above the buttons says how it will be saved, and offers
  the parent when the code uses nearly the same data as an older alpha. Save it as a new idea
  or as the next version of an alpha, so the v5 and same-hurdle limits keep counting, then
  simulate it or enter a result by hand.
- **Results**: one clear next step after every run (submit, drop, reverse or try a fix), Sharpe,
  returns and turnover by year, and the full hurdle table. Or paste a BRAIN results block or
  type the metrics, attach them to an alpha, and see the grade, each hurdle against its cutoff
  and the fixer's next version, which you can save as a child or **save & simulate**. Results of
  BRAIN runs show up here by themselves.
- **BRAIN**: sign in (the login is tried first and saved in the OS keyring only if BRAIN accepts
  it; BRAIN's extra identity check is shown as a link), simulate a whole generated round, the
  job running now (phase and elapsed time), the jobs waiting behind it (cancel any that has not
  started), finished runs with their grade or BRAIN's error, today's usage against the cap, the
  login state and the house rules.
- **Submit**: the order in which passed alphas go in, see below. It cannot submit anything.
- **History**: every alpha, searchable and filtered by family, dataset and grade; open a row
  to see its lineage (v1 to v5) as a timeline with metrics.
- **Track record**: ideas written, dropped by the checks, simulated, passed and submitted, what the
  checks caught, whether ideas that follow the results do better than ideas that explore, how the
  models compare, and the estimated against the real Sharpe of every blend. It only counts what is in
  the log and shows no expressions.
- **Hurdles**: edit `private/hurdles.toml` as a form (comments in the file are kept) or as raw
  TOML, with validation; the old file is kept as `hurdles.toml.bak`. Also shows model names,
  budgets and whether the Gemini key is set. Its value is never sent to the page.
- **Quota**: calls left per model against its budget, the last-minute rate, a countdown to the
  daily reset in UK time, and today's latest calls with how long each took and why it failed.
  "Overloaded at Google" and "no answer in time" are told apart. A model that Google does not
  offer, or that has no free requests left, is skipped until the reset.

## Finding signals and blending them

**Start research round** on the Generate page runs the whole method once: it gets ideas and keeps the
best 5, simulates each alone, downloads the profit histories it needs, runs up to 2 follow-ups on
promising signals, and tries the best blends that have room on every hurdle. If a blend
of the round misses one hurdle by a little and runs are left, it may get one repair, see below. One
click is one round of at most 10 simulations, never more than are left
today, and it leaves runs unused when no blend looks good. The cap is checked in the ledger, in the
same transaction that starts a run. **Stop** lets the current run finish and starts nothing new. It
also stops by itself when the sign-in has expired, after two BRAIN errors in a row, at a rate limit it
cannot wait out, or when the Gemini budget is used up. After a restart it shows where it stopped and
waits for a new click. It never submits.

**Follow-ups** are new versions of a signal with a Sharpe of at least 0.6 that adds at least 0.4 to the
alphas you submitted or have ready. Code picks them, not Gemini, and exactly one thing changes: a
field for the same measure that covers more stocks, twice the smoothing when it trades too much, the
liquidity step when it is weak among the largest stocks, or another form of formula when only its
Sharpe is too low. The reason is saved before the run. A line of versions stops when the problem is
fixed at 85% of the Sharpe or more, and at version 3. A blend uses one version per line, the latest
usable one, and loses 0.05 of its estimated Sharpe for every other version that was tried.

**A repair** changes one thing in a blend that missed a single hurdle by a little. Either one part is
swapped for another tested signal with the same weights, or a blend of three gets a fourth part: the
heaviest keeps 40% and the other three get 20% each. The new estimate has to make up for the miss. More
parts make a lucky fit easier, so a fourth part has to do that, and clear every other hurdle, even if
it earns only half of what it showed. It is also compared with the swaps at that half, and it needs
data that the blend does not use yet. A blend that missed the weight limit gets no fourth part, because
the estimate cannot see how much weight one stock gets. A round makes at most one repair.

A theme with a new reason may get one test of your own, also on closed data: write its name and its one
expression under `one_tests` in `private/hurdles.toml`. It is tested once ever, at most one such
theme a round, in place of an idea that explores. It may use a field of a submitted alpha in
another way. A run of that expression by hand uses up the test too, and it never gets another
version, whatever came of it. The page and the log say that it was such a
test, and its data stays open or closed as it was. An idea of a model that is the same signal, also
the other way round, is refused. **Single tests** on the Generate page shows the list and runs the
next ones with one click, at most 10 and never more than are left today.

**Prepare ideas** on the same page asks the strong model, or else the second strong one, but never lite, for
one set of ideas and stores those that pass every check. It uses no simulations; if neither model answers it says why and
stores nothing. It is more patient than a round, and lets the models think as long as Google does by
default. A round chooses from the stored ideas first and asks for new ones only when fewer than 10
fit its plan. Just before that each one is checked again against the latest results, closed fields
and used-up data; one that no longer passes is set aside for good, with the reason. One that only
has no place in the plan of this round keeps waiting.

**The next plan** on the same page shows how the 12 ideas of the next round are shared out. Eight
slots follow the results: forms of formula by the Sharpe of their signals, kinds of data by the lower
of that Sharpe and what the signal adds to your alphas. Data that covers too few stocks for a blend
gets no slots. Four explore what was tested least and ignore scores. No kind of data
gets more than 3 slots or moves by more than 2 between rounds; slots that the good data cannot take
explore too. After 3 dead ideas in a row a kind of data is closed (a failed idea that a blend can
use is not dead, and the count starts again after it), apart from fields of a kind that has not
failed 3 times itself: those can still get up to 2 exploring slots. **Track record** compares the
two groups, and the models that wrote the ideas. For equal shares, set `adjust_plan = false` under `[rounds]` in `private/hurdles.toml`.

**Coverage from your own runs.** Many notes give one rough coverage figure for a whole dataset. Each
simulation says how many stocks it held, and that corrects the figure of the fields in it. A field
covers at least as many stocks as any single signal that uses it held, so one run can raise a figure.
It is lowered only when two different forms of formula held too few stocks and nothing else in them
explains it. Blends, price and volume fields and operators that fill gaps prove nothing here. The corrected
figures are used wherever coverage counts: which fields are offered, the ranking, follow-ups and the
plan. The page lists them next to the next plan, with the alpha that showed each one. Your notes are not
changed, and `research-agent replay` leaves these figures out, because they were not known at the time.

**Submit** plans the order in which passed alphas go in, one or two a day, with their closest
submitted and waiting alphas and a warning when one would block another. Change the order with
Earlier and Later. The plan moves on when you mark an alpha as submitted, and the Overview names
the one for today. BRAIN's day of submissions starts at 05:00 UK time. You can also note your score
there to see the points per submission day. The page sends nothing to BRAIN and cannot submit.

**How much could be luck?** on the blend page shows how good the best signal and the best blend would
look if no signal were worth anything. It replays the whole choice many times on signals without
any worth that move together like yours. The cautious Sharpe says how strong the evidence is after
that. It is information only: BRAIN tests on the same past years, so its result holds the same luck.

**Would the rules have chosen well?** `research-agent replay` answers that on the command line. It goes
back through the log and asks every rule again, each time with only what was known then. It works on
temporary copies and changes nothing. A run that a rule prevented has no result, so only what was
really run can be judged. It takes about half a second per idea.

An alpha whose check you recorded as passed counts as submitted here until you submit it ("Ready to
submit"): new ideas and blends stay away from its data, because a close one could block it.

Below that, the page has the two halves of the method, step by step:

- **Find new signals**: Gemini writes simple single signals, to be tested alone. It may start
  from the themes in `private/idea_themes.md` (yours to edit; the names and texts are sent to
  Gemini) and is told, by label only, which data your submitted alphas already use.
  "(needs: field)" after a theme makes sure that its fields are offered. "(evidence: strong)", mixed
  or thin tells you and Gemini how well studies support it, and changes no slots or hurdles. A
  theme whose data is all closed after 3 dead ideas in a row is not sent until that data opens again.
- **Blend tested signals**: plain arithmetic, no AI. Click **Get histories** to read the daily
  profit of your own logged alphas from BRAIN, once each, one request at a time, at least 5 s
  apart; they are kept in `private/results/pnl/`. The page then estimates two- and three-signal
  blends, leaves out those too close to an alpha you marked as **submitted**, and shows how far
  the same estimate was off on blends you really ran. When that error is large, it does not rank.
  The usual miss is taken off every estimate, more when a part moves to another neutralization
  group, when a part is turned round after its result was seen, and when a part leans towards the
  most traded stocks (at least `blend_tilted_discount` in `private/hurdles.toml`).
  Blends with some room on every hurdle come first. A signal is left out when you click
  **Don't use**, when it is nearly the same as another one (correlation over 0.95), or when it
  holds far fewer stocks than the widest one (`blend_min_coverage` in `private/hurdles.toml`).
  The sub-universe number is a rough guide, so something is taken off it as well: the usual miss of
  your real blends, and at least `blend_sub_universe_discount`. When a signal scores well but holds
  too few stocks, the page says so. It also offers a version that fills the gaps in its data, which
  helps only where values come and go. Closeness to other people's alphas is a guess, made from the
  lists of closest alphas that BRAIN gave with your earlier results. A blend within 0.05 of the
  limit, or over it, is left out, unless its expected Sharpe is clearly higher than that alpha's. An
  alpha that is on none of those lists cannot be seen.
  Nothing runs until you start it.

A history counts only if it gives the
same Sharpe as BRAIN, and an unexpected reply stops the download with a message.

**Used-up signals**: when all your good alphas share one signal, list its field family under
`used_up_yields` in `private/data_families.toml`. Ideas and blends that put such an amount over a
share price or market value are then left out. A switch on both halves of the page allows them.

## What the fixer and the generator do with weak results

- **Sharpe at or below -0.5**: the first suggestion is the same alpha reversed.
- **Sharpe between -0.3 and 0.3**: no edge, so it says to drop the idea. Both limits are in
  `private/hurdles.toml` (`reverse_sharpe`, `drop_sharpe`).
- **Low Fitness with turnover under 12.5%**: no smoothing, because trading less cannot raise
  Fitness there; returns or Sharpe must rise.
- **The generator** asks for one simple signal per idea and drops blends, and ideas that use
  data of a submitted alpha. It gets one line per signal you already have for blending
  (|Sharpe| >= 0.5: family, dataset, horizon, direction, Sharpe, never code), and short lessons by
  kind of data (`lessons.py`): what worked alone, what did not and why. At most 2 ideas per
  dataset and 2 of the same form of formula are kept per round, and an idea counts towards every
  dataset it uses; price-volume scalers are free. Every idea is asked for with its own form of
  formula and its own dataset, from the plan above. Fields listed together under `same_measure` in
  `private/data_families.toml` count as one.
- **The ranking** (`ranking.py`) prefers fields confirmed on BRAIN, data that covers most stocks
  and that no submitted alpha uses, and a reasonable turnover (guessed from the kind of data and
  the smoothing). News smoothed over less than 40 days, social media over less than 20, or option
  data compared with its own past without 20 days of smoothing, is set
  aside. Data of a failed signal costs points, and so does a second idea on the same kind
  of data. No model is asked.
- **It turns a formula round** when the text plainly names one direction and only the sign of the
  formula is wrong. This happens before any test, never after a result, and the idea says so.
- **It also drops** an idea whose code does the opposite of an unclear text, one whose reason and
  position disagree, one that talks of high or low values but buys rising ones, one that differs from a
  failed signal only in its lookback or group, one that mixes up attention and sentiment, and one
  that uses a close relative of submitted data in the same way. Used in another way it only gets
  a warning. Which fields are relatives is in `private/data_families.toml`, which you fill in
  yourself (start from `data_families.example.toml`); without it only the very same fields are
  caught.
- **What Gemini is sent**: field names, each with a short label from a fixed list in
  `knowledge/labels.py` (such as "share price" or "analyst estimate per share"), the operator
  list, the hurdles, the idea themes, those summaries and lessons. The labels are worked out on your
  computer; no description or other text from your notes is sent, and no code.
- **Dropped ideas** (blocked by lint, ranking a raw price, a third idea on a dataset, outranked,
  unreadable) are kept in the log with the reason.

## Lint rules worth knowing

- **E013 one-sided book**: with Neutralization None in the settings panel, an expression
  whose output is never negative (for example `rank(...)` last) runs long-only (Short Count 0)
  and mostly earns market beta. Center it: `group_neutralize(rank(x), subindustry)`.
- **E012 unused variables** and **E010 ends on an assignment**: BRAIN rejects both.
- **E014 rejected field**: BRAIN answered "Invalid data field" for it on an earlier run.
- **E015 unavailable data**: the field starts with a prefix, or is listed in your notes under a
  dataset, that you blocked in `private/brain.toml`.
- **E016 group as signal**: a field of type Group is used as a signal instead of as the group.
- **W113 not yet confirmed on BRAIN**: no alpha of yours has run with this field, and notes can be
  wrong. Search for it on BRAIN's Data page before you use a run. Fields you found there can be
  listed in `private/knowledge/confirmed_fields.json`.
- **W109 valuation sign**: a price-over-fundamental ratio is ranked without a minus, which
  buys expensive stocks. Decided from the field's description, not its name.
- **Self-correlation**: every alpha that BRAIN lists as similar to a result is saved and listed
  on the Results page (they may not be your own). Over 0.70, the Sharpe must beat all of them
  by 10%, and even then the grade is **Check on BRAIN**, never Pass, until BRAIN's own check has
  run. Record what Check Submission said on the same page. A failure is repaired by blending in
  an unrelated signal (the best one in your log, if there is one), not by smoothing.
- **W110 raw price**: a price in dollars is ranked as it is, which only sorts stocks by share
  price. The generator drops such ideas.
- **W114 mixed units**: an amount per share is divided or multiplied by an amount of the whole
  company, which mostly sorts companies by their number of shares. Divide the first by the share
  price and the second by `cap`. It also warns when a number of estimates is added to or taken
  from an amount of money. Generated ideas that clearly do either are dropped.
- **W112 risky ratio**: it divides by an amount that can be negative or near zero, such as
  earnings, so the ratio can flip its sign or explode.
- **W111 vector field**: it needs `vec_avg()` or `vec_sum()` before any other operator.
