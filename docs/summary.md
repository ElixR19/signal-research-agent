# Project summary

*Numbers counted from the project's own log, 19 to 26 December 2026. All results are BRAIN's
backtests on past years. The formulas, the data they use and their scores are not published.*

## The question

WorldQuant BRAIN scores short formulas that try to predict stock returns. A formula has to clear
several hurdles at once: a Sharpe over 1.25, a Fitness over 1, a sensible turnover, good results among
the largest stocks too, and little similarity to formulas that already exist. Runs are limited. Can an
assistant find formulas that clear all of it without wasting runs?

## The method

1. **Ask for many, test few.** An AI model writes 12 simple ideas, each with its own form of formula
   and its own kind of data. Code checks each one for mistakes, ranks the rest by plain rules and
   keeps at most five. Ideas can be written ahead and kept in stock.
2. **Test each signal alone.** That shows what it is worth and gives its daily profit.
3. **Combine signals that differ.** From the daily profits, the assistant estimates every two- and
   three-way blend without using a run. It takes off what earlier estimates missed by, guesses how
   close the blend comes to other people's formulas, and runs it only if it still clears every hurdle.
4. **Follow up.** A promising signal with one clear problem gets a new version with one change, chosen
   by a fixed rule and written down before the run. Three versions are the limit. A blend that misses
   one hurdle by a little can have one part swapped or a fourth part added, once per round. The fourth
   part has to be enough even if it earns only half of what it showed.
5. **Learn.** Each result becomes a short lesson for the next round and a check on the estimates. Eight
   of the next 12 ideas go to the data and forms that did best, and four to what was tested least.
6. **Plan the submissions.** Passed formulas can block each other when they are too alike. The
   assistant suggests an order and warns about such pairs.

A person starts each round and makes every submission. No model was trained or fine-tuned: what the
assistant learns is counts and rules in its log.

## The results

| | Written | Simulated | Passed every hurdle and BRAIN's final check |
|---|---|---|---|
| Single signals | 222 | 100 | 0 |
| Blends of tested signals | 42 | 42 | 23 |
| **All** | **264** | **142** | **23** |

*Written* counts everything in the log: 181 ideas from the AI models, 16 effects taken from published
studies, 42 blends, and 25 repairs, new versions and formulas written by hand. Of the ideas, 44 were
dropped by the checks and 56 were set aside because others ranked higher. *Simulated* counts each
formula once; five more runs ended in an error. Five of the AI's first ideas mixed several signals;
they are counted in the first row.

- **All 23 are blends.** No single signal got through alone, which is still the main finding.
- **5 had been submitted by hand, 18 were waiting.**
- **14 of the 23 came from automatic rounds.** Of 14 rounds started, 11 ran to the end, 3 were stopped,
  and 6 found at least one. The other nine were started one by one.
- **The estimates are useful, but too high.** On the 40 blends that can be compared, the estimated
  Sharpe was too high in 35.

## What went wrong, and what changed

- **Published effects mostly did not hold up here.** Sixteen effects from studies were each tested
  exactly once, and only 2 were strong alone. Both later became parts of blends that passed.
- **Ideas that argue against themselves.** 26 ideas did the opposite of what their own text said. All
  came from the small model; the strong one had made none in 53 ideas. A direction check now drops
  them, or turns the formula round when only its sign is wrong, always before a test.
- **Follow-ups rarely help.** Of seven new versions, one was stronger and one removed the problem at a
  small cost. Five were worse. The two good ones are both in blends that passed.
- **A pass that was not one.** One signal cleared the basic hurdles and then failed BRAIN's final check,
  because it was too similar to an existing formula. New ideas and blends now stay away from data
  that is already in use.
- **Estimates that were too hopeful.** One of the worst used a signal that was turned round after its
  result was known, which is a classic way to fool yourself. Such blends now lose the most from their
  estimate.
- **A model that was busy.** Free AI models are sometimes overloaded, and rounds waited for nothing.
  Answers are now streamed, a second strong model steps in, and ideas can be prepared ahead.

## Does the choice of blends hold up?

A check on years the choice did not see, made on 23 December: the 20 best blends were chosen on 2019
to 2021 only and then measured on 2022 to 2023. On average they kept 72% of their Sharpe. Twenty
random allowed blends kept 42%. Two limits: the 20 blends share signals, so they are not 20 separate
tests, and the signals themselves were kept with all five years in view.

**Does following the results help?** Not so far. Of the AI's ideas that followed what worked before, 2
of 14 still added something to the formulas already found. Of those that explored, it was 8 of 28. The
numbers are small, but there is no sign yet that the plan beats exploring.

**Would today's rules have chosen well?** The replay asks each rule again with only what was known at
the time. Of the 40 blends, the rules would run 30, and 22 of those passed. They would stop 10, and one
of those had passed. That looks good, but the rules were shaped by this same log. The points that rank
ideas before a test show no benefit yet: 11 of the 44 higher-ranked ideas were usable, and 10 of the 44
lower-ranked ones.

## What the numbers do not show

- **Part of it is luck.** The search compares thousands of blends and picks the best. Replayed on
  signals that are worth nothing, the winner would still look good enough to clear BRAIN's Sharpe
  hurdle. A pass near that level is weak evidence.
- **BRAIN tests on the same years as the search.** Its result confirms the arithmetic, not the future.
- **The 23 are not independent.** They share parts, and many use the same kinds of signal.
- How the submitted formulas do on new data is not known yet.
