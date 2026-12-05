# Undervisited Radar — probit ranker

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox
Breakout** ($500). Reads one snapshot (`/input/<id>.in`), writes a ranked
shortlist (`/output/<id>.out`).

## Model

A probit ranker. A ridge regression (lambda 1.0), fitted offline on the 12
public practice snapshots, predicts `log(next-30-days visits + 1)` for each
eligible game (visits < 25,000) from 26 shape features of its 14 daily
counts, plus favorites share, session length, age and visits. Games are
ranked by `P(total visits reach 100k) = 1 - Phi((log(100000 - visits + 1)
- mu) / sigma)`, sigma the residual standard deviation of the fit.

Key structure the features encode:

- **Spikes are a trap.** A single day at 10–30x a game's own level fades
  within days, so the recent level uses the *median* of the last 7 days,
  not the last day, and spike ratios (max / median, last day / median)
  are explicit features. True breakouts are smooth growers or sustained
  new launches.
- **Staying power** (favorites share, session length) separates breakouts
  from fizzles among similar-looking launches.
- **Week kind from platform drift** (last-3-days / first-3-days total daily
  visits over all games): viral weeks drift up, quiet weeks drift down,
  no-breakout weeks sit near flat. Pick count follows the expected number
  of breakouts: drift < 1.05 → empty list (nothing broke out); < 1.30 →
  3 picks; < 1.70 → 6 picks; otherwise 10 picks.

Pure Python 3.13 standard library. No randomness, no network, no
environment reads except `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
(defaulting to `/input` and `/output`). Deterministic: ties break by game
id.

## Verification (all run before shipping)

- `makefun grade-local` (process driver): **92 / 100, 12 of 13 cases
  passed** — ex1 4/4, p02–p12 8/8 each; only p01 fails (0.235, a quiet
  week whose second breakout is a declining 3-day launch nothing in the
  snapshot predicts). Compressed size 2035.8 bytes.
- Leave-one-snapshot-out CV (model refit per held-out snapshot): mean DCG
  **0.592**, **10/12** passes at the 0.4 bar, **3/3** no-breakout weeks
  correctly answered with an empty list.
- ex1 outputs exactly `{"ranked": ["g114"]}` (score 1.0).
- Determinism: same input twice → identical bytes; grade-local L1 regrade
  reproduced byte for byte.
- Timing: slowest case ~0.03 s including interpreter start (cap 2 s).
- Runs from a different directory and from a read-only copy of the repo,
  exit 0, writes the output file.
- `makefun check`: 6 passed, 0 failed (transcript checks run at submission
  by the site).
