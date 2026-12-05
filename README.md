# Undervisited Radar — Rank the Next Roblox Breakout

A probit ranker that predicts which under-25k-visit games will pass 100,000
visits within 30 days.

## How it works

1. **Shape features.** Each game gets 26 features from its 14 daily counts:
   recent levels (median of the last 7 days — never the last day alone, so a
   one-day spike cannot masquerade as a breakout), log-linear slopes,
   acceleration, spike ratios, favorites share, session length, age, total
   visits, headroom to 100k, and shape statistics.
2. **Probit ranking.** A ridge regression (fitted offline on the 12 public
   practice snapshots, with breakout games up-weighted 10x) predicts
   log(next-30-day visits + 1). Games are ranked by
   P(total >= 100k) = 1 - Phi((log(need + 1) - mu) / sigma), which blends
   growth potential with the visits head start in one probability.
3. **Week kind from platform drift.** The median log-slope of daily visits
   over all games separates the week kinds: sharply negative means a
   no-breakout week (return an empty list); otherwise pick 3, 6, or 10 games
   to match the expected number of breakouts.

## Validation (practice snapshots)

- Leave-one-snapshot-out CV: mean DCG 0.611, 11/12 cases pass the 0.4 bar,
  all 3 no-breakout weeks answered with an empty list.
- Full-fit in-sample: mean DCG 0.628, 11/12 pass; ex1 outputs `["g114"]`.
- Deterministic (no RNG, ties broken by game id), pure stdlib Python 3.13,
  well under the 2 s per-case cap.

## Usage

Reads the single `/input/<id>.in` snapshot, writes `/output/<id>.out` as
`{"ranked": [...]}`. Honors `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
when set (defaulting to `/input` and `/output`).
