# Undervisited Radar

An entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout" ($500).

`main.py` reads one snapshot at `/input/<id>.in` and writes its ranking of
the games most likely to reach 100,000 visits in the 30 days after the
snapshot to `/output/<id>.out`. Only games below 25,000 visits can be
picked, and at most 10 are listed, likeliest first; an empty list is
written when the week looks like a no-breakout week.

## How the ranking works

A hand-built banded scorecard — a rule-based gated scorer, no fitted
regression and no learned weights. Every eligible game earns integer
points from which band its shape falls in, with separate branches for
new launches (age 7 days or less) and established growers, plus a tiny
continuous tie-break. The bands were set from breakout rates measured on
the 12 public practice snapshots.

- **Launches** are judged on their own trajectory, not on the jump from
  zero: the log-slope across their nonzero days and the ratio of the
  last two nonzero days to the first two. A launch whose daily counts
  fall (ratio below 0.7) is vetoed outright. A launch with a single day
  of history only counts when that day is big (700+ visits) and the
  game is well liked.
- **Steady growers** are judged on their nonzero-day log-slope (a smooth
  rise of 0.10–0.30 per day is the sweet spot), favorites share, recent
  level, headroom (recent daily rate against the daily rate still needed
  to reach 100,000), and the spike ratio. A recent surge to 2.0–2.5x the
  median daily count is good; a one-day blowout above 3.5x is the trap
  and is vetoed. Favorites share only earns its full points while the
  game is actually growing.
- **Age** is a hard filter: no game aged 61 days or more broke out in any
  practice snapshot (0 of 868), so those are vetoed.

**How many to list** follows the week kind, read from whole-platform
momentum: the drift of total daily visits (last 3 days over first 3)
and the median per-game log-slope. Drift below 1.05 means a no-breakout
week and an empty list; otherwise 3 picks on a quiet week, 6 on a normal
week, and 10 on a viral week (drift at or above 1.49, or median slope at
or above 0.025).

Standard library only, fully deterministic (ties break by game id), no
network, no randomness. The slowest practice snapshot ranks in about
6 ms in-process, far inside the 2-second per-case cap.

## Verification on the public examples

- ex1 outputs exactly `["g114"]` (score 1.0).
- Practice snapshots: mean DCG 0.695, 11 of 12 weeks at or above the
  0.4 bar (p01 is the one miss — both of its breakouts are flat or
  fading games that only break out on an unforeseeable late kick).
  All three no-breakout weeks correctly return an empty list.
- Same input run twice gives byte-identical output.

## License

MIT
