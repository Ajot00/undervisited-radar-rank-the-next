# Undervisited Radar — Rank the Next Roblox Breakout

A pure-stdlib Python entry (`main.py`) that reads one snapshot of game
records and writes a ranked list of at most 10 eligible games (visits
under 25,000) it expects to pass 100,000 visits within the 30 days after
the snapshot, likeliest first. An empty list is a valid answer for a
week where nothing is expected to break out.

## How it works

A hand-built banded scorecard — no fitted weights, no randomness, no
network. Each eligible game is scored from its own 14-day history plus
two staying-power signals (favorites share, session length):

- **Smooth growth wins.** The core signal is the log-linear slope of
  daily visits over the game's nonzero days, with a 0.10–0.30 per day
  sweet spot, ramping up from 0.02 and tapering out past 0.30–0.45.
- **Spikes are vetoed.** A one-day jump of 3x or more, or a biggest day
  1.5x both its neighbours, is a one-day blowout that fades — in the
  practice snapshots no breakout ever looked like that, so both veto.
- **Launches get their own branch.** Games with 7 or fewer nonzero days
  are judged on their short history and staying power: a single-day
  launch only counts when its one day is big (700+ visits) and well
  liked; a falling launch survives only when favorites and sessions are
  both strong; two-day launches are discounted as the noisiest evidence.
- **Staying power gates everything.** Favorites share and session length
  scale the score — low favorites or short sessions drag a fast grower
  down, because launches that keep their players are the ones that last.
- **Old games are vetoed.** No game 61 days or older broke out in the
  practice set, so age 61+ scores nothing.
- **Flat-but-loved games get a second chance.** A steady game that is
  flat but heavily favorited with long sessions earns a modest score
  instead of zero.

## How many to pick

The week kind is inferred from the data, never from a label:

- Platform drift (total daily visits, last 3 days vs first 3) under 1.05
  means a no-breakout week: the entry returns an empty list.
- Drift 1.49+ (or median per-game slope 0.025+) means a viral week:
  pick 10. Drift 1.30+ means a normal week: pick 6. Otherwise a quiet
  week: pick 3, because with only 2–4 breakouts a long list costs more
  than it gains.

## Results on the public examples

- ex1: exactly `["g114"]` (score 1).
- 12 practice snapshots: mean DCG 0.777, 11 of 12 pass at the 0.4 bar
  (the one miss is a quiet week at 0.235); all three no-breakout weeks
  correctly return an empty list.
- Deterministic: the same input always produces identical output bytes.
  Slowest practice case runs in ~0.02 s including interpreter start,
  far under the 2 s cap.

## Running it

The entry honors `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` when set
(the local process driver hands the snapshot over that way) and
defaults to `/input` / `/output` otherwise. It reads the single `.in`
file in the input directory and writes `<id>.out` with
`{"ranked": [...]}`.

```
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```
