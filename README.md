# Undervisited Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout".

`main.py` reads one snapshot from `/input/<id>.in` and writes its ranked list of
up to 10 eligible games (under 25,000 visits) most likely to pass 100,000 visits
within the 30 days after the snapshot to `/output/<id>.out`.

Method: a ridge regression on log(next-30-days visits), fitted on the 12 public
practice snapshots, over 26 shape features of each game's 14 daily counts
(recent levels, growth slopes, acceleration, single-day spike ratios, favorites
share, session length, age, visits, headroom). Games are ranked by the
probability that visits + next-30-days reach 100,000. The number of picks
adapts to the week kind, read from whole-platform drift: an empty list when the
platform drifts down hard (a no-breakout week), 3 picks on a quiet week, 6 on a
normal week, 10 on a viral week.

Pure Python standard library, deterministic, no network, no randomness.
Runs well inside the 2-second per-case cap.

Verified on the kit's 13 public examples: 11/13 pass at the 0.4 bar —
ex1 scores 1.0 with exactly `["g114"]`; p02 and p06 are the known plateau
fails. Grade-local: 84/100.

## License

MIT
