# Undervisited Radar

An entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout".

`main.py` reads one snapshot at `/input/<id>.in` and writes its ranking of
the games most likely to reach 100,000 visits in the 30 days after the
snapshot to `/output/<id>.out`. Only games below 25,000 visits can be
picked, and at most 10 are listed, likeliest first.

How the ranking works: a ridge regression over log(next-30-days visits),
fitted on the 12 public practice snapshots, scores 26 shape descriptors
taken from each game's 14 daily counts — recent levels, growth trends,
acceleration, one-day spike ratios, favorites share, session length, age,
visits, and headroom. Games are ordered by their probability of reaching
100,000 visits in total. How many are listed follows the week kind, read
from whole-platform momentum: nothing at all when the platform is
falling hard (a week with no breakout), 3 picks on a quiet week, 6 on a
normal week, and 10 on a viral week.

Standard library only, fully deterministic, no network, no randomness.
The slowest snapshot runs in about a quarter of a second, far inside the
2-second per-case cap.

On the kit's 13 public examples: 11/13 beat the 0.4 bar — ex1 scores
1.0 with exactly `["g114"]`, while p02 and p06 are the known plateau
misses that no variant tried so far has cleared. Grade-local: 84/100.

## License

MIT
