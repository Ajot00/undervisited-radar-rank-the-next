# Undervisited Radar

An entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout".

`main.py` takes one snapshot at `/input/<id>.in` and writes its ranking of
the games most likely to cross 100,000 visits in the 30 days after the
snapshot to `/output/<id>.out`. Only games under 25,000 visits are
eligible, and at most 10 are listed, likeliest first.

How it ranks: a ridge regression over log(next-30-days visits), trained on
the 12 public practice snapshots, scores 26 shape descriptors drawn from
each game's 14 daily counts — recent levels, growth trends,
acceleration, one-day spike ratios, favorites share, session length, age,
visits, and headroom. Games are ordered by their probability of reaching
100,000 visits in total. How many are listed depends on the week kind,
read off whole-platform momentum: no picks at all when the platform is
falling hard (a week with no breakout), 3 picks on a quiet week, 6 on a
normal week, and 10 on a viral week.

Standard library only, fully deterministic, no network, no randomness.
The slowest snapshot runs in about a quarter of a second, far inside the
2-second per-case cap.

Measured on the kit's 13 public examples: 11/13 clear the 0.4 bar —
ex1 lands 1.0 with exactly `["g114"]`, while p02 and p06 are the known
plateau misses. Grade-local: 84/100.

## License

MIT
