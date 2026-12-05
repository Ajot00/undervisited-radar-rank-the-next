#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Model: a probit ranker.  A ridge regression (fitted offline on the 12
public practice snapshots) predicts log(next-30-days visits + 1) for each
eligible game from 26 shape features of its 14 daily counts plus its
favorites share, session length, age and visits.  Games are ranked by
P(total visits reach 100k) = 1 - Phi((log(100000 - visits + 1) - mu)/sigma)
with sigma the residual standard deviation of the fit.

Why this shape: single-day spikes are a trap (one day 10-30x a game's own
level fades within days), so the recent level uses the median of the last
7 days, not the last day, and spike ratios are explicit features.  True
breakouts are smooth growers or sustained new launches, and staying power
(favorites share, session length) separates them from fizzles.

Week kind is read off platform drift (last-3-days / first-3-days total
daily visits over all games): viral weeks drift up, quiet weeks drift
down, no-breakout weeks are near flat.  The pick count follows the
expected number of breakouts for the kind: drift < 1.05 means nothing
broke out, so the answer is the empty list; otherwise 3 / 6 / 10 picks.

Pure standard library, no randomness, no network, no environment reads
except MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (defaulting to /input and
/output).  Deterministic: ties break by game id.
"""

import json
import math
import os

# Ridge fit on log(next30 + 1) over all eligible games of the 12 practice
# snapshots (lambda = 1.0, features standardised with MU / SD below).
MU = (4.0845, 4.7122, 4.6248, 4.4454, 0.1791, 0.1235, 0.0874, 0.1795,
      0.6485, 0.1228, 0.0149, 0.0525, 13.8987, 3.5728, 0.2563, 8.0603,
      11.4470, 0.8523, 0.7400, 0.1477, 0.2669, 4.5727, 0.0285, 5.4011,
      4.6051, 0.6291)
SD = (1.9269, 1.5461, 1.5022, 1.4295, 0.4147, 0.2043, 0.3996, 0.3266,
      0.7985, 0.6597, 0.3090, 0.0298, 7.7481, 1.5817, 0.4366, 1.3150,
      0.0715, 0.2877, 0.7916, 0.2877, 0.6315, 1.6761, 0.4945, 1.5729,
      1.4753, 0.4395)
W = (0.1000, 0.5398, 0.5180, 0.3089, -0.0920, -0.2826, 0.1413, 1.0306,
     -0.3022, -0.0888, 0.5844, 0.0594, 0.0598, -0.2173, 0.0899, 0.0461,
     0.0441, 0.5020, -0.4648, -0.5020, 0.6224, 0.1886, -0.2388, -1.1881,
     0.9925, 0.3260)
YM = 8.0095
SIGMA = 0.7084


def _log1p(x):
    return math.log1p(x) if x > 0 else 0.0


def _slope(vals):
    """Least-squares slope of log1p(values) against time."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [_log1p(v) for v in vals]
    mt = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mt) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mt) ** 2 for i in range(n))
    return num / den if den else 0.0


def features(g):
    """26 shape features, in the same order the fit used."""
    d = g["daily_visits"]
    n = len(d)
    nz = [v for v in d if v > 0]
    med = sorted(nz)[len(nz) // 2] if nz else 0
    last7 = sorted(d[-7:])
    med7 = last7[len(last7) // 2] if last7 else 0
    mean = sum(d) / n if n else 0.0
    var = sum((v - mean) ** 2 for v in d) / n if n else 0.0
    r1 = d[-1] if n else 0
    r3 = sum(d[-3:]) / min(3, n) if n else 0.0
    r7 = sum(d[-7:]) / min(7, n) if n else 0.0
    r14 = mean
    visits = g["visits"]
    fav = g["favorites"] / visits if visits else 0.0
    age = g["days_since_release"]
    prev = d[-2] if n >= 2 else 0
    return (
        _log1p(med7),
        _log1p(r3),
        _log1p(r7),
        _log1p(r14),
        _slope(d[-7:]),
        _slope(d),
        _log1p(r3) - _log1p(r7),
        _log1p(r7) - _log1p(r14),
        math.log(max(d) / med) if med else 0.0,
        math.log(r1 / med) if med and r1 else 0.0,
        math.log(r1 / r3) if r3 and r1 else 0.0,
        fav,
        g["avg_session_min"],
        math.log(age) if age > 0 else 0.0,
        1.0 if age < 14 else 0.0,
        _log1p(visits),
        math.log(max(100000 - visits, 1)),
        len(nz) / n if n else 0.0,
        math.sqrt(var) / mean if mean else 0.0,
        (n - len(nz)) / n if n else 0.0,
        _log1p(r3) - _log1p(r14),
        _log1p(prev),
        math.log(r1 / prev) if prev and r1 else 0.0,
        _log1p(r1 + prev),
        _log1p(med),
        math.log(max(d) / r7) if r7 and max(d) else 0.0,
    )


def predict(x):
    mu = YM
    for j in range(len(W)):
        mu += ((x[j] - MU[j]) / SD[j]) * W[j]
    return mu


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), encoding="utf-8") as f:
        snap = json.load(f)
    games = snap["games"]

    first3 = sum(sum(g["daily_visits"][:3]) for g in games)
    last3 = sum(sum(g["daily_visits"][-3:]) for g in games)
    drift = last3 / first3 if first3 else 1.0
    if drift < 1.05:
        picks = 0
    elif drift < 1.30:
        picks = 3
    elif drift < 1.70:
        picks = 6
    else:
        picks = 10

    ranked = []
    if picks:
        scored = []
        for g in games:
            if g["visits"] >= 25000:
                continue
            mu = predict(features(g))
            need = math.log(max(100000 - g["visits"], 1))
            prob = 1.0 - _phi((need - mu) / SIGMA)
            scored.append((-prob, g["id"]))
        scored.sort()
        ranked = [gid for _, gid in scored[:picks]]

    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.splitext(name)[0] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
