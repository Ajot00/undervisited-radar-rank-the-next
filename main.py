"""Undervisited Radar: rank the next Roblox breakout.

A probit ranker. A ridge regression (fitted offline on the 12 public
practice snapshots, with breakout games up-weighted 10x) predicts
log(next-30-day visits + 1) for each eligible game from 26 shape features
of its 14 daily counts. Games are then ordered by
P(total visits >= 100k) = 1 - Phi((log(need + 1) - mu) / sigma), a single
probability that blends growth potential (mu) with the visits head start
(need) and the residual spread (sigma).

Week kind comes from the platform's median log-slope over all games: a
sharply negative median slope means a no-breakout week (answer with an
empty list); otherwise the list length tracks the expected number of
breakouts (3 / 6 / 10). The recent level is the MEDIAN of the last 7 days,
never the last day alone, so one day's spike cannot masquerade as a
breakout. A log history-span feature (days of nonzero history) was tried
as a p01 fix and rejected: it left p01 at 0 and cost p06, so it is not
part of this model.

Pure stdlib, deterministic, no randomness, no network.
"""

import json
import math
import os

# --- fitted constants (ridge on log(next30 + 1), 12 practice snapshots) ---
# Features are demeaned with MEANS, then weighted with W; B is the intercept
# (mean target) and SIGMA the residual standard deviation.
MEANS = [4.084460925793641, 4.4453585731693, 4.7122287438902815,
         0.12352616154429845, 0.17914760628792875, 0.08947555075450762,
         0.08967205553342113, 1.159037165783588, 0.6430551415477065,
         0.3432459031675045, 0.05246721000601697, 13.898709677419355,
         3.6516849955654793, 8.06029058782559, 11.44699286693362,
         6.543975194096584, 1.4034863161485673, 0.7213169190102685,
         0.8522580645161291, 0.14774193548387096, 4.5684409731119615,
         4.727516067341347, 0.7064351235168757, 0.006508871391407502,
         1.7238596298045878, 0.7409964731083395]
W = [1.8315301600724063, -3.824142238140148, -1.5074627990267175,
     -6.19010272780654, 0.6233248666377671, 1.2134118633409017,
     -0.5900869966935672, 0.5921982907429507, -0.37439758028457076,
     -0.4502611760652939, 4.803313949822786, 0.017650303663282147,
     -0.27136365768580456, 0.2075094028039508, 2.6682211871372026,
     3.7076308264405027, 0.18282977627578567, -1.5718608999525232,
     0.3875602628483461, -0.3875602628500067, -0.7332742185101399,
     1.4571325797278933, 1.5230249946627954, 6.7389047613823685,
     -0.4414669678918211, 0.07100254577192328]
B = 8.00946972607484
SIGMA = 0.8246967418457427


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def log_slope(xs):
    """OLS slope of xs against t = 0..n-1."""
    n = len(xs)
    if n < 2:
        return 0.0
    mt = (n - 1) / 2.0
    mx = sum(xs) / n
    num = 0.0
    den = 0.0
    for t, x in enumerate(xs):
        num += (t - mt) * (x - mx)
        den += (t - mt) ** 2
    return num / den if den else 0.0


def features(g):
    """26 shape features of one game's snapshot record."""
    d = g["daily_visits"]
    visits = g["visits"]
    favs = g["favorites"]
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    n = len(d)
    ld = [math.log(x + 1.0) for x in d]
    last7 = d[-7:]
    first7 = d[:7]
    m7 = median(last7)
    m3 = median(d[-3:])
    mean14 = sum(d) / float(n) if n else 0.0
    s7 = sum(last7)
    s3 = sum(d[-3:])
    sf7 = sum(first7)
    mx = max(d) if d else 0
    smax = sorted(d)[-2] if n >= 2 else mx
    nz = sum(1 for x in d if x > 0)
    lead0 = 0
    for x in d:
        if x == 0:
            lead0 += 1
        else:
            break
    var = sum((x - mean14) ** 2 for x in d) / float(n) if n else 0.0
    sd = math.sqrt(var)
    fav_share = favs / float(visits) if visits else 0.0
    slope14 = log_slope(ld)
    slope7 = log_slope(ld[-7:])
    slope_first7 = log_slope(ld[:7])
    return [
        math.log(m7 + 1.0),
        math.log(mean14 + 1.0),
        math.log(s3 / 3.0 + 1.0),
        slope14,
        slope7,
        slope_first7,
        slope7 - slope_first7,
        math.log(mx + 1.0) - math.log(m7 + 1.0),
        math.log(d[-1] + 1.0) - math.log(m7 + 1.0) if d else 0.0,
        math.log(mx + 1.0) - math.log(smax + 1.0),
        fav_share,
        sess,
        math.log(age + 1.0),
        math.log(visits + 1.0),
        math.log(max(1.0, 100000 - visits + 1.0)),
        math.log(s7 + 1.0),
        math.log((s7 + 1.0) / (sf7 + 1.0)),
        sd / (mean14 + 1.0),
        nz / float(n) if n else 0.0,
        lead0 / float(n) if n else 0.0,
        math.log(m3 + 1.0),
        math.log(d[-1] + 1.0) if d else 0.0,
        math.log(s3 + 1.0) - math.log(sum(d[-6:-3]) + 1.0),
        slope14 * fav_share,
        math.log(sum(1 for x in d if x > m7) + 1.0),
        math.log(m7 + 1.0) - math.log(median(first7) + 1.0),
    ]


def predict_mu(f):
    mu = B
    for i in range(len(W)):
        mu += W[i] * (f[i] - MEANS[i])
    return mu


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def pick_count(games):
    """How many games to list, from the platform's median log-slope.

    Viral weeks grow fast across the whole platform, normal weeks are flat,
    quiet weeks drift down, and no-breakout weeks fall fastest. The median
    slope separates the four kinds cleanly on the practice snapshots.
    """
    slopes = []
    for g in games:
        d = g["daily_visits"]
        slopes.append(log_slope([math.log(x + 1.0) for x in d]))
    ms = median(slopes)
    if ms < -0.008:
        return 0
    if ms < 0.005:
        return 3
    if ms < 0.020:
        return 6
    return 10


def rank_games(snap):
    games = snap.get("games", [])
    k = pick_count(games)
    if k == 0:
        return []
    scored = []
    for g in games:
        visits = g["visits"]
        if visits >= 25000:
            continue
        mu = predict_mu(features(g))
        need = math.log(max(1.0, 100000 - visits + 1.0))
        p = 1.0 - phi((need - mu) / SIGMA)
        scored.append((-p, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_games(snap)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
