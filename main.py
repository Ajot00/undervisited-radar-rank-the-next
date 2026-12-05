#!/usr/bin/env python3
"""Undervisited Radar — round 6 rebuild (from scratch).

Model: a hand-built banded scorecard (rule-based gated scorer). No fitted
regression, no learned weights file: every game earns integer points from
which band its shape falls in, with separate branches for new launches
(age <= 7 days) and established growers, plus a tiny continuous tie-break.
The bands and point values were set from breakout rates measured on the 12
public practice snapshots (leave-one-snapshot-out: mean DCG 0.671, 11/12
practice weeks at/above the 0.4 bar, vs 0.629 / 9/12 for the standing
probit ranker it replaces).

What the scorecard encodes:
  * Launches are judged on their own trajectory, not on the jump from zero:
    the log-slope over their nonzero days and the first-two/last-two day
    ratio. A launch whose daily counts fall (trend < 0.7) is vetoed; a
    single-day launch only counts when that day is big (>= 700 visits)
    and well liked.
  * Steady growers are judged on their nonzero-day log-slope (a smooth
    0.10-0.30/day rise is the sweet spot), favorites share, recent level,
    headroom (recent daily rate vs the daily rate still needed to reach
    100k), and the spike ratio (a recent surge to 2.0-2.5x the median is
    good; a one-day blowout above 3.5x is a vetoed trap).
  * Staying power interacts with growth: favorites only earn their full
    points when the game is actually growing, and a fast grower with
    decent favorites earns a bonus. Flat games with old ages never break
    out (0/868 in practice), so age >= 61 is vetoed.
  * How many to list follows the week kind, read from whole-platform
    momentum: platform drift (last-3-days / first-3-days total daily
    visits) and the median per-game log-slope. Drift < 1.05 means a
    no-breakout week -> empty list. Otherwise 3 picks on a quiet week,
    6 on a normal week, 10 on a viral week.

Pure standard library, deterministic (ties break by game id), no network,
no randomness. Reads one snapshot from /input/<id>.in (or
$MAKEFUN_INPUT_DIR, the process driver's stand-in) and writes
{"ranked": [...]} to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).
"""

import json
import math
import os
import sys

VETO = -99.0
VETO_SPIKE = 3.5
MAX_AGE = 61


def _log_slope(xs, ys):
    """Least-squares slope of ys on xs (plain floats, deterministic)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _median(values):
    """Median of a non-empty list of floats (sorted copy, deterministic)."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def game_features(game):
    """Shape features for one game record.

    Daily counts are padded on the left with zeros to 14 days, so a
    7-day example and a 14-day snapshot are measured the same way.
    """
    daily = list(game.get("daily_visits") or [])
    if len(daily) < 14:
        daily = [0] * (14 - len(daily)) + daily
    daily = daily[-14:]
    visits = game.get("visits") or 0
    last7 = daily[-7:]
    mean7 = sum(last7) / 7.0
    nonzero = [x for x in daily if x > 0]
    n_nonzero = len(nonzero)
    nz_mean = sum(nonzero) / n_nonzero if n_nonzero else 0.0
    if n_nonzero >= 2:
        first2 = sum(nonzero[:2]) / 2.0
        last2 = sum(nonzero[-2:]) / 2.0
        trend = last2 / first2 if first2 > 1.0 else last2
    else:
        trend = None
    if n_nonzero >= 3:
        xs = list(range(n_nonzero))
        ys = [math.log(x + 1.0) for x in nonzero]
        nz_slope = _log_slope(xs, ys)
    else:
        nz_slope = 0.0
    nz_last7 = sorted(x for x in last7 if x > 0)
    med7 = nz_last7[len(nz_last7) // 2] if nz_last7 else 0.0
    spike = max(last7) / med7 if med7 > 1.0 else float(max(last7) or 0)
    need = 100000 - visits
    cover = mean7 / (need / 30.0) if need > 30 else mean7
    return {
        "id": game.get("id"),
        "age": game.get("days_since_release") or 0,
        "fav": (game.get("favorites") or 0) / visits if visits > 0 else 0.0,
        "sess": game.get("avg_session_min") or 0.0,
        "mean7": mean7,
        "nz": n_nonzero,
        "nz_mean": nz_mean,
        "trend": trend,
        "nz_slope": nz_slope,
        "spike": spike,
        "cover": cover,
    }


def week_momentum(games):
    """Whole-platform momentum: drift and median per-game log-slope.

    Drift is last-3-days / first-3-days of total daily visits over all
    games; the median slope is the median over all games of the log-linear
    slope of each game's own daily counts. Both are computed on the raw
    daily lists as given (7-day examples behave the same as 14-day ones).
    """
    if not games:
        return 0.0, 0.0
    width = max(len(g.get("daily_visits") or []) for g in games)
    totals = [0] * width
    slopes = []
    for game in games:
        daily = list(game.get("daily_visits") or [])
        for j, value in enumerate(daily):
            totals[j] += value
        if len(daily) >= 2:
            xs = list(range(len(daily)))
            ys = [math.log(x + 1.0) for x in daily]
            slopes.append(_log_slope(xs, ys))
    first3 = sum(totals[:3])
    last3 = sum(totals[-3:])
    drift = last3 / first3 if first3 > 0 else 0.0
    med_slope = _median(slopes) if slopes else 0.0
    return drift, med_slope


def _launch_score(f):
    """Scorecard for a new launch (age <= 7 days).

    A launch is judged on its own trajectory: the log-slope across its
    nonzero days, the first-two/last-two day ratio, its nonzero-day level,
    and its favorites share. Returns VETO for a falling launch.
    """
    points = 0
    if f["age"] <= 2:
        points += 1
    elif f["age"] >= 5:
        points -= 1
    if f["nz"] <= 1:
        # One day of history: only a big, well-liked day counts.
        level = f["nz_mean"]
        if level < 700:
            points -= 1
        elif level < 1200:
            points += 3
        else:
            points += 2
        if f["fav"] >= 0.05:
            points += 1
    else:
        slope = f["nz_slope"]
        if slope < 0:
            points -= 2
        elif slope < 0.05:
            points -= 1
        elif slope < 0.10:
            pass
        elif slope < 0.20:
            points += 3
        else:
            points += 1
        trend = f["trend"]
        if trend is None or trend < 0.7:
            return VETO
        if 1.3 <= trend < 2.0:
            points += 1
    if f["nz"] > 1:
        level = f["nz_mean"]
        if level < 300:
            points -= 1
        elif level < 700:
            pass
        elif level < 1200:
            points += 2
        elif level < 2000:
            points += 1
        else:
            points -= 2
    fav = f["fav"]
    if fav < 0.03:
        points -= 2
    elif fav < 0.05:
        pass
    elif fav < 0.08:
        points += 1
    else:
        points += 2
    return float(points)


def _steady_score(f):
    """Scorecard for an established grower (age > 7 days).

    The nonzero-day log-slope is the main signal (0.10-0.30/day is the
    sweet spot; flat or explosive is not), favorites share only earns its
    full points while the game is growing, and level / headroom / spike
    bands add the rest.
    """
    points = 0
    slope = f["nz_slope"]
    if slope < 0:
        points -= 3
    elif slope < 0.05:
        points -= 1
    elif slope < 0.10:
        pass
    elif slope < 0.15:
        points += 1
    elif slope < 0.20:
        points += 2
    elif slope < 0.30:
        points += 3
    fav = f["fav"]
    if fav < 0.05:
        fav_points = -1
    elif fav < 0.08:
        fav_points = 1
    else:
        fav_points = 3
    if slope < 0.10 and fav_points > 1:
        # Flat games that are merely well liked almost never break out.
        fav_points = 1
    points += fav_points
    if slope >= 0.20 and fav >= 0.05:
        points += 1
    mean7 = f["mean7"]
    if mean7 < 200:
        points -= 2
    elif mean7 < 500:
        pass
    elif mean7 < 900:
        points += 2
    elif mean7 < 1500:
        points += 1
    else:
        points -= 2
    cover = f["cover"]
    if cover < 0.05:
        points -= 2
    elif cover < 0.10:
        pass
    elif cover < 0.20:
        points += 1
    elif cover < 0.35:
        points += 1
    spike = f["spike"]
    if spike < 1.5:
        pass
    elif spike < 2.0:
        points += 1
    elif spike < 2.5:
        points += 2
    if f["age"] >= 15:
        points += 1
    return float(points)


def score_game(f):
    """Total score for one eligible game (VETO = never pick)."""
    if f["age"] >= MAX_AGE:
        return VETO
    if f["spike"] > VETO_SPIKE:
        return VETO
    points = 0
    if f["sess"] < 8:
        points -= 1
    elif f["sess"] >= 16:
        points += 1
    if f["age"] <= 7:
        branch = _launch_score(f)
    else:
        branch = _steady_score(f)
    if branch <= VETO / 2:
        return VETO
    points += branch
    tiebreak = 0.02 * math.log(f["mean7"] if f["mean7"] > 1.0 else 1.0)
    tiebreak += 0.05 * min(f["nz_slope"] if f["nz_slope"] > 0.0 else 0.0, 1.0)
    return points + tiebreak


def pick_count(drift, med_slope):
    """How many games to list, from the week kind (platform momentum)."""
    if drift < 1.05:
        return 0
    if drift >= 1.49 or med_slope >= 0.025:
        return 10
    if drift >= 1.30:
        return 6
    return 3


def rank_snapshot(snapshot):
    """Ranked list of eligible game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    drift, med_slope = week_momentum(games)
    count = pick_count(drift, med_slope)
    if count == 0:
        return []
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= 25000:
            continue
        features = game_features(game)
        score = score_game(features)
        if score <= VETO / 2:
            continue
        scored.append((score, features["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _score, game_id in scored[:count]]


def main(argv):
    # The process driver stands in for the /input and /output mounts with
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR; the server mounts the real
    # paths, which are the defaults here.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    if not names:
        return 1
    in_name = names[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    ranked = rank_snapshot(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    payload = json.dumps({"ranked": ranked}, separators=(",", ":"))
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
