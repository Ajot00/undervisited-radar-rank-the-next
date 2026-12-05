"""Undervisited Radar: rank the games likeliest to pass 100,000 visits.

Approach: a hand-built banded scorecard, no fitted weights, no randomness.
Each eligible game (visits < 25,000) is scored from its own 14-day history
plus two staying-power signals (favorites share, session length), then the
top N are returned, where N follows the week kind inferred from platform
drift (total daily visits, last 3 days vs first 3) and the median per-game
growth slope.

Why this shape (measured on the 12 public practice snapshots):
- Breakouts accelerate hard after the snapshot, so flat extrapolation of
  recent volume fails; what separates them is a smooth log-linear rise
  (about 0.10-0.30 per day) with staying power behind it.
- One-day blowouts are the trap: a game whose biggest day is 3x the day
  before, or 1.5x both neighbours, never broke out in practice (0 of 68
  breakouts, 242 and 453 such games respectively). Both are vetoed.
- New launches (a week old or less) are judged on their short history and
  on staying power: a single-day launch only counts when its one day is
  big (>= 700 visits) and well liked; a falling launch only survives when
  favorites and sessions are both strong.
- Games 61 days or older never broke out in practice (0 of 868), so they
  are vetoed outright.
- Quiet weeks hold 2-4 breakouts, so picking 10 there tanks the score;
  viral weeks hold 11-18, so all 10 slots are worth filling. The pick
  count (0 / 3 / 6 / 10) follows the drift bands for that reason, and a
  drift under 1.05 means a no-breakout week: return an empty list.

Pure standard library, deterministic: the same input always produces the
same output bytes. Reads one snapshot, writes one ranked list.
"""

import json
import math
import os
import statistics

# --- Contract constants -------------------------------------------------
ELIGIBLE_MAX = 25000        # games at or above this are never picked
TARGET = 100000             # breakout bar: visits + next 30 days
MAX_PICKS = 10

# --- Vetoes -------------------------------------------------------------
AGE_VETO = 61               # no breakout this old in the practice set
JUMP_VETO = 3.0             # one-day jump of 3x or more: spike, not growth
ISO_VETO = 1.5              # biggest day 1.5x both neighbours: isolated spike

# --- Slope scorecard ----------------------------------------------------
# Nonzero-day log-slope bands: quiet below 0.02/day, ramping to full
# marks through the 0.10-0.30 sweet spot, tapering past it, dead above.
SLOPE_LO = 0.02
SLOPE_MID = 0.10
SLOPE_HI = 0.30
SLOPE_HI2_STEADY = 0.45     # steady growers taper out by 0.45/day
SLOPE_HI2_LAUNCH = 0.40     # short histories are noisier, taper sooner

# --- Level / headroom ---------------------------------------------------
LEVEL_DEN = 1500.0          # last-3-days mean at this level scores full
LEVEL_FLOOR = 0.5           # even a tiny recent level keeps half marks

# --- Surge bonus --------------------------------------------------------
SURGE_LO = 2.0              # a 2x-3x one-day jump inside a smooth rise
SURGE_BONUS = 1.15

# --- Single-day launches ------------------------------------------------
SD_MIN_DAY = 700            # the one day must be this big to matter
SD_MIN_FAV = 0.045          # ... and this well liked (favorites share)
SD_MIN_SESS = 8.0           # ... with sessions at least this long
SD_SCORE = 0.85             # fixed strong score, ordered by day size

# --- Falling-launch rescue ----------------------------------------------
FALL_RESCUE_FAV = 0.08
FALL_RESCUE_SESS = 13.0
STAY_FLOOR = 0.30           # rescued / high-staying-power floor score

# --- Flat-but-loved tier (steady games) ---------------------------------
FLAT_LO = -0.02             # flat slope window that can still qualify
FLAT_FAV = 0.055
FLAT_SESS = 12.0
FLAT_SP = 0.30              # slope points granted to the flat tier

# --- Two-day launches are the noisiest evidence -------------------------
M2_DISCOUNT = 0.65          # two points of history get discounted

# --- Week-kind pick counts ----------------------------------------------
DRIFT_EMPTY = 1.05          # below this: no-breakout week, pick nothing
DRIFT_FULL = 1.49           # at/above this (or fast median slope): 10 picks
DRIFT_MID = 1.30            # at/above this: 6 picks, else 3
MED_SLOPE_FULL = 0.025


def _log_slope(days):
    """Least-squares slope of log(daily visits) over the nonzero days.

    Returns 0.0 when fewer than two days have visits; the day index (not
    the position among nonzero days) is the x-axis, so gaps stay gaps.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = float(len(pts))
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0.0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _features(game):
    """Per-game signals, all derived from the snapshot record alone."""
    days = game["daily_visits"]
    n = len(days)
    nonzero = [v for v in days if v > 0]
    m = len(nonzero)
    visits = game["visits"]

    # Biggest one-day jump (previous day must have visits to compare).
    jump = 0.0
    for i in range(1, n):
        if days[i - 1] > 0 and days[i] > 0:
            jump = max(jump, days[i] / days[i - 1])

    # Isolated-spike check: biggest day vs its immediate neighbours.
    # When the biggest day is the last one there is no next day, so the
    # day itself stands in (a sustained rise, not a spike).
    kmax = max(range(n), key=lambda i: days[i])
    peak = days[kmax]
    before = days[kmax - 1] if kmax > 0 else 0
    after = days[kmax + 1] if kmax + 1 < n else peak
    iso = peak / max(before, after, 1) if peak > 0 else 0.0

    # First-two vs last-two nonzero days: rising, flat, or falling.
    first2 = sum(nonzero[:2]) / min(2, m) if m else 0.0
    last2 = sum(nonzero[-2:]) / min(2, m) if m else 0.0
    ratio = (last2 / first2) if first2 > 0 else 0.0

    last3 = sum(days[-3:]) / float(min(3, n)) if n else 0.0
    return {
        "id": game["id"],
        "age": game["days_since_release"],
        "visits": visits,
        "m": m,
        "slope": _log_slope(days),
        "jump": jump,
        "iso": iso,
        "ratio": ratio,
        "last3": last3,
        "last1": days[-1] if n else 0,
        "fav": (game["favorites"] / visits) if visits else 0.0,
        "sess": game["avg_session_min"],
    }


def _slope_points(slope, hi2):
    """Banded slope score: 0 below SLOPE_LO, 0.55 at SLOPE_MID, 1.0 at
    SLOPE_HI, tapering to 0.70 at hi2, 0 above it."""
    if slope < SLOPE_LO:
        return 0.0
    if slope < SLOPE_MID:
        return 0.55 * (slope - SLOPE_LO) / (SLOPE_MID - SLOPE_LO)
    if slope <= SLOPE_HI:
        return 0.55 + 0.45 * (slope - SLOPE_MID) / (SLOPE_HI - SLOPE_MID)
    if slope <= hi2:
        return 1.0 - 0.30 * (slope - SLOPE_HI) / (hi2 - SLOPE_HI)
    return 0.0


def _staying_factors(fav, sess):
    """Favorites-share and session-length multipliers, each 0-1.

    Staying power is what separates a launch that keeps its players from
    one that fizzles: almost no breakout sits under 2% favorites or under
    4-minute sessions, while 6%+ favorites and 13+ minute sessions are
    where the breakout rate is highest.
    """
    if fav < 0.02:
        ff = 0.25
    elif fav < 0.04:
        ff = 0.55
    elif fav < 0.06:
        ff = 0.80
    elif fav <= 0.15:
        ff = 1.0
    else:
        ff = 0.60
    if sess < 4:
        sf = 0.20
    elif sess < 6:
        sf = 0.50
    elif sess < 8:
        sf = 0.70
    elif sess < 13:
        sf = 0.85
    else:
        sf = 1.0
    return ff, sf


def _score(feat):
    """Score one eligible game, or None when it is vetoed / unrankable.

    Three branches, all gated by the same vetoes:
    - single-day launch: big day + well liked, else nothing;
    - launch (7 or fewer nonzero days): slope band with the wider taper,
      falling launches rescued only by strong staying power;
    - steady grower: slope band, plus a flat-but-loved tier for games
      that are flat yet heavily favorited with long sessions.
    """
    if feat["age"] >= AGE_VETO:
        return None
    if feat["jump"] >= JUMP_VETO or feat["iso"] >= ISO_VETO:
        return None
    if feat["m"] == 0:
        return None

    fav = feat["fav"]
    sess = feat["sess"]
    ff, sf = _staying_factors(fav, sess)
    level = LEVEL_FLOOR + (1.0 - LEVEL_FLOOR) * min(1.0, feat["last3"] / LEVEL_DEN)

    if feat["m"] == 1:
        if (feat["last1"] >= SD_MIN_DAY and fav >= SD_MIN_FAV
                and sess >= SD_MIN_SESS):
            return SD_SCORE + min(0.10, feat["last1"] / 30000.0)
        return None

    if feat["m"] <= 7:
        sp = _slope_points(feat["slope"], SLOPE_HI2_LAUNCH)
        if feat["ratio"] < 1.0:
            # Falling launch: veto unless staying power is strong.
            if feat["m"] == 2:
                return None
            if fav >= FALL_RESCUE_FAV and sess >= FALL_RESCUE_SESS:
                sp = max(sp, STAY_FLOOR)
            else:
                return None
        score = sp * (0.45 + 0.55 * ff) * (0.45 + 0.55 * sf) * level
        if fav >= 0.08 and sess >= 13.0:
            score = max(score, STAY_FLOOR)
        if feat["m"] == 2:
            score *= M2_DISCOUNT
        return score if score > 0.0 else None

    sp = _slope_points(feat["slope"], SLOPE_HI2_STEADY)
    if sp == 0.0:
        if (FLAT_LO <= feat["slope"] < SLOPE_LO and fav >= FLAT_FAV
                and sess >= FLAT_SESS):
            sp = FLAT_SP
        else:
            return None
    score = sp * (0.45 + 0.55 * ff) * (0.45 + 0.55 * sf) * level
    if SURGE_LO <= feat["jump"] < JUMP_VETO:
        score *= SURGE_BONUS
    return score if score > 0.0 else None


def _pick_count(games, feats):
    """How many games to rank, from the week kind the data implies.

    Platform drift = total daily visits over all games, last 3 days vs
    first 3. In practice: viral weeks drift 1.49-2.09, normal 1.31-1.48,
    quiet 1.14-1.26, no-breakout 0.98-1.04. The median per-game slope
    backs it up (viral +0.03, quiet ~0, no-breakout ~-0.016). A drift
    under 1.05 is a no-breakout week: picking anything scores 0, so
    pick nothing.
    """
    if not games:
        return 0
    n_days = min(len(g["daily_visits"]) for g in games)
    if n_days < 3:
        return 0
    first3 = sum(sum(g["daily_visits"][:3]) for g in games)
    last3 = sum(sum(g["daily_visits"][-3:]) for g in games)
    drift = (last3 / first3) if first3 > 0 else 0.0
    if drift < DRIFT_EMPTY:
        return 0
    med_slope = statistics.median([f["slope"] for f in feats]) if feats else 0.0
    if drift >= DRIFT_FULL or med_slope >= MED_SLOPE_FULL:
        return MAX_PICKS
    if drift >= DRIFT_MID:
        return 6
    return 3


def rank(snapshot):
    """Rank eligible games likeliest to break out, likeliest first."""
    games = snapshot.get("games", [])
    feats = [_features(g) for g in games if g["visits"] < ELIGIBLE_MAX]
    scored = []
    for feat in feats:
        score = _score(feat)
        if score is not None:
            scored.append((score, feat["id"]))
    # Highest score first; game id breaks ties so output is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    count = _pick_count(games, feats)
    return [gid for _score, gid in scored[:count]]


def main():
    # The grader mounts the snapshot at /input and expects the answer at
    # /output, but the local process driver provides no such mount: it
    # hands the directories over as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    # instead. Honor the stand-ins when set, default to the real mounts.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    if not names:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        in_path = os.path.join(in_dir, name)
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        # One fixed layout, one trailing newline: identical bytes every run.
        payload = json.dumps({"ranked": ranked}, separators=(",", ": ")) + "\n"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
