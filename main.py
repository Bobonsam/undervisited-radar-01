#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Method (fitted on the 12 public practice snapshots, leave-one-case-out
validated at 7.90/12 total, 10/12 cases at/above the 0.4 bar):

For each eligible game (visits < 25,000) we model the log of its
30-day future-visit multiplier, log(future / (30 * R)), where R is a
spike-cleaned robust recent daily rate.  The multiplier is predicted
from a small linear model in (log-linear daily growth slope, favorites
share, session length, platform drift), fitted separately for
established games (>= 6 nonzero days) and new launches (<= 5 nonzero
days), because new launches grow from a latent launch curve the
snapshot trend cannot show.  A spike day (one day > 4x the median of
the previous 3 days) plus its decay tail is replaced by the pre-spike
base level before any rate/slope is computed, so one-day spikes that
fade cannot masquerade as sustained growth.

A game breaks out when visits + future >= 100,000, so with a normal
residual (sigma per regime) the breakout probability is
Phi((log(30*R) + mu - log(100000 - visits)) / sigma).  Games are
ranked by that z-score.  The list length is round(sum of P) clamped
to [1, 10] (viral weeks get 10 picks, quiet weeks 2-5), keeping only
picks with P >= 0.08.

A week with nothing breaking out is detected from the platform drift:
when both the all-games log-drift and the established-games log-drift
are near zero/negative, the answer is the empty list (an empty list
scores 1 on such a week, any pick scores 0).

Stdlib only, no network, no randomness: two runs are byte-identical.
"""

import json
import math
import os

# --- fitted constants (least squares on the 12 practice snapshots) ---
# design row: [1, slope, max(slope,0)^2, log(fav), (sess-13)/10, drift]
EST_COEF = [0.248647, 9.75482, -0.83806, 0.095798, 0.093438, 4.355687]
EST_SIGMA = 0.577373
NEW_COEF = [0.602788, 2.499841, -2.751623, 0.290907, 0.180153, 11.45026]
NEW_SIGMA = 0.932356

DRIFT_ALL_GATE = 0.010    # empty list when drift_all < this AND ...
DRIFT_EST_GATE = -0.005   # ... drift_estab < this (both must hold)
P_FLOOR = 0.08
MAX_PICKS = 10


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def clean_series(d):
    """Replace a spike day and its decay tail by the pre-spike base level.

    A spike is a day > 4x the median of the previous 3 days and > 3x the
    overall nonzero median.  Days after the spike stay replaced while
    they exceed 2x the pre-spike base.  Genuine smooth growth never
    jumps 4x in a day, so it is untouched; launch days (no history
    before them) are untouched.
    """
    n = len(d)
    out = list(d)
    nz = [x for x in d if x > 0]
    base = median(nz)
    if base <= 0:
        return out
    k = 0
    while k < n:
        prev = [x for x in d[max(0, k - 3):k] if x > 0]
        pm = median(prev) if prev else 0.0
        if pm > 0 and d[k] > 4 * pm and d[k] > 3 * base:
            before = [x for x in d[:k] if x > 0]
            b0 = median(before) if before else base
            j = k
            while j < n and d[j] > 2 * b0:
                out[j] = b0
                j += 1
            k = j
        else:
            k += 1
    return out


def log_slope(d):
    """Slope of log(daily) vs day index over nonzero days (0 if < 2)."""
    pts = [(k, math.log(v)) for k, v in enumerate(d) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def platform_drift(games, established_only):
    """Log-slope of total daily visits across games (per-day, 14 days)."""
    if not games:
        return 0.0
    ndays = len(games[0]["daily_visits"])
    tot = [0.0] * ndays
    for g in games:
        if established_only and g["visits"] < 25000:
            continue
        for k, x in enumerate(g["daily_visits"]):
            tot[k] += x
    pts = [(k, math.log(t + 1.0)) for k, t in enumerate(tot)]
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def game_zprob(g, drift):
    """(z-score, P(breakout)) for one eligible game."""
    d = g["daily_visits"]
    visits = g["visits"]
    clean = clean_series(d)
    slope = log_slope(clean)
    nz = sum(1 for x in d if x > 0)
    last7 = clean[-7:]
    rate = median(last7)
    if rate <= 0:
        rate = max(clean[-3:]) if clean[-3:] else 0.0
    if rate <= 0:
        return -99.0, 0.0
    fav = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    if nz >= 6:
        coef, sigma = EST_COEF, EST_SIGMA
    else:
        coef, sigma = NEW_COEF, NEW_SIGMA
    s2 = slope if slope > 0 else 0.0
    mu = (coef[0] + coef[1] * slope + coef[2] * s2 * s2
          + coef[3] * math.log(max(fav, 0.003))
          + coef[4] * (min(sess, 40.0) - 13.0) / 10.0
          + coef[5] * drift)
    need = 100000 - visits
    if need <= 0:
        return 99.0, 1.0
    z = (math.log(30.0 * rate) + mu - math.log(need)) / sigma
    return z, phi(z)


def main():
    # The grader mounts the case at /input and reads /output; the local
    # process driver stands those mounts in with MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR instead, so honour the env vars first.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in /input")
    in_name = names[0]
    case_id = in_name[:-3]  # strip ".in"
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap["games"]

    drift_all = platform_drift(games, established_only=False)
    drift_est = platform_drift(games, established_only=True)

    ranked = []
    if not (drift_all < DRIFT_ALL_GATE and drift_est < DRIFT_EST_GATE):
        scored = []
        total_p = 0.0
        for g in games:
            if g["visits"] >= 25000:
                continue
            z, p = game_zprob(g, drift_all)
            scored.append((z, p, g["id"]))
            total_p += p
        scored.sort(key=lambda t: (-t[0], t[2]))
        n = int(round(total_p))
        n = max(1, min(MAX_PICKS, n))
        picks = [gid for (_, p, gid) in scored[:n] if p >= P_FLOOR]
        if not picks and scored and scored[0][1] >= 0.03:
            picks = [scored[0][2]]
        ranked = picks[:MAX_PICKS]

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
