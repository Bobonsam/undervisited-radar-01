#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Method (v2, refitted after the v1 QC dissection; the 12 public practice
snapshots score 12/12 at the 0.4 bar both full-fit and under
leave-one-case-out refits, 96/96 practice points):

For each eligible game (visits < 25,000) we model the log of its
30-day future-visit multiplier, log(future / (30 * R)), where R is the
spike-cleaned, recency-weighted recent daily rate (weights 1..7 over
the last 7 cleaned days, so an accelerating game is not understated by
a plain median the way v1 understated it).  The multiplier is predicted
by a small linear model fitted by least squares on the 12 practice
snapshots, separately for established games (>= 6 nonzero days) and
new launches (<= 5 nonzero days).  Features: the log-slope of the full
cleaned series, the log-slope of the last 7 days, a momentum term
log(mean of last 3 days / median of last 7), log favorites share,
session length, the platform-wide drift, and a damped exponential
projection of the next 30 days relative to the visits still needed.
A spike day (one day > 4x the median of the previous 3 days) plus its
decay tail is replaced by the pre-spike base level before any feature
is computed, so one-day spikes that fade cannot masquerade as growth.

A game breaks out when visits + future >= 100,000, so with a normal
residual (sigma per regime) the breakout probability is
Phi((log(30*R) + mu - log(100000 - visits)) / sigma).  Games are
ranked by that z-score.  The list length is round(sum of P) clamped
to [1, 10], keeping only picks with P >= 0.08.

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
# design row: [1, slope, slope7, momentum, log(fav), (sess-13)/10,
#              drift_all, log(proj / need)]
EST_COEF = [0.1950168900638542, 9.30085977575594, -0.6746728152049735,
            -0.1094863796531475, 0.07487782440684221, 0.07101282145187814,
            2.501890162130438, 0.0019811423442774867]
EST_SIGMA = 0.5297676882809773
NEW_COEF = [0.3052426859823965, 1.9013655223095938, 1.9013655223095953,
            0.03005658060052374, 0.2710798393774261, 0.24312734644446649,
            11.550407656185827, -0.32306538715579114]
NEW_SIGMA = 0.9866566718996029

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


def slope_of(vals):
    """Slope of log(values) vs position over the nonzero entries."""
    pts = [(k, math.log(v)) for k, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def weighted_rate(clean):
    """Recency-weighted mean of the last 7 cleaned days (weights 1..7)."""
    last7 = clean[-7:]
    den = sum(range(1, len(last7) + 1))
    if den == 0:
        return 0.0
    return sum((i + 1) * x for i, x in enumerate(last7)) / den


def projection(rate, slope7, need):
    """Damped exponential projection of the next 30 days, log vs need.

    The recent growth factor persists but decays 6% a day toward 1, so
    a hot last week projects strongly without running away.
    """
    if rate <= 0 or need <= 0:
        return -99.0
    proj = 0.0
    r = rate
    gf = math.exp(max(-0.05, min(slope7, 0.35)))
    for t in range(30):
        if t:
            r = r * gf
            gf = 1.0 + (gf - 1.0) * 0.94
        proj += r
    if proj <= 0:
        return -99.0
    return math.log(proj / need)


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
    rate = weighted_rate(clean)
    if rate <= 0:
        return -99.0, 0.0
    slope = slope_of(clean)
    slope7 = slope_of(clean[-7:])
    med7 = median(clean[-7:])
    mean3 = sum(clean[-3:]) / 3.0
    mom = math.log(max(mean3, 1.0) / max(med7, 1.0)) if med7 > 0 else 0.0
    fav = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    need = 100000 - visits
    if need <= 0:
        return 99.0, 1.0
    nz = sum(1 for x in d if x > 0)
    if nz >= 6:
        coef, sigma = EST_COEF, EST_SIGMA
    else:
        coef, sigma = NEW_COEF, NEW_SIGMA
    row = [1.0, slope, slope7, mom, math.log(max(fav, 0.003)),
           (min(sess, 40.0) - 13.0) / 10.0, drift,
           projection(rate, slope7, need)]
    mu = sum(c * x for c, x in zip(coef, row))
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
