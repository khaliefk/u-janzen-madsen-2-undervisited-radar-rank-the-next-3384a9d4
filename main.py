#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games by projected 30-day breakout odds.

Reads each snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. Standard library only, no network, deterministic.

Model sketch: for every eligible game estimate the current daily level
and its log growth rate from the nonzero daily counts, reject one-day
spikes (a large single-day jump off a flat baseline fades instead of
compounding), and score breakout probability with an ensemble of logistic
models over projection ratios (growth persisted, level held, growth
damped by staying power), trajectory shape, staying power (favorites
share and session length), youth, launch shape, and the platform drift
read from established games. The list length is chosen by simulating
week kinds from the drift and keeping the length that passes the most
score bars.
"""

import json
import math
import os
import sys


def _num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v


def _slope(points):
    """Least-squares slope of log(value) against day index."""
    if len(points) < 2:
        return 0.0, (math.log(points[0][1]) if points else 0.0)
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(math.log(p[1]) for p in points) / n
    den = sum((p[0] - mx) ** 2 for p in points)
    if den <= 0:
        return 0.0, my
    num = sum((p[0] - mx) * (math.log(p[1]) - my) for p in points)
    slope = num / den
    return slope, my - slope * mx


def _slope_w(points):
    """Count-weighted slope of log(value): high-count days are steadier."""
    if len(points) < 2:
        return _slope(points)
    sw = sum(p[1] for p in points)
    mx = sum(p[1] * p[0] for p in points) / sw
    my = sum(p[1] * math.log(p[1]) for p in points) / sw
    den = sum(p[1] * (p[0] - mx) ** 2 for p in points)
    if den <= 0:
        return 0.0, my
    num = sum(p[1] * (p[0] - mx) * (math.log(p[1]) - my) for p in points)
    slope = num / den
    return slope, my - slope * mx


def _median(values):
    if not values:
        return 0.0
    s = sorted(values)
    m = len(s) // 2
    if len(s) % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _daily(game):
    raw = game.get("daily_visits")
    if not isinstance(raw, list):
        return []
    out = []
    for x in raw:
        v = _num(x, 0.0)
        out.append(v if v > 0 else 0.0)
    return out


def _staying_power(game, visits):
    fav = game.get("favorites")
    favr = (_num(fav, -1.0) / max(visits, 1.0)) if fav is not None else 0.05
    favr = _clip(favr, 0.004, 0.5)
    ses = _num(game.get("avg_session_min"), 13.0)
    ses = _clip(ses, 1.0, 90.0)
    sp = 0.85 * math.log(favr / 0.05) + 0.5 * math.log(ses / 13.0)
    return _clip(sp, -1.3, 1.3)


def _grow30(level0, g):
    """Sum of 30 daily counts if the current growth rate persisted."""
    total = 0.0
    for t in range(1, 31):
        total += level0 * math.exp(_clip(g * t, -6.0, 9.0))
    return total


def _features(game, drift):
    """Feature vector for one eligible game, or None if it has no signal."""
    visits = _num(game.get("visits"), 0.0)
    d = _daily(game)
    n = len(d)
    nz = [(i, x) for i, x in enumerate(d) if x > 0]
    h = len(nz)
    if h == 0 or n == 0:
        return None

    fav = game.get("favorites")
    favr = (_num(fav, -1.0) / max(visits, 1.0)) if fav is not None else 0.05
    favr = _clip(favr, 0.004, 0.5)
    ses = _clip(_num(game.get("avg_session_min"), 13.0), 1.0, 90.0)
    sp_f = math.log(favr / 0.05)
    sp_s = math.log(ses / 13.0)
    age = _num(game.get("days_since_release"), 30.0)

    # One-day spike: a jump of more than 4x in a single day off an
    # established baseline. Such games fall back to the baseline; only a
    # short decaying residue of the spike survives.
    jump = 1.0
    jump_at = None
    for i in range(1, n):
        if d[i - 1] >= 15.0 and d[i] > 0:
            step = d[i] / d[i - 1]
            if step > jump:
                jump = step
                jump_at = i
    spike = 0.0
    extra = 0.0
    seg = nz
    if jump > 4.0 and jump_at is not None and jump_at >= 3:
        pre = [(i, x) for i, x in nz if i < jump_at]
        if len(pre) >= 3:
            spike = 1.0
            seg = pre
            tail = [x for _, x in pre[-3:]]
            level0 = sum(tail) / len(tail)
            g = _clip(_slope(pre)[0], -0.05, 0.08)
            slope_all = g
            slope_recent = g
            extra = max(d[-1] - level0, 0.0) * 1.1

    if not spike:
        slope_all, intercept = _slope_w(nz)
        recent = [(i, x) for i, x in nz if i >= n - 7]
        slope_recent = _slope_w(recent)[0] if len(recent) >= 3 else slope_all
        if h >= 8:
            g_raw = 0.4 * slope_all + 0.6 * slope_recent
            if slope_recent < 0:
                g_raw = slope_recent * 0.8
            g = _clip(g_raw * h / (h + 2.5), -0.12, 0.30)
        elif h >= 6:
            g_raw = 0.4 * slope_all + 0.6 * slope_recent
            if slope_recent < 0:
                g_raw = slope_recent * 0.8
            g = _clip(g_raw * h / (h + 5.0), -0.12, 0.30)
        else:
            g = _clip(slope_all * h / (h + 5.0), -0.12, 0.30)
        if h == 1:
            level0 = nz[0][1]
        else:
            weights = (0.5, 0.3, 0.2)
            tail = [x for _, x in nz[-3:]][::-1]
            wsum = sum(weights[: len(tail)])
            recent_level = sum(w * x for w, x in zip(weights, tail)) / wsum
            fitted = math.exp(_clip(intercept + slope_all * n, -20.0, 20.0))
            fitted = _clip(fitted, 0.6 * recent_level, 1.7 * recent_level)
            level0 = 0.7 * fitted + 0.3 * recent_level

    ratio_grow = (visits + _grow30(level0, g) + extra) / 100000.0
    # Young games rarely hold their launch level for a full month.
    retention = 1.0 if h >= 12 else 0.5 + 0.5 * h / 12.0
    ratio_flat = (visits + 30.0 * level0 * retention + extra) / 100000.0
    log_grow = math.log(max(ratio_grow, 1e-6))
    log_flat = math.log(max(ratio_flat, 1e-6))
    decel = 1.0 if (slope_all > 0.05 and slope_recent < 0) else 0.0
    launch = 1.0 if h <= 5 else 0.0
    need_avg = max((100000.0 - visits) / 30.0, 1.0)
    cover = _clip(math.log(max(level0, 1.0) / need_avg), -4.0, 2.0)
    sustained = 1.0 if (h >= 10 and slope_recent > 0.05 and age <= 50) else 0.0
    fade_log = _clip(
        math.log(max(seg[-1][1], 1.0) / max(max(x for _, x in seg), 1.0)), -2.0, 0.0
    )

    # Shape of the log trajectory: curvature, fit noise, late acceleration.
    quad = 0.0
    resid = 0.0
    late_accel = 0.0
    slope_t = 0.0
    if len(seg) >= 4:
        ts = [p[0] - seg[0][0] for p in seg]
        ys = [math.log(p[1]) for p in seg]
        mt = sum(ts) / len(ts)
        my = sum(ys) / len(ys)
        s_tt = sum((t - mt) ** 2 for t in ts)
        if s_tt > 0:
            lin = sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / s_tt
            resid = math.sqrt(
                sum((y - (my + lin * (t - mt))) ** 2 for t, y in zip(ts, ys))
                / len(ts)
            )
            slope_t = _clip(lin * math.sqrt(s_tt) / max(resid, 0.04), -4.0, 8.0) / 3.0
            # Quadratic term from the normal equations on centred time.
            u = [t - mt for t in ts]
            s2 = sum(v * v for v in u)
            s3 = sum(v ** 3 for v in u)
            s4 = sum(v ** 4 for v in u)
            sy = sum(v * (y - my) for v, y in zip(u, ys))
            syy = sum(v * v * (y - my) for v, y in zip(u, ys))
            det = s2 * s4 - s3 * s3
            if abs(det) > 1e-9:
                quad = (s2 * syy - s3 * sy) / det
    if len(seg) >= 7:
        late = _slope_w(seg[-4:])[0]
        early = _slope_w(seg[-10:-4])[0] if len(seg) >= 10 else _slope_w(seg[:-4])[0]
        late_accel = _clip((late - early) * 5.0, -3.0, 3.0)

    head = [x for _, x in seg[:3]]
    startlev = sum(head) / len(head) if head else level0
    growth_mult = _clip(math.log(max(level0, 1.0) / max(startlev, 1.0)), -1.0, 3.0)
    early_slope = _slope_w(seg[:7])[0] if len(seg) >= 4 else slope_all
    episode_age = 0.0
    for i, x in seg:
        if x >= 2.0 * startlev:
            episode_age = _clip((n - 1 - i) / 7.0, 0.0, 2.0)
            break
    plateau_young = (
        1.0 if (age <= 14 and abs(slope_all) < 0.05 and level0 > 700) else 0.0
    )

    # Projection with growth persisting only as long as staying power,
    # youth and the week's drift support, then decaying to baseline.
    sp = _clip(0.85 * sp_f + 0.5 * sp_s, -1.3, 1.3)
    age_factor = 1.0 if age <= 50 else 0.45 if age <= 80 else 0.18
    week_factor = _clip(1.0 + drift * 14.0, 0.35, 1.35)
    dur = _clip((10.0 + 8.0 * sp) * age_factor * week_factor, 1.0, 30.0)
    baseline = min(startlev, level0) if h >= 6 else 0.4 * level0
    peak = level0 * math.exp(_clip(g * dur, -6.0, 9.0))
    proj_dur = 0.0
    for t in range(1, 31):
        if t <= dur:
            proj_dur += level0 * math.exp(_clip(g * t, -6.0, 9.0))
        else:
            proj_dur += baseline + (peak - baseline) * (0.72 ** (t - dur))
    log_dur = math.log(max((visits + proj_dur + extra) / 100000.0, 1e-6))

    return [
        log_grow,
        log_flat,
        slope_all * 5.0,
        sp_f,
        sp_s,
        1.0 if age <= 50 else 0.0,
        launch,
        spike,
        drift * 10.0,
        decel,
        1.0 if h <= 2 else 0.0,
        launch * log_grow,
        slope_recent * 5.0,
        cover,
        sustained * log_grow,
        _clip(math.log(max(age, 1.0) / 30.0), -2.0, 2.5),
        visits / 25000.0,
        _clip(quad * 50.0, -3.0, 3.0),
        _clip(resid * 2.0, 0.0, 3.0),
        _clip(math.log(max(jump, 1.0)), 0.0, 3.5),
        log_dur,
        growth_mult,
        late_accel,
        _clip(early_slope * 5.0, -2.0, 2.0),
        episode_age,
        plateau_young,
        launch * cover,
        _clip(sp_f * sp_s, -2.0, 2.0),
        min(sp_f, sp_s),
        _clip(_slope_w(seg[-4:])[0] * 5.0, -2.5, 2.5) if len(seg) >= 4 else 0.0,
        fade_log,
        min(n - 1 - max(seg, key=lambda p: p[1])[0], 7) / 7.0,
        slope_t,
        launch * fade_log,
        sustained * cover,
        1.0 if (launch and level0 > 1800) else 0.0,
    ]


# Ensemble of three logistic models (different L2 strengths) fitted on
# the twelve public practice snapshots; the probability is their mean.
_MODELS = [
    (
        [-0.0884, 0.1155, -0.3117, 0.6314, 0.1176, 0.3119, 0.9702, -3.0146,
         4.7677, -3.5002, 1.0573, 0.2472, -0.276, 0.8223, 0.8377, -0.0842,
         0.631, -0.1127, 0.9847, 0.4043, 0.0974, 0.1628, -1.4864, 0.6219,
         1.0897, 0.6931, -0.1115, -0.8363, 1.3744, 0.3836, 2.1948, 0.6917,
         0.5394, -2.5977, 0.8122, -1.7443],
        -3.4659,
    ),
    (
        [0.0096, 0.1868, -0.0852, 0.674, 0.2667, 0.2796, 0.8598, -1.5098,
         4.2456, -2.5948, 0.8602, 0.1098, -0.2922, 0.6603, 0.6586, -0.0861,
         0.408, -0.1366, 1.119, 0.0304, 0.1699, 0.2353, -1.2315, 0.4698,
         0.9689, 0.6637, -0.089, -0.649, 0.9707, 0.2953, 1.4183, 0.3587,
         0.4475, -1.6044, 0.7049, -1.5408],
        -3.1236,
    ),
    (
        [0.09, 0.2036, 0.0312, 0.5833, 0.3147, 0.223, 0.6181, -0.7332,
         3.2727, -1.6377, 0.6126, 0.0024, -0.1826, 0.4921, 0.5088, -0.0855,
         0.2129, -0.1626, 0.7714, -0.0752, 0.2444, 0.2456, -0.9182, 0.3257,
         0.7889, 0.651, -0.0698, -0.404, 0.6594, 0.2002, 0.7408, -0.0196,
         0.3077, -0.7531, 0.4721, -1.1871],
        -2.6833,
    ),
]


def _prob(feats):
    total = 0.0
    for weights, bias in _MODELS:
        z = bias + sum(w * x for w, x in zip(weights, feats))
        if z >= 0:
            total += 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            total += ez / (1.0 + ez)
    return total / len(_MODELS)


def _platform_drift(games):
    slopes = []
    for game in games:
        if _num(game.get("visits"), 0.0) < 25000:
            continue
        d = _daily(game)
        nz = [(i, x) for i, x in enumerate(d) if x > 0]
        if len(nz) >= 4:
            slopes.append(_slope(nz)[0])
    if len(slopes) < 3:
        return 0.0
    return _median(slopes)


_GAIN = [1.0 / math.log2(i + 2) for i in range(10)]
_IDEAL = [sum(_GAIN[:m]) for m in range(11)]
# Week kinds by platform drift centre, with their breakout-count ranges.
_KINDS = [(-0.023, (0, 0)), (-0.009, (2, 4)), (0.001, (4, 8)), (0.027, (11, 18))]


def _choose_length(scored, drift):
    """Pick the list length with the best simulated pass value.

    Each simulation draws a week kind from the drift, a breakout count
    from that kind's range, and a breakout set by probability-weighted
    sampling from the strongest candidates. A length earns the share of
    the 0.2/0.4/0.6 bars it passes, plus a small term for raw score.
    The fixed seed keeps the two graded runs byte-identical.
    """
    import random

    rng = random.Random(20261204)
    pool = scored[:40]
    kind_weights = [
        math.exp(-(((drift - centre) / 0.006) ** 2) / 2.0) for centre, _ in _KINDS
    ]
    weight_total = sum(kind_weights)
    values = [0.0] * 11
    for _ in range(700):
        u = rng.random() * weight_total
        count_range = _KINDS[-1][1]
        for (_, rng_range), wgt in zip(_KINDS, kind_weights):
            u -= wgt
            if u <= 0:
                count_range = rng_range
                break
        count = rng.randint(count_range[0], count_range[1]) if count_range[1] else 0
        inset = set()
        if count:
            keys = [
                (rng.random() ** (1.0 / max(p, 1e-6)), j)
                for j, (p, _) in enumerate(pool)
            ]
            keys.sort(reverse=True)
            inset = {j for _, j in keys[:count]}
        gain = 0.0
        for length in range(11):
            if length and (length - 1) in inset:
                gain += _GAIN[length - 1]
            if count == 0:
                score = 1.0 if length == 0 else 0.0
            elif length == 0:
                score = 0.0
            else:
                score = gain / _IDEAL[max(length, min(count, 10))]
            passed = (score >= 0.2) + (score >= 0.4) + (score >= 0.6)
            values[length] += passed / 3.0 + 0.05 * score
    best = 0
    for length in range(1, 11):
        if values[length] > values[best]:
            best = length
    return best


def predict(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = _platform_drift(games)
    scored = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if _num(game.get("visits"), 1e18) >= 25000:
            continue
        feats = _features(game, drift)
        if feats is None:
            continue
        scored.append((_prob(feats), gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    best_len = _choose_length(scored, drift)
    return [gid for _, gid in scored[:best_len]]


def _run_file(in_path, out_path):
    with open(in_path, "rb") as fh:
        raw = fh.read()
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        snapshot = json.loads(text)
    except ValueError:
        snapshot = {}
    ranked = predict(snapshot)
    payload = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)


def main(argv):
    if len(argv) >= 3:
        _run_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    inputs = [nm for nm in names if nm.endswith(".in")]
    if inputs:
        os.makedirs(out_dir, exist_ok=True)
    for nm in inputs:
        _run_file(os.path.join(in_dir, nm), os.path.join(out_dir, nm[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
