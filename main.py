#!/usr/bin/env python3
"""Undervisited Radar entry: rank Roblox games most likely to break out.

Reads each snapshot in /input/<id>.in and writes /output/<id>.out with a
ranked list of at most 10 eligible game ids (visits < 25,000).

Model: per-game breakout probability from a ridge regression on log 30-day
visit gain (fitted on the kit's 12 labelled practice snapshots), converted
with a normal CDF against the gain needed to reach 100,000 visits. List
length is chosen by exact expected-points maximisation over the breakout
distribution (Poisson-binomial), with a platform-drift gate for weeks where
nothing broke out.
"""
import json
import math
import os
import sys

DISC = [1.0 / math.log2(i + 1) for i in range(1, 11)]
S = [0.0]
for _v in DISC:
    S.append(S[-1] + _v)

def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (os.environ.get("MAKEFUN_BOT_DIR"), here, "/bot", "."):
        if not base:
            continue
        path = os.path.join(base, "weights.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError("weights.json not found")


WEIGHTS = _load_weights()


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def snapshot_drift(games):
    drifts = []
    for g in games:
        if g["visits"] >= 25000:
            d = g["daily_visits"]
            drifts.append((sum(d[-7:]) + 7) / (sum(d[:7]) + 7))
    drifts.sort()
    return drifts[len(drifts) // 2] if drifts else 1.0


def pct_fn(vals):
    sv = sorted(vals)
    return lambda v: sum(1 for x in sv if x < v) / max(1, len(sv))


def game_features(g, drift, ctx):
    d = [float(v) for v in g["daily_visits"]] or [0.0]
    n = len(d)
    first_nz = next((i for i, v in enumerate(d) if v > 0), n)
    hist = d[first_nz:] if first_nz < n else d
    hn = len(hist)
    last1 = d[-1]
    last3 = sum(d[-3:]) / 3
    last7 = sum(d[-7:]) / 7
    total14 = sum(d)
    xs = list(range(hn))
    ys = [math.log(v + 1) for v in hist]
    slope_all = ols_slope(xs, ys)
    slope7 = ols_slope(xs[-7:], ys[-7:]) if hn >= 4 else slope_all
    slope_first = ols_slope(xs[:7], ys[:7]) if hn >= 8 else slope_all
    if hn >= 2:
        mx = sum(xs) / hn
        my = sum(ys) / hn
        level_log = my + slope_all * (hn - 1 - mx)
        fitted = [my + slope_all * (x - mx) for x in xs]
        ss_res = sum((y - f) ** 2 for y, f in zip(ys, fitted))
        ss_tot = sum((y - my) ** 2 for y in ys)
        trend_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        trend_resid = math.sqrt(ss_res / hn)
    else:
        level_log = math.log(last1 + 1)
        trend_r2, trend_resid = 0.0, 0.0
    slope5 = ols_slope(xs[-5:], ys[-5:]) if hn >= 3 else slope_all
    slope_mid = ols_slope(xs[-10:-5], ys[-10:-5]) if hn >= 8 else slope_all
    var7 = sum((v - last7) ** 2 for v in d[-7:]) / 7
    cv7 = math.sqrt(var7) / (last7 + 1)
    fav_ratio = g["favorites"] / max(1, g["visits"])
    need_gain = 100000 - g["visits"]

    def proj(slp, H):
        s = 0.0
        for t in range(1, 31):
            s += math.exp(level_log + slp * min(t, H)) - 1
        return s

    argmax_d = max(range(n), key=lambda i: d[i])
    run = 0
    for i in range(n - 1, 0, -1):
        if d[i] > d[i - 1]:
            run += 1
        else:
            break
    f = {
        "log_visits": math.log(g["visits"] + 1),
        "log_last7": math.log(last7 + 1),
        "log_last3": math.log(last3 + 1),
        "log_last1": math.log(last1 + 1),
        "level_log": level_log,
        "slope_all": slope_all,
        "slope7": slope7,
        "accel": slope7 - slope_first,
        "g_7v7": math.log((sum(d[-7:]) + 7) / (sum(d[:7]) + 7)),
        "g_3v4": math.log((sum(d[-3:]) + 3) / (sum(d[-7:-3]) + 4)),
        "spike_share": (max(d) / total14) if total14 else 0.0,
        "last_share7": (last1 / sum(d[-7:])) if sum(d[-7:]) else 0.0,
        "up_share": sum(1 for i in range(1, n) if d[i] > d[i - 1]) / max(1, n - 1),
        "cv7": cv7,
        "fav_ratio": fav_ratio,
        "log_fav_ratio": math.log(fav_ratio + 0.001),
        "session": g["avg_session_min"],
        "log_age": math.log(max(1, g["days_since_release"])),
        "hist_days": float(hn),
        "young": 1.0 if g["days_since_release"] < 14 else 0.0,
        "need_log": math.log(need_gain),
        "headroom": math.log(last7 + 1) - math.log(need_gain / 30),
        "proj_gap": math.log(g["visits"] + last7 * 30 + 1) - math.log(100000),
        "drift": drift,
        "slope7_x_fav": slope7 * fav_ratio * 10,
        "slope7_x_sess": slope7 * g["avg_session_min"] / 10,
        "slope_all_x_fav": slope_all * fav_ratio * 10,
        "drift_x_slope7": drift * slope7,
        "trend_r2": trend_r2,
        "trend_resid": trend_resid,
        "slope5": slope5,
        "slope_mid": slope_mid,
        "slope5_minus_mid": slope5 - slope_mid,
        "slope_x_r2": slope_all * trend_r2,
        "slope7_x_r2": slope7 * trend_r2,
        "days_since_peak": float(n - 1 - argmax_d),
        "end_up_run": float(run),
        "last3_share7": (sum(d[-3:]) / sum(d[-7:])) if sum(d[-7:]) else 0.0,
        "fav_pct": ctx["fav_pct"](fav_ratio),
        "sess_pct": ctx["sess_pct"](g["avg_session_min"]),
        "visits_pct": ctx["visits_pct"](g["visits"]),
        "last7_pct": ctx["last7_pct"](last7),
    }
    for H in (5, 10, 20, 30):
        f[f"proj_ratio_{H}"] = math.log((g["visits"] + proj(slope_all, H) + 1) / 100000)
    f["proj_ratio_s7_10"] = math.log((g["visits"] + proj(slope7, 10) + 1) / 100000)
    f["proj_ratio_s7_20"] = math.log((g["visits"] + proj(slope7, 20) + 1) / 100000)
    last4 = sum(d[-4:]) / 4
    lifetime_rate = g["visits"] / max(1, g["days_since_release"])
    f["slope4"] = ols_slope(xs[-4:], ys[-4:]) if hn >= 3 else slope_all
    f["log_last4"] = math.log(last4 + 1)
    f["last4_over_last7"] = (last4 + 1) / (last7 + 1)
    f["fav_x_sess"] = fav_ratio * g["avg_session_min"]
    f["log_lifetime_rate"] = math.log(lifetime_rate + 1)
    f["last7_over_lifetime"] = (last7 + 1) / (lifetime_rate + 1)
    f["zero_days_7"] = float(sum(1 for v in d[-7:] if v == 0))
    f["recent_spike"] = max(d[-3:]) / (last7 + 1)
    f["floor7"] = min(d[-7:]) / (last7 + 1)
    f["slope_x_drift"] = slope_all * drift
    f["headroom_x_drift"] = f["headroom"] * drift
    f["proj10_x_drift"] = f["proj_ratio_10"] * drift
    return f


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def ridge_mu(feats):
    m = WEIGHTS["ridge"]
    s = m["ym"]
    for name, mu, sd, w in zip(m["feats"], m["mu"], m["sd"], m["w"]):
        s += w * (feats[name] - mu) / sd
    return s


def gbm_mu(m, feats):
    xs = [(feats[name] - mu) / sd for name, mu, sd in zip(m["feats"], m["mu"], m["sd"])]
    total = m["base"]
    for tree in m["trees"]:
        node = tree
        while "f" in node:
            node = node["l"] if xs[node["f"]] <= node["t"] else node["r"]
        total += m["lr"] * node["v"]
    return total


def breakout_p(g, feats):
    need = math.log(100000 - g["visits"])
    ps = [phi((ridge_mu(feats) - need) / WEIGHTS["ridge"]["sigma"])]
    for m in WEIGHTS.get("gbms", []):
        ps.append(phi((gbm_mu(m, feats) - need) / m["sigma"]))
    p = sum(ps) / len(ps)
    return min(max(p, 1e-6), 1 - 1e-6)


def poisson_binomial(ps, cap=40):
    dist = [1.0] + [0.0] * cap
    for p in ps:
        nd = [0.0] * (cap + 1)
        for k in range(cap + 1):
            nd[k] += dist[k] * (1 - p)
            nd[min(k + 1, cap)] += dist[k] * p
        dist = nd
    return dist


def expected_points(p_sorted, L):
    picks = p_sorted[:L]
    out_dist = poisson_binomial(p_sorted[L:])
    total = 0.0
    for mask in range(1 << L):
        prob = 1.0
        num = 0.0
        hits_in = 0
        for i in range(L):
            if mask & (1 << i):
                prob *= picks[i]
                num += DISC[i]
                hits_in += 1
            else:
                prob *= (1 - picks[i])
        if prob == 0.0:
            continue
        for k, pk in enumerate(out_dist):
            if pk == 0.0:
                continue
            T = hits_in + k
            w = prob * pk
            if T == 0:
                total += w * (5.0 if L == 0 else 0.0)
            else:
                score = num / S[max(L, min(T, 10))]
                total += w * 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))
    return total


def choose_picks(games):
    drift = snapshot_drift(games)
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    gate = WEIGHTS.get("drift_gate")
    if gate is not None and drift < gate:
        return []
    ctx = {
        "fav_pct": pct_fn([g["favorites"] / max(1, g["visits"]) for g in elig]),
        "sess_pct": pct_fn([g["avg_session_min"] for g in elig]),
        "visits_pct": pct_fn([g["visits"] for g in elig]),
        "last7_pct": pct_fn([sum(g["daily_visits"][-7:]) / 7 for g in elig]),
    }
    scored = []
    for g in elig:
        f = game_features(g, drift, ctx)
        scored.append((breakout_p(g, f), g["id"]))
    soft = WEIGHTS.get("soft_gate")
    if soft:
        w = min(1.0, max(0.05, (drift - soft[0]) / soft[1]))
        scored = [(p * w, i) for p, i in scored]
    scored.sort(key=lambda t: (-t[0], t[1]))
    p_sorted = [p for p, _ in scored]
    ids = [i for _, i in scored]
    best_L, best_val = 0, -1.0
    for L in range(0, min(10, len(p_sorted)) + 1):
        v = expected_points(p_sorted, L)
        if v > best_val + 1e-12:
            best_val, best_L = v, L
    return ids[:best_L]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = choose_picks(snap["games"])
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
