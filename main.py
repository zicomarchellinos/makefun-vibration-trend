#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one UTF-8 JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes one UTF-8 JSON line per case to MAKEFUN_OUTPUT_DIR (default
/output) with the same stem: {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3.13 standard library, deterministic,
no network, no randomness.

Method (all work in log10 amplitude, which makes multiplicative noise and
multi-order-of-magnitude levels comparable):
  1. Split off low inactive (floor) readings: the largest gap in the sorted
     log values, when it separates a low cluster from the rest.
  2. Apply the insufficient-data rules A (fewer than 15 active readings)
     and B (active span under 14 days).
  3. Drop isolated glitches (a reading far from both neighbouring medians)
     for shape fitting, but keep them for the rule counts/timestamps.
  4. Bin the de-glitched active readings into ~25-30 count-adaptive bins;
     each bin's value is its 75th percentile, which tracks the upper
     operating level when two levels alternate.
  5. Find the first sustained departure above a noise-adaptive baseline
     level; classify the post-departure shape as spike (recovery),
     sustained rise (keeps climbing) or step (new plateau); estimate the
     onset (back-extrapolation for rises, two-stage split for steps/spikes).
  6. Enforce the confirmed-change rules and rule C (tail-only departure
     with 2-5 elevated readings inside 7 days is insufficient data).
"""

import json
import math
import os
import statistics
import sys


def med(xs):
    return statistics.median(xs)


def quant(xs, q):
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    f = pos - lo
    return s[lo] * (1 - f) + s[hi] * f


def mad_sigma(vals):
    if len(vals) < 3:
        return 0.0
    m = med(vals)
    return 1.4826 * med([abs(x - m) for x in vals])


def deglitch(ta, ya):
    """Drop isolated glitches: a point far (>0.5 dex) from the medians of
    both its previous and its next neighbours."""
    kt, ky = [], []
    m = len(ya)
    for j in range(m):
        prev = ya[max(0, j - 3):j]
        nxt = ya[j + 1:j + 4]
        devs = []
        if prev:
            devs.append(abs(ya[j] - med(prev)))
        if nxt:
            devs.append(abs(ya[j] - med(nxt)))
        if devs and min(devs) > 0.5:
            continue
        kt.append(ta[j])
        ky.append(ya[j])
    return kt, ky


def count_bins(kt, ky):
    """Adaptive bins by count (~25 bins). Value = 75th percentile (upper
    operating mode); time = median time of the bin."""
    m = len(ky)
    g = max(5, m // 25)
    bt, bq = [], []
    i = 0
    while i < m:
        j = min(m, i + g)
        bt.append(med(kt[i:j]))
        bq.append(quant(ky[i:j], 0.75))
        i = j
    return bt, bq


def refine_onset_split(kt, ky, t_dep, bt=None, bq=None):
    """Two-stage onset refinement for a step/spike.
    Stage 1: best two-mean split of the binned upper series around t_dep.
    Stage 2: best two-mean split of raw de-glitched points near that bin.
    If no clear level change is inside stage 2 (transition hidden in a
    gap), return the midpoint of the largest time gap in the window."""
    if bt is not None and bq is not None and len(bt) >= 6:
        idx = [j for j in range(len(bt)) if t_dep - 25 <= bt[j] <= t_dep + 15]
        if len(idx) >= 4:
            ys = [bq[j] for j in idx]
            py = [0.0]
            py2 = [0.0]
            for x in ys:
                py.append(py[-1] + x)
                py2.append(py2[-1] + x * x)

            def sse(a, b):
                c = b - a
                if c <= 0:
                    return 0.0
                s = py[b] - py[a]
                s2 = py2[b] - py2[a]
                return s2 - s * s / c

            best, bk = 1e18, -1
            for k in range(2, len(ys) - 1):
                c = sse(0, k) + sse(k, len(ys))
                if c < best:
                    best, bk = c, k
            if bk > 0:
                t_bin = bt[idx[bk]]
                return _raw_split(kt, ky, t_bin - 10, t_bin + 10, t_dep)
    return _raw_split(kt, ky, t_dep - 25, t_dep + 15, t_dep)


def _raw_split(kt, ky, lo, hi, fallback):
    idx = [i for i, x in enumerate(kt) if lo <= x <= hi]
    if len(idx) < 4:
        return fallback
    ys = [ky[i] for i in idx]
    ts = [kt[i] for i in idx]
    py = [0.0]
    py2 = [0.0]
    for x in ys:
        py.append(py[-1] + x)
        py2.append(py2[-1] + x * x)

    def sse(a, b):
        c = b - a
        if c <= 0:
            return 0.0
        s = py[b] - py[a]
        s2 = py2[b] - py2[a]
        return s2 - s * s / c

    best, bk = 1e18, -1
    for k in range(2, len(ys) - 1):
        c = sse(0, k) + sse(k, len(ys))
        if c < best:
            best, bk = c, k
    if bk < 0:
        return fallback
    left_m = sum(ys[:bk]) / bk
    right_m = sum(ys[bk:]) / (len(ys) - bk)
    if abs(right_m - left_m) < 0.05:
        # no clear transition in window: use the largest time gap
        gaps = [(ts[i + 1] - ts[i], i) for i in range(len(ts) - 1)]
        g, gi = max(gaps)
        if g > 3:
            return (ts[gi] + ts[gi + 1]) / 2.0
        return fallback
    return (ts[bk - 1] + ts[bk]) / 2.0


def refine_onset_rise(kt, ky, L0h, Lpeak, t_dep):
    """Onset of a rise by back-extrapolation: fit a line to the band of
    points between 25% and 75% of the total rise (restricted to near the
    departure so a saturating tail cannot drag the slope) and extrapolate
    it back to the baseline level. A back-extrapolation landing before the
    pre-onset window can hold is pathological: fall back to the first time
    the 5-point rolling median exceeds a quarter of the rise."""
    d = max(Lpeak - L0h, 1e-9)
    lo_y, hi_y = L0h + 0.25 * d, L0h + 0.75 * d
    pts = [(kt[i], ky[i]) for i in range(len(ky))
           if lo_y <= ky[i] <= hi_y and kt[i] <= t_dep + 10]
    if len(pts) >= 5:
        mt = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        sxx = sum((p[0] - mt) ** 2 for p in pts)
        sxy = sum((p[0] - mt) * (p[1] - my) for p in pts)
        if sxx > 0:
            b = sxy / sxx
            if b > 0:
                a = my - b * mt
                on = (L0h - a) / b
                if kt[0] + 10 <= on <= t_dep + 2:
                    return on
    # fallback: first time the 5-point rolling median exceeds L0h + 0.25*d
    for i in range(len(ky)):
        w = ky[max(0, i - 2):i + 3]
        if med(w) > L0h + 0.25 * d:
            return kt[i]
    return t_dep


def classify(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]

    # ---- floor split: largest usable gap in sorted log values ----
    ys = sorted(y)
    cands = []
    for k in range(n - 1):
        g = ys[k + 1] - ys[k]
        lo_n = k + 1
        hi_n = n - lo_n
        if g >= 0.55 and lo_n >= 3 and hi_n >= 3:
            lo_med = 10 ** med(ys[:lo_n])
            cands.append((g, k, lo_med))
    floor_thr = None
    if cands:
        # a sensor floor is a very low cluster: prefer the lowest such gap
        floorish = [c for c in cands if c[2] < 0.2]
        if floorish:
            g, bk, _ = min(floorish, key=lambda c: c[2])
        else:
            g, bk, _ = max(cands, key=lambda c: c[0])
        # A low cluster that is one clean block at the start with no
        # return to it afterwards may be a pre-change baseline, not a
        # floor: only split such a block when its level is floor-like in
        # absolute terms. A low cluster interleaved with, or bracketed by,
        # high readings (a floor block mid-series, or scattered inactive
        # readings) is a floor regardless of its level.
        thr_c = (ys[bk] + ys[bk + 1]) / 2.0
        trans = 0
        prev_low = y[0] <= thr_c
        for yy in y[1:]:
            low = yy <= thr_c
            if low != prev_low:
                trans += 1
            prev_low = low
        lo_med = 10 ** med(ys[:bk + 1])
        if (lo_med < 0.2 or trans >= 2) and (bk + 1 <= int(0.7 * n)
                                             or g >= 0.8):
            floor_thr = thr_c
    act = [i for i in range(n) if floor_thr is None or y[i] > floor_thr]
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]

    # ---- rules A / B (active = floor excluded, glitches counted) ----
    if len(act) < 15:
        return ("insufficient_data", None)
    if ta[-1] - ta[0] < 14:
        return ("insufficient_data", None)

    kt, ky = deglitch(ta, ya)
    if len(kt) < 15:
        kt, ky = ta, ya
    bt, bq = count_bins(kt, ky)
    mb = len(bq)
    if mb < 4:
        return ("no_change", None)
    diffs = [bq[i + 1] - bq[i] for i in range(mb - 1)]
    adiffs = sorted(abs(d) for d in diffs)
    sig = max(0.003, quant(adiffs, 0.25) / 0.45) if adiffs else 0.01
    half = max(3, mb // 2)
    L0h = quant(bq[:half], 0.65)
    thr = max(0.025, 2.5 * sig)
    t_first = kt[0]

    # ---- departure scan: first sustained exceedance, >=10 d in ----
    dep = -1
    for j in range(mb):
        if bt[j] - t_first < 10:
            continue
        if bq[j] <= L0h + thr:
            continue
        nxt = bq[j + 1:j + 5]
        above_half = sum(1 for x in nxt if x > L0h + thr / 2)
        above_full = sum(1 for x in nxt if x > L0h + thr)
        two_bin = len(nxt) >= 1 and med(bq[j:j + 2]) > L0h + thr
        if two_bin or (len(nxt) >= 2 and above_half >= 2 and above_full >= 1):
            dep = j
            break

    def span_of(xs):
        return (max(xs) - min(xs)) if xs else 0.0

    def confirm(onset):
        pre = [x for x in ta if x < onset]
        post_act = [x for x in ta if x >= onset]
        if len(post_act) <= 1:
            return "no_change"
        if (len(pre) < 6 or span_of(pre) < 10
                or len(post_act) < 7 or span_of(post_act) < 14):
            return "insufficient_data"
        return None

    if dep >= 0:
        post = bq[dep:]
        Lp = quant(post, 0.90)
        Lend = med(bq[-max(3, mb // 5):])
        t_on = bt[dep]
        t_end = bt[-1]
        pspan = max(t_end - t_on, 1e-9)
        f3 = [bq[k] for k in range(dep, mb) if bt[k] - t_on <= pspan / 3]
        l3 = [bq[k] for k in range(dep, mb) if bt[k] - t_on >= 2 * pspan / 3]
        Lmid = med(f3) if f3 else med(post)
        Llate = med(l3) if l3 else Lend
        elev = [kj for kj in range(len(ky))
                if kt[kj] >= bt[dep] and ky[kj] > L0h + thr]
        elev_t = [kt[kj] for kj in elev]
        # a very short elevation that decays is a restart transient/glitch
        if len(elev) <= 3:
            return ("no_change", None)
        if elev_t and (elev_t[-1] - elev_t[0]) < 2:
            return ("no_change", None)
        # negligible drift is not a change
        if (Lend - L0h) < 0.05 and (Lp - L0h) < 0.08:
            return ("no_change", None)
        # ---- shape -> label ----
        label = None
        if (Lp - L0h) > 0.03 and (Lp - Lend) / (Lp - L0h) > 0.4:
            label = "spike_recovery"
        elif (Llate - Lmid) > max(0.06, 4 * sig):
            label = "sustained_rise"
        else:
            target = L0h + 0.9 * (Lend - L0h)
            t90 = None
            for j in range(dep, mb):
                if med(bq[j:j + 2]) >= target:
                    t90 = bt[j]
                    break
            if t90 is not None and (t90 - t_on) > 0.35 * pspan:
                label = "sustained_rise"
            else:
                label = "step_stable"
        # ---- onset by label ----
        if label == "sustained_rise":
            onset = refine_onset_rise(kt, ky, L0h, Lp, bt[dep])
        else:
            onset = refine_onset_split(kt, ky, bt[dep], bt, bq)
        # ---- rule C: tail-only departure, 2-5 elevated readings ----
        if 2 <= len(elev) <= 5:
            pre_dep = [x for x in ta if x < elev_t[0]]
            t_last_pre = pre_dep[-1] if pre_dep else ta[0]
            midp = (t_last_pre + elev_t[0]) / 2.0
            if ta[-1] - midp < 7:
                return ("insufficient_data", None)
        r = confirm(onset)
        if r:
            return (r, None)
        return (label, onset)

    # ---- fallbacks: a significant step / linear rise the bin scan missed ----
    py = [0.0]
    py2 = [0.0]
    for x in bq:
        py.append(py[-1] + x)
        py2.append(py2[-1] + x * x)

    def sse(a, b):
        c = b - a
        if c <= 0:
            return 0.0
        s = py[b] - py[a]
        s2 = py2[b] - py2[a]
        return s2 - s * s / c

    sse_const = sse(0, mb)
    best_step, best_k, best_d = 1e18, -1, 0.0
    for k in range(3, mb - 2):
        c = sse(0, k) + sse(k, mb)
        if c < best_step:
            best_step, best_k = c, k
            best_d = (py[mb] - py[k]) / (mb - k) - py[k] / k
    mt = sum(bt) / mb
    my = sum(bq) / mb
    sxx = sum((x - mt) ** 2 for x in bt)
    sxy = sum((bt[i] - mt) * (bq[i] - my) for i in range(mb))
    slope = sxy / sxx if sxx > 0 else 0.0
    sse_lin = sum((bq[i] - (my + slope * (bt[i] - mt))) ** 2
                  for i in range(mb))
    dlin = slope * (bt[-1] - bt[0])
    Lend = med(bq[-max(3, mb // 5):])
    if (best_k > 0 and abs(best_d) > 0.04
            and best_step < 0.7 * sse_lin and best_step < 0.7 * sse_const):
        z = abs(best_d) / (sig * math.sqrt(1.0 / best_k + 1.0 / (mb - best_k)))
        if z > 8:
            onset = refine_onset_split(kt, ky, bt[best_k], bt, bq)
            post = bq[best_k:]
            Lp = quant(post, 0.90)
            if (Lp - L0h) > 0.03 and (Lp - Lend) / max(Lp - L0h, 1e-9) > 0.4:
                label = "spike_recovery"
            else:
                label = "step_stable"
            r = confirm(onset)
            if r:
                return (r, None)
            return (label, onset)
    if dlin > 0.10 and sse_lin < 0.8 * sse_const:
        z = abs(slope) / (sig / math.sqrt(sxx)) if sxx > 0 else 0
        if z > 8:
            onset = refine_onset_rise(kt, ky, L0h, quant(bq, 0.90), bt[-1])
            r = confirm(onset)
            if r:
                return (r, None)
            return ("sustained_rise", onset)
    return ("no_change", None)


def run_case(data):
    """Classify one parsed input object; never raise on odd inputs."""
    try:
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
    except Exception:
        return {"label": "insufficient_data", "onset_time": None}
    if len(t) != len(v) or len(t) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    if any(not math.isfinite(x) for x in t + v):
        return {"label": "insufficient_data", "onset_time": None}
    if any(vv <= 0 for vv in v):
        return {"label": "insufficient_data", "onset_time": None}
    try:
        label, onset = classify(t, v)
    except Exception:
        # never crash a case: fall back to the plain rules
        if len(t) < 15 or t[-1] - t[0] < 14:
            return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[0]
        onset = min(max(float(onset), t[0]), t[-1])
        return {"label": label, "onset_time": round(onset, 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.loads(f.read())
        except Exception:
            data = None
        if data is None:
            result = {"label": "insufficient_data", "onset_time": None}
        else:
            result = run_case(data)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
