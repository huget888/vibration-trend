"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only.

Method: inactive floor readings are cut off at the largest log-value gap;
rules A/B (too few active readings, too short an active span) give
insufficient_data. The active level is tracked with a rolling upper
quantile (robust to floor readings, glitches and recurring levels), then
four robust models (flat / step / rise / spike) are compared by L1 loss in
log space; a change is accepted only when it is significant and confirmed
(enough readings on both sides of onset). A tail-only departure with 2-5
elevated readings is rule C -> insufficient_data. Otherwise no_change.
"""
import bisect
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(a):
    s = sorted(a)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def q75(a):
    s = sorted(a)
    return s[min(len(s) - 1, int(0.75 * len(s)))]


def l1(a, c):
    return sum(abs(x - c) for x in a)


def wmed(pairs):
    pairs = sorted(pairs)
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= 0.5 * tot:
            return v
    return pairs[-1][0]


def active_points(t, v):
    """(times, log-values, raw values) of active readings: cut below the
    largest log gap."""
    lv = [math.log(x) for x in v]
    s = sorted(lv)
    best, bi = 0.0, -1
    for i in range(len(s) - 1):
        g = s[i + 1] - s[i]
        if g > best:
            best, bi = g, i
    cut = None
    if best >= 1.0:
        cut = 0.5 * (s[bi] + s[bi + 1])
        # The cut separates a low cluster from a high one. When the
        # clusters' medians are far apart (>6x) the low side is floor,
        # whatever its shape. When they are close, a low side that is one
        # block at one end and a high side that is the other block may be
        # a genuine pre-step baseline, not floor: keep everything and let
        # the shape decide. An interleaved low side is floor too.
        lo_vals = [y for y in lv if y < cut]
        hi_vals = [y for y in lv if y >= cut]
        ratio = med(hi_vals) - med(lo_vals)
        if ratio <= math.log(6):
            low = [i for i, y in enumerate(lv) if y < cut]
            high = [i for i, y in enumerate(lv) if y >= cut]
            if low and high and (max(low) < min(high)
                                 or max(high) < min(low)):
                cut = None
    pts = [(ti, yi, vi) for ti, yi, vi in zip(t, lv, v)
           if cut is None or yi >= cut]
    return pts, cut


def smooth(pts, w=9):
    """Rolling upper quantile of log-values; one smoothed level per reading.
    A window of 5 keeps a multi-reading spike visible while ignoring
    isolated glitches and the low recurring level."""
    ys = [p[1] for p in pts]
    n = len(ys)
    h = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append((pts[i][0], q75(ys[lo:hi])))
    return out


def binned(sm, nb=60):
    """Time bins of the smoothed series; each bin -> (median time, median)."""
    if not sm:
        return [], []
    t0, t1 = sm[0][0], sm[-1][0]
    span = max(t1 - t0, 1e-9)
    n = min(nb, max(1, len(sm)))
    bins = [[] for _ in range(n)]
    for ti, yi in sm:
        k = min(n - 1, int((ti - t0) / span * n))
        bins[k].append(yi)
    bt, by = [], []
    for k, b in enumerate(bins):
        if not b:
            continue
        bt.append(t0 + (k + 0.5) / n * span)
        by.append(med(b))
    return bt, by


def seg_loss(y, lo, hi):
    seg = y[lo:hi]
    if not seg:
        return 0.0, 0.0
    c = med(seg)
    return l1(seg, c), c


def rise_fit_at(ts, ys, j, shape):
    """Flat before j, then c1 + b*d after j; d = dt (lin) or sqrt(dt).
    Returns (loss, c1, b) in the space of ys, or None."""
    c1 = med(ys[:j])
    ratios = []
    for x, y in zip(ts[j:], ys[j:]):
        dt = x - ts[j]
        if dt <= 0:
            continue
        d = dt if shape == "lin" else math.sqrt(dt)
        if y > c1:
            ratios.append(((y - c1) / d, d))
    if not ratios:
        return None
    b = wmed(ratios)
    if b <= 0:
        return None
    loss = l1(ys[:j], c1)
    for x, y in zip(ts[j:], ys[j:]):
        dt = x - ts[j]
        d = dt if shape == "lin" else math.sqrt(dt)
        loss += abs(y - (c1 + b * d))
    return loss, c1, b


def rise_log_loss(bt, by, k, shape, space):
    """Log-space L1 loss of a rise fit whose line is fitted in `space`."""
    if space == "log":
        r = rise_fit_at(bt, by, k, shape)
        return None if r is None else r[0]
    yv = [math.exp(y) for y in by]
    r = rise_fit_at(bt, yv, k, shape)
    if r is None:
        return None
    _loss, c1, b = r
    loss = 0.0
    for i, (x, y) in enumerate(zip(bt, by)):
        if i < k:
            fit = c1
        else:
            dt = x - bt[k]
            d = dt if shape == "lin" else math.sqrt(dt)
            fit = c1 + b * d
        if fit <= 0:
            return None
        loss += abs(y - math.log(fit))
    return loss


def fit_models(bt, by):
    """Best flat/step/rise/spike fits on the binned series (log space)."""
    m = len(by)
    c0 = med(by)
    l0 = l1(by, c0)
    out = {"m": m, "l0": l0, "c0": c0}
    if m < 6:
        return out
    best = (1e18, -1, 0.0, 0.0)
    for k in range(2, m - 1):
        a, c1 = seg_loss(by, 0, k)
        b, c2 = seg_loss(by, k, m)
        if a + b < best[0]:
            best = (a + b, k, c1, c2)
    out["step"] = best
    best = (1e18, -1, None, None)
    for k in range(2, m - 2):
        for shape, space in (("lin", "log"), ("lin", "value"),
                             ("sqrt", "value")):
            loss = rise_log_loss(bt, by, k, shape, space)
            if loss is not None and loss < best[0]:
                best = (loss, k, shape, space)
    out["rise"] = best
    best = (1e18, -1, -1, 0.0, 0.0, 0.0)
    for k1 in range(2, m - 3):
        a0, c1 = seg_loss(by, 0, k1)
        for k2 in range(k1 + 2, m - 1):
            a, c2 = seg_loss(by, k1, k2)
            b, c3 = seg_loss(by, k2, m)
            if c2 <= c1 or c2 <= c3:
                continue
            loss = a0 + a + b
            if loss < best[0]:
                best = (loss, k1, k2, c1, c2, c3)
    out["spike"] = best
    return out


def thin_for_refine(pts, t_guess, cap=600):
    """Thin a long active series for the refine scan, keeping every reading
    near the guessed change so the onset stays exact."""
    n = len(pts)
    if n <= cap:
        return pts
    s = (n + cap - 1) // cap
    keep = [pts[i] for i in range(0, n, s)]
    near = [p for p in pts if abs(p[0] - t_guess) <= 5.0]
    merged = sorted(set(keep) | set(near))
    return merged


def refine_step(pts, t_guess):
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(pts)
    j0 = bisect.bisect_left(ts, t_guess)
    best = (1e18, j0)
    for j in range(max(1, j0 - 8), min(n - 1, j0 + 8) + 1):
        a, _ = seg_loss(ys, 0, j)
        b, _ = seg_loss(ys, j, n)
        if a + b < best[0]:
            best = (a + b, j)
    j = best[1]
    return 0.5 * (ts[j - 1] + ts[j]) if 0 < j < n else t_guess


def refine_rise(pts, t_guess, shape, space):
    """Best flat-then-curve split near t_guess, in the winning shape/space."""
    ts = [p[0] for p in pts]
    ys = [p[1] if space == "log" else p[2] for p in pts]
    n = len(pts)
    j0 = bisect.bisect_left(ts, t_guess)
    best = (1e18, j0)
    for j in range(max(1, j0 - 25), min(n - 2, j0 + 25) + 1):
        r = rise_fit_at(ts, ys, j, shape)
        if r is not None and r[0] < best[0]:
            best = (r[0], j)
    j = best[1]
    return 0.5 * (ts[j - 1] + ts[j]) if 0 < j < n else t_guess


def refine_spike(pts, t_guess, t_end, c1, c2):
    """Onset = first reading that clearly departs toward the spike level.

    A three-median scan is biased by baseline wander before the spike, so
    instead take the first reading above the midpoint between the pre-spike
    and spike levels, with the next readings staying elevated.
    """
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(pts)
    thr_hi = c1 + 0.5 * (c2 - c1)
    thr_lo = c1 + 0.3 * (c2 - c1)
    start = bisect.bisect_left(ts, t_guess - 10.0)
    for j in range(max(1, start), n - 2):
        if ts[j] > t_end:
            break
        if ys[j] > thr_hi and med(ys[j:j + 3]) > thr_lo:
            return 0.5 * (ts[j - 1] + ts[j])
    return t_guess


def rule_c(pts):
    """Rule C: a clear upward departure only at the very end, 2-5 elevated
    active readings, inside 7 days. Not a lone glitch, not a return to an
    earlier high regime."""
    n = len(pts)
    if n < 20:
        return False
    base = pts[:max(10, int(0.8 * n))]
    c = med([p[1] for p in base])
    # earlier sustained levels, to spot a return to an earlier high regime
    early = [med([p[1] for p in base[i:i + 8]])
             for i in range(0, max(1, len(base) - 7))]
    for k in range(2, 6):
        tail = pts[n - k:]
        pre = pts[n - k - 1]
        if not all(p[1] > c + 0.35 for p in tail):
            continue
        mid = 0.5 * (pre[0] + tail[0][0])
        if pts[-1][0] - mid >= 7:
            continue
        tl = med([p[1] for p in tail])
        if any(abs(e - tl) < 0.2 for e in early):
            continue
        return True
    return False


def classify(t, v, debug=False):
    pts, cut = active_points(t, v)
    n = len(pts)
    info = {"cut": cut, "n_active": n}
    if n < 15:
        info["why"] = "rule A: <15 active"
        return "insufficient_data", None, info
    span = pts[-1][0] - pts[0][0]
    if span < 14:
        info["why"] = "rule B: active span <14d"
        return "insufficient_data", None, info
    bt, by = binned(smooth(pts))
    f = fit_models(bt, by)
    info["fit"] = f
    m = f["m"]
    if m < 6:
        return "no_change", None, info
    diffs = [abs(by[i + 1] - by[i]) for i in range(m - 1)]
    noise = med(diffs) if diffs else 0.0
    res = sorted(abs(y - f["c0"]) for y in by)
    l0_trim = sum(res[:max(1, int(0.9 * len(res)))])
    bar = max(0.6, 0.18 * l0_trim, 6.0 * noise)
    info["noise"] = noise
    info["bar"] = bar
    l0 = f["l0"]
    cands = []
    s_loss, s_k, s_c1, s_c2 = f["step"]
    if s_k > 0 and l0 - s_loss > bar and s_c2 > s_c1 and s_c2 - s_c1 > 0.12:
        cands.append(("step_stable", s_loss, s_k, None, None))
    r_loss, r_k, r_shape, r_space = f["rise"]
    if r_k > 0 and l0 - r_loss > bar:
        cands.append(("sustained_rise", r_loss + 0.15 * bar, r_k,
                      r_shape, r_space))
    p_loss, p_k1, p_k2, p_c1, p_c2, p_c3 = f["spike"]
    if (p_k1 > 0 and l0 - p_loss > bar
            and p_c2 - p_c1 > 0.25 and p_c2 - p_c3 > 0.25
            and abs(p_c3 - p_c1) < abs(p_c3 - p_c2)):
        cands.append(("spike_recovery", p_loss + 0.3 * bar, p_k1,
                      p_k2, None))
    if not cands:
        if rule_c(pts):
            info["why"] = "rule C: tail-only departure"
            return "insufficient_data", None, info
        return "no_change", None, info
    cands.sort(key=lambda c: c[1])
    label, _loss, k, k2, extra = cands[0]
    info["label_model"] = label
    thin = thin_for_refine(pts, bt[k])
    if label == "sustained_rise":
        onset = refine_rise(thin, bt[k], k2, extra)
    elif label == "spike_recovery":
        _pl, _pk1, _pk2, pc1, pc2, _pc3 = f["spike"]
        onset = refine_spike(thin, bt[k], bt[k2], pc1, pc2)
    else:
        onset = refine_step(thin, bt[k])
    pre = [p for p in pts if p[0] < onset]
    post = [p for p in pts if p[0] >= onset]
    info["pre_n"] = len(pre)
    info["post_n"] = len(post)
    info["pre_span"] = (pre[-1][0] - pre[0][0]) if len(pre) > 1 else 0.0
    info["post_span"] = (post[-1][0] - post[0][0]) if len(post) > 1 else 0.0
    if (len(pre) < 6 or info["pre_span"] < 10
            or len(post) < 7 or info["post_span"] < 14):
        info["why"] = "change not confirmed"
        return "insufficient_data", None, info
    return label, onset, info


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(inp) if f.endswith(".in"))
    if not names:
        return
    stem = names[0][:-3]
    with open(os.path.join(inp, names[0]), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    label, onset, _info = classify(data["timestamps"], data["values"])
    os.makedirs(outp, exist_ok=True)
    with open(os.path.join(outp, stem + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
