"""Vibration Trend Classification and Onset Estimation.

Reads one JSON case ({"timestamps": [...], "values": [...]}) from each .in
file in MAKEFUN_INPUT_DIR (default /input) and writes the matching .out file
in MAKEFUN_OUTPUT_DIR (default /output) holding {"label", "onset_time"}.

Method, in log10 amplitude space:
  1. Drop low inactive-floor readings (a tight low cluster separated by a
     wide gap from the operating readings).
  2. Flag isolated glitches (readings far from both temporal neighbours);
     they still count as active timestamps but not for level estimation.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data.
  4. Bin the clean active readings in time and fit constant / step /
     rise / spike models to the upper-quantile bin levels with L1 costs.
  5. A change must beat the constant model clearly and pass the brief's
     confirmation counts; rule C (a short elevated tail at the very end)
     is checked before settling on no_change.
"""

import json
import math
import os
import statistics as st


def median(xs):
    return st.median(xs)


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def wmedian(vals, ws):
    pairs = sorted(zip(vals, ws))
    tot = sum(ws)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= tot / 2:
            return v
    return pairs[-1][0]


def cost_const(by, bw, lo, hi):
    c = wmedian(by[lo:hi], bw[lo:hi])
    return sum(bw[i] * abs(by[i] - c) for i in range(lo, hi)), c


def fit_line(xs, ys, ws):
    sw = sum(ws)
    mx = sum(w * x for x, w in zip(xs, ws)) / sw
    my = sum(w * y for y, w in zip(ys, ws)) / sw
    sxx = sum(w * (x - mx) ** 2 for x, w in zip(xs, ws))
    sxy = sum(w * (x - mx) * (y - my) for x, y, w in zip(xs, ys, ws))
    if sxx <= 0:
        return my, 0.0
    b = sxy / sxx
    return my - b * mx, b


def floor_split(y):
    """Indices of low inactive-floor readings: a low cluster split from
    the rest by a wide gap in sorted log values, sitting far below the
    operating level (a genuine pre-step baseline is not that far below
    the post-step level, so the ratio guard keeps big steps intact)."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    lim = max(1, int(0.7 * n))
    best_gap = 0.0
    best_k = -1
    for k in range(lim - 1):
        g = sy[k + 1] - sy[k]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_k < 0 or best_gap < 0.5:
        return set()
    below_max = 10 ** sy[best_k]
    above_q75 = 10 ** quantile(sy[best_k + 1:], 0.75)
    if below_max >= 0.18 * above_q75:
        return set()
    return set(order[:best_k + 1])


def flag_glitches(y, idx):
    """Positions in idx whose reading is far from both neighbours."""
    m = len(idx)
    gl = set()
    for p in range(m):
        prev = [y[idx[q]] for q in range(max(0, p - 3), p)]
        nxt = [y[idx[q]] for q in range(p + 1, min(m, p + 4))]
        if not prev or not nxt:
            continue
        if abs(y[idx[p]] - median(prev)) > 0.4 and abs(y[idx[p]] - median(nxt)) > 0.4:
            gl.add(p)
    return gl


def make_bins(ct, cy, nb_target=48):
    span = ct[-1] - ct[0]
    bw = max(0.5, span / nb_target)
    bins = []
    cur = []
    start = ct[0]
    for k in range(len(ct)):
        if ct[k] - start >= bw and cur:
            bins.append(cur)
            cur = []
            start = ct[k]
        cur.append(k)
    if cur:
        bins.append(cur)
    bt = [median([ct[j] for j in b]) for b in bins]
    bmed = [median([cy[j] for j in b]) for b in bins]
    bq = [quantile([cy[j] for j in b], 0.8) for b in bins]
    bw_ = [len(b) for b in bins]
    return bt, bmed, bq, bw_, bw


def upper_level_only(ct, cy):
    """If clean log values form two clear levels that interleave in time
    (recurring operating levels), return only the upper level's readings
    for fitting; a step's two clusters are separated in time instead and
    are left alone."""
    n = len(cy)
    if n < 20:
        return ct, cy
    order = sorted(range(n), key=lambda i: cy[i])
    sy = [cy[i] for i in order]
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        g = sy[k + 1] - sy[k]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_gap < 0.18:
        return ct, cy
    lower = order[:best_k + 1]
    upper = order[best_k + 1:]
    if len(lower) < 0.15 * n or len(upper) < 0.15 * n:
        return ct, cy
    span = ct[-1] - ct[0]
    if span <= 0:
        return ct, cy
    lt = [ct[i] for i in lower]
    ut = [ct[i] for i in upper]
    if (max(lt) - min(lt)) < 0.6 * span or (max(ut) - min(ut)) < 0.6 * span:
        return ct, cy
    keep = sorted(upper)
    return [ct[i] for i in keep], [cy[i] for i in keep]


def smooth3(cy):
    n = len(cy)
    return [median(cy[max(0, k - 1):min(n, k + 2)]) for k in range(n)]


def refine_onset_raw(ct, cy, approx_t, l1, shift, hi_t=None):
    """Two-median split on raw clean readings near approx_t, then walk
    back along a monotone ramp to where the series left the baseline.
    hi_t caps the window's right edge (used for spikes, so the post
    segment is the elevated part only, not the recovery)."""
    n = len(ct)
    hi_cap = approx_t + 35 if hi_t is None else hi_t
    lo_i, hi_i = 0, n
    for k in range(n):
        if ct[k] >= approx_t - 35:
            lo_i = k
            break
    for k in range(n - 1, -1, -1):
        if ct[k] <= hi_cap:
            hi_i = k + 1
            break
    if hi_i - lo_i < 12:  # widen once for sparse series
        for k in range(n):
            if ct[k] >= approx_t - 70:
                lo_i = k
                break
        if hi_t is None:
            for k in range(n - 1, -1, -1):
                if ct[k] <= approx_t + 70:
                    hi_i = k + 1
                    break
    if hi_i - lo_i < 10:
        return approx_t
    stride = max(1, (hi_i - lo_i) // 150)
    best = None
    for k in range(lo_i + 4, hi_i - 3, stride):
        pre = cy[lo_i:k]
        post = cy[k:hi_i]
        m1 = median(pre)
        m2 = median(post)
        if m2 <= m1:
            continue
        c = sum(abs(x - m1) for x in pre) + sum(abs(x - m2) for x in post)
        if best is None or c < best[0]:
            best = (c, k)
    if best is None:
        return approx_t
    k = best[1]
    sm = smooth3(cy)
    thresh = l1 + 0.1 * shift
    j = k
    while j > 0 and sm[j - 1] > thresh and sm[j - 1] <= sm[j] + 0.02:
        j -= 1
    if j == 0:
        return ct[0]
    return 0.5 * (ct[j - 1] + ct[j])


def rise_onset_bins(bt, bmed, s_step, l1_med, end_level):
    """Interpolated crossing of baseline + 8% of the total rise on the
    bin-median curve. For very slow rises, where even that crossing is
    many days after the departure, extrapolate the fitted post-onset
    line back to the baseline instead."""
    shift = end_level - l1_med
    if shift <= 0:
        return bt[s_step]
    thresh = l1_med + 0.08 * shift
    start = max(1, s_step - 10)
    crossing = bt[s_step]
    cross_i = None
    for i in range(start, len(bt)):
        if bmed[i] >= thresh and median(bmed[i:i + 4]) >= thresh - 0.01:
            if bmed[i] > bmed[i - 1]:
                frac = (thresh - bmed[i - 1]) / (bmed[i] - bmed[i - 1])
                crossing = bt[i - 1] + frac * (bt[i] - bt[i - 1])
            else:
                crossing = bt[i]
            cross_i = i
            break
    if cross_i is not None:
        # Lag correction: the threshold is crossed some days after the
        # departure; back off by the time the local slope needs to climb
        # from the previous bin's level to the threshold.
        seg = list(range(max(0, cross_i - 1), min(len(bt), cross_i + 5)))
        if len(seg) >= 3:
            _a, b = fit_line([bt[j] for j in seg], [bmed[j] for j in seg],
                             [1.0] * len(seg))
            if b > 0:
                lag = (thresh - bmed[cross_i - 1]) / b
                crossing -= min(max(lag, 0.0), 6.0)
    if len(bt) - s_step >= 3:
        a, b = fit_line(bt[s_step:], bmed[s_step:], [1.0] * (len(bt) - s_step))
        if b > 0 and (thresh - l1_med) / b > 15:
            onset = (l1_med - a) / b
            return min(max(onset, bt[0]), crossing)
    return crossing


def confirmed(active_times, onset):
    pre = [x for x in active_times if x < onset]
    post = [x for x in active_times if x >= onset]
    if len(pre) < 6 or pre[-1] - pre[0] < 10:
        return False
    if len(post) < 7 or post[-1] - post[0] < 14:
        return False
    return True


def rule_c(t, y, active, gl, clean_idx):
    """A clear upward departure only at the very end: 2-5 elevated active
    readings (glitches excluded from the count) whose span from the
    departure midpoint to the last active reading is under 7 days."""
    if len(clean_idx) < 10 or len(active) < 10:
        return False
    # Baseline from clean readings before the final few active readings.
    cut_time = t[active[-8]] if len(active) > 8 else t[active[0]]
    base = [y[i] for i in clean_idx if t[i] < cut_time]
    if len(base) < 8:
        base = [y[i] for i in clean_idx]
    l0 = median(base)
    mad = median([abs(x - l0) for x in base])
    thresh = l0 + max(0.08, 5.0 * mad)
    # Elevated suffix on the full active set.
    suffix = []
    for p in range(len(active) - 1, -1, -1):
        if y[active[p]] > thresh:
            suffix.append(p)
        elif p not in gl:
            break
    if not suffix:
        return False
    suffix.reverse()
    elevated = [p for p in suffix if p not in gl]
    if not (2 <= len(elevated) <= 5):
        return False
    first_elev_t = t[active[suffix[0]]]
    pre_pos = suffix[0] - 1
    if pre_pos < 0:
        return False
    last_pre_t = t[active[pre_pos]]
    last_active_t = t[active[-1]]
    if last_active_t - 0.5 * (last_pre_t + first_elev_t) >= 7:
        return False
    tail_level = median([y[active[p]] for p in elevated])
    # Return to an earlier high regime is not rule C.
    earlier = [y[i] for i in clean_idx if t[i] < first_elev_t]
    if earlier and quantile(earlier, 0.9) >= tail_level - 0.05:
        return False
    # A restart transient (elevated right after a gap, decaying) is not C.
    if first_elev_t - last_pre_t > 7:
        vals = [y[active[p]] for p in elevated]
        if len(vals) >= 2 and vals[-1] < vals[0]:
            return False
    return True


def rolling_curve(ft, fy, bt):
    """Wide-window rolling median / upper-quantile levels at the bin
    centres. A fallback curve for series whose operating levels switch
    in blocks longer than a narrow bin: the wide window always contains
    the upper level, so the curve tracks it instead of flipping."""
    span = ft[-1] - ft[0]
    win = max(10.0, span / 6.0)
    bmed = []
    bq = []
    bw_ = []
    lo = 0
    hi = 0
    n = len(ft)
    for c in bt:
        while lo < n and ft[lo] < c - win / 2:
            lo += 1
        while hi < n and ft[hi] <= c + win / 2:
            hi += 1
        seg = fy[lo:hi] if hi > lo else fy[max(0, lo - 1):lo + 1]
        bmed.append(median(seg))
        bq.append(quantile(seg, 0.8))
        bw_.append(min(len(seg), 10))
    return bmed, bq, bw_


def decide_change(bt, bmed, by, bw_, binw, ft, fy, ct, cv, active_times, t_lo, t_hi):
    """Fit constant/step/rise/spike models to a binned curve and return
    (label, onset) for a confirmed change, else None."""
    nb = len(bt)
    if nb < 6:
        return None
    c0, _lev0 = cost_const(by, bw_, 0, nb)
    min_shift = 0.06
    best_step = None
    best_rise = None
    for s in range(2, nb - 1):
        c1, l1 = cost_const(by, bw_, 0, s)
        c2, l2 = cost_const(by, bw_, s, nb)
        if l2 - l1 >= min_shift and (best_step is None or c1 + c2 < best_step[0]):
            best_step = (c1 + c2, s, l1, l2)
        if s <= nb - 3:
            a, b = fit_line(bt[s:], by[s:], bw_[s:])
            if b > 0 and (a + b * bt[-1]) - l1 >= min_shift:
                c2r = sum(bw_[i] * abs(by[i] - (a + b * bt[i])) for i in range(s, nb))
                if best_rise is None or c1 + c2r < best_rise[0]:
                    best_rise = (c1 + c2r, s, l1, a, b)
    best_spike = None
    for s1 in range(2, nb - 3):
        for s2 in range(s1 + 1, nb - 1):
            base_idx = list(range(0, s1)) + list(range(s2, nb))
            lb = wmedian([by[i] for i in base_idx], [bw_[i] for i in base_idx])
            lm = wmedian(by[s1:s2], bw_[s1:s2])
            if lm - lb < min_shift:
                continue
            c = sum(bw_[i] * abs(by[i] - (lm if s1 <= i < s2 else lb)) for i in range(nb))
            if best_spike is None or c < best_spike[0]:
                best_spike = (c, s1, s2, lb, lm)
    change_cost = min([x[0] for x in (best_step, best_rise) if x] or [1e18])
    change_ok = change_cost <= 0.8 * c0
    spike_ok = best_spike is not None and best_spike[0] <= 0.92 * c0

    label = None
    onset = None
    if spike_ok:
        c, s1, s2, lb, lm = best_spike
        ta = bt[s1] - binw / 2
        tb = bt[s2] - binw / 2
        pre = [cv[k] for k in range(len(ct)) if ct[k] < ta]
        mid = [cv[k] for k in range(len(ct)) if ta <= ct[k] < tb]
        mid_t = [ct[k] for k in range(len(ct)) if ta <= ct[k] < tb]
        post = [cv[k] for k in range(len(ct)) if ct[k] >= tb]
        if pre and mid and post and len(mid) >= 3 and mid_t[-1] - mid_t[0] >= 2:
            lpre = quantile(pre, 0.7)
            lmid = quantile(mid, 0.7)
            lpost = quantile(post, 0.7)
            rec = (lmid - lpost) / (lmid - lpre) if lmid > lpre else 0.0
            # A restart transient starts at its peak and only decays, and
            # it follows an inactive gap; a genuine spike rises to an
            # interior peak first.
            peak_pos = max(range(len(mid)), key=lambda k: mid[k])
            third = max(1, len(mid) // 3)
            decays = median(mid[-third:]) < median(mid[:third]) * 0.9
            gap_before = bool(pre) and mid_t[0] - max(
                ct[k] for k in range(len(ct)) if ct[k] < ta) > 7
            transient = peak_pos <= max(1, len(mid) // 7) and decays and gap_before
            # A recurring operating level also appears outside the segment;
            # a genuine spike's elevation is unique to its segment.
            thresh_lin = (lpre + lmid) / 2
            outside = pre + post
            recurring = (sum(1 for x in outside if x >= thresh_lin)
                         / max(1, len(outside)) > 0.15)
            # The recovery must be observed over a real stretch of
            # readings, not just a trailing handful.
            post_t = [ct[k] for k in range(len(ct)) if ct[k] >= tb]
            post_ok = len(post) >= 4 and post_t[-1] - post_t[0] >= 6
            # A spike whose cost ratio is only marginal still counts when
            # the elevation is clear and the recovery is strong.
            clear = c <= 0.8 * c0 or (lm - lb >= 0.15 and rec >= 0.7)
            if (rec >= 0.55 and c <= 1.2 * change_cost and not transient
                    and not recurring and post_ok and clear):
                label = "spike_recovery"
                onset = refine_onset_raw(ft, fy, bt[s1], lb, lm - lb, hi_t=tb)
    if label is None and change_ok:
        if best_step and (not best_rise or best_step[0] <= 1.3 * best_rise[0]):
            s0 = best_step[1]
        else:
            s0 = best_rise[1]
        _c1, l1 = cost_const(by, bw_, 0, s0)
        cs2, l2 = cost_const(by, bw_, s0, nb)
        a, b = fit_line(bt[s0:], by[s0:], bw_[s0:])
        cr2 = sum(bw_[i] * abs(by[i] - (a + b * bt[i])) for i in range(s0, nb))
        post_idx = list(range(s0, nb))
        tail = post_idx[len(post_idx) * 2 // 3:] if len(post_idx) >= 3 else post_idx
        _at, btail = fit_line([bt[i] for i in tail], [by[i] for i in tail],
                              [bw_[i] for i in tail])
        rise_like = (b > 0 and len(post_idx) >= 4
                     and (cr2 < 0.6 * cs2 or (cr2 < 0.85 * cs2 and btail > 0.0015)))
        if rise_like:
            s_step = best_step[1] if best_step else s0
            l1_med = median(bmed[:s_step]) if s_step >= 2 else bmed[0]
            end_level = quantile(bmed[-4:], 0.75)
            label = "sustained_rise"
            onset = rise_onset_bins(bt, bmed, s_step, l1_med, end_level)
        else:
            label = "step_stable"
            onset = refine_onset_raw(ft, fy, bt[s0], l1, l2 - l1)
    if label is not None:
        onset = min(max(onset, t_lo), t_hi)
        if confirmed(active_times, onset):
            return label, onset
    return None


def classify(t, v):
    n = len(t)
    y = [math.log10(max(x, 1e-12)) for x in v]
    floor = floor_split(y)
    active = [i for i in range(n) if i not in floor]
    if len(active) < 15:
        return "insufficient_data", None
    active_times = [t[i] for i in active]
    if active_times[-1] - active_times[0] < 14:
        return "insufficient_data", None
    gl = flag_glitches(y, active)
    clean = [active[p] for p in range(len(active)) if p not in gl]
    ct = [t[i] for i in clean]
    cy = [y[i] for i in clean]
    cv = [v[i] for i in clean]
    ft, fy = upper_level_only(ct, cy)
    bt, bmed, by, bw_, binw = make_bins(ft, fy)
    if len(bt) >= 6:
        got = decide_change(bt, bmed, by, bw_, binw, ft, fy, ct, cv,
                            active_times, t[0], t[-1])
        if got is not None:
            return got
    # Rule C before the rolling fallback: its wide window would smear a
    # short elevated tail into a gradual-looking rise.
    if rule_c(t, y, active, gl, clean):
        return "insufficient_data", None
    if len(bt) >= 6:
        rbmed, rby, rbw = rolling_curve(ft, fy, bt)
        got = decide_change(bt, rbmed, rby, rbw, binw, ft, fy, ct, cv,
                            active_times, t[0], t[-1])
        if got is not None:
            return got
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.readline())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
