"""
ECG burst model in Python: extractBurstFeatures.m, decideBurstLabel.m and
classifyECGBursts.m.

The trained random forest (a MATLAB TreeBagger object in ECGBurstModel.mat) cannot be
read outside MATLAB, so export_burst_model_for_python.m writes its trees once to
ECGBurstModel_python.mat (plain arrays). This module runs those same trees: every tree
gives the class probabilities of the leaf an observation reaches (x < cut -> left
child; a missing value stops at that node, as MATLAB does without surrogate splits) and
the forest averages them, as TreeBagger's predict does.
"""
import numpy as np

from matlab_compat import (findpeaks, mean, mround, mround_int, movmedian, nanmax, nanmean,
                           nanmedian, nanmin, prctile, std)

CATS = ["keep", "misfire", "reject"]


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def _cellstr(v):
    return [str(x) for x in np.atleast_1d(v).ravel()]


def load_burst_model(path):
    """ECGBurstModel_python.mat (from export_burst_model_for_python.m) -> dict."""
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "pyModel" not in m:
        raise ValueError(f"{path} has no pyModel; make it with export_burst_model_for_python.m")
    pm = m["pyModel"]
    trees = []
    for k in range(int(pm.nTrees)):
        cut_var = np.atleast_1d(pm.treeCutVar[k]).astype(int).ravel()       # 1-based, 0 = leaf
        children = np.atleast_2d(pm.treeChildren[k]).astype(int)
        if children.shape[1] != 2:
            children = children.reshape(-1, 2)
        prob = np.atleast_2d(pm.treeClassProb[k]).astype(float)
        if prob.shape[0] != cut_var.size:
            prob = prob.reshape(cut_var.size, -1)
        tree_classes = _cellstr(pm.treeClassNames[k])
        trees.append({"var": cut_var - 1,                                     # -1 = leaf
                      "cut": np.atleast_1d(pm.treeCutPoint[k]).astype(float).ravel(),
                      "children": children - 1,                               # 0-based nodes
                      "prob": prob, "classes": tree_classes})
    noise = {}
    nt = pm.noiseThr
    for f in getattr(nt, "_fieldnames", []):
        noise[f] = float(getattr(nt, f))
    model = {
        "trees": trees,
        "classes": _cellstr(pm.classNames),
        "features": _cellstr(pm.features),
        "noiseThr": noise,
        "reviewBelow": float(pm.reviewBelow),
        "minKeep": float(pm.minKeep) if np.size(pm.minKeep) else 0.0,
        "minMisfire": float(pm.minMisfire) if np.size(pm.minMisfire) else 0.0,
    }
    # The export stores test inputs with MATLAB's TreeBagger scores: same answers here?
    if hasattr(pm, "checkX") and hasattr(pm, "checkScore"):
        X = np.atleast_2d(np.asarray(pm.checkX, float))
        ref = np.atleast_2d(np.asarray(pm.checkScore, float))
        diff = float(np.nanmax(np.abs(forest_scores(model, X) - ref)))
        if not diff < 1e-6:
            raise RuntimeError(f"{path}: the trees give scores up to {diff:.3g} away from "
                               "MATLAB's TreeBagger; the model cannot be used")
        print(f"ECG burst model: {len(trees)} trees, match MATLAB's scores on "
              f"{X.shape[0]} test inputs (max difference {diff:.1g})")
    return model


def forest_scores(model, X):
    """Mean class probabilities over the trees, columns in model['classes'] order."""
    X = np.asarray(X, dtype=float)
    classes = model["classes"]
    S = np.zeros((X.shape[0], len(classes)))
    for tr in model["trees"]:
        col = [tr["classes"].index(c) for c in classes]
        for i in range(X.shape[0]):
            node = 0
            while tr["var"][node] >= 0:
                v = X[i, tr["var"][node]]
                if np.isnan(v):
                    break                         # missing value: stop at this node
                node = tr["children"][node, 0] if v < tr["cut"][node] else tr["children"][node, 1]
            S[i] += tr["prob"][node, col]
    return S / max(len(model["trees"]), 1)


def decide_burst_label(P, min_keep, min_misfire):
    """decideBurstLabel.m: most likely class, moved to reject when keep / misfire is
    not probable enough. Returns (labels, leaned)."""
    b = np.argmax(P, axis=1)                      # first maximum, as MATLAB max
    lab = np.array([CATS[k] for k in b], dtype=object)
    leaned = ((lab == "keep") & (P[:, 0] < min_keep)) | ((lab == "misfire") & (P[:, 1] < min_misfire))
    lab[leaned] = "reject"
    return lab, leaned


# --------------------------------------------------------------------------------------
# Features (extractBurstFeatures.m)
# --------------------------------------------------------------------------------------
def _idx_win(t, w):
    return np.flatnonzero((t >= w[0]) & (t < w[1]))


def _tile_ptp(x, L):
    n = x.size // L if L > 0 else 0
    p = np.full(n, np.nan)
    for k in range(n):
        seg = x[k * L:(k + 1) * L]
        if np.mean(np.isnan(seg)) < 0.5:
            p[k] = nanmax(seg) - nanmin(seg)
    return p


def _longest_run(m):
    best = c = 0
    for v in m:
        c = c + 1 if v else 0
        best = max(best, c)
    return best


def _segments(x, pul, per):
    pul = pul[pul + per - 1 <= x.size - 1]
    M = np.column_stack([x[p:p + per] for p in pul]) if pul.size else np.zeros((per, 0))
    return pul, M


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return np.nan if d == 0 else float((a * b).sum() / d)


def _pulse_template_corr(x, pul, per):
    pul, M = _segments(x, pul, per)
    cc = np.zeros(pul.size)
    if pul.size < 3 or np.isnan(M).any():
        return cc
    for k in range(pul.size):
        others = np.delete(np.arange(pul.size), k)
        tk = np.median(M[:, others], axis=1)
        cc[k] = _corr(M[:, k], tk)
    return cc


def _lock_index(x, pul, per):
    pul, M = _segments(x, pul, per)
    if pul.size < 3 or np.isnan(M).any():
        return np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(M, rowvar=False)
    iu = np.triu_indices(C.shape[0], 1)
    return float(np.mean(C[iu]))


def _band_pow(x, fs, f0):
    from scipy.signal.windows import hann
    x = x[~np.isnan(x)]
    x = x - (x.mean() if x.size else 0)
    if x.size < 16:
        return np.nan
    nfft = int(2 ** np.ceil(np.log2(x.size * 4)))
    X = np.abs(np.fft.fft(x * hann(x.size, sym=True), nfft)) ** 2
    f = np.arange(nfft) * fs / nfft
    return float(X[(f >= f0 - 2) & (f <= f0 + 2)].sum())


def _beats(x, fs, prom):
    if np.all(np.isnan(x)) or not (prom > 0):
        return np.array([], int), np.array([])
    x = np.where(np.isnan(x), 0.0, x)
    _, pk = findpeaks(x, min_prominence=prom, min_distance=mround_int(0.045 * fs))
    return pk, np.diff(pk) / fs


def _clip_frac(x):
    with np.errstate(invalid="ignore"):
        return float(np.mean((x >= 3.8) | (x <= -0.15))) if x.size else np.nan


def _flat_frac(x, fs):
    with np.errstate(invalid="ignore"):
        d = (np.abs(np.diff(x)) < 0.01).astype(float)
    run = mround_int(0.015 * fs)
    if d.size == 0:
        return np.nan
    # conv(d, ones(1, run), 'same')
    full = np.convolve(d, np.ones(run))
    start = run // 2                                  # MATLAB conv(..., 'same') offset
    m = full[start:start + d.size] >= run
    return float(np.mean(m))


def _quality(raw, hp, wan, rr, tiles, fs, base):
    q = {}
    if rr.size >= 3:
        q["rrCV"] = std(rr) / rr.mean()
        md = np.median(rr)
        q["rrBadFrac"] = float(np.mean((rr < 0.7 * md) | (rr > 1.4 * md)))
    else:
        q["rrCV"] = 1.0
        q["rrBadFrac"] = 1.0
    x = np.where(np.isnan(hp), 0.0, hp)
    pa, _ = findpeaks(x, min_prominence=0.35 * base, min_distance=mround_int(0.045 * fs))
    q["pkAmpCV"] = std(pa) / np.mean(np.abs(pa)) if pa.size >= 3 else 1.0
    q["nBeatsPerS"] = pa.size / (hp.size / fs)
    q["wanderRel"] = std(wan, omitnan=True) / base
    q["clipFrac"] = _clip_frac(raw)
    q["flatFrac"] = _flat_frac(raw, fs)
    q["tileSpread"] = (prctile(tiles, 90) - prctile(tiles, 10)) / base
    q["maxExcursion"] = (nanmax(raw) - nanmin(raw)) / base
    return q


def extract_burst_features(blocks, t):
    """One dict of features per laser train. blocks: list of dicts with ecg, laser, HR
    (arrays on the block time vector t, s from block onset), burstOnsetS, block."""
    t = np.asarray(t, dtype=float)
    fs = 1 / np.median(np.diff(t))
    pre_win, post_win, amp_thr = (-1.0, 0.0), (0.6, 1.9), 1.35
    rows = []
    for r, blk in enumerate(blocks):
        ecg = np.asarray(blk["ecg"], float)
        laser = np.asarray(blk["laser"], float) > 0.5
        hr = np.asarray(blk["HR"], float)
        rise = np.flatnonzero(np.diff(np.r_[False, laser].astype(int)) == 1)
        wander = movmedian(ecg, mround_int(0.2 * fs))
        hp = ecg - wander
        for b, on in enumerate(np.atleast_1d(blk["burstOnsetS"])):
            i0 = int(np.flatnonzero(t >= on - 0.005)[0])
            pul = rise[(rise >= i0 - 2) & (rise <= i0 + mround_int(0.6 * fs))]
            if pul.size < 2:
                pul = i0 + mround(np.arange(8) * 0.0667 * fs).astype(int)
            per = mround_int(np.median(np.diff(pul)))
            s = {"row": r + 1, "block": blk["block"], "burst": b + 1, "onsetS": float(on),
                 "nPulses": pul.size}
            i_pre = _idx_win(t, (on + pre_win[0], on + pre_win[1]))
            i_las = np.arange(pul[0], min(pul[-1] + per - 1, t.size - 1) + 1)
            i_post = _idx_win(t, (on + post_win[0], on + post_win[1]))
            s["validFrac"] = float(np.mean(~np.isnan(ecg[np.r_[i_pre, i_las, i_post]])))

            ptp_pre = _tile_ptp(hp[i_pre], per)
            ptp_post = _tile_ptp(hp[i_post], per)
            base = nanmedian(np.r_[ptp_pre, ptp_post])
            if not base > 0:
                base = np.nan
            s["basePtp"] = base
            with np.errstate(invalid="ignore", divide="ignore"):
                s["prePostPtpRatio"] = nanmedian(ptp_post) / nanmedian(ptp_pre)

            pp = np.full(pul.size, np.nan)
            for k, p0 in enumerate(pul):
                seg = hp[p0:min(p0 + per - 1, hp.size - 1) + 1]
                pp[k] = nanmax(seg) - nanmin(seg)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = pp / base
                up = ratio > amp_thr
            s["ampRatioMed"] = nanmedian(ratio)
            s["ampRatioMean"] = nanmean(ratio)
            s["ampRatioMax"] = nanmax(ratio)
            s["fracPulsesUp"] = float(np.mean(up))
            s["longestRunUp"] = _longest_run(up) / ratio.size
            h = ratio.size // 2
            s["ampRatio1stHalf"] = nanmedian(ratio[:h])
            s["ampRatio2ndHalf"] = nanmedian(ratio[h:])
            with np.errstate(invalid="ignore", divide="ignore"):
                s["ampVsBaseP90"] = nanmedian(pp) / prctile(np.r_[ptp_pre, ptp_post], 90)

            s["lockLaser"] = _lock_index(hp, pul, per)
            null_pul = pul + mround_int(-0.8 * fs)
            null_pul = null_pul[null_pul >= 0]                   # MATLAB: index > 0 (1-based)
            s["lockPre"] = _lock_index(hp, null_pul, per)
            s["lockGain"] = s["lockLaser"] - s["lockPre"]
            cc = _pulse_template_corr(hp, pul, per)
            cc = np.r_[cc, np.zeros(max(0, ratio.size - cc.size))]
            with np.errstate(invalid="ignore"):
                cap = (cc > 0.6) & (ratio > 1.2)
            s["fracCaptured"] = float(np.mean(cap))
            s["longestCaptured"] = _longest_run(cap) / cap.size
            first = np.flatnonzero(cap)
            s["firstCaptured"] = ((first[0] + 1) if first.size else cap.size + 1) / cap.size
            s["lastCaptured"] = ((first[-1] + 1) if first.size else 0) / cap.size
            s["lockFirstHalf"] = _lock_index(hp, pul[:pul.size // 2], per)
            s["lockSecondHalf"] = _lock_index(hp, pul[pul.size // 2:], per)

            f_las = fs / per
            pre_tail = i_pre[max(0, i_pre.size - i_las.size):]
            with np.errstate(invalid="ignore", divide="ignore"):
                den = _band_pow(hp[pre_tail], fs, f_las)
                den = np.finfo(float).eps if np.isnan(den) else max(den, np.finfo(float).eps)
                s["pulseFreqPowRatio"] = _band_pow(hp[i_las], fs, f_las) / den

            prom = 0.35 * base
            pk_pre, rr_pre = _beats(hp[i_pre], fs, prom)
            pk_las, _ = _beats(hp[i_las], fs, prom)
            pk_post, rr_post = _beats(hp[i_post], fs, prom)
            with np.errstate(invalid="ignore", divide="ignore"):
                rate_pre = pk_pre.size / (i_pre.size / fs)
                rate_las = pk_las.size / (i_las.size / fs)
                rate_post = pk_post.size / (i_post.size / fs)
                s["beatRateRatio"] = rate_las / np.mean([rate_pre, rate_post])
            s["beatsInLaserPerPulse"] = pk_las.size / pul.size
            s["hrPre"] = nanmean(hr[i_pre])
            s["hrLaser"] = nanmean(hr[_idx_win(t, (on + 0.2, on + 0.7))])
            s["hrPost"] = nanmean(hr[i_post])
            s["hrDelta"] = s["hrLaser"] - s["hrPre"]
            with np.errstate(invalid="ignore", divide="ignore"):
                s["hrDeltaRel"] = s["hrDelta"] / s["hrPre"]

            with np.errstate(invalid="ignore", divide="ignore"):
                for prefix, idx, rr, tiles in (("pre_", i_pre, rr_pre, ptp_pre),
                                               ("post_", i_post, rr_post, ptp_post)):
                    q = _quality(ecg[idx], hp[idx], wander[idx], rr, tiles, fs, base)
                    s.update({prefix + k: v for k, v in q.items()})
                s["las_clipFrac"] = _clip_frac(ecg[i_las])
                s["las_flatFrac"] = _flat_frac(ecg[i_las], fs)
                s["las_wanderRel"] = std(wander[i_las], omitnan=True) / base
                i_np = _idx_win(t, (on - 0.3, on))
                i_npo = _idx_win(t, (on + 0.5, on + 0.9))
                s["nearPre_maxExcursion"] = (nanmax(ecg[i_np]) - nanmin(ecg[i_np])) / base
                s["nearPost_maxExcursion"] = (nanmax(ecg[i_npo]) - nanmin(ecg[i_npo])) / base
                s["nearPre_maxTile"] = nanmax(_tile_ptp(hp[i_np], per)) / base
                s["nearPost_maxTile"] = nanmax(_tile_ptp(hp[i_npo], per)) / base
                s["nearPre_wanderRel"] = std(wander[i_np], omitnan=True) / base
                s["nearPost_wanderRel"] = std(wander[i_npo], omitnan=True) / base
            # MATLAB max ignores NaN
            s["worst_rrCV"] = nanmax([s["pre_rrCV"], s["post_rrCV"]])
            s["worst_rrBadFrac"] = nanmax([s["pre_rrBadFrac"], s["post_rrBadFrac"]])
            s["worst_ampCV"] = nanmax([s["pre_pkAmpCV"], s["post_pkAmpCV"]])
            s["worst_wanderRel"] = nanmax([s["pre_wanderRel"], s["post_wanderRel"]])
            s["worst_clip"] = nanmax([s["pre_clipFrac"], s["post_clipFrac"], s["las_clipFrac"]])
            s["worst_flat"] = nanmax([s["pre_flatFrac"], s["post_flatFrac"], s["las_flatFrac"]])
            s["worst_tileSpread"] = nanmax([s["pre_tileSpread"], s["post_tileSpread"]])
            rows.append(s)
    return rows


# --------------------------------------------------------------------------------------
# Classification (classifyECGBursts.m)
# --------------------------------------------------------------------------------------
PRETTY = {"rrCV": "irregular RR", "rrBadFrac": "missed/extra beats",
          "pkAmpCV": "variable peak height", "wanderRel": "baseline wander",
          "tileSpread": "variable amplitude", "maxExcursion": "large excursion",
          "flatFrac": "flat/saturated"}


def _explain(f, lab, thr):
    resp = "captured %d/8 pulses, amp x%.1f, lock %.2f, HR %+.0f bpm" % (
        mround(f["fracCaptured"] * 8), f["ampRatioMed"], f["lockGain"], f["hrDelta"])
    bad = [k for k, v in thr.items() if k in f and f[k] > v]
    where = []
    if any(b.startswith("nearPre_") for b in bad):
        where.append("right before")
    if any(b.startswith("pre_") for b in bad):
        where.append("before")
    if any(b.startswith("nearPost_") for b in bad):
        where.append("right after")
    if any(b.startswith("post_") for b in bad):
        where.append("after")
    if f["las_flatFrac"] > 0.05 or (f["las_clipFrac"] > 0.3 and f["lockGain"] < 0.5):
        where.append("during")
    noise = ""
    if where:
        import re
        what = sorted(set(re.sub(r"^(nearPre|nearPost|pre|post)_", "", b) for b in bad))
        noise = "noise %s laser (%s)" % ("/".join(where), ", ".join(PRETTY.get(w, w) for w in what))
    partial = (0 < f["fracCaptured"] < 0.5) or (0.3 < f["lockGain"] < 0.6 and f["ampRatioMed"] < 1.5)
    if lab == "keep":
        s = "increase during laser: " + resp
        if noise:
            s += "; note " + noise
        return s
    if lab == "misfire":
        return "clean trace, no increase: " + resp
    parts = [noise] if noise else []
    if 0 < f["fracCaptured"] < 0.5:
        parts.append("increase in < 50% of laser period")
    elif partial:
        parts.append("increase unclear")
    if not parts:
        parts.append("trace quality / response borderline")
    return "; ".join(parts) + " [" + resp + "]"


def classify_ecg_bursts(blocks, t, model):
    """Label every laser train keep / misfire / reject. Returns a list of dicts with
    block, burst, predLabel, confidence, needsReview, reason, pKeep, pMisfire, pReject."""
    F = extract_burst_features(blocks, t)
    if not F:
        return []
    X = np.array([[f.get(name, np.nan) for name in model["features"]] for f in F], dtype=float)
    sc = forest_scores(model, X)
    P = np.column_stack([sc[:, model["classes"].index(c)] for c in CATS])
    conf = P.max(axis=1)
    pred, leaned = decide_burst_label(P, model["minKeep"], model["minMisfire"])
    out = []
    for i, f in enumerate(F):
        no_data = f["validFrac"] < 0.9
        c = 1.0 if no_data else conf[i]
        lab = "reject" if no_data else pred[i]
        if no_data:
            reason = "missing ECG data"
        else:
            reason = _explain(f, lab, model["noiseThr"])
            if leaned[i]:
                top = int(np.argmax(P[i, :2]))
                reason = "not clearly %s (p=%.2f), rejected to be safe; " % (CATS[top], P[i, top]) + reason
        out.append({"block": f["block"], "burst": f["burst"], "predLabel": lab,
                    "confidence": float(np.round(c, 3)), "needsReview": bool(c < model["reviewBelow"]),
                    "reason": reason, "pKeep": float(np.round(P[i, 0], 3)),
                    "pMisfire": float(np.round(P[i, 1], 3)), "pReject": float(np.round(P[i, 2], 3))})
    n = {k: sum(o["predLabel"] == k for o in out) for k in CATS}
    print("Classified %d bursts in %d blocks: %d keep, %d misfire, %d reject (%d flagged for review)"
          % (len(out), len(blocks), n["keep"], n["misfire"], n["reject"],
             sum(o["needsReview"] for o in out)))
    return out
