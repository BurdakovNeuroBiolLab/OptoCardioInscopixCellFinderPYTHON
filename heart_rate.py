"""
Heart rate and HRV from the ECG: Python versions of flag_bad_ibi.m,
continuous_hrv_mouse.m, dfa_alpha1_local.m and the two R-peak methods of
A_Parent_Align_Heka_Pupil_Inscopix.m ('claude' and 'nikMattia').
"""
import warnings

import numpy as np

from matlab_compat import bandpass, findpeaks, local_prctile, movmean, movmedian, mround_int


def flag_bad_ibi(ibi, range_sec, rel_tol=None, med_win=21):
    """True for inter-beat intervals from missed or extra beats (flag_bad_ibi.m)."""
    ibi = np.asarray(ibi, dtype=float).ravel()
    with np.errstate(invalid="ignore"):
        bad = (ibi < range_sec[0]) | (ibi > range_sec[1]) | np.isnan(ibi)
        if rel_tol is not None and ibi.size >= 3:
            x = ibi.copy()
            x[bad] = np.nan
            med = movmedian(x, med_win)
            bad = bad | (np.abs(ibi / med - 1) > rel_tol)
    return bad


def dfa_alpha1_local(x):
    """Short-term DFA exponent (boxes of 4 to min(N/4, 16) beats; needs >= 8 values)."""
    x = np.asarray(x, dtype=float).ravel()
    n_all = x.size
    if n_all == 0:
        return np.nan
    y = np.cumsum(x - x.mean())
    n_vals = np.arange(4, min(n_all // 4, 16) + 1)
    F = np.full(n_vals.size, np.nan)
    for i, n in enumerate(n_vals):
        n_seg = n_all // n
        if n_seg < 2:
            continue
        t = np.arange(1, n + 1, dtype=float)
        rms = np.empty(n_seg)
        for s in range(n_seg):
            seg = y[s * n:(s + 1) * n]
            p = np.polyfit(t, seg, 1)
            rms[s] = np.sqrt(np.mean((seg - np.polyval(p, t)) ** 2))
        F[i] = np.sqrt(np.mean(rms ** 2))
    valid = ~np.isnan(F) & (F > 0)
    if valid.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(n_vals[valid]), np.log(F[valid]), 1)[0])


def continuous_hrv_mouse(beat_times, window_sec, step_sec, ibi_range_sec=None, ibi_rel_tol=None):
    """Windowed HR and HRV from R-peak times (continuous_hrv_mouse.m). Returns a dict
    of arrays, one value per window: t, HR, CVSD, CV_IBI, RMSSD, alpha1_DFA,
    logRMSSD, HRV_resid, nIBI."""
    if ibi_range_sec is None:
        ibi_range_sec = (0, np.inf)
    bt = np.asarray(beat_times, dtype=float).ravel()
    ibi_all = np.diff(bt)
    bad_all = flag_bad_ibi(ibi_all, ibi_range_sec, ibi_rel_tol, 21)

    # MATLAB colon tStart:step:(tEnd - window)
    t_start, t_stop = bt[0], bt[-1] - window_sec
    n_win = int(np.floor((t_stop - t_start) / step_sec + 1e-10)) + 1 if t_stop >= t_start else 0
    win_starts = t_start + np.arange(n_win) * step_sec

    out = {k: np.full(n_win, np.nan) for k in
           ("t", "HR", "RMSSD", "CVSD", "CV_IBI", "alpha1_DFA", "logRMSSD")}
    n_ibi = np.zeros(n_win)
    for i, t0 in enumerate(win_starts):
        t1 = t0 + window_sec
        out["t"][i] = t0 + window_sec / 2
        b = np.flatnonzero((bt > t0) & (bt <= t1))
        if b.size < 2:
            continue
        ibi = ibi_all[b[0]:b[-1]].copy()
        ibi[bad_all[b[0]:b[-1]]] = np.nan
        good = ibi[~np.isnan(ibi)]
        n_ibi[i] = good.size
        if good.size == 0:
            continue
        m = good.mean()
        out["HR"][i] = 60 / m
        d = np.diff(ibi)
        d = d[~np.isnan(d)]
        if d.size:
            out["RMSSD"][i] = np.sqrt(np.mean(d ** 2))
        sdnn = np.sqrt(np.mean((good - m) ** 2))
        out["CVSD"][i] = out["RMSSD"][i] / m
        out["CV_IBI"][i] = sdnn / m
        out["alpha1_DFA"][i] = dfa_alpha1_local(good)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["logRMSSD"][i] = np.log(out["RMSSD"][i])

    hr, lr = out["HR"], out["logRMSSD"]
    valid = np.isfinite(hr) & np.isfinite(lr)
    resid = np.full(n_win, np.nan)
    if valid.sum() >= 3:
        X = np.column_stack([np.ones(valid.sum()), hr[valid]])
        beta = np.linalg.lstsq(X, lr[valid], rcond=None)[0]
        resid[valid] = lr[valid] - X @ beta
    out["HRV_resid"] = resid
    out["nIBI"] = n_ibi
    return out


def r_peaks_claude(ecg, heka_t, fs, hr_range, thresh_frac, baseline_win_sec):
    """'claude' R peaks: threshold, refractory period, parabolic sub-sample timing.
    Returns (rIdx 0-based, rT in HEKA s, filtered ECG, threshold)."""
    ecg_hp = ecg - movmean(ecg, max(3, mround_int(baseline_win_sec * fs)))
    if abs(local_prctile(ecg_hp, 0.1)) > abs(local_prctile(ecg_hp, 99.9)):
        ecg_hp = -ecg_hp                                  # R peaks point down
    thresh = thresh_frac * local_prctile(ecg_hp, 99.5)
    mid = ecg_hp[1:-1]
    with np.errstate(invalid="ignore"):
        cand = np.flatnonzero((mid > thresh) & (mid >= ecg_hp[:-2]) & (mid > ecg_hp[2:])) + 1
    min_gap = mround_int(60 / hr_range[1] * fs)
    r = []
    for c in cand:
        if r and c - r[-1] < min_gap:
            if ecg_hp[c] > ecg_hp[r[-1]]:
                r[-1] = c
        else:
            r.append(c)
    r_idx = np.array(r, dtype=int)
    shift = np.zeros(r_idx.size)
    inner = (r_idx > 0) & (r_idx < ecg_hp.size - 1)
    a, p, b = ecg_hp[r_idx[inner] - 1], ecg_hp[r_idx[inner]], ecg_hp[r_idx[inner] + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ps = 0.5 * (a - b) / (a - 2 * p + b)
    ps[~np.isfinite(ps)] = 0
    shift[inner] = np.clip(ps, -0.5, 0.5)
    r_t = heka_t[r_idx] + shift / fs
    return r_idx, r_t, ecg_hp, thresh


def r_peaks_nik_mattia(ecg, heka_t, fs, band, min_prom, max_width_sec, min_dist_sec, invert):
    """'nikMattia' R peaks: band-pass + findpeaks, no beat rejection.
    Returns (rIdx 0-based, rT in HEKA s, filtered ECG)."""
    if invert:
        ecg = -ecg
    ecg_hp = bandpass(ecg, band, fs)
    # findpeaks(ecgHP, fs, ...) works in seconds; here in samples
    _, idx = findpeaks(ecg_hp, min_prominence=min_prom,
                       min_distance=min_dist_sec * fs, max_width=max_width_sec * fs)
    peak_sec = idx / fs                                   # findpeaks x axis starts at 0
    r_t = heka_t[0] + peak_sec
    return idx, r_t, ecg_hp


def interp_nan(x, xp, fp):
    """interp1(xp, fp, x, 'linear', NaN)."""
    xp = np.asarray(xp, float)
    fp = np.asarray(fp, float)
    if xp.size < 2:
        return np.full(np.shape(x), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = np.interp(x, xp, fp, left=np.nan, right=np.nan)
    return y
