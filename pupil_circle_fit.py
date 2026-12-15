"""
pupilCircleFit.m in Python: fit a circle to the DeepLabCut pupil points of every video
frame, clean the radius (few points, blinks, poor fits, moving-median outliers) and
save <name>_circlefit.csv next to the input.
"""
import os

import numpy as np

from matlab_compat import isoutlier_movmedian, movmax

SETTINGS = dict(
    conf_thresh=0.99,   # points with likelihood < this are set to NaN
    min_points=6,       # step 1: minimum good points for a fit
    blink_min_bad=3,    # step 2: a blink if >= this many points are low-confidence
    blink_pad=2,        # step 2: also remove this many frames before / after a blink
    max_rel_resid=0.1,  # step 3: reject fits whose RMS point scatter > this x radius
    do_outliers=True,   # step 4: remove spikes from the moving median
    outlier_win=31,     # step 4: moving-median window (frames)
    outlier_k=5,        # step 4: threshold in scaled MADs
    do_fill_gaps=False, # step 5: interpolate short NaN gaps
    max_gap_fill=10,    # step 5: longest gap filled (frames)
)


def find_pupil_file(folder):
    names = [f for f in sorted(os.listdir(folder))
             if "zoompup" in f and f.lower().endswith(".csv")
             and not f.startswith("._") and not f.endswith("_circlefit.csv")]
    if not names:
        raise FileNotFoundError(f'No pupil CSV (*zoompup*.csv) found in:\n  {folder}')
    if len(names) > 1:
        raise RuntimeError(f"Found {len(names)} pupil CSVs (*zoompup*.csv) in:\n  {folder}\n"
                           "Keep only one of:\n  " + "\n  ".join(names))
    return os.path.join(folder, names[0])


def fit_circle(x, y):
    """Algebraic least-squares circle (Kasa): x^2 + y^2 + D x + E y + F = 0."""
    A = np.column_stack([x, y, np.ones_like(x)])
    p = np.linalg.lstsq(A, -(x ** 2 + y ** 2), rcond=None)[0]
    xc, yc = -p[0] / 2, -p[1] / 2
    return xc, yc, np.sqrt(xc ** 2 + yc ** 2 - p[2])


def _fill_gaps(x, max_gap):
    """fillmissing(x, 'linear', 'MaxGap', max_gap): interior gaps of <= max_gap frames."""
    x = x.copy()
    nan = np.isnan(x)
    good = np.flatnonzero(~nan)
    if good.size < 2:
        return x
    for a, b in zip(good[:-1], good[1:]):
        if b - a > 1 and (b - a) <= max_gap:       # MaxGap: distance between known points
            x[a + 1:b] = np.interp(np.arange(a + 1, b), [a, b], [x[a], x[b]])
    return x


def pupil_circle_fit(path, settings=None, verbose=True):
    """Returns (diameter per video frame, cleaned, NaN where removed; results dict)."""
    S = dict(SETTINGS, **(settings or {}))
    if verbose:
        print(f"Loading {os.path.basename(path)}")
    data = np.genfromtxt(path, delimiter=",", skip_header=3)
    data = np.atleast_2d(data)
    frame = data[:, 0]
    n = data.shape[0]
    n_pts = (data.shape[1] - 1) // 3
    xcols = 1 + 3 * np.arange(n_pts)
    X, Y, conf = data[:, xcols].copy(), data[:, xcols + 1].copy(), data[:, xcols + 2]
    with np.errstate(invalid="ignore"):
        bad = conf < S["conf_thresh"]
    X[bad] = np.nan
    Y[bad] = np.nan
    if verbose:
        print(f"Points set to NaN (likelihood < {S['conf_thresh']:g}): {100 * bad.mean():.1f}%")

    xc, yc, radius, rel = (np.full(n, np.nan) for _ in range(4))
    n_valid = (~bad).sum(1)
    for i in range(n):
        ok = ~np.isnan(X[i]) & ~np.isnan(Y[i])
        if ok.sum() >= 3:
            xi, yi = X[i, ok], Y[i, ok]
            xc[i], yc[i], radius[i] = fit_circle(xi, yi)
            rel[i] = np.sqrt(np.mean((np.hypot(xi - xc[i], yi - yc[i]) - radius[i]) ** 2)) / radius[i]
    radius_raw = radius.copy()

    rej_few = (n_valid < S["min_points"]) & ~np.isnan(radius)
    radius[rej_few] = np.nan
    blink = bad.sum(1) >= S["blink_min_bad"]
    blink = movmax(blink.astype(float), 2 * S["blink_pad"] + 1) > 0
    rej_blink = blink & ~np.isnan(radius)
    radius[blink] = np.nan
    with np.errstate(invalid="ignore"):
        rej_resid = (rel > S["max_rel_resid"]) & ~np.isnan(radius)
    radius[rej_resid] = np.nan
    rej_out = np.zeros(n, bool)
    if S["do_outliers"]:
        rej_out = isoutlier_movmedian(radius, S["outlier_win"], S["outlier_k"]) & ~np.isnan(radius)
        radius[rej_out] = np.nan
    if S["do_fill_gaps"]:
        radius = _fill_gaps(radius, S["max_gap_fill"])
    if verbose:
        print(f"Step 1: frames removed with < {S['min_points']} good points: {rej_few.sum()}")
        print(f"Step 2: frames removed as blinks (+/- {S['blink_pad']} frames): {rej_blink.sum()}")
        print(f"Step 3: frames removed for poor fit (rel. residual > {S['max_rel_resid']:g}): "
              f"{rej_resid.sum()}")
        print(f"Step 4: frames removed as moving-median outliers: {rej_out.sum()}")
    lost = np.isnan(radius) & ~np.isnan(radius_raw)
    xc[lost] = np.nan
    yc[lost] = np.nan
    diameter = 2 * radius
    if verbose:
        print(f"Total frames without a valid radius: {np.isnan(radius).sum()} of {n} "
              f"({100 * np.isnan(radius).mean():.2f}%)")

    res = {"frame": frame, "centerX": xc, "centerY": yc, "radiusRaw": radius_raw,
           "diameterRaw": 2 * radius_raw, "radius": radius, "diameter": diameter,
           "nValidPoints": n_valid, "relResidual": rel, "removedFewPoints": rej_few,
           "removedBlink": rej_blink, "removedPoorFit": rej_resid, "removedOutlier": rej_out}
    out = os.path.splitext(path)[0] + "_circlefit.csv"
    keys = list(res)
    with open(out, "w") as f:
        f.write(",".join(keys) + "\n")
        for i in range(n):
            vals = []
            for k in keys:
                v = res[k][i]
                if isinstance(v, (bool, np.bool_)):
                    vals.append("1" if v else "0")
                elif np.isnan(v):
                    vals.append("NaN")
                else:
                    vals.append(f"{v:.10g}")
            f.write(",".join(vals) + "\n")
    if verbose:
        print(f"Saved results to {out}")
    return diameter, res
