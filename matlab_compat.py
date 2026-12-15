"""
MATLAB functions used by the alignment scripts, reimplemented so the Python port gives the
same numbers: rounding, moving-window statistics with MATLAB's window and edge rules,
prctile, discretize, isoutlier (movmedian), findpeaks and bandpass.

Indices are 0-based everywhere in Python; only files written for MATLAB are 1-based.
"""
import numpy as np


def mround(x):
    """MATLAB round: halves away from zero (NumPy rounds halves to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def mround_int(x):
    r = mround(x)
    return r.astype(int) if np.ndim(r) else int(r)


def _window_bounds(n, k):
    """MATLAB moving-window extents for window length k (shrinking at the ends):
    odd k: (k-1)/2 before and after; even k: k/2 before, k/2-1 after."""
    k = int(k)
    if k < 1:
        raise ValueError("window length must be >= 1")
    before = k // 2 if k % 2 == 0 else (k - 1) // 2
    after = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    idx = np.arange(n)
    return np.maximum(idx - before, 0), np.minimum(idx + after, n - 1)


def movmean(x, k, omitnan=True):
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return x.copy()
    lo, hi = _window_bounds(n, k)
    valid = ~np.isnan(x)
    xs = np.where(valid, x, 0.0) if omitnan else x
    cs = np.r_[0.0, np.cumsum(xs)]
    cn = np.r_[0, np.cumsum(valid if omitnan else np.ones(n, bool))]
    s = cs[hi + 1] - cs[lo]
    c = cn[hi + 1] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    out[c == 0] = np.nan
    return out


def _moving_apply(x, k, func):
    """Apply func(window_matrix, axis=1) over MATLAB-shaped windows, NaN-padded."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return x.copy()
    k = int(k)
    before = k // 2 if k % 2 == 0 else (k - 1) // 2
    after = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    padded = np.r_[np.full(before, np.nan), x, np.full(after, np.nan)]
    out = np.empty(n)
    chunk = max(1, 2_000_000 // max(k, 1))           # bound memory for long signals
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        win = np.lib.stride_tricks.sliding_window_view(padded[s:e + before + after], k)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[s:e] = func(win, axis=1)
    return out


def movmedian(x, k):
    """movmedian(x, k, 'omitnan') with shrinking end windows."""
    return _moving_apply(x, k, np.nanmedian)


def movmax(x, k):
    return _moving_apply(x, k, np.nanmax)


def prctile(x, p):
    """MATLAB prctile (midpoint / 'hazen' interpolation, NaNs removed)."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan if np.ndim(p) == 0 else np.full(np.shape(p), np.nan)
    return np.percentile(x, p, method="hazen")


def local_prctile(x, p):
    """localPrctile in the MATLAB scripts (no interpolation; 0 if all NaN)."""
    x = np.sort(np.asarray(x, dtype=float).ravel())
    x = x[~np.isnan(x)]
    if x.size == 0:
        return 0.0
    i = int(mround(p / 100 * x.size))
    return float(x[max(1, min(x.size, i)) - 1])


def nanmax(x):
    x = np.asarray(x, dtype=float)
    return np.nan if x.size == 0 or np.all(np.isnan(x)) else float(np.nanmax(x))


def nanmin(x):
    x = np.asarray(x, dtype=float)
    return np.nan if x.size == 0 or np.all(np.isnan(x)) else float(np.nanmin(x))


def nanmean(x):
    x = np.asarray(x, dtype=float)
    return np.nan if x.size == 0 or np.all(np.isnan(x)) else float(np.nanmean(x))


def nanmedian(x):
    x = np.asarray(x, dtype=float)
    return np.nan if x.size == 0 or np.all(np.isnan(x)) else float(np.nanmedian(x))


def mean(x):
    """MATLAB mean (NaN propagates, empty -> NaN)."""
    x = np.asarray(x, dtype=float)
    return np.nan if x.size == 0 else float(np.mean(x))


def std(x, omitnan=False):
    """MATLAB std (N-1 normalisation; a single value gives 0)."""
    x = np.asarray(x, dtype=float).ravel()
    if omitnan:
        x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    if x.size == 1:
        return 0.0
    return float(np.std(x, ddof=1))


def discretize(x, edges):
    """MATLAB discretize: bin j for edges[j] <= x < edges[j+1], the last bin also
    includes edges[-1]. Returns 0-based bins with -1 outside (MATLAB: NaN)."""
    x = np.asarray(x, dtype=float)
    edges = np.asarray(edges, dtype=float)
    b = np.searchsorted(edges, x, side="right") - 1
    nb = edges.size - 1
    b[x == edges[-1]] = nb - 1
    b[(b < 0) | (b >= nb) | np.isnan(x)] = -1
    return b


def mode_smallest(v):
    """MATLAB mode: most frequent value, the smallest on ties."""
    vals, counts = np.unique(v, return_counts=True)
    return vals[np.argmax(counts)]          # unique() sorts, argmax takes the first


def isoutlier_movmedian(x, window, threshold):
    """isoutlier(x, 'movmedian', window, 'ThresholdFactor', threshold): more than
    threshold scaled MADs from the moving median (NaNs ignored)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    k = int(window)
    before = k // 2 if k % 2 == 0 else (k - 1) // 2
    after = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    padded = np.r_[np.full(before, np.nan), x, np.full(after, np.nan)]
    win = np.lib.stride_tricks.sliding_window_view(padded, k)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=1)
        mad = np.nanmedian(np.abs(win - med[:, None]), axis=1)
    c = 1.4826022185056018                 # -1 / (sqrt(2) * erfcinv(3/2))
    lower = med - threshold * c * mad
    upper = med + threshold * c * mad
    with np.errstate(invalid="ignore"):
        return (x > upper) | (x < lower)


# --------------------------------------------------------------------------------------
# findpeaks
# --------------------------------------------------------------------------------------
def findpeaks(y, min_prominence=None, min_distance=None, max_width=None):
    """MATLAB findpeaks(y, 'MinPeakProminence', p, 'MinPeakDistance', d,
    'MaxPeakWidth', w) with d and w in samples. Like MATLAB (and unlike SciPy), the
    prominence and width tests come first and the distance test last (keeping the
    tallest peaks, removing neighbours within <= d samples). Flat peaks are placed on
    their first sample. Returns (values, 0-based indices)."""
    from scipy.signal import find_peaks, peak_widths
    y = np.asarray(y, dtype=float).ravel()
    if y.size < 3:
        return np.array([]), np.array([], dtype=int)
    ys = np.where(np.isnan(y), -np.inf, y)
    pk, props = find_peaks(ys, plateau_size=(None, None))
    if pk.size == 0:
        return np.array([]), np.array([], dtype=int)
    left = props["left_edges"]
    if min_prominence is not None:
        if not np.isfinite(min_prominence):
            return np.array([]), np.array([], dtype=int)
        from scipy.signal import peak_prominences
        prom = peak_prominences(ys, pk)[0]
        keep = prom >= min_prominence
        pk, left = pk[keep], left[keep]
    if max_width is not None and pk.size:
        w = peak_widths(ys, pk, rel_height=0.5)[0]
        keep = w <= max_width
        pk, left = pk[keep], left[keep]
    idx = left                                   # MATLAB reports a flat peak's first sample
    if min_distance is not None and idx.size > 1:
        order = np.argsort(-y[idx], kind="stable")
        removed = np.zeros(idx.size, bool)
        for i in order:
            if removed[i]:
                continue
            near = (idx >= idx[i] - min_distance) & (idx <= idx[i] + min_distance)
            near[i] = False
            removed |= near
        idx = idx[~removed]
    idx = np.sort(idx)
    return y[idx], idx


# --------------------------------------------------------------------------------------
# bandpass
# --------------------------------------------------------------------------------------
def bandpass(x, band, fs, steepness=0.85, stop_atten=60.0):
    """MATLAB bandpass(x, band, fs): linear-phase FIR with 60 dB stopband attenuation and
    transition bands set by Steepness 0.85, applied once with the group delay removed
    (zero phase). Kaiser-window design; MATLAB's own minimum-order design can differ
    slightly in the filter length."""
    from scipy.signal import firwin, kaiserord
    x = np.asarray(x, dtype=float)
    nyq = fs / 2.0
    w1, w2 = band[0] / nyq, band[1] / nyq
    tw1 = (1 - steepness) * w1                       # lower transition width
    tw2 = (1 - steepness) * (1 - w2)                 # upper transition width
    width = min(tw1, tw2)
    numtaps, beta = kaiserord(stop_atten, width)
    numtaps |= 1                                     # odd length: integer delay
    f1 = (w1 - tw1 / 2)                              # cut-offs mid-transition
    f2 = (w2 + tw2 / 2)
    h = firwin(numtaps, [f1, f2], window=("kaiser", beta), pass_zero=False, fs=2.0)
    delay = (numtaps - 1) // 2
    xm = np.mean(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0
    xp = np.where(np.isfinite(x), x, xm)
    y = np.convolve(xp, h, mode="full")[delay:delay + x.size]
    return y
