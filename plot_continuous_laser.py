"""ECG and heart rate through long continuous laser trains, straight from the HEKA file.

For a recording whose laser runs in long blocks (tens of seconds) rather than the short
bursts of the opto protocol, this finds every block, detects the R peaks the same way the
merge does ("nikMattia": band-pass + findpeaks), and draws, for each block:

  left    the ECG over the whole window
  middle  the first ZOOM_S of the train, so capture of individual pulses is visible
  right   the beat-by-beat heart rate (60 / RR)

The laser adds its own artefact to the ECG, which costs and invents R peaks, and every
invented one shortens an interval and so raises the rate. Intervals that fail the merge's
own plausibility test (flag_bad_ibi over HR_RANGE) are therefore drawn in grey and left
out of the red line and of every number quoted, and the share of them is printed per
block: when it rises inside the train, read the median rather than the mean.

Underneath, every block's heart rate on one axis with their mean, so a change that
repeats over blocks can be told from one that does not.

It needs only the HEKA .mat: no merge, no cell traces, no laser-train table.

  python plot_continuous_laser.py <session folder> [-o out.png] [--pre 20] [--post 20]
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import extract_heka_data_grin as E
from heart_rate import flag_bad_ibi, r_peaks_nik_mattia

BLOCK_GAP_S = 5.0          # laser off for longer than this starts a new block
MIN_BLOCK_S = 5.0          # blocks shorter than this are not "continuous" and are skipped
ZOOM_S = 2.0               # s of the train shown close up
PRE_S, POST_S = 20.0, 20.0  # s of ECG shown before and after the block
# the merge's own R-peak settings, so the beats here are the beats there
NM_BAND, NM_PROM, NM_WIDTH, NM_DIST, NM_INVERT = (8, 30), 0.15, 0.15, 0.05, False
HR_RANGE = (250, 900)      # bpm, the plausible range an interval is tested against
LASER = "#1f77b4"


def blocks(t, las):
    """Start and end time of each run of laser pulses, and the pulse times."""
    up = np.flatnonzero((las[1:] > 0.5) & (las[:-1] <= 0.5)) + 1
    if not up.size:
        return []
    pt = t[up]
    starts = np.r_[0, np.flatnonzero(np.diff(pt) > BLOCK_GAP_S) + 1]
    out = []
    for i, s in enumerate(starts):
        e = starts[i + 1] - 1 if i + 1 < starts.size else pt.size - 1
        if pt[e] - pt[s] >= MIN_BLOCK_S:
            out.append((pt[s], pt[e], pt[s:e + 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-o", default=None)
    ap.add_argument("--pre", type=float, default=PRE_S)
    ap.add_argument("--post", type=float, default=POST_S)
    a = ap.parse_args()

    heka = [h for h in sorted(glob.glob(os.path.join(a.folder, "*.mat")))
            if "hekaAligned" not in os.path.basename(h)]
    if not heka:
        sys.exit(f"no HEKA .mat in {a.folder}")
    h = E.extract_heka_data_grin(heka[0], plot=False, verbose=False)
    crop = h["extractedMatGRINcrop"]
    t = crop[:, 0] / 1000.0
    fs = 1.0 / float(np.median(np.diff(t)))
    ecg = crop[:, h["outTitles"].index("ECG")].astype(float)
    las = crop[:, h["outTitles"].index("Laser")].astype(float)

    bl = blocks(t, las)
    if not bl:
        sys.exit("no laser block found")
    _, r_t, _ = r_peaks_nik_mattia(ecg, t, fs, NM_BAND, NM_PROM, NM_WIDTH, NM_DIST, NM_INVERT)
    rr = np.diff(r_t)
    bt, hr = r_t[1:], 60.0 / rr
    bad = flag_bad_ibi(rr, tuple(sorted(60.0 / np.asarray(HR_RANGE, float))))
    rate = 1.0 / np.median(np.diff(bl[0][2]))
    print(f"{os.path.basename(heka[0])}: {len(bl)} laser blocks, "
          f"{bl[0][1] - bl[0][0]:.1f} s each at {rate:.1f} Hz, {r_t.size} R peaks")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(bl)
    fig = plt.figure(figsize=(15, 2.1 * n + 3.4))
    gs = fig.add_gridspec(n + 1, 3, width_ratios=[2.6, 1, 2.2],
                          height_ratios=[1] * n + [1.6], hspace=0.55, wspace=0.2,
                          left=0.055, right=0.99, top=1 - 0.5 / (2.1 * n + 3.4),
                          bottom=0.5 / (2.1 * n + 3.4))
    allhr = []
    for i, (on, off, pulses) in enumerate(bl):
        d = off - on
        lo, hi = on - a.pre, off + a.post
        s = (t >= lo) & (t <= hi)
        k = (bt >= lo) & (bt <= hi)
        base = (bt >= on - d) & (bt < on) & ~bad
        during = (bt >= on) & (bt <= off) & ~bad
        allb = (bt >= on - d) & (bt < on)
        alld = (bt >= on) & (bt <= off)
        b0 = float(np.median(hr[base])) if base.any() else np.nan
        d0 = float(np.median(hr[during])) if during.any() else np.nan
        print(f"  block {i + 1}: {on:7.1f} s, {d:.1f} s, {pulses.size} pulses;  "
              f"median HR {b0:.0f} -> {d0:.0f} bpm ({d0 - b0:+.0f}),  "
              f"mean {np.mean(hr[base]):.0f} -> {np.mean(hr[during]):.0f},  "
              f"beats {allb.sum()} -> {alld.sum()},  "
              f"rejected intervals {100 * bad[allb].mean():.1f}% -> "
              f"{100 * bad[alld].mean():.1f}%")

        ax = fig.add_subplot(gs[i, 0])
        ax.plot(t[s] - on, ecg[s], "k", lw=0.25)
        ax.axvspan(0, d, color=LASER, alpha=0.15, lw=0)
        ax.set_ylabel(f"block {i + 1}\nECG", fontsize=9)
        ax.set_xlim(lo - on, hi - on)

        z = (t >= on - 0.25) & (t <= on + ZOOM_S)
        az = fig.add_subplot(gs[i, 1])
        az.plot(t[z] - on, ecg[z], "k", lw=0.6)
        az.axvspan(0, ZOOM_S, color=LASER, alpha=0.15, lw=0)
        for p in pulses[pulses <= on + ZOOM_S]:
            az.axvline(p - on, color=LASER, lw=0.6, alpha=0.7)
        rr = r_t[(r_t >= on - 0.25) & (r_t <= on + ZOOM_S)]
        az.plot(rr - on, np.interp(rr, t, ecg), "v", color="#c0392b", ms=4)
        az.set_xlim(-0.25, ZOOM_S)
        if i == 0:
            az.set_title(f"first {ZOOM_S:g} s of the train", fontsize=9)

        ah = fig.add_subplot(gs[i, 2])
        ah.plot(bt[k & bad] - on, hr[k & bad], ".", color="0.7", ms=2.5,
                label="rejected interval")
        ah.plot(bt[k & ~bad] - on, hr[k & ~bad], "-", color="#c0392b", lw=0.9)
        ah.axvspan(0, d, color=LASER, alpha=0.15, lw=0)
        ah.axhline(b0, color="0.5", ls="--", lw=0.9)
        ah.axhline(rate * 60, color=LASER, ls=":", lw=1.1)
        ah.set_ylabel("HR (bpm)", fontsize=9)
        ah.set_xlim(lo - on, hi - on)
        if i == 0:
            ah.set_title(f"beat by beat, grey = rejected (dashed = median before, "
                         f"dotted = {rate * 60:.0f} bpm, the pulse rate)", fontsize=9)
        ah.text(0.99, 0.04, f"rejected {100 * bad[alld].mean():.0f}% in the train, "
                f"{100 * bad[allb].mean():.0f}% before", transform=ah.transAxes,
                ha="right", va="bottom", fontsize=7.5, color="0.4")
        for x in (ax, az, ah):
            x.tick_params(labelsize=8)
            for sp in ("top", "right"):
                x.spines[sp].set_visible(False)
            if i == n - 1:
                x.set_xlabel("time from laser onset (s)", fontsize=9)
        allhr.append((bt[k & ~bad] - on, hr[k & ~bad]))

    ax = fig.add_subplot(gs[n, :])
    tt = np.arange(-a.pre, (bl[0][1] - bl[0][0]) + a.post, 0.25)
    stack = []
    for i, (x, y) in enumerate(allhr):
        ax.plot(x, y, lw=0.7, alpha=0.55, label=f"block {i + 1}")
        stack.append(np.interp(tt, x, y, left=np.nan, right=np.nan))
    m = np.nanmean(np.vstack(stack), 0)
    ax.plot(tt, m, "k", lw=2.4, label="mean")
    ax.axvspan(0, bl[0][1] - bl[0][0], color=LASER, alpha=0.15, lw=0)
    ax.axhline(rate * 60, color=LASER, ls=":", lw=1.2)
    ax.set_xlim(-a.pre, (bl[0][1] - bl[0][0]) + a.post)
    ax.set_xlabel("time from laser onset (s)")
    ax.set_ylabel("HR (bpm)")
    ax.legend(fontsize=8, frameon=False, ncol=len(bl) + 1, loc="upper left")
    ax.set_title("every block and their mean, rejected intervals left out", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    mouse = os.path.basename(os.path.normpath(a.folder))
    expt = os.path.basename(os.path.dirname(os.path.normpath(a.folder)))
    fig.suptitle(f"{expt}  {mouse}: ECG and heart rate through {len(bl)} continuous "
                 f"{bl[0][1] - bl[0][0]:.0f} s laser trains at {rate:.1f} Hz",
                 fontsize=12, y=1 - 0.12 / (2.1 * n + 3.4))
    out = a.o or os.path.join(a.folder, f"{mouse}_continuous_laser_ecg_hr.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
