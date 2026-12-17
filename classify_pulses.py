"""Every individual laser pulse scored keep / misfire / reject, for a whole experiment.

The merge's burst model labels a whole train of 8 pulses. This applies the same test to
each pulse on its own, so a train that captures only part way through is not scored as
one thing. The rule is the model's: on the median high-passed ECG (ecg minus a 200 ms
moving median), the segment of one pulse period after each pulse is

  reject   unscorable: the raw segment is clipped or flat past the model's thresholds,
           or the burst has no usable pre/post baseline
  keep     captured: its correlation with the median of the burst's other segments is
           over CAP_CORR and its peak-to-peak is over CAP_AMP x the baseline
  misfire  anything else: a pulse that was scorable and did not capture

Bursts are runs of pulses closer together than BURST_GAP_S, and runs (the 5 minute
blocks) are bursts separated by more than RUN_GAP_S.

  python classify_pulses.py <experiment folder> [-o out.png] [--mouse m949]

It reads only the HEKA .mat of each mouse folder: no merge is needed. Where the GRIN
sync is missing the whole recording is used instead of the cropped part, and that is
reported.
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import extract_heka_data_grin as E
from ecg_burst_model import _clip_frac, _flat_frac, _pulse_template_corr, _tile_ptp
from matlab_compat import mround_int, movmedian, nanmedian

BURST_GAP_S = 0.5          # pulses further apart than this start a new burst
RUN_GAP_S = 10.0           # bursts further apart than this start a new run (they repeat
                           # every 2 s inside a run, so this has to be well above that)
CAP_CORR = 0.6             # the model's capture test: correlation with the burst template
CAP_AMP = 1.2              # ... and peak-to-peak over the baseline
CLIP_FRAC = 0.3            # a pulse segment more clipped than this is unscorable
FLAT_FRAC = 0.05           # ... or flatter than this
PRE_WIN, POST_WIN = (-1.0, 0.0), (0.6, 1.9)   # s from burst onset, for the baseline
LABELS = ("keep", "misfire", "reject")
COLOUR = {"keep": "#2ca02c", "misfire": "#ff9900", "reject": "#999999"}


def load_heka(path):
    """The cropped recording, or the whole one when there is no GRIN sync."""
    try:
        return E.extract_heka_data_grin(path, plot=False, verbose=False), True
    except RuntimeError as err:
        if "sync" not in str(err):
            raise
        orig = E.sync_on_off
        E.sync_on_off = lambda trace, name: (0, len(trace) - 1)
        try:
            return E.extract_heka_data_grin(path, plot=False, verbose=False), False
        finally:
            E.sync_on_off = orig


def group(x, gap):
    """Start index of each run of x whose steps are at most gap."""
    return np.r_[0, np.flatnonzero(np.diff(x) > gap) + 1] if x.size else np.array([], int)


def score(folder):
    heka = [h for h in sorted(glob.glob(os.path.join(folder, "*.mat")))
            if "hekaAligned" not in os.path.basename(h)]
    if not heka:
        return None
    h, cropped = load_heka(heka[0])
    crop = h["extractedMatGRINcrop"]
    t = crop[:, 0] / 1000.0
    fs = 1.0 / float(np.median(np.diff(t)))
    ecg = crop[:, h["outTitles"].index("ECG")].astype(float)
    las = crop[:, h["outTitles"].index("Laser")].astype(float)
    hp = ecg - movmedian(ecg, mround_int(0.2 * fs))

    rise = np.flatnonzero((las[1:] > 0.5) & (las[:-1] <= 0.5)) + 1
    if rise.size < 2:
        return None
    pt = t[rise]
    bst = group(pt, BURST_GAP_S)
    on = pt[bst]
    run_of_burst = np.cumsum(np.r_[0, np.diff(on) > RUN_GAP_S])

    rows = []
    for b, s0 in enumerate(bst):
        e0 = bst[b + 1] - 1 if b + 1 < bst.size else pt.size - 1
        pul = rise[s0:e0 + 1]
        if pul.size < 2:
            continue
        per = mround_int(np.median(np.diff(pul)))
        o = pt[s0]
        i_pre = np.flatnonzero((t >= o + PRE_WIN[0]) & (t < o + PRE_WIN[1]))
        i_post = np.flatnonzero((t >= o + POST_WIN[0]) & (t < o + POST_WIN[1]))
        base = nanmedian(np.r_[_tile_ptp(hp[i_pre], per), _tile_ptp(hp[i_post], per)])
        cc = _pulse_template_corr(hp, pul, per)
        for k, p0 in enumerate(pul):
            seg_hp = hp[p0:min(p0 + per, hp.size)]
            seg_raw = ecg[p0:min(p0 + per, ecg.size)]
            ratio = ((np.nanmax(seg_hp) - np.nanmin(seg_hp)) / base
                     if base > 0 and seg_hp.size else np.nan)
            if (not base > 0 or not np.isfinite(ratio)
                    or _clip_frac(seg_raw) > CLIP_FRAC or _flat_frac(seg_raw, fs) > FLAT_FRAC):
                lab = "reject"
            elif k < cc.size and cc[k] > CAP_CORR and ratio > CAP_AMP:
                lab = "keep"
            else:
                lab = "misfire"
            rows.append((int(run_of_burst[b]) + 1, b + 1, k + 1, float(pt[s0 + k]),
                         float(ratio), float(cc[k]) if k < cc.size else np.nan, lab))
    return {"rows": rows, "cropped": cropped, "file": os.path.basename(heka[0]),
            "rate": 1.0 / float(np.median(np.diff(pt[:min(9, pt.size)]))),
            "nburst": bst.size, "nrun": int(run_of_burst[-1]) + 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("-o", default=None)
    ap.add_argument("--mouse", default=None)
    a = ap.parse_args()

    mice = sorted(d for d in os.listdir(a.root)
                  if os.path.isdir(os.path.join(a.root, d))
                  and (a.mouse is None or d == a.mouse))
    data, skipped = {}, []
    for m in mice:
        r = score(os.path.join(a.root, m))
        if r is None:
            skipped.append(m)
            continue
        data[m] = r
        lab = [x[6] for x in r["rows"]]
        n = len(lab)
        print(f"{m}: {r['file']}{'' if r['cropped'] else '   [no GRIN sync, whole recording]'}")
        print(f"   {r['nrun']} runs, {r['nburst']} bursts, {n} pulses at {r['rate']:.1f} Hz;  "
              + ",  ".join(f"{k} {lab.count(k)} ({100 * lab.count(k) / n:.1f}%)"
                           for k in LABELS))
    if skipped:
        print("no HEKA file, left out:", ", ".join(skipped))
    if not data:
        sys.exit("nothing to plot")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(data)
    fig, axs = plt.subplots(n, 3, figsize=(15, 2.5 * n), squeeze=False,
                            gridspec_kw={"width_ratios": [2.6, 1.0, 1.0], "hspace": 0.55,
                                         "wspace": 0.24, "left": 0.06, "right": 0.99,
                                         "top": 1 - 0.55 / (2.5 * n),
                                         "bottom": 0.55 / (2.5 * n)})
    for i, (m, r) in enumerate(sorted(data.items())):
        rows = r["rows"]
        run = np.array([x[0] for x in rows])
        burst = np.array([x[1] for x in rows])
        pos = np.array([x[2] for x in rows])
        tt = np.array([x[3] for x in rows])
        lab = np.array([x[6] for x in rows])

        # keep fraction of each burst, over the recording
        ax = axs[i][0]
        ub = np.unique(burst)
        kf = np.array([np.mean(lab[burst == b] == "keep") for b in ub])
        rf = np.array([np.mean(lab[burst == b] == "reject") for b in ub])
        bt = np.array([tt[burst == b][0] for b in ub])
        ax.plot(bt / 60, 100 * kf, ".", color=COLOUR["keep"], ms=3, label="keep")
        ax.plot(bt / 60, 100 * rf, ".", color=COLOUR["reject"], ms=2, label="reject")
        for u in np.unique(run):
            s = tt[run == u]
            ax.axvspan(s.min() / 60, s.max() / 60, color="#1f77b4", alpha=0.08, lw=0)
        ax.set_ylim(-4, 104)
        ax.set_ylabel(f"{m}\n% of burst", fontsize=9)
        if i == 0:
            ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
            ax.set_title("each burst over the recording (shaded = a 5 min run)", fontsize=9)

        # per run, the share of each label
        ax = axs[i][1]
        ur = np.unique(run)
        bottom = np.zeros(ur.size)
        for k in LABELS:
            v = np.array([100 * np.mean(lab[run == u] == k) for u in ur])
            ax.bar(ur, v, bottom=bottom, color=COLOUR[k], width=0.75, label=k)
            bottom += v
        ax.set_xticks(ur)
        ax.set_ylim(0, 100)
        ax.set_xlabel("run", fontsize=9)
        ax.set_ylabel("% of pulses", fontsize=9)
        if i == 0:
            ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower center")
            ax.set_title("by run", fontsize=9)

        # keep rate against the pulse's place in its burst
        ax = axs[i][2]
        up = np.unique(pos)
        ax.plot(up, [100 * np.mean(lab[pos == p] == "keep") for p in up], "-o",
                color=COLOUR["keep"], ms=4)
        ax.set_ylim(-4, 104)
        ax.set_xticks(up)
        ax.set_xlabel("pulse in the burst", fontsize=9)
        ax.set_ylabel("% keep", fontsize=9)
        if i == 0:
            ax.set_title("by position in the burst", fontsize=9)
        for x in axs[i]:
            x.tick_params(labelsize=8)
            for sp in ("top", "right"):
                x.spines[sp].set_visible(False)
        if i == n - 1:
            axs[i][0].set_xlabel("time (min)", fontsize=9)

    expt = os.path.basename(os.path.normpath(a.root))
    r0 = next(iter(data.values()))
    fig.suptitle(f"{expt}: every pulse scored keep / misfire / reject "
                 f"({r0['nburst']} bursts of 8 pulses over {r0['nrun']} runs, "
                 f"{r0['rate']:.1f} Hz)", fontsize=12, y=1 - 0.13 / (2.5 * n))
    out = a.o or os.path.join(a.root, "pulse_labels.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)

    csv_path = os.path.splitext(out)[0] + ".csv"
    with open(csv_path, "w", newline="") as fh:
        fh.write("mouse,run,burst,pulseInBurst,timeS,ampRatio,templateCorr,label\n")
        for m, r in sorted(data.items()):
            for x in r["rows"]:
                fh.write("%s,%d,%d,%d,%.4f,%.3f,%.3f,%s\n" % ((m,) + x))
    print("saved", csv_path)


if __name__ == "__main__":
    main()
