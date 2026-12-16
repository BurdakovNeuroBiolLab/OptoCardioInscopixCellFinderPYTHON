"""
Laser-train responses of the cells tracked across two days (track_cells_across_days.py),
with heart rate, pupil and running, split by the keep / misfire decision of each train.

One figure per mouse, two columns per day (misfire, then keep), for every day that has a
_hekaAligned.mat with laser trains. Cells come from the tracking, so they are the ones
matched on at least MIN_DAYS days; a cell missing from one day leaves that column blank.
  A  (spans the two columns of a day) field of view of that day; its own ROIs solid, and
     dashed in the same colour the first day's ROIs moved into this day's frame with the
     saved alignment (on the first day's own panel, the second day's). Labels are the
     tracked cell numbers, with "r" if the cell was rejected on that day (e.g. 30r).
  B  heatmap: one row per tracked cell, its average response to the trains of that column
     (baseline = mean of the PRE_S before the train onset subtracted). Cells accepted on that
     day first in numerical order, then the rejected ones (below the white line), then the
     cells not found on that day (marked -, blank row).
  C  the average over the cells accepted on that day, and below it over the rejected ones;
     each panel also shows its own cells thin, in the ROI colours (mean +- SEM over cells).
  D  heart rate: every train in a thin line, the average thick; then pupil and running.
The laser train (TRAIN_S) is shaded. Window: PRE_S before to TRAIN_S + POST_S after the
onset of each train.

Needs, in the output folder of track_cells_across_days.py: <mouse>_tracked_cells.csv and
<mouse>_registration-transform.csv; and in each recording folder the CNMFe outputs and the
HEKA / pupil merge (<traces>_hekaAligned.mat from A_Parent_Align_Heka_Pupil_Inscopix.py).

    python plot_tracked_laser_responses.py testData --mouse m949 --tracking testData/tracking_auto
"""
import argparse
import csv
import os
import re
import sys

import numpy as np

PRE_S = 1.0      # window before the train onset (s)
TRAIN_S = 0.5    # train length (s), shaded
POST_S = 1.0     # window after the end of the train (s)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import track_cells_across_days as T  # noqa: E402


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load(root, mouse, tracking):
    T.INCLUDE_REJECTED = True
    sessions = T.find_sessions(root, re.compile(T.DAY_PATTERN, re.I))[mouse]
    days = [(day, files, T.load_day(files)) for day, files in sessions]
    cells = read_csv_rows(os.path.join(tracking, f"{mouse}_tracked_cells.csv"))
    tf = {r["day"]: np.array([float(r[k]) for k in ("a00", "a01", "t0", "a10", "a11", "t1")],
                             np.float32).reshape(2, 3)
          for r in read_csv_rows(os.path.join(tracking, f"{mouse}_registration-transform.csv"))}
    return days, cells, tf


def behaviour(D):
    """Per-frame pupil and running, and a beat-by-beat heart rate (60 / interval) from the
    R peaks, on the cell-trace timebase.

    hrDS in the merge is 60 / mean(interval) over a 3 s window (nikMattia,
    NM_HRV_WINDOW_SEC), which spreads a 500 ms laser train over +-1.5 s. With trains 2 s
    apart a window centred on a train holds one train and a window centred 1 s away holds
    two, so the pacing shows up as a dip of about 20 bpm on the train. The beat-by-beat
    rate has no window and shows the real response.
    """
    import scipy.io as sio
    path = D["beh"]["path"]
    m = sio.loadmat(path, squeeze_me=True,
                    variable_names=["t", "pupilDS", "runDS", "rT", "binStart", "stretch"])
    t = np.asarray(m["t"], float).ravel()
    out = {"t": t, "pupilDS": np.asarray(m["pupilDS"], float).ravel(),
           "runDS": np.asarray(m["runDS"], float).ravel()}
    r = np.asarray(m["rT"], float).ravel()                  # R peaks, HEKA seconds
    bin_start = np.asarray(m["binStart"], float).ravel()    # HEKA second of each trace frame
    r = t[0] + (r - bin_start[0]) / float(m["stretch"])     # -> cell-trace seconds
    out["hr_t"], out["hr"] = (r[:-1] + r[1:]) / 2, 60 / np.diff(r)
    return out


def epochs(t, x, onsets, tt):
    """x around every onset at the times tt (rows: trains); trains whose window does not
    fit in the recording are left out."""
    ok = [o for o in onsets if o + tt[0] >= t[0] and o + tt[-1] <= t[-1]]
    return np.array([np.interp(o + tt, t, x) for o in ok]).reshape(len(ok), len(tt))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="experiment folder (day folders with mouse folders)")
    p.add_argument("--mouse", required=True)
    p.add_argument("--tracking", help="output folder of track_cells_across_days.py "
                                      "(default: root)")
    p.add_argument("-o", "--out", help="output png (default: <tracking>/<mouse>_laser_responses.png)")
    a = p.parse_args(argv)
    tracking = a.tracking or a.root

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from scipy import ndimage

    days, cells, tf = load(a.root, a.mouse, tracking)
    skipped = [d for d, _, D in days if not (D["beh"] and D["beh"].get("trains"))]
    if skipped:
        print("no laser trains (run A_Parent_Align_Heka_Pupil_Inscopix.py): "
              + ", ".join(skipped))
    days = [d for d in days if d[2]["beh"] and d[2]["beh"].get("trains")]
    if not days:
        p.error(f"{a.mouse}: no day has a _hekaAligned.mat with laser trains")
    nd = len(days)
    dnames = [d for d, _, _ in days]
    n = len(cells)
    col = T.colours(n)
    # trace times in seconds (track_cells_across_days keeps them in minutes)
    tsec = {k: days[k][2]["t"] * 60.0 for k in range(nd)}
    dt = float(np.median(np.diff(tsec[0])))
    tt = np.arange(-PRE_S, TRAIN_S + POST_S + dt / 2, dt)
    base = tt < 0

    # ------------------------------------------------------------ responses per column
    #   a day gets a column per decision that it has trains for, so a day with no keep
    #   train takes one column, not an empty pair
    columns = []          # (day index, decision)
    for k in range(nd):
        for dec in ("misfire", "keep"):
            if any(tr["decision"] == dec for tr in days[k][2]["beh"]["trains"]):
                columns.append((k, dec))
    empty = [f"{dnames[k]} {dec}" for k in range(nd) for dec in ("misfire", "keep")
             if (k, dec) not in columns]
    if empty:
        print("no trains, column left out: " + ", ".join(empty))
    ncol = len(columns)
    res = {}
    for k, dec in columns:
        day, files, D = days[k]
        trains = [tr["onsetS"] for tr in D["beh"]["trains"] if tr["decision"] == dec]
        B = behaviour(D)
        rows, status = [], []
        for c in cells:
            name = c[day]
            if not name:                      # cell not found on this day
                rows.append(np.full(tt.size, np.nan)); status.append("")
                continue
            x = np.asarray(D["traces"][name], float)
            bad = ~np.isfinite(x)
            if bad.any():
                x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
            e = epochs(tsec[k], x, trains, tt)
            e = e - e[:, base].mean(1, keepdims=True) if len(e) else e
            rows.append(e.mean(0) if len(e) else np.full(tt.size, np.nan))
            status.append(c[f"{day}_status"])
        beh = {key: epochs(B["t"], B[key], trains, tt) for key in ("pupilDS", "runDS")}
        beh["hr"] = epochs(B["hr_t"], B["hr"], trains, tt)
        res[(k, dec)] = dict(rows=np.array(rows), status=status, n=len(epochs(tsec[k], tsec[k], trains, tt)),
                             beh=beh)

    # row order per day: accepted on that day (cell number order), then rejected
    order = {}
    for k in range(nd):
        st = [c[f"{dnames[k]}_status"] if c[dnames[k]] else "" for c in cells]
        acc = [i for i in range(n) if st[i] == "accepted"]
        rej = [i for i in range(n) if st[i] not in ("accepted", "")]
        absent = [i for i in range(n) if st[i] == ""]
        order[k] = (acc + rej + absent, len(acc))

    # colour scale from the columns with enough trains (a 2-train average is mostly noise)
    allrows = np.concatenate([r["rows"] for r in res.values() if r["n"] >= 5]
                             or [r["rows"] for r in res.values()])
    vmax = np.nanpercentile(np.abs(allrows), 99) or 1

    # ------------------------------------------------------------ figure
    width = 5.25 * ncol
    # the field of view keeps its shape, so row 0 is as tall as the widest day's panel
    span = max(sum(kk == k for kk, _ in columns) for k in range(nd))
    fig = plt.figure(figsize=(width, 24))
    gs = GridSpec(7, ncol, figure=fig,
                  height_ratios=[3.3 * span, 0.32 * n + 0.6, 1.3, 1.3, 1.4, 1.1, 1.1],
                  hspace=0.32, wspace=0.22, left=1.05 / width, right=1 - 1.47 / width,
                  top=0.95, bottom=0.062)
    dlist = ", ".join(dnames[:-1]) + f" and {dnames[-1]}"
    fig.suptitle(f"{a.mouse}: responses of the {n} cells tracked across {dlist} "
                 f"to the laser trains ({PRE_S * 1000:.0f} ms before, "
                 f"{TRAIN_S * 1000:.0f} ms train, {POST_S * 1000:.0f} ms after)", fontsize=13)

    # A: fields of view
    for k in range(nd):
        day, files, D = days[k]
        mine = [ci for ci, (kk, _) in enumerate(columns) if kk == k]
        if not mine:
            continue
        # dashed: the reference day's ROIs (the second day's on the reference panel itself),
        # moved into this day's frame with the saved alignment
        other = (1 if k == 0 else 0) if nd > 1 else k
        Do = days[other][2]
        W = tf[dnames[other if k == 0 else k]]
        ax = fig.add_subplot(gs[0, mine[0]:mine[-1] + 1])
        lo, hi = np.percentile(D["fov"], (1, 99.7))
        ax.imshow(D["fov"], cmap="gray", vmin=lo, vmax=hi)
        h, w = D["imgs"][0].shape
        for i, c in enumerate(cells):
            if other != k and c[dnames[other]]:
                oth = Do["imgs"][Do["names"].index(c[dnames[other]])].astype(np.float32)
                flags = cv2.INTER_LINEAR + (cv2.WARP_INVERSE_MAP if k == 0 else 0)
                T.outline(ax, cv2.warpAffine(oth, W, (w, h), flags=flags),
                          D["scale"], col[i], 1.3, (0, (2.5, 1.5)))
            if not c[day]:
                continue
            own = D["imgs"][D["names"].index(c[day])]
            T.outline(ax, own, D["scale"], col[i], 1.9, "-")
            cy, cx = ndimage.center_of_mass(own)
            lab = f"{c['cell']}{'r' if c[f'{day}_status'] != 'accepted' else ''}"
            ax.text(cx * D["scale"] + 8, cy * D["scale"] - 8, lab, color=col[i], fontsize=10,
                    fontweight="bold")
        ax.set_title(f"{day} field of view\n{day} ROIs solid"
                     + ("" if other == k else f", {dnames[other]} ROIs dashed")
                     + f" (r = rejected on {day})", fontsize=10)
        ax.set_axis_off()
        if mine[0] == 0:
            ax.text(-0.02, 1.02, "A", transform=ax.transAxes, fontsize=16, fontweight="bold")

    # shared limits
    def lim(key):
        vals = np.concatenate([np.ravel(r["beh"][key]) for r in res.values() if r["beh"][key].size])
        lo, hi = np.nanpercentile(vals, (0.5, 99.5))
        pad = 0.05 * (hi - lo or 1)
        return lo - pad, hi + pad
    clo, chi = np.nanpercentile(allrows, (0.3, 99.7))
    cpad = 0.1 * (chi - clo or 1)
    beh_rows = [("hr", "heart rate (bpm, beat by beat)", 4, "#c0392b"),
                ("pupilDS", "pupil (px)", 5, "#2c7fb8"),
                ("runDS", "running (a.u.)", 6, "#555555")]
    beh_lim = {key: lim(key) for key, *_ in beh_rows}

    tms = tt * 1000
    im = None
    for ci, (k, dec) in enumerate(columns):
        r = res[(k, dec)]
        day = dnames[k]
        rows_order, n_acc = order[k]
        dcol = {"keep": "#00cc00", "misfire": "#ff9900"}[dec]
        # B heatmap
        ax = fig.add_subplot(gs[1, ci])
        M = r["rows"][rows_order]
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=(tms[0] - dt * 500, tms[-1] + dt * 500, len(M) - 0.5, -0.5),
                       interpolation="nearest")
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(TRAIN_S * 1000, color="k", lw=0.8, ls="--")
        if n_acc < len(M):
            ax.axhline(n_acc - 0.5, color="w", lw=2.5)
            ax.axhline(n_acc - 0.5, color="k", lw=0.8)
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels([f"{cells[i]['cell']}"
                            + ("" if r["status"][i] == "accepted"
                               else "-" if r["status"][i] == "" else "r")
                            for i in rows_order], fontsize=7)
        for lbl, i in zip(ax.get_yticklabels(), rows_order):
            lbl.set_color(col[i])
            lbl.set_fontweight("bold")
        ax.set_title(f"{day} {dec}  ({r['n']} trains)", fontsize=12, color="k",
                     bbox=dict(facecolor=dcol, alpha=0.35, edgecolor="none"))
        ax.tick_params(labelsize=7)
        ax.set_xticklabels([])
        if ci == 0:
            ax.set_ylabel("tracked cell")
            ax.text(-0.18, 1.02, "B", transform=ax.transAxes, fontsize=16, fontweight="bold")
        # C the cells accepted on that day, then the rejected ones: each cell thin in its
        #   ROI colour, the average thick
        for gi, want in enumerate(("accepted", "rejected")):
            ax = fig.add_subplot(gs[2 + gi, ci])
            ax.axvspan(0, TRAIN_S * 1000, color=dcol, alpha=0.25, lw=0)
            idx = [i for i in range(n)
                   if (r["status"][i] == "accepted") == (want == "accepted")
                   and np.isfinite(r["rows"][i, 0])]
            for i in idx:
                ax.plot(tms, r["rows"][i], color=col[i], lw=0.7, alpha=0.55)
            if idx:
                m = np.nanmean(r["rows"][idx], 0)
                sem = np.nanstd(r["rows"][idx], 0) / np.sqrt(len(idx))
                ax.fill_between(tms, m - sem, m + sem, color="k", alpha=0.25, lw=0)
                ax.plot(tms, m, color="k", lw=2.2)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_ylim(clo - cpad, chi + cpad)
            ax.set_xlim(tms[0], tms[-1])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            ax.set_xticklabels([])
            ax.text(0.98, 0.95, f"{len(idx)} {want}", transform=ax.transAxes, ha="right",
                    va="top", fontsize=8)
            if ci == 0:
                ax.set_ylabel(f"{want} cells\nmean +-SEM", fontsize=9)
                if gi == 0:
                    ax.text(-0.18, 1.02, "C", transform=ax.transAxes, fontsize=16,
                            fontweight="bold")
        # D behaviour
        for key, label, row, colour in beh_rows:
            ax = fig.add_subplot(gs[row, ci])
            E = r["beh"][key]
            ax.axvspan(0, TRAIN_S * 1000, color=dcol, alpha=0.25, lw=0)
            for e in E:
                ax.plot(tms, e, color=colour, lw=0.6, alpha=0.4)
            if len(E):
                ax.plot(tms, np.nanmean(E, 0), color=colour, lw=2.2)
            ax.set_ylim(*beh_lim[key])
            ax.set_xlim(tms[0], tms[-1])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            if row < 6:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time from train onset (ms)")
            if ci == 0:
                ax.set_ylabel(label, fontsize=9)
                if row == 4:
                    ax.text(-0.18, 1.02, "D", transform=ax.transAxes, fontsize=16,
                            fontweight="bold")
    cax = fig.add_axes([1 - 1.15 / width, 0.55, 0.25 / width, 0.16])
    fig.colorbar(im, cax=cax).set_label("response (CNMFe trace,\nbaseline subtracted)", fontsize=8)
    fig.text(0.5, 0.024, "Heart rate is 60 / interval from the R peaks, not the 3 s windowed "
             "hrDS of the merge (that window hides the pacing).", ha="center", fontsize=9,
             color="0.3")
    fig.text(0.5, 0.009, "Rows of B: cells accepted on that day in numerical order, then the "
             f"rejected ones (r, below the line), then the cells not found on that day "
             f"(-, blank row). Baseline = mean of the {PRE_S * 1000:.0f} ms "
             "before the onset. Trains are 2 s apart, so the end of the window overlaps the "
             "next train of the block.", ha="center", fontsize=9, color="0.3")
    out = a.out or os.path.join(tracking, f"{a.mouse}_laser_responses.png")
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
