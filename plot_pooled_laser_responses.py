#!/usr/bin/env python
"""
plot_pooled_laser_responses.py: every kept cell of every session of every mouse in one
figure, split by the keep / misfire decision of the laser trains.

Three columns of cells, each a window of PRE_S before to POST_S after the TRAIN_S train:
the misfire trains, the keep trains, and running events. A running event is running rising
above RUN_THRESHOLD after at least RUN_QUIET_S below it, taken only from stretches of the
recording with no laser train within LASER_PAD_S, so the laser cannot drive it.
--first-in-block takes only the first misfire and the first keep train of each block.

Where the DF/F movies are next to the exports, a second figure carries the whole-field
signal: the mean of the movie before CNMFe inside a disc centred on the image of radius
RING_RADIUS x its height. It has the same three columns and the same layout, but a row of
its A is one session rather than one cell, because there is one whole-field trace per
session; it says how much of the cells' response is in the field as a whole. --no-ring
leaves it out, and with it the reading of the movies, which is the slow part.
  A  heatmap, one row per cell and session: the cell's average response to that column's
     trains, baseline subtracted. Rows run mouse by mouse (the first mouse at the top), and
     within a mouse day by day, in cell-number order. A thick line separates mice, a thin
     one separates days.
  B  the average over all those rows (mean +- SEM over cells), with every cell thin behind it.
  C  heart rate, then pupil, then running: each session's own average thin, the average over
     sessions thick, so a session with many trains does not outweigh the others.

"Kept cells" are the cells the tracking kept (matched on at least MIN_DAYS days,
track_cells_across_days.py) that are also accepted on that day. --with-rejected keeps the
cells rejected on the day as well, --all-cells every cell of the session, tracked or not.

Responses are in units of each cell's own noise (its trace MAD x 1.4826), so cells and mice
with different CNMFe amplitudes can be pooled; --raw leaves the CNMFe units.

    python plot_pooled_laser_responses.py testData --tracking testData/tracking_4days

Needs, in the output folder of track_cells_across_days.py, <mouse>_tracked_cells.csv; and in
each recording folder the CNMFe exports and the HEKA / pupil merge
(<traces>_hekaAligned.mat from A_Parent_Align_Heka_Pupil_Inscopix.py).
"""
import argparse
import os
import re
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import track_cells_across_days as T                      # noqa: E402
import plot_tracked_laser_responses as P                 # noqa: E402

COLUMNS = ("misfire", "keep", "running")
COLOUR = {"misfire": "#ff9900", "keep": "#00cc00", "running": "#8e8ec6"}
RUN_THRESHOLD = 2.0     # running above this (a.u.) is a running event
RUN_QUIET_S = 2.0       # running has to stay below it for this long before the event
LASER_PAD_S = 5.0       # running events this close to any laser train are left out
BLOCK_GAP_S = 10.0      # a gap longer than this starts a new block of laser trains
RING_RADIUS = 0.25      # the whole-field signal: a disc of this x the image height,
                        # centred on the image, read from the DF/F movie before CNMFe
Z_BASE = (-0.75, -0.25)  # s from the onset: the window every trace is z-scored against
RESP_WIN = (0.0, 0.5)    # s from the onset: the window a cell is called ON or OFF on
CLASS_SD = 1.0           # z in RESP_WIN at or above this = ON, at or below minus this = OFF
CLASS_COLOUR = {"ON": "#c0392b", "none": "#999999", "OFF": "#2c6fb8"}


def zscore(e, tt):
    """The average of the epochs e (trials x time), in SD of the Z_BASE window.

    The SD is that of the averaged baseline, which is what the averaged trace has to be
    judged against: the single-trial baseline SD over all trials at once, divided by the
    square root of the number of trials. Taking it from the five baseline samples of the
    one averaged trace instead would be the same quantity, but from far too few samples.
    It does mean a column with more trials has a smaller SD and so larger z: compare
    within a column, not between columns."""
    e = np.atleast_2d(e)
    m = (tt >= Z_BASE[0]) & (tt <= Z_BASE[1])
    b = e[:, m]
    if not m.any() or not np.isfinite(b).any():
        return np.full(e.shape[1], np.nan)
    sd = np.nanstd(b) / np.sqrt(max(len(e), 1))
    if not sd > 0:
        return np.full(e.shape[1], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.nanmean(e, 0) - np.nanmean(b)) / sd


def classify(z, tt):
    """ON / OFF / none from the mean z over RESP_WIN."""
    m = (tt >= RESP_WIN[0]) & (tt <= RESP_WIN[1])
    if not np.isfinite(z[m]).any():
        return None
    v = np.nanmean(z[m])
    return "ON" if v >= CLASS_SD else "OFF" if v <= -CLASS_SD else "none"


def ring_trace(folder, radius_frac=RING_RADIUS):
    """Mean of the DF/F movie inside a disc centred on the image, of radius
    radius_frac x the image height: the whole-field signal CNMFe took the cells out of.
    Returns (times in s, values) or None when the folder has no DF/F movie. The movie is
    read once and the result cached next to it as <movie>_ring<radius>.csv."""
    import glob as _glob
    mv = [f for f in sorted(_glob.glob(os.path.join(folder, "*.isxd")))
          if "dff" in os.path.basename(f).lower() and "-CNMFE" not in os.path.basename(f)]
    if not mv:
        return None
    cache = f"{mv[0][:-len('.isxd')]}_ring{radius_frac:g}.csv"
    if os.path.exists(cache):
        a = np.loadtxt(cache, delimiter=",", skiprows=1)
        return a[:, 0], a[:, 1]
    import isx
    m = isx.Movie.read(mv[0])
    h, w = m.spacing.num_pixels
    yy, xx = np.ogrid[:h, :w]
    disc = ((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2) <= (radius_frac * h) ** 2
    n = m.timing.num_samples
    v = np.array([float(np.mean(m.get_frame_data(i)[disc])) for i in range(n)])
    # once, not once a frame: get_offsets_since_start rebuilds the whole list each call,
    # so asking it per frame is quadratic and takes hours on a full movie
    offs = m.timing.get_offsets_since_start()
    t = np.array([offs[i].to_usecs() / 1e6 for i in range(n)])
    np.savetxt(cache, np.column_stack([t, v]), delimiter=",", header="t_s,ring_mean",
               comments="", fmt="%.6f")
    print(f"  {os.path.basename(cache)}: {n} frames, disc r = {radius_frac * h:.0f} px "
          f"of {h}x{w}")
    return t, v


def first_in_block(trains, dec):
    """Onsets of the first train of each block that was decided `dec`. Trains more than
    BLOCK_GAP_S apart are in different blocks."""
    ons = sorted((tr["onsetS"], tr["decision"]) for tr in trains)
    out, seen = [], True
    for i, (o, d) in enumerate(ons):
        if i == 0 or o - ons[i - 1][0] > BLOCK_GAP_S:
            seen = False                      # new block
        if not seen and d == dec:
            out.append(o)
            seen = True
    return out


def running_onsets(B, trains, tt):
    """Times at which running rises above RUN_THRESHOLD after at least RUN_QUIET_S below
    it, in stretches of the recording with no laser train: no train within LASER_PAD_S of
    the quiet period or of the window tt around the onset."""
    t, r = B["t"], np.asarray(B["runDS"], float)
    laser = np.array([tr["onsetS"] for tr in trains], float)
    above = r > RUN_THRESHOLD
    out = []
    for i in np.flatnonzero(above[1:] & ~above[:-1]) + 1:
        o = float(t[i])
        quiet = (t >= o - RUN_QUIET_S) & (t < o)
        if not quiet.any() or above[quiet].any():
            continue
        if laser.size:
            lo = o + float(tt[0]) - RUN_QUIET_S - LASER_PAD_S
            hi = o + float(tt[-1]) + LASER_PAD_S
            if ((laser > lo) & (laser < hi)).any():
                continue
        out.append(o)
    return out


def cell_rows(D, names, tsec, trains, tt, raw):
    """Average response of each named cell to those trains, in z of its own Z_BASE window
    (or, with raw, baseline subtracted in CNMFe units)."""
    base = (tt >= Z_BASE[0]) & (tt <= Z_BASE[1])
    out = []
    for name in names:
        x = np.asarray(D["traces"][name], float)
        bad = ~np.isfinite(x)
        if bad.any():
            x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
        e = P.epochs(tsec, x, trains, tt)
        if not len(e):
            out.append(np.full(tt.size, np.nan))
            continue
        out.append(e.mean(0) - e[:, base].mean() if raw else zscore(e, tt))
    return out


def whole_field_figure(plt, GridSpec, R, beh_rows, labels, tms, lims, BEH, unit,
                       a, tracking):
    """The whole-field signal on its own, the three events side by side.

    The same layout as the cell figure, but a row of A is one session rather than one
    cell, because there is one whole-field trace per session and not one per cell.
    """
    ns = len(labels)
    margins, col_w = 2.9, 2.57
    width = margins + col_w * len(COLUMNS)
    b_h = 4.5
    fig = plt.figure(figsize=(width, 6.0 + 0.16 * ns + 1.1 * (b_h - 1.5)))
    gs = GridSpec(5, len(COLUMNS), figure=fig,
                  height_ratios=[0.16 * ns + 1.2, b_h, 1.3, 1.1, 1.1],
                  hspace=0.3, wspace=0.1, left=1.6 / width, right=1 - 1.1 / width,
                  top=0.90, bottom=0.175)   # room for the four footnotes below
    # clear of the column titles, which are two lines of their own above the top row
    fig.suptitle("All mice and sessions: the whole field before CNMFe,\nresponse to the "
                 + ("first misfire and first keep train of each block" if a.first_in_block
                    else "laser trains")
                 + " and to running "
                 f"({P.PRE_S * 1000:.0f} ms before, {P.TRAIN_S * 1000:.0f} ms train, "
                 f"{P.POST_S * 1000:.0f} ms after)", fontsize=11, y=0.995,
                 va="top")

    # its own scale: the whole field is one trace over the image, not a cell, so its
    # spread has no reason to match the cells'
    allv = np.concatenate([R[d] for d in COLUMNS])
    vmax = np.nanpercentile(np.abs(allv), 99) or 1
    clo, chi = np.nanpercentile(allv, (0.5, 99.5))
    mid, half = (chi + clo) / 2, 0.8 * (chi - clo or 1) / 2
    clo, chi = mid - half, mid + half

    im = None
    for ci, dec in enumerate(COLUMNS):
        dcol = COLOUR[dec]
        run = dec == "running"

        def mark(ax):
            if run:
                ax.axvline(0, color=dcol, lw=1.6)
            else:
                ax.axvspan(0, P.TRAIN_S * 1000, color=dcol, alpha=0.25, lw=0)
        # A one row per session
        ax = fig.add_subplot(gs[0, ci])
        im = ax.imshow(R[dec], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=(tms[0], tms[-1], ns - 0.5, -0.5), interpolation="nearest")
        ax.axvline(0, color="k", lw=0.8)
        if not run:
            ax.axvline(P.TRAIN_S * 1000, color="k", lw=0.8, ls="--")
        for i, (m, day, _, _) in enumerate(labels):
            if i and labels[i - 1][0] != m:
                ax.axhline(i - 0.5, color="k", lw=2.2)
        ax.set_yticks(range(ns))
        ax.set_yticklabels([f"{m} {day}" for m, day, _, _ in labels] if ci == 0 else [],
                           fontsize=8)
        ax.tick_params(length=0)
        ax.set_xticklabels([])
        n_tr = sum(b["n"] for b in beh_rows[dec])
        ax.set_title(f"{dec}\n({n_tr} {'events' if run else 'trains'} over {ns} sessions)",
                     fontsize=11,
                     bbox=dict(facecolor=dcol, alpha=0.35, edgecolor="none"))
        if ci == 0:
            ax.set_ylabel("mouse, session")
            ax.text(-0.17, 1.0, "A", transform=ax.transAxes, fontsize=16, fontweight="bold")
        # B the average over sessions
        ax = fig.add_subplot(gs[1, ci])
        mark(ax)
        ok = np.isfinite(R[dec][:, 0])
        for r in R[dec][ok]:
            ax.plot(tms, r, color="0.85", lw=0.5, alpha=0.6)
        if ok.any():
            mean = np.nanmean(R[dec][ok], 0)
            sem = np.nanstd(R[dec][ok], 0) / np.sqrt(ok.sum())
            ax.fill_between(tms, mean - sem, mean + sem, color=dcol, alpha=0.25, lw=0)
            ax.plot(tms, mean, color=dcol, lw=2.2)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_ylim(clo, chi)
        ax.set_xlim(tms[0], tms[-1])
        ax.set_xticklabels([])
        if ci:
            ax.set_yticklabels([])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.text(0.98, 0.97, f"{ok.sum()} sessions", transform=ax.transAxes, ha="right",
                va="top", fontsize=8)
        if ci == 0:
            ax.set_ylabel(f"mean +-SEM\n({unit})", fontsize=9)
            ax.text(-0.38, 1.02, "B", transform=ax.transAxes, fontsize=16,
                    fontweight="bold")
        # C the behaviour of the same sessions, as in the cell figure
        for key, ylab, row, colr in BEH:
            ax = fig.add_subplot(gs[row, ci])
            mark(ax)
            V = np.array([b[key] for b in beh_rows[dec]])
            for v in V:
                ax.plot(tms, v, color=colr, lw=0.6, alpha=0.5)
            okb = np.isfinite(V[:, 0])
            if okb.any():
                ax.plot(tms, np.nanmean(V[okb], 0), color=colr, lw=2.4)
            ax.set_ylim(*lims[key])
            ax.set_xlim(tms[0], tms[-1])
            if ci:
                ax.set_yticklabels([])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if row < 4:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(f"time from {'running' if run else 'train'} onset (ms)",
                              fontsize=10)
            if ci == 0:
                ax.set_ylabel(ylab, fontsize=9)
                if row == 2:
                    ax.text(-0.38, 1.02, "C", transform=ax.transAxes, fontsize=16,
                            fontweight="bold")

    cax = fig.add_axes([1 - 0.95 / width, 0.62, 0.17 / width, 0.16])
    fig.colorbar(im, cax=cax).set_label(f"whole field ({unit})", fontsize=9)
    cax.tick_params(labelsize=8)
    fig.text(0.5, 0.090, "The mean of the DF/F movie before CNMFe inside a disc centred on "
             f"the image, of radius {RING_RADIUS:g} x its height;\none row of A per session, "
             "blank where that session has no movie or no train of that kind.",
             ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.062, f"In SD of the averaged {Z_BASE[0] * 1000:.0f} to "
             f"{Z_BASE[1] * 1000:.0f} ms baseline (single-trial SD / sqrt(trains)), so z "
             "is larger in a column with more trains: compare within a column.",
             ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.034, "The scale is the whole field's own, not the cells': one trace "
             "over the image has no reason to spread like a cell.", ha="center",
             fontsize=9, color="0.3")
    fig.text(0.5, 0.008, "C: one line per session, the average over sessions thick.",
             ha="center", fontsize=9, color="0.3")
    out = a.out_ring or os.path.join(
        tracking, "pooled_whole_field%s.png" % ("_first" if a.first_in_block else ""))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?",
                   help="experiment folder (day folders with mouse folders); left out, a "
                        "folder picker opens")
    p.add_argument("--tracking", help="output folder of track_cells_across_days.py "
                                      "(default: root)")
    p.add_argument("-o", "--out", help="output png (default: <tracking>/pooled_laser_responses.png)")
    p.add_argument("--with-rejected", action="store_true",
                   help="also the tracked cells rejected on that day")
    p.add_argument("--all-cells", action="store_true",
                   help="every cell of the session, tracked or not")
    p.add_argument("--raw", action="store_true", help="CNMFe units, not the cell's own noise")
    p.add_argument("--out-ring", help="output png of the whole-field figure "
                                      "(default: <tracking>/pooled_whole_field.png)")
    p.add_argument("--no-ring", action="store_true",
                   help="leave out the whole-field figure (do not read the DF/F movies)")
    p.add_argument("--first-in-block", action="store_true",
                   help="only the first misfire and the first keep train of each block")
    p.add_argument("--mouse", action="append", help="only this mouse (repeat for more)")
    a = p.parse_args(argv)
    if not a.root:
        # two folders are needed, not one, so the picker asks twice; cancelling the second
        # keeps the default, the tracking CSVs beside the day folders
        import isx_cnmfe_dff as cnmfe
        ui = cnmfe.Dialogs()
        try:
            a.root = ui.filedialog.askdirectory(
                parent=ui.root, mustexist=True,
                title="Experiment folder (the day folders with the mouse folders in them)")
            if not a.root:
                return
            if not a.tracking:
                a.tracking = ui.filedialog.askdirectory(
                    parent=ui.root, mustexist=True, initialdir=a.root,
                    title="Folder of <mouse>_tracked_cells.csv "
                          "(Cancel: the experiment folder itself)")
        finally:
            ui.root.destroy()
    tracking = a.tracking or a.root

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    T.INCLUDE_REJECTED = True
    sessions = T.find_sessions(a.root, re.compile(T.DAY_PATTERN, re.I))
    mice = sorted(m for m in sessions if not a.mouse or m in a.mouse)
    if not mice:
        p.error("no mouse found")

    tt = None
    rows = {d: [] for d in COLUMNS}            # one entry per cell and session
    beh_rows = {d: [] for d in COLUMNS}        # one entry per session
    ring = {d: [] for d in COLUMNS}            # whole-field signal, one entry per session
    no_ring = []
    labels = []                                # (mouse, day, first row, number of rows)
    skipped = []
    for m in mice:
        tracked = {}
        tf = os.path.join(tracking, f"{m}_tracked_cells.csv")
        if os.path.exists(tf):
            for c in P.read_csv_rows(tf):
                for k, v in c.items():
                    if re.fullmatch(r"d\d+", k) and v:
                        tracked.setdefault(k, {})[v] = c[f"{k}_status"]
        elif not a.all_cells:
            skipped.append(f"{m} (no {os.path.basename(tf)})")
            continue
        for day, files in sessions[m]:
            D = T.load_day(files)
            if not (D["beh"] and D["beh"].get("trains")):
                skipped.append(f"{m} {day} (no laser trains)")
                continue
            if a.all_cells:
                names = [n for i, n in enumerate(D["names"])
                         if a.with_rejected or D["status"][i] == "accepted"]
            else:
                names = [n for n in D["names"] if n in tracked.get(day, {})
                         and (a.with_rejected or tracked[day][n] == "accepted")]
            if not names:
                skipped.append(f"{m} {day} (no kept cell)")
                continue
            tsec = D["t"] * 60.0
            if tt is None:
                dt = float(np.median(np.diff(tsec)))
                tt = np.arange(-P.PRE_S, P.TRAIN_S + P.POST_S + dt / 2, dt)
                base = (tt >= Z_BASE[0]) & (tt <= Z_BASE[1])
            rt = None if a.no_ring else ring_trace(os.path.dirname(files["traces"]))
            if rt is None:
                no_ring.append(f"{m} {day}")
            B = P.behaviour(D)
            n0 = len(rows["misfire"])
            for dec in COLUMNS:
                if dec == "running":
                    onsets = running_onsets(B, D["beh"]["trains"], tt)
                elif a.first_in_block:
                    onsets = first_in_block(D["beh"]["trains"], dec)
                else:
                    onsets = [tr["onsetS"] for tr in D["beh"]["trains"]
                              if tr["decision"] == dec]
                rows[dec] += cell_rows(D, names, tsec, onsets, tt, a.raw)
                e = {k: P.epochs(B["t"], B[k], onsets, tt) for k in ("pupilDS", "runDS")}
                e["hr"] = P.epochs(B["hr_t"], B["hr"], onsets, tt)
                with warnings.catch_warnings():       # all-NaN columns are expected
                    warnings.simplefilter("ignore", RuntimeWarning)
                    b = {k: (np.nanmean(v, 0) if len(v) else np.full(tt.size, np.nan))
                         for k, v in e.items()}
                    # the pupil in z of the same window, so eyes and camera distances pool
                    b["pupilDS"] = zscore(e["pupilDS"], tt) if len(e["pupilDS"]) \
                        else b["pupilDS"]
                b["n"] = len(onsets)
                beh_rows[dec].append(b)
                r = np.full(tt.size, np.nan)
                if rt is not None:
                    rtt, rv = rt
                    if len(rv) == len(tsec):
                        rtt = tsec              # the movie the traces came from
                    e2 = P.epochs(rtt, rv, onsets, tt)
                    if len(e2):
                        r = (e2.mean(0) - e2[:, base].mean()) if a.raw else zscore(e2, tt)
                ring[dec].append(r)
            labels.append((m, day, n0, len(names)))
    if skipped:
        print("left out: " + ", ".join(skipped))
    if not labels:
        p.error("nothing to plot")
    M = {d: np.array(rows[d]) for d in COLUMNS}
    R = {d: np.array(ring[d]) for d in COLUMNS}
    has_ring = any(np.isfinite(R[d]).any() for d in COLUMNS)
    if no_ring:
        print("no DF/F movie, no whole-field signal: " + ", ".join(no_ring))
    ncol = len(COLUMNS)
    nrow = M["misfire"].shape[0]
    print(f"{nrow} cell x session rows from {len(labels)} sessions of {len(mice)} mice")

    # ------------------------------------------------------------ figure
    tms = tt * 1000
    # half the earlier column width, so three columns are no wider than the old two
    margins, col_w = 2.9, 2.57
    width = margins + col_w * ncol
    b_h = 4.5                   # panel B, three times the height of the other traces
    fig = plt.figure(figsize=(width, 6.5 + 0.12 * nrow + 1.1 * (b_h - 1.5)))
    gs = GridSpec(5, ncol, figure=fig,
                  height_ratios=[0.1 * nrow + 2, b_h, 1.3, 1.1, 1.1],
                  hspace=0.3, wspace=0.1, left=1.6 / width, right=1 - 1.1 / width,
                  top=0.95, bottom=0.125)
    unit = "CNMFe trace" if a.raw else f"z of {Z_BASE[0] * 1000:.0f} to {Z_BASE[1] * 1000:.0f} ms"
    what = ("every cell" if a.all_cells else
            "tracked cells" if a.with_rejected else "cells kept by the tracking and accepted")
    fig.suptitle(f"All mice and sessions: {what},\nresponse to the "
                 + ("first misfire and first keep train of each block" if a.first_in_block
                    else "laser trains")
                 + " and to "
                 f"running ({P.PRE_S * 1000:.0f} ms before, {P.TRAIN_S * 1000:.0f} ms train, "
                 f"{P.POST_S * 1000:.0f} ms after)", fontsize=11)

    vmax = np.nanpercentile(np.abs(np.concatenate([M[d] for d in COLUMNS])), 99) or 1
    clo, chi = np.nanpercentile(np.concatenate([M[d] for d in COLUMNS]), (0.5, 99.5))
    cpad = 0.1 * (chi - clo or 1)
    # 20% tighter about the middle, to see the mean: the outermost cells are clipped
    mid, half = (chi + clo) / 2, 0.8 * (chi - clo + 2 * cpad) / 2
    clo, chi, cpad = mid - half, mid + half, 0.0

    def beh_lim(key):
        v = np.concatenate([[b[key] for b in beh_rows[d]] for d in COLUMNS])
        lo, hi = np.nanpercentile(v, (1, 99))
        pad = 0.08 * (hi - lo or 1)
        return lo - pad, hi + pad
    BEH = [("hr", "heart rate (bpm)", 2, "#c0392b"),
           ("pupilDS", "pupil (z of baseline)", 3, "#2c7fb8"),
           ("runDS", "running (a.u.)", 4, "#555555")]
    lims = {k: beh_lim(k) for k, *_ in BEH}

    # ON / OFF / no change, from the mean z over RESP_WIN of that column's own rows
    cls = {d: [classify(r, tt) for r in M[d]] for d in COLUMNS}
    print("cells by response (z over %g-%g s, cutoff %g SD):"
          % (RESP_WIN[0], RESP_WIN[1], CLASS_SD))
    for d in COLUMNS:
        c = cls[d]
        print("  %-8s ON %3d   no change %3d   OFF %3d   (no response measurable %d)"
              % (d, c.count("ON"), c.count("none"), c.count("OFF"), c.count(None)))

    im = None
    for ci, dec in enumerate(COLUMNS):
        dcol = COLOUR[dec]
        run = dec == "running"

        def mark(ax):
            """the laser train shaded, or the running onset as a line"""
            if run:
                ax.axvline(0, color=dcol, lw=1.6)
            else:
                ax.axvspan(0, P.TRAIN_S * 1000, color=dcol, alpha=0.25, lw=0)
        # A pooled heatmap
        ax = fig.add_subplot(gs[0, ci])
        im = ax.imshow(M[dec], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=(tms[0], tms[-1], nrow - 0.5, -0.5), interpolation="nearest")
        ax.axvline(0, color="k", lw=0.8)
        if not run:
            ax.axvline(P.TRAIN_S * 1000, color="k", lw=0.8, ls="--")
        ticks, names = [], []
        for i, (m, day, n0, nc) in enumerate(labels):
            if i and labels[i - 1][0] != m:
                ax.axhline(n0 - 0.5, color="k", lw=2.2)      # new mouse
            elif i:
                ax.axhline(n0 - 0.5, color="0.45", lw=0.8)   # new day
            ticks.append(n0 + nc / 2 - 0.5)
            names.append(f"{m} {day} ({nc})")
        ax.set_yticks(ticks)
        ax.set_yticklabels(names if ci == 0 else [], fontsize=8)
        ax.tick_params(length=0)
        ax.set_xticklabels([])
        # a strip at the left edge: ON red, no change grey, OFF blue
        from matplotlib.patches import Rectangle
        pad = 0.06 * (tms[-1] - tms[0])
        ax.set_xlim(tms[0] - pad, tms[-1])
        for i, c in enumerate(cls[dec]):
            if c:
                ax.add_patch(Rectangle((tms[0] - pad * 0.95, i - 0.5), pad * 0.7, 1,
                                       color=CLASS_COLOUR[c], lw=0))
        n_tr = sum(b["n"] for b in beh_rows[dec])
        ax.set_title(f"{dec}\n({n_tr} {'events' if run else 'trains'} over "
                     f"{len(labels)} sessions)", fontsize=11,
                     bbox=dict(facecolor=dcol, alpha=0.35, edgecolor="none"))
        if ci == 0:
            ax.set_ylabel("mouse, session (cells)")
            ax.text(-0.17, 1.0, "A", transform=ax.transAxes, fontsize=16, fontweight="bold")
        # B average over all cells
        ax = fig.add_subplot(gs[1, ci])
        mark(ax)
        ok = np.isfinite(M[dec][:, 0])
        for r in M[dec][ok]:
            ax.plot(tms, r, color="0.85", lw=0.4, alpha=0.5)
        for grp in ("ON", "none", "OFF"):
            g = np.array([c == grp for c in cls[dec]]) & ok
            if not g.any():
                continue
            mean = np.nanmean(M[dec][g], 0)
            sem = np.nanstd(M[dec][g], 0) / np.sqrt(g.sum())
            ax.fill_between(tms, mean - sem, mean + sem, color=CLASS_COLOUR[grp],
                            alpha=0.25, lw=0)
            ax.plot(tms, mean, color=CLASS_COLOUR[grp], lw=2.2,
                    label=f"{grp} ({g.sum()})")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False, loc="lower left", ncol=1)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_ylim(clo - cpad, chi + cpad)
        ax.set_xlim(tms[0], tms[-1])
        ax.set_xticklabels([])
        if ci:
            ax.set_yticklabels([])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.text(0.98, 0.97, f"{ok.sum()} cells", transform=ax.transAxes, ha="right",
                va="top", fontsize=8)
        if ci == 0:
            ax.set_ylabel(f"mean +-SEM\n({unit})", fontsize=9)
            ax.text(-0.38, 1.02, "B", transform=ax.transAxes, fontsize=16, fontweight="bold")
        # C behaviour, one line per session
        for key, ylab, row, colr in BEH:
            ax = fig.add_subplot(gs[row, ci])
            mark(ax)
            V = np.array([b[key] for b in beh_rows[dec]])
            for v in V:
                ax.plot(tms, v, color=colr, lw=0.6, alpha=0.5)
            ok = np.isfinite(V[:, 0])
            if ok.any():
                ax.plot(tms, np.nanmean(V[ok], 0), color=colr, lw=2.4)
            ax.set_ylim(*lims[key])
            ax.set_xlim(tms[0], tms[-1])
            if ci:
                ax.set_yticklabels([])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if row < 4:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(f"time from {'running' if run else 'train'} onset (ms)",
                              fontsize=10)
            if ci == 0:
                ax.set_ylabel(ylab, fontsize=9)
                if row == 2:
                    ax.text(-0.38, 1.02, "C", transform=ax.transAxes, fontsize=16,
                            fontweight="bold")
    cax = fig.add_axes([1 - 0.95 / width, 0.62, 0.17 / width, 0.16])
    fig.colorbar(im, cax=cax).set_label(f"response ({unit}, baseline subtracted)", fontsize=9)
    cax.tick_params(labelsize=8)
    fig.text(0.5, 0.029, "Rows of A: one cell of one session, mice top to bottom (thick line) "
             "and days within a mouse (thin line); a blank block is a session with no train "
             "of that kind.", ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.104, f"Cells and pupil are in SD of the averaged {Z_BASE[0] * 1000:.0f} "
             f"to {Z_BASE[1] * 1000:.0f} ms baseline (single-trial SD / sqrt(trains)), so z "
             "is larger in a column with more trains: compare within a column.",
             ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.082, f"A cell is ON (red) when its mean z over "
             f"{RESP_WIN[0] * 1000:.0f}-{RESP_WIN[1] * 1000:.0f} ms is at least "
             f"{CLASS_SD:g} SD, OFF (blue) at or below minus that, no change (grey) "
             "between.", ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.064, "The strip at the left of A gives each cell's class.",
             ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.050, f"Heart rate is 60 / interval from the R peaks. Running events: running rises above {RUN_THRESHOLD:g} a.u. after "
             f"at least {RUN_QUIET_S:g} s below it, in stretches with no laser train within "
             f"{LASER_PAD_S:g} s.", ha="center", fontsize=9, color="0.3")
    fig.text(0.5, 0.008, "C: one line per session, the average over sessions thick, so a "
             "session with many trains does not outweigh the others.", ha="center",
             fontsize=9, color="0.3")
    out = a.out or os.path.join(
        tracking, "pooled_laser_responses%s.png" % ("_first" if a.first_in_block else ""))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)

    if has_ring:
        whole_field_figure(plt, GridSpec, R, beh_rows, labels, tms, lims, BEH, unit,
                           a, tracking)


if __name__ == "__main__":
    main()
