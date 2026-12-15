#!/usr/bin/env python
"""
Track cells across days: match the CNMFe cells of one mouse between recording days and plot
them side by side.

Uses the outputs of isx_cnmfe_dff.py in each day's folder:
    <name>-CNMFE.isxd                  cell set (footprints)      required
    <name>_cnmfe_celltrace-props.csv   accepted / rejected        (duplicate rejections used)
    <name>_cnmfe_celltrace.csv         traces                     required for the trace rows
    <name>_cnmfe_cellmap-fov.tif       field of view              (else _cnmfe_cellmap.tif)

Cells are matched with the IDPS longitudinal registration (isx.longitudinal_registration): the
fields of view are aligned to the first day, then cells whose footprints correlate by at least
MIN_CORRELATION are matched. Only accepted cells are used.

Folder layout: pick any folder; every cell set below it is found and grouped by mouse and day,
so one run tracks every mouse of an experiment across all its days.
    experiment/  day 1/m946/  day 2/m946/ ...  (experiment > day > mouse, as on P: with d10, d11)
    m946/        d10/  d11/ ...                (mouse > day, as in testData)
The mouse is the mXXX in the file names (as in isx_cnmfe_dff.py), else the nearest folder
named m + digits. The day is the nearest folder named like d10, day1 or "day 1" (DAY_PATTERN),
else the mouse folder's parent folder. Days are put in order by their number (d9 before d10).

For each mouse with two or more days it writes, into the chosen folder (or -o):
    <mouse>_tracked_cells.png    one column per day: field of view with the ROIs on top
                                 (tracked cells in colour, same colour and number on every
                                 day; other accepted cells dashed), and below one row per
                                 tracked cell with its trace on each day
    <mouse>_tracked_cells.csv    one row per tracked cell: its cell name on each day, the
                                 lowest footprint correlation (NCC) and largest centroid
                                 distance of its matches, and whether it is a weak match
    <mouse>_registration-idps.csv        the IDPS match table
    <mouse>_registration-transform.csv   affine transform from the first day to each day

Traces of different days are different sessions and are not expected to look alike; only the
footprints decide a match. Weak matches (NCC below WEAK_NCC) are marked "?".

Started without a folder (double-click, Spyder Run/F5), it opens a folder dialog and reports
the result in a message box.

Examples
  python track_cells_across_days.py                                  # choose the folder
  python track_cells_across_days.py testData/m946
  python track_cells_across_days.py "P:/.../Expt1_Opto_15Hz_intermittent_30s" --mouse m946
  python track_cells_across_days.py "P:/.../Expt1_..." --min-days 3 -o tracked
"""

# ======================= Settings you can change =======================
MIN_CORRELATION = 0.5   # IDPS: minimum footprint correlation for two cells to match
WEAK_NCC = 0.7          # matches below this are marked "?" (weak) in the figure and table
MIN_DAYS = 2            # plot cells found on at least this many days
DAY_PATTERN = r"d(ay)?[ _-]?\d+"   # folder name of a recording day: d10, day1, day 1, Day_2
# ========================================================================

import argparse
import csv
import glob
import logging
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import isx_cnmfe_dff as cnmfe  # noqa: E402  (isx API, mouse ID rule, dialogs)

isx = cnmfe.isx
log = logging.getLogger("track_cells")
MOUSE_FOLDER = re.compile(r"m\d+", re.IGNORECASE)


# ---------------------------------------------------------------- finding the sessions
def session_for(cellset, day_regex):
    """(mouse, day, files) for one -CNMFE.isxd cell set."""
    folder = os.path.dirname(os.path.abspath(cellset))
    stem = os.path.basename(cellset)[:-len("-CNMFE.isxd")]
    m = cnmfe.MOUSE_ID.search(stem)
    mouse = m.group(1).lower() if m else None
    parts = folder.replace("\\", "/").split("/")
    if not mouse:
        mouse = next((p.lower() for p in reversed(parts) if MOUSE_FOLDER.fullmatch(p)), None)
    day = next((p for p in reversed(parts) if day_regex.fullmatch(p)), None)
    if not day:  # no day-named folder: the mouse folder's parent, else the folder itself
        name = os.path.basename(folder)
        day = os.path.basename(os.path.dirname(folder)) if MOUSE_FOLDER.fullmatch(name) else name
    f = lambda suf: os.path.join(folder, stem + suf)  # noqa: E731
    fov = next((p for p in (f("_cnmfe_cellmap-fov.tif"), f("_cnmfe_cellmap.tif"))
                if os.path.exists(p)), None)
    return mouse, day, dict(cellset=cellset, props=f("_cnmfe_celltrace-props.csv"),
                            traces=f("_cnmfe_celltrace.csv"), fov=fov, folder=folder)


def find_sessions(root, day_regex):
    """{mouse: [(day, files), ...]} sorted by day; one cell set per mouse and day."""
    sets = sorted(p for p in glob.glob(os.path.join(glob.escape(root), "**", "*-CNMFE.isxd"),
                                       recursive=True)
                  if "_cnmfe_tmp" not in p)
    found = {}
    for cs in sets:
        mouse, day, files = session_for(cs, day_regex)
        if not mouse:
            log.warning("No mouse ID for %s; skipped", cs)
            continue
        prev = found.setdefault(mouse, {}).get(day)
        if prev:
            newer = max(prev, files, key=lambda x: os.path.getmtime(x["cellset"]))
            log.warning("%s %s: two cell sets (%s, %s); using the newer %s", mouse, day,
                        os.path.basename(prev["cellset"]), os.path.basename(cs),
                        os.path.basename(newer["cellset"]))
            files = newer
        found[mouse][day] = files
    return {m: sorted(d.items(), key=lambda kv: cnmfe.natural_key(kv[0]))
            for m, d in sorted(found.items())}


# ---------------------------------------------------------------- loading one day
def read_props_status(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {r["Name"].strip(): r["Status"].strip()
                for r in csv.DictReader(f, skipinitialspace=True)}


def read_traces(path):
    if not os.path.exists(path):
        return None, {}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    vals = np.array([[float(x) if x.strip() else np.nan for x in r] for r in rows[2:]])
    return vals[:, 0] / 60, {h: vals[:, j] for j, h in enumerate(head) if j > 0}


def clean_fov(path):
    """The cell map tif without its burned-in outlines (65535), filled from nearest pixels."""
    import tifffile
    from scipy import ndimage
    a = tifffile.imread(path).astype(float)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (3, 4) else a[0]
    mask = a >= 65535
    if mask.any() and not mask.all():
        idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    return a


def load_day(files):
    cs = isx.CellSet.read(files["cellset"])
    names = [cs.get_cell_name(i) for i in range(cs.num_cells)]
    props = read_props_status(files["props"])
    status = [props.get(n, cs.get_cell_status(i)) for i, n in enumerate(names)]
    imgs = [cs.get_cell_image_data(i).astype(float) for i in range(cs.num_cells)]
    fov = clean_fov(files["fov"]) if files["fov"] else np.max(imgs, axis=0)
    t, traces = read_traces(files["traces"])
    return dict(names=names, status=status, imgs=imgs, fov=fov,
                scale=fov.shape[1] / imgs[0].shape[1], t=t, traces=traces)


# ---------------------------------------------------------------- registration
def register(days, work):
    """Run the IDPS longitudinal registration on the days' cell sets, with the accepted /
    rejected status from the props CSV (it includes the duplicate rejections).
    Returns (match rows, transform csv path)."""
    ins = []
    for k, (day, files, D) in enumerate(days):
        p = os.path.join(work, f"{k:02d}_{day}-CNMFE.isxd")
        shutil.copyfile(files["cellset"], p)
        try:
            cs = isx.CellSet.read(p, read_only=False)
            for i, s in enumerate(D["status"]):
                if cs.get_cell_status(i) != s:
                    cs.set_cell_status(i, s)
            cs.flush()
            del cs
        except Exception as e:  # keep the cell set's own statuses
            log.warning("  %s: could not apply the props statuses (%s)", day,
                        " ".join(str(e).split()))
        ins.append(p)
    outs = [p[:-5] + "-LR.isxd" for p in ins]
    match_csv, tf_csv = os.path.join(work, "lr.csv"), os.path.join(work, "tf.csv")
    isx.longitudinal_registration(ins, outs, csv_file=match_csv, min_correlation=MIN_CORRELATION,
                                  accepted_cells_only=True, transform_csv_file=tf_csv,
                                  crop_csv_file=os.path.join(work, "crop.csv"))
    with open(match_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, match_csv, tf_csv


def tracked_cells(rows, n_days, min_days):
    """[{day index: (cell index, ncc, distance)}] for global cells found on >= min_days days,
    longest-tracked and best-matched first."""
    cells = {}
    for r in rows:
        cells.setdefault(int(r["global_cell_index"]), {})[int(r["local_cellset_index"])] = (
            int(r["local_cell_index"]), float(r["ncc_score"]), float(r["centroid_distance"]))
    out = [c for c in cells.values() if len(c) >= min(min_days, n_days)]

    def quality(c):  # the reference day's own entry has ncc 1: use the other days
        ncc = [v[1] for k, v in c.items() if v[2] > 0 or v[1] < 0.999] or [1.0]
        return min(ncc)
    for c in out:
        c["min_ncc"] = quality(c)
        c["max_dist"] = max(v[2] for k, v in c.items() if isinstance(k, int))
    out.sort(key=lambda c: (-sum(isinstance(k, int) for k in c), -c["min_ncc"]))
    return out


# ---------------------------------------------------------------- figure
def colours(n):
    import matplotlib.pyplot as plt
    # strong colours only (pale ones vanish on the bright field of view)
    strong = [plt.cm.tab10(i) for i in range(10)] + [plt.cm.Dark2(i) for i in range(8)] + \
             [plt.cm.Set1(i) for i in (0, 1, 2, 3, 4, 6, 7)]
    if n <= len(strong):
        return np.array(strong[:n])
    return plt.cm.hsv(np.linspace(0, 0.92, n))


def outline(ax, img, scale, color, lw, ls="-"):
    from scipy import ndimage
    from skimage import measure
    img = ndimage.zoom(img, scale, order=1) if scale != 1 else img
    for c in measure.find_contours(img, 0.35 * img.max()):
        ax.plot(c[:, 1], c[:, 0], color=color, lw=lw, ls=ls)


def plot(mouse, days, cells, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from scipy import ndimage

    nd, n = len(days), len(cells)
    col = colours(n)
    fov_h = 6.5 if nd <= 2 else 4.2
    row_h = 0.95
    fig = plt.figure(figsize=(8 * nd if nd <= 2 else 5.5 * nd, fov_h + row_h * max(n, 1) + 0.8))
    gs = GridSpec(1 + max(n, 1), nd, figure=fig,
                  height_ratios=[fov_h] + [row_h] * max(n, 1), hspace=0.35, wspace=0.08)
    t_max = max((D["t"][-1] for _, _, D in days if D["t"] is not None), default=1)
    for c, (day, files, D) in enumerate(days):
        ax = fig.add_subplot(gs[0, c])
        lo, hi = np.percentile(D["fov"], (1, 99.7))
        ax.imshow(D["fov"], cmap="gray", vmin=lo, vmax=hi)
        mine = {cell[c][0] for cell in cells if c in cell}
        for i, s in enumerate(D["status"]):
            if s == "accepted" and i not in mine:
                outline(ax, D["imgs"][i], D["scale"], "k", 1.8)
                outline(ax, D["imgs"][i], D["scale"], "w", 1.0, (0, (3, 2)))
        for k, cell in enumerate(cells):
            if c not in cell:
                continue
            i = cell[c][0]
            outline(ax, D["imgs"][i], D["scale"], col[k], 1.8)
            cy, cx = ndimage.center_of_mass(D["imgs"][i])
            ax.text(cx * D["scale"] + 9, cy * D["scale"] - 9,
                    f"{k + 1}{'?' if cell['min_ncc'] < WEAK_NCC else ''}",
                    color=col[k], fontsize=10, fontweight="bold")
        n_acc = sum(s == "accepted" for s in D["status"])
        ax.set_title(f"{mouse} {day}: {n_acc} accepted, {len(mine)} tracked", fontsize=11)
        ax.set_axis_off()

    for k, cell in enumerate(cells):
        tr = {c: days[c][2]["traces"].get(days[c][2]["names"][cell[c][0]])
              for c in range(nd) if c in cell}
        vals = [x for x in tr.values() if x is not None]
        lo = min((np.nanmin(x) for x in vals), default=0)
        hi = max((np.nanmax(x) for x in vals), default=1)
        pad = 0.05 * (hi - lo or 1)
        for c, (day, files, D) in enumerate(days):
            ax = fig.add_subplot(gs[1 + k, c])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            ax.set_xlim(0, t_max)
            if c in cell:
                name = D["names"][cell[c][0]]
                if tr[c] is not None:
                    ax.plot(D["t"], tr[c], color=col[k], lw=0.6)
                    ax.set_ylim(lo - pad, hi + pad)
                ncc, dist = cell[c][1], cell[c][2]
                note = "" if (ncc > 0.999 and dist == 0) else \
                    f"   (NCC {ncc:.2f}, {dist:.1f} px{', weak' if ncc < WEAK_NCC else ''})"
                ax.text(0.003, 0.97, f"{k + 1}  {day} {name}{note}", transform=ax.transAxes,
                        fontsize=8, va="top", color=col[k], fontweight="bold")
            else:
                ax.text(0.5, 0.5, f"{k + 1}: not found on {day}", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color="0.6")
                ax.set_yticks([])
            if k < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (min)", fontsize=9)
            if c == 0 and k == n // 2:
                ax.set_ylabel("CNMFe trace", fontsize=9)
    H = fig.get_size_inches()[1]
    y0 = min(ax.get_position().y0 for ax in fig.axes)
    fig.text(0.5, y0 - 0.75 / H,
             f"Matched with IDPS longitudinal registration (accepted cells, footprint "
             f"correlation >= {MIN_CORRELATION}; NCC and distance to the first day). "
             f"'?' = weak match (NCC < {WEAK_NCC}). Traces are separate sessions and are not "
             f"expected to look alike.", ha="center", fontsize=9, color="0.3")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- one mouse
def track_mouse(mouse, sessions, out_dir, min_days):
    days = []
    for day, files in sessions:
        try:
            days.append((day, files, load_day(files)))
        except Exception as e:
            log.warning("%s %s: could not read (%s); day skipped", mouse, day,
                        " ".join(str(e).split()))
    if len(days) < 2:
        return f"skipped: {len(days)} day(s) with a cell set"
    label = ", ".join(d for d, _, _ in days)
    log.info("%s: %d days (%s)", mouse, len(days), label)
    work = tempfile.mkdtemp(prefix=f"track_{mouse}_")
    try:
        rows, match_csv, tf_csv = register(days, work)
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(match_csv, os.path.join(out_dir, f"{mouse}_registration-idps.csv"))
        with open(tf_csv) as f, open(os.path.join(out_dir, f"{mouse}_registration-transform.csv"),
                                     "w", newline="") as g:
            g.write("day,a00,a01,t0,a10,a11,t1\n")
            for (day, _, _), line in zip(days, f.read().split()):
                g.write(f"{day},{line}\n")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    cells = tracked_cells(rows, len(days), min_days)
    with open(os.path.join(out_dir, f"{mouse}_tracked_cells.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell"] + [d for d, _, _ in days] + ["days", "min_ncc", "max_distance_px", "weak"])
        for k, cell in enumerate(cells, 1):
            w.writerow([k] + [days[c][2]["names"][cell[c][0]] if c in cell else ""
                              for c in range(len(days))]
                       + [sum(isinstance(x, int) for x in cell), f"{cell['min_ncc']:.3f}",
                          f"{cell['max_dist']:.2f}", int(cell["min_ncc"] < WEAK_NCC)])
    png = os.path.join(out_dir, f"{mouse}_tracked_cells.png")
    plot(mouse, days, cells, png)
    weak = sum(c["min_ncc"] < WEAK_NCC for c in cells)
    log.info("  %d cells tracked on >= %d days (%d weak) -> %s", len(cells), min(min_days, len(days)),
             weak, png)
    return f"{len(cells)} cells tracked over {len(days)} days ({label})" + (
        f", {weak} weak" if weak else "")


def main(argv=None):
    global MIN_CORRELATION, WEAK_NCC
    p = argparse.ArgumentParser(description="Track CNMFe cells of each mouse across days.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("folder", nargs="?", help="folder to search (none: a dialog asks)")
    p.add_argument("-o", "--out-dir", help="output folder (default: the chosen folder)")
    p.add_argument("--mouse", action="append", help="only this mouse (repeat for more)")
    p.add_argument("--min-days", type=int, default=MIN_DAYS,
                   help="plot cells found on at least this many days")
    p.add_argument("--min-correlation", type=float, default=MIN_CORRELATION)
    p.add_argument("--weak", type=float, default=WEAK_NCC, help="NCC below this = weak match")
    p.add_argument("--day-pattern", default=DAY_PATTERN)
    a = p.parse_args(argv)
    MIN_CORRELATION, WEAK_NCC = a.min_correlation, a.weak
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    ui = None
    if not a.folder:
        ui = cnmfe.Dialogs()
        a.folder = ui.filedialog.askdirectory(
            parent=ui.root, mustexist=True,
            title="Select the folder to track cells in (a mouse, day or experiment folder)")
        if not a.folder:
            ui.close()
            return
    try:
        sessions = find_sessions(a.folder, re.compile(a.day_pattern, re.IGNORECASE))
        if a.mouse:
            want = {m.lower() for m in a.mouse}
            sessions = {m: s for m, s in sessions.items() if m in want}
        if not sessions:
            msg = f"No CNMFe cell sets (*-CNMFE.isxd) found in\n{a.folder}"
            if ui:
                ui.info(msg, error=True)
            sys.exit(msg)
        out_dir = a.out_dir or a.folder
        status = []
        for mouse, sess in sessions.items():
            try:
                s = track_mouse(mouse, sess, out_dir, a.min_days)
            except Exception as e:
                log.exception("%s failed", mouse)
                s = "FAILED: " + " ".join(str(e).split())
            status.append((mouse, s))
        log.info("Summary (outputs in %s):", out_dir)
        for m, s in status:
            log.info("  %-8s %s", m, s)
        if ui:
            ui.info(f"Finished. Outputs in\n{out_dir}\n\n" +
                    "\n".join(f"{m}: {s[:150]}" for m, s in status),
                    error=any(s.startswith("FAILED") for _, s in status))
    finally:
        if ui:
            ui.close()


if __name__ == "__main__":
    main()
