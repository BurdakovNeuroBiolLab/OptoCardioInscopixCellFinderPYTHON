#!/usr/bin/env python
"""
Track cells across days: match the CNMFe cells of one mouse between recording days and plot
them side by side.

Uses the outputs of isx_cnmfe_dff.py in each day's folder:
    <name>-CNMFE.isxd                  cell set (footprints)      required
    <name>_cnmfe_celltrace-props.csv   accepted / rejected        (duplicate rejections used)
    <name>_cnmfe_celltrace.csv         traces                     required for the trace rows
    <name>_cnmfe_cellmap-fov.tif       field of view              (else _cnmfe_cellmap.tif)

Registration (METHOD, --method):
  auto (default) every later day is aligned to the first day in five ways: a cell search,
       not at all, a shift and a shift + rotation fitted on the fields of view (as in fov
       below), and the IDPS transform (as in idps below). The cell search tries shifts up
       to MAX_SHIFT (30) px, rotations up to MAX_ROTATION (5) deg and a stretch / squeeze in
       x and y up to MAX_STRETCH (5%) and keeps the one under which the most footprints
       overlap; a stretch is only used when it adds real overlap. The one under which the two days' footprints match best
       (sum of the footprint correlations of the pairs >= MIN_CORRELATION) is kept, then cells
       are paired as in fov. Neither image alone is always right: on these recordings the
       tissue sometimes moves against the lens edge between sessions (the field of view then
       misleads), and with few cells the IDPS alignment can fail. The log, the alignment
       figure and <mouse>_registration-transform.csv say which alignment was used.
  manual  (--manual, or MANUAL_ALIGN) after the automatic choice, a window shows the first
       day (magenta) over the day being aligned (green), as field of view, cell footprints or
       both; shift and rotate the green day with the boxes, the arrow keys (1 px; with Shift
       0.25 px) and , / . (rotation 0.1 deg; with Shift 1 deg), or start again from one of
       the automatic alignments. The number of cells that pair up is shown as you go.
       "Accept" keeps it. The alignments are saved in <mouse>_alignment-manual.csv (in the
       output folder) and used again on later runs without asking; --manual opens the
       window again (starting from the saved alignment), --ignore-manual ignores the file.
  fov  every day's field of view (<name>_cnmfe_cellmap-fov.tif, high-pass filtered:
       lens edge, vessels, cells) is aligned to the first day's with a rotation + shift (OpenCV
       ECC); the footprints are moved into the first day's frame and cells are paired one to
       one (Hungarian assignment) by footprint correlation (>= MIN_CORRELATION) within
       MAX_DISTANCE px. <mouse>_fov-alignment.png shows the alignment (first day magenta,
       other day green; white where they agree). A cell found on a later day but not the first
       can still be matched between later days.
  idps the IDPS longitudinal registration (isx.longitudinal_registration): aligns on the cell
       footprints themselves, then matches cells whose footprints correlate by at least
       MIN_CORRELATION. With few cells on a day the alignment can fail or be wrong. Only accepted cells are used, unless INCLUDE_REJECTED
(--include-rejected): then every cell is registered and tracked, and rejected cells are
drawn with dashed outlines and marked "(rejected)".

When a recording has been merged with HEKA and pupil (<traces>_hekaAligned.mat, written by
A_Parent_Align_Heka_Pupil_Inscopix.py), its column ends with the heart rate (the method
used in the merge, e.g. nikMattia) and the laser, with every laser train shaded keep (green),
misfire (orange) or reject (red).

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
    <mouse>_registration-<method>.csv    the match table (fov or idps)
    <mouse>_fov-alignment.png            method fov: the field-of-view alignment check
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
METHOD = "auto"         # "auto": per day, the alignment (cell search, none, field-of-view
                        # shift, field-of-view shift + rotation, IDPS) whose footprints match best, then
                        # one-to-one footprint matching; "fov": field-of-view alignment only;
                        # "idps": IDPS longitudinal registration only.
MANUAL_ALIGN = False    # True: a window opens for every later day to align it by hand
                        # (starting from the automatic choice); saved in
                        # <mouse>_alignment-manual.csv and reused on later runs
MAX_SHIFT = 30          # automatic cell search: largest shift tried (px of the cell set)
MAX_ROTATION = 5        # automatic cell search: largest rotation tried (deg)
MAX_STRETCH = 0.05      # automatic cell search: largest stretch / squeeze in x and in y
                        # (0.05 = 5%; 0 = none). A stretch must add real overlap to be used
MIN_SEPARATION = 0.25   # two cells closer than this x the median cell diameter (over every
                        # cell of every day of the mouse) are taken to be the same cell:
                        # only the best of them is tracked. 0 = keep every cell
MIN_CORRELATION = 0.5   # minimum footprint correlation for two cells to match
MAX_DISTANCE = 8        # "fov": max. centroid distance (px of the cell set) for a match
WEAK_NCC = 0.7          # matches below this are marked "?" (weak) in the figure and table
MIN_DAYS = 2            # plot cells found on at least this many days
INCLUDE_REJECTED = False  # True: register and track the rejected cells as well
SHOW_BEHAVIOUR = True   # heart rate and laser keep / misfire / reject under the traces, from
                        # <traces>_hekaAligned.mat (A_Parent_Align_Heka_Pupil_Inscopix.py)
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
# the settings above, kept so a second run in the same console starts from them again
DEFAULTS = dict(MIN_CORRELATION=MIN_CORRELATION, WEAK_NCC=WEAK_NCC, METHOD=METHOD,
                MAX_DISTANCE=MAX_DISTANCE, MANUAL_ALIGN=MANUAL_ALIGN, MAX_SHIFT=MAX_SHIFT,
                MAX_ROTATION=MAX_ROTATION, MAX_STRETCH=MAX_STRETCH,
                MIN_SEPARATION=MIN_SEPARATION,
                INCLUDE_REJECTED=INCLUDE_REJECTED)
LAST_METHOD = "fov"
IGNORE_MANUAL = False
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
def read_props(path):
    """{cell name: props row} from the exported _celltrace-props.csv."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {r["Name"].strip(): {k.strip(): (v or "").strip() for k, v in r.items() if k}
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
    props = read_props(files["props"])
    status = [props.get(n, {}).get("Status") or cs.get_cell_status(i)
              for i, n in enumerate(names)]
    imgs = [cs.get_cell_image_data(i).astype(float) for i in range(cs.num_cells)]
    fov = clean_fov(files["fov"]) if files["fov"] else np.max(imgs, axis=0)
    t, traces = read_traces(files["traces"])
    return dict(names=names, status=status, imgs=imgs, fov=fov, props=props,
                use=[True] * len(names), drop={},
                scale=fov.shape[1] / imgs[0].shape[1], t=t, traces=traces,
                beh=load_behaviour(files["traces"]) if SHOW_BEHAVIOUR else None)


def load_behaviour(traces_csv):
    """Heart rate, laser and the laser trains (keep / misfire / reject) from the HEKA /
    pupil merge <traces>_hekaAligned.mat; None if the recording has not been merged."""
    if not traces_csv:
        return None
    path = traces_csv[:-len(".csv")] + "_hekaAligned.mat"
    if not os.path.exists(path):
        return None
    try:
        import scipy.io as sio
        from isx_viewer import read_laser_trains
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False,
                        variable_names=["t", "hrDS", "laserDS", "hrMethod", "pupilDS"])
        t = np.asarray(m["t"], float).ravel()
        trains, _ = read_laser_trains(path, t)
        return dict(t=t, hr=np.asarray(m.get("hrDS", []), float).ravel(),
                    laser=np.asarray(m.get("laserDS", []), float).ravel(),
                    method=str(m.get("hrMethod", "")), trains=trains, path=path)
    except Exception as e:
        log.warning("  could not read %s (%s)", os.path.basename(path), " ".join(str(e).split()))
        return None


# ---------------------------------------------------------------- registration
def use_cell(D, i):
    """Is cell i of this day tracked? (not dropped as the same cell as a better one, and
    accepted unless INCLUDE_REJECTED)."""
    return D["use"][i] and (D["status"][i] == "accepted" or INCLUDE_REJECTED)


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def cell_geometry(D):
    """(centroid x, centroid y, diameter) of every cell, in cell-set pixels. The centroid is
    the footprint's centre of mass, as in the day-to-day matching; the props CentroidX / Y
    are whole pixels, too coarse for a threshold of about two pixels. The diameter is the
    props Size, else the circle of the same area as the footprint."""
    from scipy import ndimage
    cx, cy, dia = [], [], []
    for i, n in enumerate(D["names"]):
        r = D["props"].get(n, {})
        im = np.clip(D["imgs"][i].astype(float), 0, None)
        y, x = ndimage.center_of_mass(im) if im.any() else (np.nan, np.nan)
        d = _num(r.get("Size"), np.nan)
        if not np.isfinite(d):
            d = 2 * np.sqrt((im > 0.35 * (im.max() or 1)).sum() / np.pi)
        cx.append(x); cy.append(y); dia.append(d)
    return np.array(cx), np.array(cy), np.array(dia)


def cell_score(D):
    """How good each cell is, for choosing between cells that sit on top of each other:
    cell_quality's score (log(1 + trace SNR), penalties for several ROI pieces and for an
    unusual size, plus the accept / reject decision)."""
    cols = [D["traces"].get(n) for n in D["names"]]
    if not cols or any(c is None for c in cols):
        return np.zeros(len(D["names"]))
    X = np.nan_to_num(np.column_stack(cols).astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    if X.shape[0] < 10:
        return np.zeros(len(D["names"]))
    try:
        from cell_quality import cell_scores
    except ImportError:
        log.warning("  cell_quality.py not found; cells are ranked by trace amplitude")
        return X.std(axis=0)
    size = [_num(D["props"].get(n, {}).get("Size"), np.nan) for n in D["names"]]
    ncomp = [_num(D["props"].get(n, {}).get("NumComponents"), 1) for n in D["names"]]
    return cell_scores(X, D["status"], size, ncomp)[0]


def drop_close_cells(mouse, days):
    """Median cell diameter over every cell of every day; then, within each day, of any
    group of cells whose centroids are closer than MIN_SEPARATION x that median only the
    best (cell_score) is kept and the others are left out of the tracking.
    Returns (median diameter, number dropped)."""
    if MIN_SEPARATION <= 0:
        return np.nan, 0
    geo = [cell_geometry(D) for _, _, D in days]
    dia = np.concatenate([g[2] for g in geo])
    dia = dia[np.isfinite(dia) & (dia > 0)]
    if not dia.size:
        log.warning("  %s: no cell diameters; close cells not dropped", mouse)
        return np.nan, 0
    med = float(np.median(dia))
    thr = MIN_SEPARATION * med
    log.info("  median cell diameter %.2f px (%d cells, %d days); cells closer than %.2f px "
             "(%g x) are one cell", med, dia.size, len(days), thr, MIN_SEPARATION)
    n_drop = 0
    for (day, files, D), (cx, cy, _) in zip(days, geo):
        score = cell_score(D)
        kept = []
        for i in np.argsort(-score, kind="stable"):
            i = int(i)
            if not (INCLUDE_REJECTED or D["status"][i] == "accepted"):
                continue
            near = [k for k in kept if np.hypot(cx[i] - cx[k], cy[i] - cy[k]) < thr] \
                if np.isfinite(cx[i]) and np.isfinite(cy[i]) else []
            if near:
                k = near[0]
                D["use"][i], D["drop"][i] = False, k
                n_drop += 1
                log.info("    %s %s (%s) dropped: %.2f px from %s (%s), score %.2f vs %.2f",
                         day, D["names"][i], D["status"][i],
                         np.hypot(cx[i] - cx[k], cy[i] - cy[k]), D["names"][k],
                         D["status"][k], score[i], score[k])
            else:
                kept.append(i)
    if n_drop:
        log.info("  %s: %d cell(s) dropped as the same cell as a better one", mouse, n_drop)
    return med, n_drop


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
                if not D["use"][i]:
                    s = "rejected"          # dropped as the same cell as a better one
                elif INCLUDE_REJECTED:
                    s = "accepted"          # register every cell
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


def fov_small(D):
    """The day's field of view at cell-set resolution."""
    import cv2
    h, w = D["imgs"][0].shape
    return cv2.resize(D["fov"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)


def highpass(a):
    from scipy import ndimage
    a = a - ndimage.gaussian_filter(a, 8)
    a = ndimage.gaussian_filter(a, 1)
    return ((a - a.mean()) / (a.std() or 1)).astype(np.float32)


def align_fov(ref, img, translation_only=False):
    """2x3 matrix W mapping reference pixel coordinates to img's (rotation + shift), the
    ECC correlation, and the correlation of the high-passed images before / after."""
    import cv2
    a, b = highpass(ref), highpass(img)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    best = None
    # start from no shift and from the phase-correlation shift; keep the better fit
    for start in ([[1, 0, 0], [0, 1, 0]], [[1, 0, dx], [0, 1, dy]]):
        try:
            cc, W = cv2.findTransformECC(a, b, np.array(start, np.float32),
                                         cv2.MOTION_TRANSLATION if translation_only
                                         else cv2.MOTION_EUCLIDEAN,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6),
                                         None, 5)
        except cv2.error:
            continue
        if best is None or cc > best[0]:
            best = (cc, W)
    if best is None:
        raise RuntimeError("the fields of view could not be aligned (ECC did not converge)")
    cc, W = best
    bw = cv2.warpAffine(b, W, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    before = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    after = float(np.corrcoef(a.ravel(), bw.ravel())[0, 1])
    return W, float(cc), before, after, (a, bw)


def footprint_score(days, k, W):
    """How well day k's footprints, moved with W into the first day's frame, match the
    first day's: sum of the correlations of the one-to-one pairs >= MIN_CORRELATION, and
    the number of those pairs."""
    import cv2
    from scipy.optimize import linear_sum_assignment
    H, Wd = days[0][2]["imgs"][0].shape

    def fps(kk, M):
        D = days[kk][2]
        out = []
        for i, img in enumerate(D["imgs"]):
            if not use_cell(D, i):
                continue
            img = img.astype(np.float32)
            if M is not None:
                img = cv2.warpAffine(img, M, (Wd, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            img = img[:H, :Wd]
            out.append(img.ravel() / (np.linalg.norm(img) or 1))
        return np.array(out)
    A, B = fps(0, None), fps(k, W)
    if not len(A) or not len(B):
        return 0.0, 0
    M = A @ B.T
    r, c = linear_sum_assignment(-M)
    v = M[r, c]
    v = v[v >= MIN_CORRELATION]
    return float(v.sum()), int(v.size)


def read_manual(path):
    """{day: 2x3 matrix} from <mouse>_alignment-manual.csv."""
    out = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out[r["day"]] = np.array([float(r[k]) for k in ("a00", "a01", "t0", "a10", "a11", "t1")],
                                         np.float32).reshape(2, 3)
        log.info("  using the manual alignment in %s", os.path.basename(path))
    return out


def write_manual(path, days, saved):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "reference_day", "shift_x_px", "shift_y_px", "rotation_deg",
                    "stretch_x_pct", "stretch_y_pct", "a00", "a01", "t0", "a10", "a11", "t1"])
        for day, _, _ in days[1:]:
            if day in saved:
                W = saved[day]
                dx, dy, ang, sx, sy = matrix_to_params(W, days[0][2]["imgs"][0].shape)
                w.writerow([day, days[0][0], f"{dx:.3f}", f"{dy:.3f}", f"{ang:.3f}",
                            f"{100 * (sx - 1):.2f}", f"{100 * (sy - 1):.2f}"]
                           + [f"{x:.6g}" for x in np.ravel(W)])
    log.info("  saved %s", os.path.basename(path))


def params_to_matrix(dx, dy, ang, shape, sx=1.0, sy=1.0):
    """Stretch (sx, sy) and rotation by ang degrees about the image centre, then a shift
    (dx, dy): the 2x3 matrix mapping first-day pixel coordinates to the other day's (as cv2
    WARP_INVERSE_MAP uses)."""
    h, w = shape
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    t = np.radians(ang)
    A = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([sx, sy])
    return np.hstack([A, (c - A @ c + [dx, dy]).reshape(2, 1)]).astype(np.float32)


def matrix_to_params(W, shape):
    h, w = shape
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    W = np.asarray(W, float)
    ang = np.degrees(np.arctan2(W[1, 0], W[0, 0]))
    sx, sy = np.hypot(W[0, 0], W[1, 0]), np.hypot(W[0, 1], W[1, 1])
    A = W[:, :2]
    dx, dy = W[:, 2] - (c - A @ c)
    return float(dx), float(dy), float(ang), float(sx), float(sy)


def describe(W, shape):
    dx, dy, ang, sx, sy = matrix_to_params(W, shape)
    out = f"shift ({dx:.1f}, {dy:.1f}) px, rotation {ang:.2f} deg"
    if abs(sx - 1) > 5e-4 or abs(sy - 1) > 5e-4:
        out += f", stretch x {100 * (sx - 1):+.1f}% y {100 * (sy - 1):+.1f}%"
    return out


def cell_search(days, k):
    """Search shift (up to MAX_SHIFT px), rotation (up to MAX_ROTATION deg) and stretch in x
    and y (up to MAX_STRETCH) for the alignment of day k under which the most footprints
    overlap the first day's. Coarse: cross-correlation of the footprint maps for every
    shift, at rotations 0.5 deg apart; fine: pattern search on the footprint match score,
    from the best coarse candidates."""
    import cv2
    from scipy.signal import fftconvolve
    from scipy.ndimage import maximum_filter
    shape = days[0][2]["imgs"][0].shape
    H, Wd = shape
    A = footprint_map(days[0][2]).astype(np.float32)[:H, :Wd]
    B = footprint_map(days[k][2]).astype(np.float32)
    S = int(MAX_SHIFT)
    coarse = []
    for ang in np.arange(-MAX_ROTATION, MAX_ROTATION + 1e-6, 0.5):
        B0 = cv2.warpAffine(B, params_to_matrix(0, 0, ang, shape), (Wd, H),
                            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        cc = fftconvolve(B0, A[::-1, ::-1], mode="full")[H - 1 - S:H + S, Wd - 1 - S:Wd + S]
        peaks = (cc == maximum_filter(cc, size=5)) & (cc > 0)
        for i, j in zip(*np.nonzero(peaks)):
            coarse.append((cc[i, j], ang, j - S, i - S))      # value, angle, shift x, y
    coarse.sort(key=lambda x: -x[0])
    t = np.radians

    def to_params(ang, sxs, sys_):
        R = np.array([[np.cos(t(ang)), -np.sin(t(ang))], [np.sin(t(ang)), np.cos(t(ang))]])
        dx, dy = R @ [sxs, sys_]
        return np.array([dx, dy, ang, 1.0, 1.0])

    lo = np.array([-S, -S, -MAX_ROTATION, 1 - MAX_STRETCH, 1 - MAX_STRETCH])
    hi = np.array([S, S, MAX_ROTATION, 1 + MAX_STRETCH, 1 + MAX_STRETCH])
    cache = {}

    def f(q):
        key = tuple(np.round(q, 4))
        if key not in cache:
            sc, n = footprint_score(days, k, params_to_matrix(q[0], q[1], q[2], shape, q[3], q[4]))
            # a small cost for stretch, so it is only used when it adds real overlap
            cache[key] = (sc - 2.0 * (abs(q[3] - 1) + abs(q[4] - 1)), sc, n)
        return cache[key]

    starts = [to_params(a, x, y) for _, a, x, y in coarse[:15]]
    starts.sort(key=lambda q: -f(q)[0])
    best = None
    for p in starts[:4]:
        steps = np.array([2.0, 2.0, 0.5, 0.01, 0.01]) * ([1, 1, 1, 1, 1] if MAX_STRETCH > 0
                                                      else [1, 1, 1, 0, 0])
        v = f(p)
        while steps[0] >= 0.25:
            moved = False
            for i in range(5):
                if not steps[i]:
                    continue
                for sgn in (1, -1):
                    q = p.copy()
                    q[i] = np.clip(q[i] + sgn * steps[i], lo[i], hi[i])
                    w = f(q)
                    if w[0] > v[0] + 1e-9:
                        p, v, moved = q, w, True
                        break
            if not moved:
                steps = steps / 2
        if best is None or v[0] > best[1][0]:
            best = (p, v)
    p, v = best
    return params_to_matrix(p[0], p[1], p[2], shape, p[3], p[4])


class ManualAligner:
    """Window to align one day to the first day by hand. run() returns the 2x3 matrix, or
    None if cancelled."""

    def __init__(self, mouse, days, k, candidates, start):
        self.mouse, self.days, self.k = mouse, days, k
        self.cands = candidates
        self.shape = days[0][2]["imgs"][0].shape
        self.start = start
        H, W = self.shape
        self.ref_fov = norm01(highpass(fov_small(days[0][2]))[:H, :W])
        self.day_fov = highpass(fov_small(days[k][2]))
        self.ref_fp = norm01(footprint_map(days[0][2]))
        self.day_fp = footprint_map(days[k][2])

    def run(self):
        import tkinter as tk
        from tkinter import ttk
        import matplotlib
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        root = get_ui().root
        win = tk.Toplevel(root)
        d0, dk = self.days[0][0], self.days[self.k][0]
        win.title(f"Align {self.mouse} {dk} to {d0}")
        win.attributes("-topmost", True)
        dx0, dy0, a0, sx0, sy0 = matrix_to_params(self.start[1], self.shape)
        self.vars = {n: tk.DoubleVar(win, value=round(v, 2)) for n, v in
                     (("dx", dx0), ("dy", dy0), ("ang", a0), ("sx", 100 * (sx0 - 1)),
                      ("sy", 100 * (sy0 - 1)))}
        self.view = tk.StringVar(win, value="both")
        top = ttk.Frame(win, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text=f"{self.mouse}: {d0} magenta, {dk} green (white = same). "
                            "Arrows: shift 1 px (Shift: 0.25)   , / . : rotate 0.1 deg (Shift: 1)",
                  ).pack(side="left")
        fig = Figure(figsize=(9, 5.8), dpi=100)
        self.ax = fig.add_axes([0, 0, 1, 1])
        self.ax.set_axis_off()
        self.im = self.ax.imshow(np.zeros(self.shape + (3,)))
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas = canvas
        bar = ttk.Frame(win, padding=6)
        bar.pack(fill="x")
        for n, lab, step in (("dx", "shift x (px)", 0.25), ("dy", "shift y (px)", 0.25),
                             ("ang", "rotation (deg)", 0.1), ("sx", "stretch x (%)", 0.5),
                             ("sy", "stretch y (%)", 0.5)):
            ttk.Label(bar, text=lab).pack(side="left", padx=(8, 2))
            sb = ttk.Spinbox(bar, from_=-200, to=200, increment=step, width=7,
                             textvariable=self.vars[n], command=self.draw)
            sb.pack(side="left")
            sb.bind("<Return>", lambda e: self.draw())
            sb.bind("<FocusOut>", lambda e: self.draw())
        ttk.Label(bar, text="  show").pack(side="left")
        for v, lab in (("fov", "field of view"), ("cells", "cells"), ("both", "both")):
            ttk.Radiobutton(bar, text=lab, value=v, variable=self.view,
                            command=self.draw).pack(side="left")
        bar2 = ttk.Frame(win, padding=6)
        bar2.pack(fill="x")
        ttk.Label(bar2, text="start from").pack(side="left")
        names = [n for n, _ in self.cands]
        self.pick = tk.StringVar(win, value=self.start[0] if self.start[0] in names else names[0])
        cb = ttk.Combobox(bar2, values=names, textvariable=self.pick, state="readonly", width=30)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.use(dict(self.cands)[self.pick.get()]))
        self.info = ttk.Label(bar2, text="")
        self.info.pack(side="left", padx=12)
        result = {}

        def accept():
            result["W"] = self.matrix()
            win.destroy()
        ttk.Button(bar2, text="Cancel", command=win.destroy).pack(side="right")
        ttk.Button(bar2, text="Accept", command=accept).pack(side="right", padx=4)

        def nudge(e):
            fine = bool(e.state & 0x1)
            step = 0.25 if fine else 1.0
            moves = {"Left": ("dx", -step), "Right": ("dx", step), "Up": ("dy", -step),
                     "Down": ("dy", step), "comma": ("ang", -(1.0 if fine else 0.1)),
                     "less": ("ang", -1.0), "period": ("ang", 1.0 if fine else 0.1),
                     "greater": ("ang", 1.0)}
            if e.keysym in moves and not isinstance(e.widget, (ttk.Spinbox, tk.Entry)):
                n, dv = moves[e.keysym]
                self.vars[n].set(round(self.vars[n].get() + dv, 2))
                self.draw()
        win.bind("<Key>", nudge)
        win.bind("<Escape>", lambda e: win.destroy())
        self.draw()
        win.focus_force()
        win.grab_set()
        root.wait_window(win)
        return result.get("W")

    def use(self, W):
        dx, dy, a, sx, sy = matrix_to_params(W, self.shape)
        for n, v in (("dx", dx), ("dy", dy), ("ang", a), ("sx", 100 * (sx - 1)),
                     ("sy", 100 * (sy - 1))):
            self.vars[n].set(round(v, 2))
        self.draw()

    def matrix(self):
        try:
            v = [float(self.vars[n].get()) for n in ("dx", "dy", "ang", "sx", "sy")]
        except Exception:
            v = [0.0] * 5
        return params_to_matrix(v[0], v[1], v[2], self.shape, 1 + v[3] / 100, 1 + v[4] / 100)

    def draw(self):
        import cv2
        H, W = self.shape
        M = self.matrix()
        warp = lambda img: cv2.warpAffine(img.astype(np.float32), M, (W, H),  # noqa: E731
                                          flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        mode = self.view.get()
        a = np.zeros((H, W)); b = np.zeros((H, W))
        if mode in ("fov", "both"):
            a += self.ref_fov * (0.6 if mode == "both" else 1)
            b += norm01(warp(self.day_fov[:, :]))[:H, :W] * (0.6 if mode == "both" else 1)
        if mode in ("cells", "both"):
            a = np.maximum(a, self.ref_fp)
            b = np.maximum(b, norm01(warp(self.day_fp)))
        self.im.set_data(np.clip(np.dstack([a, b, a]), 0, 1))
        sc, npair = footprint_score(self.days, self.k, M)
        self.info.configure(text=f"{npair} cells pair up (footprint correlation >= "
                                 f"{MIN_CORRELATION}), score {sc:.2f}")
        self.canvas.draw_idle()


def norm01(a):
    a = np.asarray(a, float)
    lo, hi = np.percentile(a, (1, 99.5))
    return np.clip((a - lo) / ((hi - lo) or 1), 0, 1)


def footprint_map(D):
    """Max of the (normalised) footprints of the cells used."""
    imgs = [im / (im.max() or 1) for i, im in enumerate(D["imgs"])
            if use_cell(D, i)]
    return np.max(imgs, axis=0) if imgs else np.zeros(D["imgs"][0].shape)


UI = None


def get_ui():
    global UI
    if UI is None:
        UI = cnmfe.Dialogs()
    return UI


def idps_transforms(days):
    """The IDPS transform of every day (2x3, first day = identity), or None if it failed."""
    work = tempfile.mkdtemp(prefix="track_idps_")
    try:
        _, _, tf_csv = register(days, work)
        lines = open(tf_csv).read().split()
        return [np.array([float(x) for x in ln.split(",")], np.float32).reshape(2, 3) for ln in lines]
    except Exception as e:
        log.warning("  IDPS registration failed (%s)", " ".join(str(e).split()))
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)


def register_fov(days, mouse, out_dir, method="fov"):
    """Align every day to the first (method "fov": on the field of view; "auto": the best of
    no alignment, field-of-view shift, field-of-view shift + rotation and IDPS), then match
    footprints one to one. Returns (rows like the IDPS match table, [W per day], notes)."""
    import cv2
    from scipy import ndimage
    from scipy.optimize import linear_sum_assignment
    ref = fov_small(days[0][2])
    H, Wd = days[0][2]["imgs"][0].shape
    mats, notes, overlays = [np.array([[1, 0, 0], [0, 1, 0]], np.float32)], [], []
    manual_path = os.path.join(out_dir, f"{mouse}_alignment-manual.csv")
    saved = {} if IGNORE_MANUAL else read_manual(manual_path)
    if MANUAL_ALIGN and method != "auto":
        method = "auto"                     # the window offers every automatic alignment
    idps = idps_transforms(days) if method == "auto" else None
    for k, (day, files, D) in enumerate(days[1:], 1):
        cands = []
        try:
            W, cc, before, after, ov = align_fov(ref, fov_small(D))
            cands.append(("field-of-view shift + rotation", W))
            if method == "auto":
                Wt, _, _, _, _ = align_fov(ref, fov_small(D), translation_only=True)
                cands.append(("field-of-view shift", Wt))
        except Exception as e:
            if method != "auto":
                raise
            log.warning("  %s: field-of-view alignment failed (%s)", day, " ".join(str(e).split()))
        if method == "auto":
            try:
                cands.insert(0, ("cell search", cell_search(days, k)))
            except Exception as e:
                log.warning("  %s: cell search failed (%s)", day, " ".join(str(e).split()))
            cands.append(("none", np.array([[1, 0, 0], [0, 1, 0]], np.float32)))
            if idps is not None:
                cands.append(("IDPS", idps[k]))
            scored = [(footprint_score(days, k, W), name, W) for name, W in cands]
            for (sc, npair), name, W in scored:
                log.info("    %s %-30s %d pairs, score %.2f", day, name, npair, sc)
            (sc, npair), name, W = max(scored, key=lambda x: x[0][0])
            if day in saved:
                cands.append(("saved manual alignment", saved[day]))
                if not MANUAL_ALIGN:
                    name, W = "manual (saved)", saved[day]
            if MANUAL_ALIGN:
                start = ("saved manual alignment", saved[day]) if day in saved else (name, W)
                got = ManualAligner(mouse, days, k, cands, start).run()
                if got is None:
                    log.info("  %s: manual alignment cancelled; keeping %s", day, start[0])
                    name, W = start
                else:
                    name, W = "manual", got
                    saved[day] = got
                    write_manual(manual_path, days, saved)
        else:
            name = cands[0][0]
            W = cands[0][1]
            npair = None
        notes.append(f"{day}: {name}, {describe(W, (H, Wd))}")
        log.info("  %s aligned to %s: %s", day, days[0][0], notes[-1].split(": ", 1)[1])
        mats.append(W)
        a, b = highpass(ref), highpass(fov_small(D))
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        bw = cv2.warpAffine(b[:h, :w], W, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        overlays.append((day, (a[:h, :w], bw), name))
    save_alignment_figure(mouse, days[0][0], overlays, os.path.join(out_dir, f"{mouse}_fov-alignment.png"))

    def warped(k, i):
        img = days[k][2]["imgs"][i].astype(np.float32)
        if k:
            img = cv2.warpAffine(img, mats[k], (Wd, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        img = img[:H, :Wd]
        return img / (np.linalg.norm(img) or 1)

    def used(D, i):
        return use_cell(D, i)

    globals_ = []        # each: {"fp": footprint, "c": centroid, "days": {k: (i, ncc, dist)}}
    for k, (day, files, D) in enumerate(days):
        cand = [i for i in range(len(D["imgs"])) if used(D, i)]
        fps = {i: warped(k, i) for i in cand}
        cen = {i: np.array(ndimage.center_of_mass(fps[i])) for i in cand}
        if globals_ and cand:
            score = np.zeros((len(cand), len(globals_)))
            dist = np.full_like(score, np.inf)
            for a, i in enumerate(cand):
                for g, G in enumerate(globals_):
                    d = float(np.hypot(*(cen[i] - G["c"])))
                    if d <= MAX_DISTANCE:
                        score[a, g] = float((fps[i] * G["fp"]).sum())
                        dist[a, g] = d
            rr, cc_ = linear_sum_assignment(-score)
            taken = set()
            for a, g in zip(rr, cc_):
                if score[a, g] >= MIN_CORRELATION and k not in globals_[g]["days"]:
                    i = cand[a]
                    globals_[g]["days"][k] = (i, score[a, g], dist[a, g])
                    globals_[g]["fp"], globals_[g]["c"] = fps[i], cen[i]
                    taken.add(i)
            cand = [i for i in cand if i not in taken]
        for i in cand:
            globals_.append({"fp": fps[i], "c": cen[i], "days": {k: (i, 1.0, 0.0)}})
    rows = [{"global_cell_index": g, "local_cell_index": i, "local_cellset_index": k,
             "ncc_score": ncc, "centroid_distance": d}
            for g, G in enumerate(globals_) for k, (i, ncc, d) in sorted(G["days"].items())]
    return rows, mats, notes


def save_alignment_figure(mouse, ref_day, overlays, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not overlays:
        return
    fig, axs = plt.subplots(1, len(overlays), figsize=(7 * len(overlays), 4.6), squeeze=False)
    for ax, (day, (a, b), name) in zip(axs[0], overlays):
        n = lambda z: np.clip((z - np.percentile(z, 1)) /  # noqa: E731
                              (np.percentile(z, 99.5) - np.percentile(z, 1) or 1), 0, 1)
        ax.imshow(np.dstack([n(a), n(b), n(a)]))
        ax.set_title(f"{mouse}: field of view, {ref_day} magenta, {day} green\n"
                     f"aligned with: {name} (white = same)", fontsize=10)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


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
    beh = any(D["beh"] for _, _, D in days)
    beh_h = [1.4, 0.8] if beh else []                 # heart rate, laser
    rows = max(n, 1)
    fig = plt.figure(figsize=(8 * nd if nd <= 2 else 5.5 * nd,
                              fov_h + row_h * rows + sum(beh_h) + 0.8))
    gs = GridSpec(1 + rows + len(beh_h), nd, figure=fig,
                  height_ratios=[fov_h] + [row_h] * rows + beh_h, hspace=0.35, wspace=0.08)
    used = use_cell
    t_max = max((D["t"][-1] for _, _, D in days if D["t"] is not None), default=1)
    for c, (day, files, D) in enumerate(days):
        ax = fig.add_subplot(gs[0, c])
        lo, hi = np.percentile(D["fov"], (1, 99.7))
        ax.imshow(D["fov"], cmap="gray", vmin=lo, vmax=hi)
        mine = {cell[c][0] for cell in cells if c in cell}
        for i in range(len(D["status"])):
            if used(D, i) and i not in mine:
                outline(ax, D["imgs"][i], D["scale"], "k", 1.8)
                outline(ax, D["imgs"][i], D["scale"], "w", 1.0, (0, (3, 2)))
        for k, cell in enumerate(cells):
            if c not in cell:
                continue
            i = cell[c][0]
            outline(ax, D["imgs"][i], D["scale"], col[k], 1.8,
                    "-" if D["status"][i] == "accepted" else (0, (2.5, 1.5)))
            cy, cx = ndimage.center_of_mass(D["imgs"][i])
            ax.text(cx * D["scale"] + 9, cy * D["scale"] - 9,
                    f"{k + 1}{'?' if cell['min_ncc'] < WEAK_NCC else ''}",
                    color=col[k], fontsize=10, fontweight="bold")
        keep = [i for i in range(len(D["status"])) if used(D, i)]
        n_acc = sum(D["status"][i] == "accepted" for i in keep)
        what = (f"{n_acc} accepted + {len(keep) - n_acc} rejected" if INCLUDE_REJECTED
                else f"{n_acc} accepted")
        if len(keep) < len(D["status"]):
            what += f", {len(D['status']) - len(keep)} dropped"
        ax.set_title(f"{mouse} {day}: {what}, {len(mine)} tracked", fontsize=11)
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
                if D["status"][cell[c][0]] != "accepted":
                    name += " (rejected)"
                ax.text(0.003, 0.97, f"{k + 1}  {day} {name}{note}", transform=ax.transAxes,
                        fontsize=8, va="top", color=col[k], fontweight="bold")
            else:
                ax.text(0.5, 0.5, f"{k + 1}: not found on {day}", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color="0.6")
                ax.set_yticks([])
            if k < n - 1 or beh:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (min)", fontsize=9)
            if c == 0 and k == n // 2:
                ax.set_ylabel("CNMFe trace", fontsize=9)
    if not n:
        ax = fig.add_subplot(gs[1, :])
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"No cell found on {min(MIN_DAYS, nd)} or more days (footprint "
                f"correlation >= {MIN_CORRELATION}). Check the alignment in "
                f"{mouse}_fov-alignment.png, or align by hand (--manual).",
                transform=ax.transAxes, ha="center", va="center", fontsize=10, color="0.35")
    if beh:
        plot_behaviour(fig, gs, 1 + rows, days, t_max)
    H = fig.get_size_inches()[1]
    y0 = min(ax.get_position().y0 for ax in fig.axes)
    fig.text(0.5, y0 - 0.75 / H,
             f"Matched with {'one-to-one footprint matching after alignment (see _fov-alignment.png)' if LAST_METHOD == 'fov' else 'IDPS longitudinal registration'} "
             f"({'all cells, rejected ones dashed' if INCLUDE_REJECTED else 'accepted cells'}, footprint "
             f"correlation >= {MIN_CORRELATION}; NCC and distance to the first day). "
             f"'?' = weak match (NCC < {WEAK_NCC}). Traces are separate sessions and are not "
             f"expected to look alike.", ha="center", fontsize=9, color="0.3")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_behaviour(fig, gs, row, days, t_max):
    """Heart rate and laser rows under the traces; laser trains shaded keep / misfire /
    reject in both."""
    from matplotlib.patches import Patch
    from isx_viewer import DECISION_DEFAULT
    dcol = dict(zip(DECISION_DEFAULT["names"], DECISION_DEFAULT["colours"]))
    hr_all = np.concatenate([D["beh"]["hr"] for _, _, D in days if D["beh"]] or [np.array([0.])])
    hr_ok = hr_all[np.isfinite(hr_all)]
    hr_lim = np.percentile(hr_ok, (0.5, 99.5)) if hr_ok.size else (0, 1)
    for c, (day, files, D) in enumerate(days):
        ax_hr = fig.add_subplot(gs[row, c])
        ax_l = fig.add_subplot(gs[row + 1, c], sharex=ax_hr)
        for ax in (ax_hr, ax_l):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
            ax.set_xlim(0, t_max)
        b = D["beh"]
        if not b:
            ax_hr.text(0.5, 0.5, f"{day}: no _hekaAligned.mat (run "
                       "A_Parent_Align_Heka_Pupil_Inscopix.py)", transform=ax_hr.transAxes,
                       ha="center", va="center", fontsize=8, color="0.5")
            ax_l.set_xlabel("time (min)", fontsize=9)
            continue
        tm = b["t"] / 60
        counts = {}
        trains = sorted(b["trains"], key=lambda tr: tr["onsetS"])
        for j, tr in enumerate(trains):
            dec = tr["decision"]
            counts[dec] = counts.get(dec, 0) + 1
            # each train (about 0.5 s) is drawn up to the next train of its block (max 3 s), so
            # a block shows as a band of keep / misfire / reject segments at this time scale
            nxt = trains[j + 1]["onsetS"] if j + 1 < len(trains) else np.inf
            end = min(nxt, tr["onsetS"] + 3.0)
            end = max(end, tr["onsetS"] + max(tr["durationS"], 0.5))
            for ax in (ax_hr, ax_l):
                ax.axvspan(tr["onsetS"] / 60, end / 60, ymin=0 if ax is ax_hr else 0.0,
                           ymax=1 if ax is ax_hr else 0.72, color=dcol.get(dec, "0.6"),
                           alpha=0.3 if ax is ax_hr else 0.95, lw=0)
        if b["hr"].size == tm.size:
            ax_hr.plot(tm, b["hr"], color="#c0392b", lw=0.5)
            pad = 0.05 * (hr_lim[1] - hr_lim[0] or 1)
            ax_hr.set_ylim(hr_lim[0] - pad, hr_lim[1] + pad)
        ax_hr.text(0.003, 0.97, f"{day} heart rate (bpm, {b['method'] or 'HR'})",
                   transform=ax_hr.transAxes, fontsize=8, va="top", color="#c0392b",
                   fontweight="bold")
        ax_l.set_yticks([])
        ax_l.set_ylim(0, 1)
        ax_l.text(0.003, 0.97, f"{day} laser trains: " + ", ".join(
            f"{counts.get(nm, 0)} {nm}" for nm in DECISION_DEFAULT["names"]),
            transform=ax_l.transAxes, fontsize=8, va="top", color="0.2", fontweight="bold")
        ax_l.legend(handles=[Patch(color=dcol[nm], label=nm) for nm in DECISION_DEFAULT["names"]],
                    loc="lower right", bbox_to_anchor=(1.0, 0.98), fontsize=7, ncol=3,
                    frameon=False)
        ax_hr.tick_params(labelbottom=False)
        ax_l.set_xlabel("time (min)", fontsize=9)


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
    drop_close_cells(mouse, days)
    os.makedirs(out_dir, exist_ok=True)
    method = METHOD
    if method in ("fov", "auto") and not all(files["fov"] for _, files, _ in days):
        log.warning("  %s: a day has no cell map tif; using the IDPS registration", mouse)
        method = "idps"
    tf_path = os.path.join(out_dir, f"{mouse}_registration-transform.csv")
    match_path = os.path.join(out_dir, f"{mouse}_registration-{method}.csv")
    if method in ("fov", "auto"):
        try:
            rows, mats, notes = register_fov(days, mouse, out_dir, method)
        except Exception as e:
            log.warning("  %s: field-of-view alignment failed (%s); using the IDPS registration",
                        mouse, " ".join(str(e).split()))
            method = "idps"
            match_path = os.path.join(out_dir, f"{mouse}_registration-idps.csv")
    if method in ("fov", "auto"):
        with open(match_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["global_cell_index", "local_cell_index",
                                              "local_cellset_index", "ncc_score", "centroid_distance"])
            w.writeheader()
            w.writerows(rows)
        with open(tf_path, "w", newline="") as g:
            g.write("day,a00,a01,t0,a10,a11,t1\n")
            for (day, _, _), W in zip(days, mats):
                g.write(day + "," + ",".join(f"{x:.6g}" for x in np.ravel(W)) + "\n")
    else:
        work = tempfile.mkdtemp(prefix=f"track_{mouse}_")
        try:
            raw, match_csv, tf_csv = register(days, work)
            rows = raw
            shutil.copyfile(match_csv, match_path)
            with open(tf_csv) as f, open(tf_path, "w", newline="") as g:
                g.write("day,a00,a01,t0,a10,a11,t1\n")
                for (day, _, _), line in zip(days, f.read().split()):
                    g.write(f"{day},{line}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    global LAST_METHOD
    LAST_METHOD = method if method == "idps" else "fov"
    cells = tracked_cells(rows, len(days), min_days)
    with open(os.path.join(out_dir, f"{mouse}_tracked_cells.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell"] + [d for d, _, _ in days] + [f"{d}_status" for d, _, _ in days]
                   + ["days", "min_ncc", "max_distance_px", "weak"])
        for k, cell in enumerate(cells, 1):
            w.writerow([k] + [days[c][2]["names"][cell[c][0]] if c in cell else ""
                              for c in range(len(days))]
                       + [days[c][2]["status"][cell[c][0]] if c in cell else ""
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
    global MAX_SHIFT, MAX_ROTATION, MAX_STRETCH, MIN_SEPARATION
    global MIN_CORRELATION, WEAK_NCC, INCLUDE_REJECTED, METHOD, MAX_DISTANCE, MANUAL_ALIGN, \
        IGNORE_MANUAL, UI
    globals().update(DEFAULTS)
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
    p.add_argument("--method", choices=["auto", "fov", "idps"], default=METHOD,
                   help="auto: best of field-of-view / IDPS / no alignment per day")
    p.add_argument("--max-distance", type=float, default=MAX_DISTANCE,
                   help="fov: max. centroid distance (cell-set px) for a match")
    p.add_argument("--min-separation", type=float, default=MIN_SEPARATION,
                   help="cells closer than this x the median cell diameter are one cell")
    p.add_argument("--max-shift", type=float, default=MAX_SHIFT,
                   help="cell search: largest shift (cell-set px)")
    p.add_argument("--max-rotation", type=float, default=MAX_ROTATION,
                   help="cell search: largest rotation (deg)")
    p.add_argument("--max-stretch", type=float, default=MAX_STRETCH,
                   help="cell search: largest stretch in x and y (0.05 = 5%%; 0 = none)")
    p.add_argument("--manual", action="store_true", default=MANUAL_ALIGN,
                   help="align every later day by hand in a window")
    p.add_argument("--ignore-manual", action="store_true",
                   help="ignore saved manual alignments (<mouse>_alignment-manual.csv)")
    p.add_argument("--include-rejected", action="store_true", default=INCLUDE_REJECTED,
                   help="register and track the rejected cells as well")
    a = p.parse_args(argv)
    MIN_CORRELATION, WEAK_NCC = a.min_correlation, a.weak
    INCLUDE_REJECTED = a.include_rejected
    METHOD, MAX_DISTANCE = a.method, a.max_distance
    MANUAL_ALIGN, IGNORE_MANUAL = a.manual, a.ignore_manual
    MAX_SHIFT, MAX_ROTATION, MAX_STRETCH = a.max_shift, a.max_rotation, a.max_stretch
    MIN_SEPARATION = a.min_separation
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
        UI = ui
        if not MANUAL_ALIGN:
            MANUAL_ALIGN = ui.messagebox.askyesno(
                "Track cells across days",
                "Align the days by hand?\n\nYes: a window opens for every later day, starting "
                "from the automatic alignment.\nNo: automatic alignment (or the saved manual "
                "one).", parent=ui.root)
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
        if UI is not None:
            UI.close()
            UI = None


if __name__ == "__main__":
    main()
