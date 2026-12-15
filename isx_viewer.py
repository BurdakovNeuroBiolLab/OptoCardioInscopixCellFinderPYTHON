#!/usr/bin/env python
"""
Viewer for processed Inscopix results: cell map with ROI outlines, cell traces and
cell images.

    python isx_viewer.py [folder]          (or "View results…" in isx_batch_gui.py)

Reads, from a folder (searched recursively), the files written by isx_batch_process.py
or exported from IDPS:
    <name>_celltrace.csv          traces (IDPS layout: names row, status row, time + cells)
    <name>_celltrace-props.csv    props (Name, Status, CentroidX, CentroidY, Size, ...)
    <name>_cellmap.tif            cell map with the ROI outlines drawn in white
    <name>_cellmap-fov.tif        optional: the cells on the field of view
                                  (isx_cnmfe_dff.py), shown with "FOV" above the map
    <name>_celltrace_hekaAligned.mat  optional: pupil, running, heart rate and laser per
                                  frame from A_Parent_Align_Heka_Pupil_Inscopix (.m or .py),
                                  shown under the traces (needs SciPy)

When a folder opens and it holds the HEKA export (*L.mat) and the DeepLabCut pupil file
(*zoompup*.csv), a dialog asks whether to add (or redo) the merge with the pupil and
heart-rate data: Yes runs A_Parent_Align_Heka_Pupil_Inscopix.py (in this folder, or
ALIGN_SCRIPT) on that folder and reloads. "Merge pupil / HR…" does the same at any time.
    python isx_viewer.py [folder] --no-merge-prompt     (no dialog at the start)
If the folder holds several result sets, those with "cnmfe" in the name (e.g.
<name>_cnmfe_celltrace.csv from isx_cnmfe_dff.py) are listed first and the first one is
opened; then the most recently processed (PREFER_PATTERN).

Window:
    left            the cell map, all ROI outlines in yellow; "Cell map" / "FOV" above it
                    switches the image behind the outlines
    right           one trace per cell (10 visible, scroll for more), in yellow, with a
                    check box that selects the cell (trace and ROI get their own colour,
                    several cells can be selected; "Select all" above the boxes selects
                    every listed cell); below them pupil, running, heart rate
                    and laser (trains coloured keep / misfire / reject) on the same time
                    axis, when the MATLAB alignment has been run

Outline pixels are matched to cells the way plot_cellmap_and_traces.m does it: the map's
scale relative to the cell set is estimated from the outlines and the props centroids,
then every outline pixel goes to the nearest centroid within 0.6 x Size.

Needs only NumPy and Tkinter; uses tifffile or Pillow to read TIFFs when installed,
otherwise a built-in reader for uncompressed TIFFs.
"""

import csv
import os
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_quality  # noqa: E402

YELLOW = "#ffd400"
SELECT_COLOURS = ["#00e5ff", "#ff4081", "#76ff03", "#ff9100", "#d500f9", "#2979ff",
                  "#ff1744", "#1de9b6", "#c6ff00", "#f50057", "#00b0ff", "#ffab40"]
BG = "#111111"
CONTOUR_MAX_FRAC = 0.6     # as plot_cellmap_and_traces.m
PREFER_PATTERN = "cnmfe"   # result sets with this in the name are listed (and opened)
                           # first, as preferPattern in plot_cellmap_and_traces.m; "" = none
VISIBLE_TRACES = 10
# Pupil, running, heart rate and laser under the traces, from the MATLAB alignment
# (<traces>_hekaAligned.mat, A_Parent_Align_Heka_Pupil_Inscopix.m); same order and
# colours as select_cells_gui.m
BEHAVIOUR_PANELS = [("pupilDS", "Pupil (px)", "#ffcc4d"), ("runDS", "Run (ticks/s)", "#4dccff"),
                    ("hrDS", "HR (bpm)", "#ff5959"), ("laserDS", "Laser", "#999999")]
DECISION_DEFAULT = {"names": ["keep", "misfire", "reject"], "codes": [1, 2, 0],
                    "colours": ["#00cc00", "#ff9900", "#ff3333"]}
PANEL_H = 56               # px per behaviour panel
# "Save cellTraceECGPupilRunning…": window around every laser train in the KEEP /
# MISFIRE / REJECT matrices, from EVENT_PRE_S before the train starts to EVENT_POST_S
# after the longest train of the recording ends
EVENT_PRE_S = 5.0
EVENT_POST_S = 5.0
ASK_MERGE = True           # ask at the start whether to add / redo the pupil + HR merge
ALIGN_SCRIPT = ""          # A_Parent_Align_Heka_Pupil_Inscopix.py; "" = the one in this folder


def find_align_script():
    here = os.path.dirname(os.path.abspath(__file__))
    name = "A_Parent_Align_Heka_Pupil_Inscopix.py"
    for c in ([ALIGN_SCRIPT] if ALIGN_SCRIPT else []) + [
            os.path.join(here, name)]:
        if c and os.path.isfile(c):
            return c
    return None


def merge_inputs(folder):
    """(HEKA *L.mat, *zoompup*.csv) in folder, or None for the ones missing."""
    files = [f for f in os.listdir(folder) if not f.startswith(".")]
    heka = [f for f in files if f.endswith("L.mat")]
    pupil = [f for f in files if "zoompup" in f and f.lower().endswith(".csv")
             and not f.endswith("_circlefit.csv")]
    return (heka[0] if heka else None), (pupil[0] if pupil else None)


# --------------------------------------------------------------------------------------
# File reading
# --------------------------------------------------------------------------------------
def read_tiff(path):
    """First page of a TIFF as a NumPy array (H x W or H x W x C)."""
    try:
        import tifffile
        return tifffile.imread(path, key=0)
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - fall through to the other readers
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.array(im)
    except Exception:  # noqa: BLE001
        pass
    return _read_tiff_basic(path)


def _read_tiff_basic(path):
    """Minimal reader: uncompressed, strip-based, chunky TIFF (first page)."""
    with open(path, "rb") as f:
        data = f.read()
    bo = {b"II": "<", b"MM": ">"}.get(data[:2])
    if bo is None or struct.unpack(bo + "H", data[2:4])[0] != 42:
        raise ValueError(f"{path}: not a TIFF file")
    off = struct.unpack(bo + "I", data[4:8])[0]
    n = struct.unpack(bo + "H", data[off:off + 2])[0]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8}
    codes = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q"}
    tags = {}
    for i in range(n):
        e = off + 2 + 12 * i
        tag, typ, cnt = struct.unpack(bo + "HHI", data[e:e + 8])
        nbytes = sizes.get(typ, 1) * cnt
        vo = e + 8 if nbytes <= 4 else struct.unpack(bo + "I", data[e + 8:e + 12])[0]
        if typ in codes:
            tags[tag] = list(struct.unpack(bo + codes[typ] * cnt, data[vo:vo + nbytes]))
    w, h = tags[256][0], tags[257][0]
    bits = tags.get(258, [1])[0]
    spp = tags.get(277, [1])[0]
    if tags.get(259, [1])[0] != 1:
        raise ValueError(f"{path}: compressed TIFF; install tifffile or Pillow to read it")
    fmt = tags.get(339, [1])[0]
    kind = {1: "u", 2: "i", 3: "f"}[fmt]
    dt = np.dtype(f"{bo}{kind}{bits // 8}")
    raw = b"".join(data[o:o + c] for o, c in zip(tags[273], tags[279]))
    arr = np.frombuffer(raw, dtype=dt, count=w * h * spp)
    return arr.reshape(h, w, spp) if spp > 1 else arr.reshape(h, w)


def read_props(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"Name", "CentroidX", "CentroidY"} <= set(k.strip() for k in rows[0]):
        raise ValueError(f"{os.path.basename(path)} does not look like a props file")
    rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in rows]

    def num(r, k, d):
        try:
            return float(r[k])
        except (KeyError, ValueError):
            return d
    return {
        "names": [r["Name"] for r in rows],
        "status": [r.get("Status", "undecided").lower() for r in rows],
        "cx": np.array([num(r, "CentroidX", np.nan) for r in rows]),
        "cy": np.array([num(r, "CentroidY", np.nan) for r in rows]),
        "size": np.array([num(r, "Size", 10.0) for r in rows]),
        "ncomp": np.array([num(r, "NumComponents", 1.0) for r in rows]),
    }


def read_traces(path):
    """Returns (time, names, statuses or None, data[T x N])."""
    with open(path, newline="") as f:
        l1 = f.readline()
        l2 = f.readline()
    names = [x.strip().strip('"') for x in l1.rstrip("\r\n").split(",")][1:]
    row2 = [x.strip().strip('"') for x in l2.rstrip("\r\n").split(",")][1:]

    def isnum(x):
        try:
            float(x)
            return True
        except ValueError:
            return x == ""
    has_status = not all(isnum(x) for x in row2)
    skip = 2 if has_status else 1
    try:
        import pandas as pd
        d = pd.read_csv(path, skiprows=skip, header=None, skipinitialspace=True).to_numpy(float)
    except ImportError:
        d = np.genfromtxt(path, delimiter=",", skip_header=skip)
    d = np.atleast_2d(d)[:, :len(names) + 1]
    return d[:, 0], names, ([s.lower() for s in row2] if has_status else None), d[:, 1:]


def experiment_info(path):
    """Experiment from the folder names, e.g. .../Expt4_Opto_15Hz_intermittent_5min_Anaethesia/
    <day>/<mouse>/...: name, number, condition, laser frequency, pattern, stimulation
    duration, anaesthesia, and the sub-folders below the experiment folder."""
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    info = {"experiment": "", "exptNumber": np.nan, "condition": "", "laserFreqHz": np.nan,
            "laserPattern": "", "stimDuration": "", "stimDurationS": np.nan,
            "anaesthesia": False, "subFolders": "", "mouse": ""}
    for k in range(len(parts) - 1, -1, -1):
        m = re.match(r"expt(\d+)_", parts[k], re.I)
        if not m:
            continue
        name = parts[k]
        info.update(experiment=name, exptNumber=float(m.group(1)),
                    subFolders="/".join(parts[k + 1:-1]))
        for tok in name.split("_")[1:]:
            low = tok.lower()
            if re.fullmatch(r"[\d.]+hz", low):
                info["laserFreqHz"] = float(low[:-2])
            elif re.fullmatch(r"[\d.]+(s|sec|min)", low):
                num = float(re.match(r"[\d.]+", low).group())
                info["stimDuration"] = tok
                info["stimDurationS"] = num * (60 if low.endswith("min") else 1)
            elif low in ("intermittent", "continuous"):
                info["laserPattern"] = low
            elif low.startswith("ana"):              # Anaesthesia / Anesthesia / Anaethesia
                info["anaesthesia"] = True
            elif not info["condition"]:
                info["condition"] = tok              # Opto, Ctrl, ...
        break
    mouse = re.search(r"(?<![a-z])m\d{2,}", os.path.abspath(path), re.I)
    info["mouse"] = mouse.group() if mouse else ""
    return info


def read_laser_trains(path, t):
    """Laser trains of the merged file: dicts with block, train, onsetS (trace time),
    durationS, decision, confidence. From burstTable when it is a plain struct (Python
    A_Parent_Align_Heka_Pupil_Inscopix.py); a MATLAB table cannot be read outside MATLAB,
    so then from laserDecisionDS (each run of one decision code is one train)."""
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False,
                    variable_names=["burstTable", "laserDecisionDS", "decisionNames", "decisionCodes"])
    bt = m.get("burstTable")
    if bt is not None and hasattr(bt, "_fieldnames") and "onsetTraceS" in bt._fieldnames:
        on = np.atleast_1d(bt.onsetTraceS).astype(float)
        n = on.size
        if n:
            def col(f):
                v = np.atleast_1d(getattr(bt, f, np.array([])))
                return v if v.size == n else np.full(n, np.nan)
            dec = col("decision")
            return [{"block": float(col("block")[k]), "train": float(col("train")[k]),
                     "onsetS": on[k], "durationS": float(col("durationS")[k]),
                     "decision": str(dec[k]), "confidence": float(col("confidence")[k])}
                    for k in range(n)], "burstTable"
    dec = np.asarray(m.get("laserDecisionDS", np.array([])), float).ravel()
    if dec.size != t.size:
        return [], "none"
    try:
        names = [str(x) for x in np.atleast_1d(m["decisionNames"])]
        codes = [int(x) for x in np.atleast_1d(m["decisionCodes"])]
    except (KeyError, TypeError, ValueError):
        names, codes = DECISION_DEFAULT["names"], DECISION_DEFAULT["codes"]
    by_code = dict(zip(codes, names))
    dt = float(np.median(np.diff(t)))
    trains, k = [], 0
    while k < dec.size:
        if np.isnan(dec[k]):
            k += 1
            continue
        e = k
        while e + 1 < dec.size and dec[e + 1] == dec[k]:
            e += 1
        trains.append({"block": np.nan, "train": float(len(trains) + 1), "onsetS": float(t[k]),
                       "durationS": (e - k + 1) * dt, "decision": by_code.get(int(dec[k]), ""),
                       "confidence": np.nan})
        k = e + 1
    return trains, "laserDecisionDS"


def build_behaviour_matrices(t, cell_traces, cell_names, aligned_path,
                             pre_s=EVENT_PRE_S, post_s=EVENT_POST_S):
    """cellTraceECGPupilRunning (frames x columns: time, the cells, HR, RMSSD, pupil,
    running, laser, laser decision) and, per decision, a frames x columns x trains matrix
    of windows around the laser trains (time column = s from train onset)."""
    import scipy.io as sio
    m = sio.loadmat(aligned_path, squeeze_me=True, struct_as_record=False,
                    variable_names=["t", "hrDS", "hrvDS", "pupilDS", "runDS", "laserDS",
                                    "laserDecisionDS"])
    n = t.size
    if np.asarray(m.get("t", []), float).size != n:
        raise RuntimeError(f"{os.path.basename(aligned_path)} has a different number of frames "
                           "than the traces: run the merge again")

    def get(v):
        v = np.asarray(v, float).ravel() if v is not None else np.array([])
        return v if v.size == n else np.full(n, np.nan)
    rmssd = getattr(m.get("hrvDS"), "RMSSD", None)
    beh = [("HR (bpm)", get(m.get("hrDS"))), ("RMSSD (ms)", get(rmssd)),
           ("pupil diameter (px)", get(m.get("pupilDS"))), ("running (ticks/s)", get(m.get("runDS"))),
           ("laser (fraction of frame on)", get(m.get("laserDS"))),
           ("laser decision (1 keep, 2 misfire, 0 reject)", get(m.get("laserDecisionDS")))]
    columns = ["time (s)"] + list(cell_names) + [b[0] for b in beh]
    full = np.column_stack([np.asarray(t, float), np.asarray(cell_traces, float).reshape(n, -1)]
                           + [b[1] for b in beh])

    trains, source = read_laser_trains(aligned_path, t)
    dt = float(np.median(np.diff(t)))
    max_dur = max([tr["durationS"] for tr in trains if np.isfinite(tr["durationS"])] or [0])
    pre_n = int(round(pre_s / dt))
    post_n = int(round((max_dur + post_s) / dt))
    offs = np.arange(-pre_n, post_n + 1)
    event_t = np.round(offs * dt, 9)
    events = {}
    for name in ("keep", "misfire", "reject"):
        sel = [tr for tr in trains if tr["decision"] == name]
        M = np.full((offs.size, full.shape[1], len(sel)), np.nan)
        for j, tr in enumerate(sel):
            idx = int(round((tr["onsetS"] - t[0]) / dt)) + offs
            ok = (idx >= 0) & (idx < n)
            M[ok, :, j] = full[idx[ok], :]
            M[:, 0, j] = event_t                     # time from train onset
        events[name] = (M, sel)
    return {"full": full, "columns": columns, "events": events, "eventTime": event_t,
            "preS": pre_n * dt, "postS": post_n * dt - max_dur, "maxTrainS": max_dur,
            "trainSource": source, "nTrains": len(trains)}


def read_aligned(path):
    """Pupil, running, heart rate and laser per trace frame from the MATLAB
    <traces>_hekaAligned.mat. Returns a dict, or raises with a readable message."""
    try:
        import scipy.io as sio
    except ImportError as e:
        raise RuntimeError("install SciPy to show pupil, running, heart rate and laser") from e
    wanted = ["t"] + [k for k, _, _ in BEHAVIOUR_PANELS] + \
        ["laserDecisionDS", "decisionNames", "decisionCodes", "decisionColour"]
    try:
        m = sio.loadmat(path, squeeze_me=True, variable_names=wanted)
    except NotImplementedError as e:          # MATLAB -v7.3 (HDF5) file
        raise RuntimeError("the file was saved as MATLAB v7.3; save it with -v7") from e
    if "t" not in m:
        raise RuntimeError("no time vector t in the file")
    out = {"t": np.asarray(m["t"], float).ravel()}
    for key, _, _ in BEHAVIOUR_PANELS:
        v = np.asarray(m.get(key, np.array([])), float).ravel()
        out[key] = v if v.size == out["t"].size else None
    dec = np.asarray(m.get("laserDecisionDS", np.array([])), float).ravel()
    out["decision"] = dec if dec.size == out["t"].size else None
    d = dict(DECISION_DEFAULT)
    try:
        names = [str(x) for x in np.atleast_1d(m["decisionNames"])]
        codes = [int(x) for x in np.atleast_1d(m["decisionCodes"])]
        cols = ["#%02x%02x%02x" % tuple(int(round(255 * float(c))) for c in np.ravel(rgb)[:3])
                for rgb in np.atleast_1d(m["decisionColour"])]
        if len(names) == len(codes) == len(cols):
            d = {"names": names, "codes": codes, "colours": cols}
    except (KeyError, TypeError, ValueError):
        pass
    out["decisions"] = d
    return out


def _preferred(path):
    return bool(PREFER_PATTERN) and PREFER_PATTERN in os.path.basename(path).lower()


def find_result_sets(folder):
    """All <name>_celltrace.csv under folder, each with its props, map and FOV map."""
    sets = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        lower = {f.lower(): f for f in files if not f.startswith(".")}
        for f in sorted(files):
            if f.startswith(".") or not re.search(r"celltrace\.csv$", f, re.I):
                continue
            base = f[:-len("celltrace.csv")]
            props = lower.get((base + "celltrace-props.csv").lower())
            cmap = lower.get((base + "cellmap.tif").lower()) or lower.get((base + "cellmap.tiff").lower())
            if cmap is None:  # a single cell map in the folder will do
                maps = [v for k, v in lower.items() if re.search(r"cellmap\.tiff?$", k)]
                if len(maps) > 1 and PREFER_PATTERN:   # several: the preferred one
                    maps = [v for v in maps if PREFER_PATTERN in v.lower()] or maps
                cmap = maps[0] if len(maps) == 1 else None
            aligned = lower.get((f[:-len(".csv")] + "_hekaAligned.mat").lower())
            fov = lower.get((base + "cellmap-fov.tif").lower()) or \
                lower.get((base + "cellmap-fov.tiff").lower())
            tpath = os.path.join(root, f)
            mtime = os.path.getmtime(tpath)
            sets.append({
                "label": f"{os.path.relpath(tpath, folder)}   "
                         f"({time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))})",
                "dir": root, "base": base, "traces": tpath, "mtime": mtime,
                "props": os.path.join(root, props) if props else None,
                "map": os.path.join(root, cmap) if cmap else None,
                "fov": os.path.join(root, fov) if fov else None,
                "aligned": os.path.join(root, aligned) if aligned else None,
                "files": lower,
                "outdated": _outdated_pca_ica(os.path.join(root, base + "steps.json")),
            })
    # preferred (cnmfe) results first, then the most recently processed
    sets.sort(key=lambda r: (not _preferred(r["traces"]), -r["mtime"]))
    return sets


def _outdated_pca_ica(steps_json):
    """True when the result's cell set was made by this project's NumPy PCA-ICA before
    the current implementation (older versions gave traces that all look alike),
    according to <name>_steps.json and the cell set's own header."""
    try:
        import json
        from isxd_numpy import PCA_ICA_VERSION, read_header
        with open(steps_json) as f:
            rec = json.load(f).get("pca-ica")
        if not rec:
            return False
        cellset = os.path.join(os.path.dirname(steps_json), rec["outputs"][0])
        producer = read_header(cellset)[0].get("producer", {}).get("name", "")
        return producer == "isxd_numpy" and rec.get("params", {}).get("impl") != PCA_ICA_VERSION
    except Exception:  # noqa: BLE001 - no record, Inscopix cell set, unreadable: no warning
        return False


# --------------------------------------------------------------------------------------
# Cell map: outlines and their owners
# --------------------------------------------------------------------------------------
def _fill_from_neighbours(img, mask, max_iter=50):
    """Replace the masked (outline) pixels by the mean of their unmasked neighbours,
    growing inwards, so hidden outlines leave no trace in the background."""
    out = img.astype(np.float64).copy()
    known = ~mask
    if known.all() or not known.any():
        return out
    out[mask] = 0
    for _ in range(max_iter):
        todo = ~known
        if not todo.any():
            break
        v = np.pad(out * known, 1)
        k = np.pad(known.astype(np.float64), 1)
        vs = sum(v[1 + dy:v.shape[0] - 1 + dy, 1 + dx:v.shape[1] - 1 + dx]
                 for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        ks = sum(k[1 + dy:k.shape[0] - 1 + dy, 1 + dx:k.shape[1] - 1 + dx]
                 for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        fill = todo & (ks > 0)
        out[fill] = vs[fill] / ks[fill]
        known = known | fill
    out[~known] = np.median(img[~mask])
    return out


def map_background(img, shape=None):
    """Greyscale background (float 0-1) of a cell map with its white outlines (and their
    anti-aliasing halo) painted out, and the outline mask. With `shape`, the background
    is resized (nearest pixel) to that shape, e.g. the FOV map to the cell map."""
    img = np.asarray(img)
    maxval = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
    f = img.astype(np.float64)
    if f.ndim == 3:
        f = f[..., :3] if f.shape[2] >= 3 else f[..., :1]
        white = np.all(f == maxval, axis=2)
        gray = f.mean(2)
    else:
        white = f == maxval
        gray = f
    # Enlarged IDPS maps have a 1-pixel anti-aliasing halo around the white outlines;
    # hide it with the outline so hidden ROIs leave no trace.
    halo = white.copy()
    halo[1:] |= white[:-1]; halo[:-1] |= white[1:]
    halo[:, 1:] |= white[:, :-1]; halo[:, :-1] |= white[:, 1:]
    halo[1:, 1:] |= white[:-1, :-1]; halo[:-1, :-1] |= white[1:, 1:]
    halo[1:, :-1] |= white[:-1, 1:]; halo[:-1, 1:] |= white[1:, :-1]
    bg = _fill_from_neighbours(gray, halo)
    lo, hi = np.percentile(bg, [0.5, 99.95])
    bg = np.clip((bg - lo) / max(hi - lo, 1e-12), 0, 1)
    if shape is not None and bg.shape != tuple(shape):
        ys = np.minimum((np.arange(shape[0]) * bg.shape[0] / shape[0]).astype(int), bg.shape[0] - 1)
        xs = np.minimum((np.arange(shape[1]) * bg.shape[1] / shape[1]).astype(int), bg.shape[1] - 1)
        bg = bg[np.ix_(ys, xs)]
    return bg, white


def analyse_map(img, props):
    """Background (H x W float 0-1), outline pixel coordinates (y, x), the index of the
    cell each outline pixel belongs to (-1 = none), and every cell's centroid and radius
    in map pixels (0-based; NaN when unknown)."""
    bg, white = map_background(img)
    wy, wx = np.nonzero(white)
    owner = np.full(wy.size, -1)
    n = len(props["names"])
    mcx, mcy, mrad = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ok = np.isfinite(props["cx"]) & np.isfinite(props["cy"])
    if wy.size and ok.any():
        cx, cy, size = props["cx"][ok], props["cy"][ok], props["size"][ok]
        X, Y = wx + 1.0, wy + 1.0          # 1-based, as MATLAB
        step = max(1, wy.size // 5000)
        sx, sy = X[::step], Y[::step]

        def score(s):
            d2 = ((cx[:, None] + .5) * s + .5 - sx[None]) ** 2 + \
                 ((cy[:, None] + .5) * s + .5 - sy[None]) ** 2
            return np.median(np.sqrt(d2.min(0)))
        coarse = np.arange(0.5, 12.01, 0.1)
        b = coarse[np.argmin([score(s) for s in coarse])]
        fine = np.arange(max(0.5, b - 0.1), b + 0.1001, 0.01)
        scale = fine[np.argmin([score(s) for s in fine])]
        cxI, cyI = (cx + .5) * scale + .5, (cy + .5) * scale + .5
        idx_ok = np.nonzero(ok)[0]
        mcx[idx_ok], mcy[idx_ok] = cxI - 1, cyI - 1          # 0-based map pixels
        mrad[idx_ok] = size * scale * CONTOUR_MAX_FRAC
        for s in range(0, wy.size, 20000):          # memory-friendly chunks
            d2 = (cxI[:, None] - X[None, s:s + 20000]) ** 2 + (cyI[:, None] - Y[None, s:s + 20000]) ** 2
            near = d2.argmin(0)
            dmin = np.sqrt(d2[near, np.arange(near.size)])
            good = dmin < size[near] * scale * CONTOUR_MAX_FRAC
            o = np.full(near.size, -1)
            o[good] = idx_ok[near[good]]
            owner[s:s + 20000] = o
        owner = _assign_outline_pieces(white, wy, wx, owner, mcx, mcy, mrad)
    label = _roi_interiors(white.shape, wy, wx, owner)
    return bg, wy, wx, owner, (mcx, mcy, mrad), label


def _assign_outline_pieces(white, wy, wx, owner, mcx, mcy, mrad):
    """Outline pixels too far from every centroid stay unassigned pixel by pixel; give
    each still-unassigned pixel the cell owning most of its connected outline piece (or,
    for a piece with no owner, the nearest centroid within 2 radii)."""
    try:
        from scipy import ndimage
    except ImportError:
        return owner
    lab, n = ndimage.label(white, structure=np.ones((3, 3)))
    if n == 0:
        return owner
    comp = lab[wy, wx]
    owner = owner.copy()
    has = owner >= 0
    # majority owner per piece
    best = np.full(n + 1, -1)
    if has.any():
        pairs = np.unique(np.stack([comp[has], owner[has]]), axis=1, return_counts=True)
        (pc, po), cnt = pairs
        order = np.lexsort((cnt, pc))            # per piece, highest count last
        best[pc[order]] = po[order]
    # pieces without any owner: nearest centroid
    ok = np.isfinite(mcx)
    if ok.any():
        idx = np.nonzero(ok)[0]
        cyc = ndimage.mean(wy.astype(float), comp, np.arange(1, n + 1))
        cxc = ndimage.mean(wx.astype(float), comp, np.arange(1, n + 1))
        for c in np.nonzero(best[1:] < 0)[0] + 1:
            d = np.hypot(mcx[idx] - cxc[c - 1], mcy[idx] - cyc[c - 1])
            j = np.argmin(d)
            if d[j] <= 2 * mrad[idx[j]]:
                best[c] = idx[j]
    owner[~has] = best[comp[~has]]
    return owner


def _fill_holes(mask):
    try:
        from scipy import ndimage
        return ndimage.binary_fill_holes(mask)
    except ImportError:
        pass
    # 4-connected flood fill of the background from the border
    outside = np.zeros_like(mask)
    outside[0, :] = ~mask[0, :]
    outside[-1, :] = ~mask[-1, :]
    outside[:, 0] |= ~mask[:, 0]
    outside[:, -1] |= ~mask[:, -1]
    while True:
        grow = outside.copy()
        grow[1:] |= outside[:-1]
        grow[:-1] |= outside[1:]
        grow[:, 1:] |= outside[:, :-1]
        grow[:, :-1] |= outside[:, 1:]
        grow &= ~mask
        if (grow == outside).all():
            return ~outside
        outside = grow


def _roi_interiors(shape, wy, wx, owner):
    """Map-sized label image: index of the cell whose filled outline covers each pixel
    (-1 = none). Where ROIs overlap the smaller one wins, so it stays clickable."""
    label = np.full(shape, -1, dtype=np.int32)
    cells = np.unique(owner[owner >= 0])
    fills = []
    for i in cells:
        m = owner == i
        y, x = wy[m], wx[m]
        y0, x0 = y.min(), x.min()
        box = np.zeros((y.max() - y0 + 3, x.max() - x0 + 3), bool)
        box[y - y0 + 1, x - x0 + 1] = True
        filled = _fill_holes(box)
        fills.append((int(filled.sum()), int(i), y0 - 1, x0 - 1, filled))
    for _, i, y0, x0, filled in sorted(fills, key=lambda f: -f[0]):
        yy, xx = np.nonzero(filled)
        yy, xx = yy + y0, xx + x0
        ok = (yy >= 0) & (yy < shape[0]) & (xx >= 0) & (xx < shape[1])
        label[yy[ok], xx[ok]] = i
    return label


def to_photo(rgb):
    """uint8 H x W x 3 array -> tk.PhotoImage (via PPM, no extra packages)."""
    h, w = rgb.shape[:2]
    data = b"P6\n%d %d\n255\n" % (w, h) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return tk.PhotoImage(data=data, format="PPM")


def hex_rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


# --------------------------------------------------------------------------------------
class ScrollRows(ttk.Frame):
    """Vertically scrolling frame for the trace rows."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=BG)
        self.sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, background=BG)
        self.inner.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        for w in (self.canvas, self.inner):
            w.bind("<Enter>", lambda e: self._wheel(True))
            w.bind("<Leave>", lambda e: self._wheel(False))

    def _wheel(self, on):
        if on:
            self.canvas.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(
                int(-e.delta / 120) if abs(e.delta) >= 120 else -int(e.delta), "units"))
            self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
            self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))
        else:
            for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.canvas.unbind_all(ev)


class ResultsViewer(tk.Toplevel):
    def __init__(self, master=None, folder=None, ask_merge=ASK_MERGE):
        super().__init__(master)
        self.ask_merge = ask_merge   # ask once, for the first folder opened
        self._merging = False
        self.title("Inscopix results viewer")
        self.geometry("1400x860")
        self.minsize(900, 600)
        self.configure(background=BG)
        self.sets, self.rs = [], None
        self.selected = {}          # cell index -> colour
        self.rows = []
        self._photo_map = None
        self._after = {}
        self.zoom, self.view = 1.0, None   # map zoom (1 = fit) and view centre (x, y)
        self._drag = None

        self._build()
        if folder:
            self.after(50, lambda: self.open_folder(folder))

    # ------------------------------------------------------------------ layout
    def _build(self):
        bar = ttk.Frame(self, padding=4)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open folder…", command=self.open_folder).pack(side="left")
        ttk.Label(bar, text="Result:").pack(side="left", padx=(10, 2))
        self.set_var = tk.StringVar()
        self.set_box = ttk.Combobox(bar, textvariable=self.set_var, state="readonly", width=44)
        self.set_box.pack(side="left")
        self.set_box.bind("<<ComboboxSelected>>", lambda e: self.load_set(self.set_box.current()))
        self.hide_rejected = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Hide rejected cells", variable=self.hide_rejected,
                        command=self._refresh_cells).pack(side="left", padx=(10, 4))
        self.reject_dups = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Reject duplicates", variable=self.reject_dups,
                        command=self._apply_quality).pack(side="left", padx=(0, 10))
        ttk.Button(bar, text="Clear selection", command=self.clear_selection).pack(side="left")
        ttk.Button(bar, text="Save traces…", command=self.save_traces).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Save cellTraceECGPupilRunning…",
                   command=self.save_behaviour_matrices).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Merge pupil / HR…",
                   command=lambda: self.offer_merge(explicit=True)).pack(side="left", padx=(6, 0))

        self.status = ttk.Label(bar, text="Open a folder with processed results.")
        self.status.pack(side="left", padx=10)

        pw = tk.PanedWindow(self, orient="horizontal", background="#333", sashwidth=5)
        pw.pack(fill="both", expand=True)
        left = tk.Frame(pw, background=BG)
        mbar = ttk.Frame(left, padding=(4, 2))
        mbar.pack(fill="x")
        self.show_unselected = tk.BooleanVar(value=True)
        ttk.Checkbutton(mbar, text="Show unselected ROIs", variable=self.show_unselected,
                        command=self.draw_map).pack(side="left")
        self.map_image = tk.StringVar(value="map")        # "map" or "fov"
        ttk.Label(mbar, text="Image:").pack(side="left", padx=(12, 2))
        ttk.Radiobutton(mbar, text="Cell map", value="map", variable=self.map_image,
                        command=self.draw_map).pack(side="left")
        self.fov_button = ttk.Radiobutton(mbar, text="FOV", value="fov", variable=self.map_image,
                                          command=self.draw_map, state="disabled")
        self.fov_button.pack(side="left", padx=(4, 0))
        ttk.Button(mbar, text="Fit", width=4, command=self.zoom_fit).pack(side="right")
        ttk.Button(mbar, text="−", width=3, command=lambda: self.zoom_by(1 / 1.5)).pack(side="right")
        ttk.Button(mbar, text="+", width=3, command=lambda: self.zoom_by(1.5)).pack(side="right")
        ttk.Label(mbar, text="Zoom:").pack(side="right", padx=(0, 2))
        self.map_canvas = tk.Canvas(left, background=BG, highlightthickness=0)
        self.map_canvas.pack(fill="both", expand=True)
        pw.add(left, stretch="always", width=760)
        right = tk.Frame(pw, background=BG)     # traces, full height
        pw.add(right, stretch="always")
        hdr = tk.Frame(right, background=BG)
        hdr.pack(fill="x")
        self.all_var = tk.BooleanVar(value=False)
        tk.Checkbutton(hdr, text="Select all", variable=self.all_var, command=self._select_all_clicked,
                       fg="#bbb", bg=BG, activebackground=BG, activeforeground="#fff",
                       selectcolor="#333", highlightthickness=0, bd=0,
                       font=("TkDefaultFont", 8)).pack(side="left", padx=4)
        self.time_lbl = tk.Label(hdr, text="", fg="#bbb", bg=BG, font=("TkDefaultFont", 8))
        self.time_lbl.pack(side="right", padx=20)
        self.beh_canvas = tk.Canvas(right, background=BG, highlightthickness=0, height=24)
        self.beh_canvas.pack(side="bottom", fill="x")
        self.trace_area = ScrollRows(right)
        self.trace_area.pack(fill="both", expand=True)

        self.map_canvas.bind("<Configure>", lambda e: self._schedule(self.draw_map))
        mc = self.map_canvas
        mc.bind("<ButtonPress-1>", self._map_press)
        mc.bind("<B1-Motion>", self._map_drag)
        mc.bind("<ButtonRelease-1>", self._map_release)
        mc.bind("<MouseWheel>", lambda e: self._map_wheel(e, 1 if e.delta > 0 else -1))
        mc.bind("<Button-4>", lambda e: self._map_wheel(e, 1))
        mc.bind("<Button-5>", lambda e: self._map_wheel(e, -1))
        mc.bind("<Double-Button-3>", lambda e: self.zoom_fit())
        self.trace_area.canvas.bind("<Configure>", self._on_trace_resize, add="+")
        self.beh_canvas.bind("<Configure>", lambda e: self._schedule(self.draw_behaviour, 80))

    def _schedule(self, fn, delay=60):
        """Run fn once after `delay` ms, coalescing repeated requests (resizes)."""
        key = fn.__name__
        if key in self._after:
            self.after_cancel(self._after[key])
        self._after[key] = self.after(delay, lambda: (self._after.pop(key, None), fn()))

    # ------------------------------------------------------------------ loading
    def open_folder(self, folder=None):
        folder = folder or filedialog.askdirectory(parent=self, title="Folder with results")
        if not folder:
            return
        self.sets = find_result_sets(folder)
        if not self.sets:
            messagebox.showinfo("No results", f"No *_celltrace.csv files found in\n{folder}",
                                parent=self)
            return
        self.folder = os.path.abspath(folder)
        self.set_box.configure(values=[s["label"] for s in self.sets])
        self.set_box.current(0)               # a cnmfe result if any, else the newest
        self.load_set(0)
        if self.ask_merge:
            self.ask_merge = False
            self.after(300, self.offer_merge)

    # ------------------------------------------------------------------ merge
    def offer_merge(self, explicit=False):
        """Ask whether to add / redo the merge with the pupil and heart-rate data
        (A_Parent_Align_Heka_Pupil_Inscopix.py) for the current result set's folder.
        At the start (explicit=False) it stays quiet when there is nothing to merge."""
        if self._merging:
            messagebox.showinfo("Merge running", "The merge is still running.", parent=self)
            return
        if not self.sets:
            return
        rs = self.sets[max(self.set_box.current(), 0)]
        folder = os.path.abspath(rs["dir"])
        heka, pupil = merge_inputs(folder)
        if not (heka and pupil):
            if explicit:
                missing = " and ".join(m for m, f in (("HEKA export (*L.mat)", heka),
                                                       ("pupil file (*zoompup*.csv)", pupil))
                                       if not f)
                messagebox.showinfo("Nothing to merge", f"No {missing} in\n{folder}", parent=self)
            return
        redo = bool(rs.get("aligned"))
        what = "Redo" if redo else "Add"
        script = find_align_script()
        if script is None:
            messagebox.showinfo(f"{what} pupil / heart-rate merge",
                                "A_Parent_Align_Heka_Pupil_Inscopix.py not found next to "
                                "isx_viewer.py; set ALIGN_SCRIPT in isx_viewer.py.", parent=self)
            return
        msg = (f"{what} the merge with the pupil and heart-rate data?\n\n"
               f"HEKA: {heka}\nPupil: {pupil}\n\n"
               + (f"This replaces {os.path.basename(rs['aligned'])}." if redo else
                  "Pupil, running, heart rate and laser will be shown under the traces."))
        if messagebox.askyesno(f"{what} pupil / heart-rate merge", msg, parent=self):
            self.run_merge(script, folder, rs["traces"])

    def run_merge(self, script, folder, traces):
        """Run the alignment script in its own process; reload when it has saved the
        _hekaAligned.mat (its laser figures stay open on their own)."""
        self._merging = True
        self.status.configure(text="Merging pupil and heart rate… (see the console)", foreground="")
        self.config(cursor="watch")
        q = queue.Queue()
        env = dict(os.environ, ISX_NO_RELAUNCH="1")
        env.pop("MPLBACKEND", None)

        def work():
            lines, saved = [], False
            try:
                proc = subprocess.Popen([sys.executable, "-u", script, folder, "--no-viewer"],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, text=True, env=env,
                                        cwd=os.path.dirname(script))
                for line in proc.stdout:
                    print(line, end="")
                    lines.append(line.rstrip())
                    if not saved and line.startswith("Saved") and "_hekaAligned.mat" in line:
                        saved = True
                        q.put(("saved", None))
                proc.wait()
                if not saved:
                    q.put(("err", f"exit code {proc.returncode}\n\n" + "\n".join(lines[-15:])))
            except Exception as e:  # noqa: BLE001
                q.put(("err", f"{type(e).__name__}: {e}"))
            q.put(("done", None))

        def poll():
            try:
                kind, val = q.get_nowait()
            except queue.Empty:
                self.after(200, poll)
                return
            if kind == "saved":
                self.config(cursor="")
                self._reload(traces)
            elif kind == "err":
                self.config(cursor="")
                self.status.configure(text="Merge failed", foreground="red")
                messagebox.showerror("Merge failed", val, parent=self)
            if kind == "done":
                self._merging = False
                return
            self.after(200, poll)
        threading.Thread(target=work, daemon=True).start()
        self.after(200, poll)

    def _reload(self, traces):
        """Re-scan the folder and reload the result set of `traces`."""
        self.sets = find_result_sets(self.folder)
        self.set_box.configure(values=[s["label"] for s in self.sets])
        i = next((k for k, s in enumerate(self.sets) if s["traces"] == traces), 0)
        self.set_box.current(i)
        self.load_set(i)

    def load_set(self, i):
        rs = self.sets[i]
        missing = [k for k in ("props", "map") if not rs[k]]
        if missing:
            messagebox.showerror("Missing files", f"{rs['label']}: no matching "
                                 + " / ".join({"props": "*celltrace-props.csv",
                                               "map": "*cellmap.tif"}[m] for m in missing),
                                 parent=self)
            return
        self.status.configure(text="Loading…")
        self.config(cursor="watch")

        q = queue.Queue()

        def work():  # no Tk calls in this thread
            try:
                props = read_props(rs["props"])
                t, names, statuses, data = read_traces(rs["traces"])
                img = read_tiff(rs["map"])
                bg, wy, wx, owner, cent, label = analyse_map(img, props)
                bg_fov = None
                if rs.get("fov"):
                    try:
                        bg_fov = map_background(read_tiff(rs["fov"]), bg.shape)[0]
                    except Exception:  # noqa: BLE001 - unreadable FOV map: cell map only
                        bg_fov = None
                aligned, aligned_msg = None, ("Pupil / running / HR / laser: "
                                              "click \"Merge pupil / HR…\"")
                if rs.get("aligned"):
                    try:
                        aligned = read_aligned(rs["aligned"])
                    except Exception as e:  # noqa: BLE001 - traces still shown
                        aligned_msg = f"{os.path.basename(rs['aligned'])}: {e}"
                q.put(("ok", dict(props=props, t=t, tnames=names, data=data,
                                  bg=bg, bg_fov=bg_fov, wy=wy, wx=wx, owner=owner,
                                  cent=cent, label=label, aligned=aligned,
                                  aligned_msg=aligned_msg)))
            except Exception as e:  # noqa: BLE001
                q.put(("err", f"{type(e).__name__}: {e}"))

        def poll():
            try:
                kind, val = q.get_nowait()
            except queue.Empty:
                self.after(100, poll)
                return
            if kind == "ok":
                self._loaded(rs, val)
            else:
                self._load_failed(val)
        threading.Thread(target=work, daemon=True).start()
        self.after(100, poll)

    def _load_failed(self, err):
        self.config(cursor="")
        self.status.configure(text="Could not load")
        messagebox.showerror("Could not load results", err, parent=self)

    def _loaded(self, rs, res):
        self.config(cursor="")
        self.rs, self.d = rs, res
        props = res["props"]
        col = {n: j for j, n in enumerate(res["tnames"])}
        # cells in props order that have a trace
        self.cells = [i for i, n in enumerate(props["names"]) if n in col]
        self.trace_col = {i: col[props["names"][i]] for i in self.cells}
        X = res["data"]
        self.norm = {}
        for i in self.cells:
            x = X[:, self.trace_col[i]]
            fin = x[np.isfinite(x)]
            lo, hi = (np.percentile(fin, [0.5, 99.5]) if fin.size else (0, 1))
            self.norm[i] = (lo, hi if hi > lo else lo + 1)
        self.selected = {}
        has_fov = res.get("bg_fov") is not None
        self.fov_button.configure(state="normal" if has_fov else "disabled")
        if not has_fov:
            self.map_image.set("map")
        self.zoom, self.view = 1.0, None
        cols = [self.trace_col[i] for i in self.cells]
        self.score0, self.snr = (np.full(len(props["names"]), -np.inf),
                                 np.zeros(len(props["names"])))
        sc, snr = cell_quality.cell_scores(
            X[:, cols], [props["status"][i] for i in self.cells],
            props["size"][self.cells], props["ncomp"][self.cells])
        self.score0[self.cells], self.snr[self.cells] = sc, snr
        self._apply_quality(redraw=False)
        t = res["t"]
        self.time_lbl.configure(text=f"time {t[0]:.0f} – {t[-1]:.0f} s")
        n_acc = sum(self.eff_status[i] == "accepted" for i in self.cells)
        n_rej = sum(self.eff_status[i] == "rejected" for i in self.cells)
        self.status.configure(text=f"{len(self.cells)} cells ({n_acc} accepted, {n_rej} rejected, "
                                   f"{len(self.dups)} as duplicates), {len(t)} frames")
        self.title(f"Inscopix results viewer – {rs['label']}")
        if rs.get("outdated"):
            self.status.configure(text="Made with the old PCA-ICA (traces too alike): run this "
                                       "recording again to update it", foreground="red")
        else:
            self.status.configure(foreground="")
        self._build_rows()
        self.draw_map()

    # ------------------------------------------------------------------ traces
    def _apply_quality(self, redraw=True):
        """Effective status (duplicates rejected when 'Reject duplicates' is on), the
        reason for each rejection and the cell order: most likely cell first."""
        props = self.d["props"]
        self.eff_status = list(props["status"])
        self.reason = {i: "software" for i in self.cells if props["status"][i] == "rejected"}
        self.dups = {}
        if self.reject_dups.get():
            cells = self.cells
            X = self.d["data"][:, [self.trace_col[i] for i in cells]]
            dup = cell_quality.find_duplicates(
                props["cx"][cells], props["cy"][cells], props["size"][cells], X,
                self.score0[cells], [props["status"][i] for i in cells])
            for j, k in dup.items():
                i, keep = cells[j], cells[k]
                self.dups[i] = keep
                self.eff_status[i] = "rejected"
                self.reason[i] = f"duplicate of {props['names'][keep]}"
        self.score = self.score0.copy()
        for i in self.dups:
            self.score[i] -= 3.0
        self.cells.sort(key=lambda i: -self.score[i])           # most likely cell first
        self.rank = {i: r + 1 for r, i in enumerate(self.cells)}
        if redraw:
            self._refresh_cells()
            n = len(self.dups)
            self.status.configure(text=f"{n} duplicate ROI{'s' if n != 1 else ''} rejected"
                                  if self.reject_dups.get() else "Duplicates not rejected")

    def _refresh_cells(self, keep_scroll=False):
        if not self.rs:
            return
        top = self.trace_area.canvas.yview()[0]
        self._build_rows()
        if keep_scroll:
            self.after(40, lambda: self.trace_area.canvas.yview_moveto(top))
        self.draw_map()

    def _hidden(self, i):
        """Rejected cells are hidden by 'Hide rejected cells' unless the user selected them."""
        return (self.hide_rejected.get() and self.eff_status[i] == "rejected"
                and i not in self.selected)

    def _visible_cells(self):
        return [i for i in self.cells if not self._hidden(i)]

    def _row_height(self):
        h = self.trace_area.canvas.winfo_height()
        return max(28, (h if h > 50 else 400) // VISIBLE_TRACES)

    def _build_rows(self):
        if not self.rs:
            return
        for r in self.rows:
            r["frame"].destroy()
        self.rows = []
        names, st = self.d["props"]["names"], self.d["props"]["status"]
        rh = self._row_height()
        for i in self._visible_cells():
            fr = tk.Frame(self.trace_area.inner, background=BG, height=rh)
            fr.pack(fill="x")
            fr.pack_propagate(False)
            sv = tk.BooleanVar(value=i in self.selected)
            tk.Checkbutton(fr, variable=sv, bg=BG, activebackground=BG, selectcolor="white",
                           command=lambda i=i, v=sv: self.toggle_select(i, v.get())
                           ).pack(side="left")
            tag = " dup" if i in self.dups else " rej" if self.eff_status[i] == "rejected" else ""
            lab = tk.Label(fr, text=names[i] + tag,
                           width=9, anchor="w", bg=BG, fg=self._colour(i),
                           font=("TkFixedFont", 9))
            lab.pack(side="left")
            cv = tk.Canvas(fr, background=BG, highlightthickness=0, height=rh)
            cv.pack(side="left", fill="both", expand=True)
            cv.bind("<Configure>", lambda e, i=i: self._schedule(self.draw_traces, 80))
            self.rows.append({"cell": i, "frame": fr, "sel": sv, "label": lab,
                              "canvas": cv, "line": None})
        self.trace_area.canvas.yview_moveto(0)
        self._sync_all_box()
        self.after(30, self.draw_traces)

    def _on_trace_resize(self, event):
        rh = max(28, event.height // VISIBLE_TRACES)
        for r in self.rows:
            if int(r["frame"].cget("height")) != rh:
                r["frame"].configure(height=rh)
                r["canvas"].configure(height=rh)
        self._schedule(self.draw_traces, 80)

    def draw_traces(self):
        if not self.rows:
            return
        X = self.d["data"]
        w = max(50, self.rows[0]["canvas"].winfo_width())
        h = max(20, self.rows[0]["canvas"].winfo_height())
        T = X.shape[0]
        nb = min(w, T)
        edges = np.linspace(0, T, nb + 1).astype(int)[:-1]
        xs = np.linspace(2, w - 2, nb)
        for r in self.rows:
            i = r["cell"]
            x = X[:, self.trace_col[i]].astype(float)
            if np.isnan(x).any():
                x = np.where(np.isnan(x), np.nanmean(x) if np.isfinite(x).any() else 0, x)
            mn, mx = np.minimum.reduceat(x, edges), np.maximum.reduceat(x, edges)
            lo, hi = self.norm[i]

            def ypix(v):
                return np.clip(h - 3 - (v - lo) / (hi - lo) * (h - 6), 1, h - 1)
            pts = np.empty((2 * nb, 2))
            pts[0::2, 0] = xs
            pts[1::2, 0] = xs
            pts[0::2, 1] = ypix(mn)
            pts[1::2, 1] = ypix(mx)
            cv = r["canvas"]
            cv.delete("all")
            cv.create_line(0, h - 0.5, w, h - 0.5, fill="#262626")
            r["line"] = cv.create_line(*pts.ravel().tolist(), fill=self._colour(i), width=1)
        self._schedule(self.draw_behaviour, 30)

    # ------------------------------------------------------------------ behaviour panels
    def draw_behaviour(self):
        """Pupil, running, heart rate and laser under the traces, on the traces' x axis."""
        cv = self.beh_canvas
        cv.delete("all")
        if not self.rs:
            return
        a = self.d.get("aligned")
        if a is None:
            if int(cv.cget("height")) != 24:
                cv.configure(height=24)
            cv.create_text(8, 12, anchor="w", fill="#888", font=("TkDefaultFont", 8),
                           text=self.d.get("aligned_msg", ""))
            return
        want_h = len(BEHAVIOUR_PANELS) * PANEL_H + 22
        if int(cv.cget("height")) != want_h:
            cv.configure(height=want_h)
            return                                    # redrawn by <Configure>
        cw = cv.winfo_width()
        # same x range as the trace canvases (right of the check boxes and names)
        if self.rows and self.rows[0]["canvas"].winfo_width() > 10:
            tc = self.rows[0]["canvas"]
            x0 = tc.winfo_rootx() - cv.winfo_rootx() + 2
            w = tc.winfo_width() - 4
        else:
            x0, w = 110, max(50, cw - 130)
        tt = self.d["t"]
        t0, t1 = float(tt[0]), float(tt[-1])
        span = (t1 - t0) or 1.0
        ta = a["t"]
        nb = max(2, min(int(w), ta.size))
        edges = np.linspace(0, ta.size, nb + 1).astype(int)[:-1]
        xs = x0 + (ta[edges] - t0) / span * w
        dec = a["decisions"]

        def bins(v):
            return np.fmin.reduceat(v, edges), np.fmax.reduceat(v, edges)

        def polyline(top, v, lo, hi, colour, width):
            mn, mx = bins(v)
            yl = top + PANEL_H - 4 - (np.clip(mn, lo, hi) - lo) / (hi - lo) * (PANEL_H - 10)
            yh = top + PANEL_H - 4 - (np.clip(mx, lo, hi) - lo) / (hi - lo) * (PANEL_H - 10)
            ok = np.isfinite(mn) & np.isfinite(mx)
            # one line per run of frames with data (NaN = gap)
            starts = np.flatnonzero(ok & ~np.r_[False, ok[:-1]])
            ends = np.flatnonzero(ok & ~np.r_[ok[1:], False])
            for s0, e0 in zip(starts, ends):
                idx = np.arange(s0, e0 + 1)
                pts = np.empty((2 * idx.size, 2))
                pts[0::2, 0] = pts[1::2, 0] = xs[idx]
                pts[0::2, 1], pts[1::2, 1] = yl[idx], yh[idx]
                if pts.shape[0] == 2:
                    pts = np.vstack([pts, pts[-1] + [1, 0]])
                cv.create_line(*pts.ravel().tolist(), fill=colour, width=width)

        for k, (key, name, colour) in enumerate(BEHAVIOUR_PANELS):
            top = 2 + k * PANEL_H
            cv.create_line(x0, top + PANEL_H - 3, x0 + w, top + PANEL_H - 3, fill="#262626")
            cv.create_text(4, top + (PANEL_H / 2 - 12 if key == "laserDS" else PANEL_H / 2),
                           anchor="w", fill=colour, font=("TkDefaultFont", 8), text=name)
            v = a.get(key)
            if v is None or not np.isfinite(v).any():
                cv.create_text(x0 + w / 2, top + PANEL_H / 2, fill="#666",
                               font=("TkDefaultFont", 8), text="no data")
                continue
            if key == "laserDS":
                lo, hi = -0.1, 1.1
                d = a.get("decision")
                has_dec = d is not None and np.isfinite(d).any()
                if has_dec:
                    # each train's time span shaded in its decision colour, then the
                    # laser on top (trains are too short to colour the line alone)
                    for code, col in zip(dec["codes"], dec["colours"]):
                        on = d == code
                        shade = "#%02x%02x%02x" % tuple(
                            int(0.45 * c + 0.55 * b) for c, b in zip(hex_rgb(col), hex_rgb(BG)))
                        for s0 in np.flatnonzero(on & ~np.r_[False, on[:-1]]):
                            e0 = s0 + np.argmin(on[s0:]) if not on[s0:].all() else on.size
                            xa = x0 + (ta[s0] - t0) / span * w
                            xb = x0 + (ta[min(e0, ta.size - 1)] - t0) / span * w
                            cv.create_rectangle(xa - 1, top + 2, max(xb, xa + 2) + 1,
                                                top + PANEL_H - 4, fill=shade, outline=col)
                polyline(top, v, lo, hi, "#dddddd" if has_dec else colour, 1)
                if has_dec:                   # legend under the panel name
                    for j, (nm, col) in enumerate(zip(dec["names"], dec["colours"])):
                        cv.create_text(4, top + PANEL_H / 2 + 6 + 9 * j, anchor="nw",
                                       fill=col, font=("TkDefaultFont", 7), text=nm)
            else:
                lo, hi = np.nanpercentile(v, [0.5, 99.5])
                if not hi > lo:
                    lo, hi = lo - 1, hi + 1
                polyline(top, v, lo, hi, colour, 1)
                cv.create_text(x0 - 4, top + 4, anchor="ne", fill="#888",
                               font=("TkDefaultFont", 7), text=f"{hi:.4g}")
                cv.create_text(x0 - 4, top + PANEL_H - 4, anchor="se", fill="#888",
                               font=("TkDefaultFont", 7), text=f"{lo:.4g}")
        # time axis
        ybase = len(BEHAVIOUR_PANELS) * PANEL_H + 2
        step = 10 ** np.floor(np.log10(span / 5))
        step *= 5 if span / step > 25 else 2 if span / step > 10 else 1
        for tick in np.arange(np.ceil(t0 / step) * step, t1 + 1e-9, step):
            x = x0 + (tick - t0) / span * w
            cv.create_line(x, ybase, x, ybase + 4, fill="#888")
            cv.create_text(x, ybase + 5, anchor="n", fill="#bbb", font=("TkDefaultFont", 7),
                           text=f"{tick:g}")
        cv.create_text(x0 + w, ybase + 5, anchor="ne", fill="#bbb",
                       font=("TkDefaultFont", 7), text="time (s)")

    # ------------------------------------------------------------------ selection
    def _colour(self, i):
        return self.selected.get(i, YELLOW)

    def toggle_select(self, i, on):
        if on:
            used = set(self.selected.values())
            free = [c for c in SELECT_COLOURS if c not in used]
            self.selected[i] = free[0] if free else SELECT_COLOURS[len(self.selected) % len(SELECT_COLOURS)]
        else:
            self.selected.pop(i, None)
        for k, r in enumerate(self.rows):
            if r["cell"] == i:
                r["sel"].set(on)
                if r["line"]:
                    r["canvas"].itemconfigure(r["line"], fill=self._colour(i))
                r["label"].configure(fg=self._colour(i))
                if on:  # bring the trace into view
                    self.trace_area.canvas.update_idletasks()
                    top, bottom = self.trace_area.canvas.yview()
                    pos = k / max(len(self.rows), 1)
                    if not top <= pos < bottom - 1 / max(len(self.rows), 1):
                        self.trace_area.canvas.yview_moveto(max(0, (k - 2) / len(self.rows)))
        if self.hide_rejected.get() and self.eff_status[i] == "rejected":
            self._refresh_cells(keep_scroll=True)     # its row appears / disappears
        else:
            self.draw_map()
        self._sync_all_box()

    def _select_all_clicked(self):
        if self.all_var.get():
            self.select_all()
        else:
            self.clear_selection()

    def select_all(self):
        """Select every cell listed in the trace panel (rejected ones too unless hidden)."""
        if not self.rows:
            self.all_var.set(False)
            return
        for r in self.rows:
            i = r["cell"]
            if i not in self.selected:
                self.selected[i] = SELECT_COLOURS[len(self.selected) % len(SELECT_COLOURS)]
            r["sel"].set(True)
            r["label"].configure(fg=self._colour(i))
            if r["line"]:
                r["canvas"].itemconfigure(r["line"], fill=self._colour(i))
        self.all_var.set(True)
        self.draw_map()

    def _sync_all_box(self):
        self.all_var.set(bool(self.rows) and all(r["cell"] in self.selected for r in self.rows))

    def clear_selection(self):
        self.all_var.set(False)
        for i in list(self.selected):
            self.selected.pop(i)
        if self.hide_rejected.get():
            self._refresh_cells(keep_scroll=True)
        else:
            for r in self.rows:
                r["sel"].set(False)
                r["label"].configure(fg=YELLOW)
                if r["line"]:
                    r["canvas"].itemconfigure(r["line"], fill=YELLOW)
            self.draw_map()

    # ------------------------------------------------------------------ drawing
    # ------------------------------------------------------------------ map view
    def _map_geom(self):
        """Canvas size, display scale (canvas px per map px) and top-left map coordinate."""
        cv = self.map_canvas
        cw, ch = cv.winfo_width(), cv.winfo_height()
        H, W = self.d["bg"].shape
        s = min(cw / W, ch / H) * self.zoom
        if self.view is None:
            self.view = [W / 2, H / 2]
        # the view centre stays on the image, so it can't be panned away
        hw, hh = cw / (2 * s), ch / (2 * s)
        vx = min(max(self.view[0], 0), W)
        vy = min(max(self.view[1], 0), H)
        self.view = [vx, vy]
        return cw, ch, s, vx - hw, vy - hh

    def draw_map(self):
        if not self.rs:
            return
        cv = self.map_canvas
        if cv.winfo_width() < 20 or cv.winfo_height() < 20:
            return
        show_fov = self.map_image.get() == "fov" and self.d.get("bg_fov") is not None
        bg = self.d["bg_fov"] if show_fov else self.d["bg"]
        H, W = bg.shape
        cw, ch, s, x0, y0 = self._map_geom()
        xi = np.floor(x0 + (np.arange(cw) + 0.5) / s).astype(int)
        yi = np.floor(y0 + (np.arange(ch) + 0.5) / s).astype(int)
        okx, oky = (xi >= 0) & (xi < W), (yi >= 0) & (yi < H)
        rgb = np.empty((ch, cw, 3), np.uint8)
        rgb[:] = hex_rgb(BG)
        g = (bg[np.ix_(np.clip(yi, 0, H - 1), np.clip(xi, 0, W - 1))] * 255).astype(np.uint8)
        m = oky[:, None] & okx[None, :]
        rgb[m] = np.repeat(g[:, :, None], 3, axis=2)[m]

        wy, wx, owner = self.d["wy"], self.d["wx"], self.d["owner"]
        if wy.size:
            u0 = np.floor((wx - x0) * s).astype(int)
            v0 = np.floor((wy - y0) * s).astype(int)
            k = max(1, int(np.ceil(s)))                     # outline thickness when enlarged
            vis = (u0 > -k) & (u0 < cw) & (v0 > -k) & (v0 < ch)
            if not self.show_unselected.get():   # only the user-selected ROIs
                vis &= np.isin(owner, list(self.selected))
            hidden = [i for i in self.cells if self._hidden(i)]
            if hidden:
                vis &= ~np.isin(owner, hidden)
            u0, v0, own = u0[vis], v0[vis], owner[vis]
            cols = np.tile(np.array(hex_rgb(YELLOW), np.uint8), (own.size, 1))
            for i, c in self.selected.items():
                cols[own == i] = hex_rgb(c)
            order = np.argsort(np.isin(own, list(self.selected)), kind="stable")  # selected on top
            u0, v0, cols = u0[order], v0[order], cols[order]
            for dy in range(k):
                for dx in range(k):
                    py, px = v0 + dy, u0 + dx
                    inb = (py >= 0) & (py < ch) & (px >= 0) & (px < cw)
                    rgb[py[inb], px[inb]] = cols[inb]
        self._photo_map = to_photo(rgb)
        cv.delete("all")
        cv.create_image(0, 0, image=self._photo_map, anchor="nw")
        cv.create_text(8, 8, anchor="nw", fill="#ddd", font=("TkDefaultFont", 9),
                       text=f"{os.path.basename(self.rs['fov' if show_fov else 'map'])}"
                            f"   zoom {self.zoom:.1f}x")
        cv.create_text(8, ch - 8, anchor="sw", fill="#999", font=("TkDefaultFont", 8),
                       text="click an ROI to select it · wheel: zoom · drag: pan")

    def zoom_by(self, f, at=None):
        """Zoom by factor f, keeping the map point under canvas position `at` fixed."""
        if not self.rs:
            return
        cw, ch, s, x0, y0 = self._map_geom()
        u, v = at if at else (cw / 2, ch / 2)
        px, py = x0 + u / s, y0 + v / s                       # map point under the cursor
        self.zoom = float(min(max(self.zoom * f, 1.0), 40.0))
        if self.zoom <= 1.0001:            # back at full view: re-centre
            self.zoom, self.view = 1.0, None
            self.draw_map()
            return
        H, W = self.d["bg"].shape
        s2 = min(cw / W, ch / H) * self.zoom                  # new display scale
        self.view = [px - u / s2 + cw / (2 * s2), py - v / s2 + ch / (2 * s2)]
        self.draw_map()

    def zoom_fit(self):
        self.zoom, self.view = 1.0, None
        self.draw_map()

    def _map_wheel(self, e, direction):
        self.zoom_by(1.25 if direction > 0 else 1 / 1.25, at=(e.x, e.y))

    def _map_press(self, e):
        self._drag = {"x": e.x, "y": e.y, "moved": False,
                      "view": list(self.view) if self.view else None}

    def _map_drag(self, e):
        if not self.rs or not self._drag or self._drag["view"] is None:
            return
        dx, dy = e.x - self._drag["x"], e.y - self._drag["y"]
        if abs(dx) + abs(dy) > 3:
            self._drag["moved"] = True
        if self._drag["moved"]:
            s = self._map_geom()[2]
            self.view = [self._drag["view"][0] - dx / s, self._drag["view"][1] - dy / s]
            self._schedule(self.draw_map, 15)

    def _map_release(self, e):
        d, self._drag = self._drag, None
        if not self.rs or (d and d["moved"]):
            return
        i = self.cell_at(e.x, e.y)
        if i is None:
            self.status.configure(text="No ROI at that point")
            return
        self.toggle_select(i, i not in self.selected)
        self.status.configure(text=f"{self.d['props']['names'][i]} "
                                   f"{'selected' if i in self.selected else 'deselected'}")

    def cell_at(self, u, v):
        """Cell under canvas position (u, v): the ROI whose filled outline contains it,
        else the nearest centroid within its radius, else an outline within a few
        screen pixels. Cells hidden by 'Hide rejected cells' are not picked."""
        cw, ch, s, x0, y0 = self._map_geom()
        px, py = x0 + u / s, y0 + v / s
        mcx, mcy, mrad = self.d["cent"]
        shown = set(self._visible_cells())
        lab = self.d["label"]
        iy, ix = int(np.floor(py)), int(np.floor(px))
        if 0 <= iy < lab.shape[0] and 0 <= ix < lab.shape[1] and lab[iy, ix] in shown:
            return int(lab[iy, ix])                   # inside a (filled) ROI
        cand = np.array([i for i in shown if np.isfinite(mcx[i])], dtype=int)
        if cand.size:
            dist = np.hypot(mcx[cand] - px, mcy[cand] - py)
            inside = dist <= mrad[cand]
            if inside.any():
                return int(cand[inside][np.argmin(dist[inside])])
        wy, wx, owner = self.d["wy"], self.d["wx"], self.d["owner"]
        mine = np.isin(owner, list(shown))
        if mine.any():
            d = np.hypot(wx[mine] - px, wy[mine] - py)
            j = np.argmin(d)
            if d[j] * s <= 6:
                return int(owner[mine][j])
        return None

    # ------------------------------------------------------------------ saving
    def save_traces(self):
        """Trace matrix with the cell flags: CSV (extra header rows) or MATLAB .mat."""
        if not self.rs:
            return
        try:
            import scipy.io as sio
        except ImportError:
            sio = None
        types = [("CSV", "*.csv")] + ([("MATLAB", "*.mat")] if sio else [])
        path = filedialog.asksaveasfilename(
            parent=self, title="Save traces with selection", initialdir=self.rs["dir"],
            initialfile=f"{self.rs['base']}celltrace-selection.csv",
            defaultextension=".csv", filetypes=types)
        if not path:
            return
        props, X, t = self.d["props"], self.d["data"], self.d["t"]
        cells = sorted(self.cells)                     # file order (C00, C01, ...)
        names = [props["names"][i] for i in cells]
        status = [self.eff_status[i] for i in cells]
        sel = [1 if i in self.selected else 0 for i in cells]
        rej = [1 if self.eff_status[i] == "rejected" else 0 for i in cells]
        reason = [self.reason.get(i, "") for i in cells]
        rank = [self.rank[i] for i in cells]
        colour = [self.selected.get(i, "") for i in cells]
        M = X[:, [self.trace_col[i] for i in cells]]
        try:
            if path.lower().endswith(".mat"):
                if sio is None:
                    raise RuntimeError("Saving .mat files needs SciPy")
                obj = lambda v: np.array(v, dtype=object).reshape(1, -1)  # noqa: E731
                sio.savemat(path, {
                    "t": t.reshape(-1, 1), "traces": M,
                    "cellNames": obj(names), "softwareStatus": obj(status),
                    "softwareRejected": np.array(rej, bool).reshape(1, -1),
                    "userSelected": np.array(sel, bool).reshape(1, -1),
                    "selectionColour": obj(colour),
                    "rejectReason": obj(reason),
                    "likelihoodRank": np.array(rank, float).reshape(1, -1),
                    "likelihoodScore": self.score[cells].reshape(1, -1),
                    "centroidX": props["cx"][cells].reshape(1, -1),
                    "centroidY": props["cy"][cells].reshape(1, -1),
                    "sourceTraces": os.path.basename(self.rs["traces"]),
                }, do_compression=True)
            else:
                with open(path, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["Time (s)"] + names)
                    w.writerow(["Software status"] + status)
                    w.writerow(["Software rejected (1/0)"] + rej)
                    w.writerow(["Rejection reason"] + reason)
                    w.writerow(["Likelihood rank (1 = most likely cell)"] + rank)
                    w.writerow(["User selected (1/0)"] + sel)
                    w.writerow(["Selection colour"] + colour)
                    np.savetxt(f, np.column_stack([t, M]), delimiter=",",
                               fmt=["%.6f"] + ["%.7g"] * M.shape[1])
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not save", str(e), parent=self)
            return
        self.status.configure(text=f"Saved {len(cells)} cells ({sum(sel)} selected, "
                                   f"{sum(rej)} rejected) to {os.path.basename(path)}")



    def save_behaviour_matrices(self):
        """cellTraceECGPupilRunning and its KEEP / MISFIRE / REJECT laser windows, for the
        selected cells, to a .mat file (the full matrix also as .csv)."""
        if not self.rs:
            return
        if not self.rs.get("aligned"):
            messagebox.showinfo("No pupil / heart-rate merge",
                                "This result has no _hekaAligned.mat yet: use \"Merge pupil / "
                                "HR…\" first.", parent=self)
            return
        try:
            import scipy.io as sio
        except ImportError:
            messagebox.showerror("Needs SciPy", "Saving .mat files needs SciPy.", parent=self)
            return
        cells = sorted(self.selected)                 # file order (C00, C01, ...)
        if not cells and not messagebox.askyesno(
                "No cells selected", "No cells are selected. Save heart rate, pupil, running "
                "and laser without cell traces?", parent=self):
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Save cellTraceECGPupilRunning", initialdir=self.rs["dir"],
            initialfile=f"{self.rs['base']}cellTraceECGPupilRunning.mat",
            defaultextension=".mat", filetypes=[("MATLAB", "*.mat")])
        if not path:
            return
        try:
            res, info = self.write_behaviour_matrices(path, cells)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not save", f"{type(e).__name__}: {e}", parent=self)
            return
        counts = ", ".join(f"{res['events'][k][0].shape[2]} {k}" for k in ("keep", "misfire", "reject"))
        expt = f" [{info['experiment']}]" if info["experiment"] else ""
        self.status.configure(text=f"Saved {len(cells)} cells + HR / pupil / running / laser "
                                   f"({counts} trains){expt} to {os.path.basename(path)}",
                              foreground="")

    def write_behaviour_matrices(self, path, cells):
        import scipy.io as sio
        props, X, t = self.d["props"], self.d["data"], self.d["t"]
        names = [props["names"][i] for i in cells]
        res = build_behaviour_matrices(t, X[:, [self.trace_col[i] for i in cells]],
                                       names, self.rs["aligned"])
        info = experiment_info(self.rs["traces"])
        obj = lambda v: np.array(list(v), dtype=object).reshape(1, -1)  # noqa: E731
        out = {
            "cellTraceECGPupilRunning": res["full"],
            "cellTraceECGPupilRunningColumns": obj(res["columns"]),
            "cellNames": obj(names),
            "eventTimeS": res["eventTime"].reshape(-1, 1),
            "eventWindow": {"preS": res["preS"], "postS": res["postS"],
                            "longestTrainS": res["maxTrainS"],
                            "note": "KEEP / MISFIRE / REJECT: frames x columns x trains, "
                                    "columns as cellTraceECGPupilRunningColumns but column 1 = "
                                    "s from train onset; window from preS before onset to "
                                    "postS after the longest train ends"},
            "exptInfo": info,
            "sourceTraces": os.path.basename(self.rs["traces"]),
            "sourceAligned": os.path.basename(self.rs["aligned"]),
            "laserTrainsFrom": res["trainSource"],
        }
        for name, (M, sel) in res["events"].items():
            key = "cellTraceECGPupilRunning" + name.upper()
            out[key] = M
            out[key + "Trains"] = {f: np.array([tr[f] for tr in sel], float).reshape(-1, 1)
                                   for f in ("block", "train", "onsetS", "durationS", "confidence")}
        sio.savemat(path, out, do_compression=True, oned_as="column")
        with open(os.path.splitext(path)[0] + ".csv", "w", newline="") as f:
            csv.writer(f).writerow(res["columns"])
            np.savetxt(f, res["full"], delimiter=",", fmt="%.7g")
        return res, info

# --------------------------------------------------------------------------------------
# Starting from Spyder / Jupyter
# --------------------------------------------------------------------------------------
def in_ipython_kernel():
    """True when running inside an IPython kernel (Spyder's console, Jupyter), where a
    Tkinter window clashes with the console's own event loop."""
    return any(m in sys.modules for m in ("ipykernel", "spyder_kernels")) \
        or "SPYDER_ARGS" in os.environ


def relaunch_outside_ipython(script, args=()):
    """When started from Spyder's console (Run / F5) or Jupyter, start `script` again as
    a separate Python process, so its window runs on its own and the console stays free.
    Returns True if it relaunched (the caller should then stop), False otherwise.
    Nothing to configure in Spyder: no 'Execute in an external system terminal'."""
    if os.environ.get("ISX_NO_RELAUNCH") or not in_ipython_kernel():
        return False
    script = os.path.abspath(script)
    env = dict(os.environ, ISX_NO_RELAUNCH="1")
    for k in ("MPLBACKEND", "SPYDER_ARGS"):
        env.pop(k, None)
    log_path = os.path.join(tempfile.gettempdir(),
                            os.path.splitext(os.path.basename(script))[0] + "_window.log")
    kw = {}
    if sys.platform.startswith("win"):
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    else:
        kw["start_new_session"] = True
    with open(log_path, "w") as log:
        proc = subprocess.Popen([sys.executable, script, *args], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, env=env,
                                cwd=os.path.dirname(script), **kw)
    try:
        code = proc.wait(timeout=3)          # a quick exit means it failed to start
    except subprocess.TimeoutExpired:
        print(f"{os.path.basename(script)} opened in its own window "
              f"(messages go to {log_path}).")
        return True
    with open(log_path) as f:
        msg = f.read().strip()
    print(f"{os.path.basename(script)} could not open its window (exit code {code}):\n{msg}")
    return True


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ask = ASK_MERGE and "--no-merge-prompt" not in sys.argv[1:]
    root = tk.Tk()
    root.withdraw()
    v = ResultsViewer(root, args[0] if args else None, ask_merge=ask)
    v.protocol("WM_DELETE_WINDOW", root.destroy)
    if not args:
        root.after(100, v.open_folder)
    root.mainloop()


if __name__ == "__main__":
    if not relaunch_outside_ipython(__file__, sys.argv[1:]):
        main()
