"""
The data part of plot_cellmap_and_traces.m in Python: find the Inscopix exports in a
folder (cnmfe preferred), read the props and traces, read the cell map and match its
white ROI outlines to the cells. Returns everything A_Parent_Align_Heka_Pupil_Inscopix
needs, including cellMapData for the MATLAB cell selector (1-based indices there).
"""
import os
import re

import numpy as np

from matlab_compat import local_prctile

PROPS_PATTERN = r"celltrace-props\.csv$"
TRACE_PATTERN = r"celltrace\.csv$"
MAP_PATTERN = r"cellmap\.tiff?$"
PREFER_PATTERN = "cnmfe"     # several matches: use the one with this in the name
CONTOUR_MAX_FRAC = 0.6       # outline pixels further than Size*scale*this from a centroid
                             # stay unassigned


def find_one_file(folder, names, pattern, label, prefer=PREFER_PATTERN):
    hit = [n for n in names if re.search(pattern, n, re.I)]
    if len(hit) > 1 and prefer:
        pref = [n for n in hit if prefer.lower() in n.lower()]
        hit = pref or hit
    if not hit:
        raise FileNotFoundError(f'No {label} found in:\n  {folder}\n(expected a file name '
                                f'matching "{pattern}").')
    if len(hit) > 1:
        raise RuntimeError(f"Found {len(hit)} candidate {label} files in:\n  {folder}\n"
                           "Keep only one of:\n  " + "\n  ".join(hit))
    return os.path.join(folder, hit[0])


def read_props(path):
    import csv
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rows]
    if not rows or not {"Name", "CentroidX", "CentroidY"} <= set(rows[0]):
        raise ValueError(f'"{os.path.basename(path)}" does not look like an IDPS props file '
                         "(needs Name, CentroidX, CentroidY).")

    def num(r, k, d):
        try:
            return float(r[k])
        except (KeyError, ValueError):
            return d
    return {"names": [r["Name"] for r in rows],
            "status": [r.get("Status", "undecided").lower() or "undecided" for r in rows],
            "size": np.array([num(r, "Size", 10.0) for r in rows]),
            "cx": np.array([num(r, "CentroidX", np.nan) for r in rows]),
            "cy": np.array([num(r, "CentroidY", np.nan) for r in rows])}


def read_traces(path):
    with open(path, newline="") as f:
        l1, l2 = f.readline(), f.readline()
    hdr = [x.strip().strip('"') for x in l1.rstrip("\r\n").split(",")]
    row2 = [x.strip().strip('"') for x in l2.rstrip("\r\n").split(",")]
    if hdr[0].lower() == "name":
        raise ValueError(f'"{os.path.basename(path)}" looks like a props file, not a traces file.')

    def isnum(x):
        try:
            float(x)
            return True
        except ValueError:
            return x == ""
    n_header = 1 + (not all(isnum(x) for x in row2[1:]))
    data = np.genfromtxt(path, delimiter=",", skip_header=n_header)
    data = np.atleast_2d(data)[:, :len(hdr)]
    return data[:, 0], hdr[1:], data


def read_tiff(path):
    try:
        import tifffile
        img = tifffile.imread(path)
        if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[2] not in (3, 4):
            img = np.moveaxis(img, 0, -1)
        if img.ndim > 3 or (img.ndim == 3 and img.shape[2] not in (1, 3, 4)):
            img = img[0]                                  # first page
        return img
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path))


def read_cell_data(folder, skip_rejected=True, verbose=True):
    names = sorted(f for f in os.listdir(folder)
                   if os.path.isfile(os.path.join(folder, f)) and not f.startswith("."))
    props_file = find_one_file(folder, names, PROPS_PATTERN, "cell PROPS csv")
    trace_file = find_one_file(folder, names, TRACE_PATTERN, "cell TRACES csv")
    map_file = find_one_file(folder, names, MAP_PATTERN, "cell MAP tif")
    if verbose:
        print(f"Folder: {folder}\n  props : {os.path.basename(props_file)}\n"
              f"  traces: {os.path.basename(trace_file)}\n  map   : {os.path.basename(map_file)}")

    props = read_props(props_file)
    t, trace_names, data = read_traces(trace_file)
    n_all = len(props["names"])
    col = {n: j for j, n in enumerate(trace_names)}
    in_traces = np.array([n in col for n in props["names"]])
    trace_col = np.array([col.get(n, -1) for n in props["names"]])     # 0-based, -1 = none
    keep = in_traces.copy()
    if skip_rejected:
        keep &= np.array([s != "rejected" for s in props["status"]])
    ok_idx = np.flatnonzero(keep)
    if ok_idx.size == 0:
        raise RuntimeError("No cells in the props file match the trace column names.")

    # cell map: white outlines, background with the outlines painted grey
    img = read_tiff(map_file)
    maxval = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
    f = img.astype(float)
    if f.ndim == 3 and f.shape[2] >= 3:
        f = f[:, :, :3]
        is_white = np.all(f == maxval, axis=2)
        gray = f.mean(2)
    else:
        f = f if f.ndim == 2 else f[:, :, 0]
        is_white = f == maxval
        gray = f
    bg = gray.copy()
    bg[is_white] = local_prctile(gray[~is_white], 50)
    lo, hi = local_prctile(bg, 1), local_prctile(bg, 99.8)
    bg = np.clip((bg - lo) / max(hi - lo, np.finfo(float).eps), 0, 1)
    # MATLAB find() order: column-major
    wx0, wy0 = np.nonzero(is_white.T)
    wy, wx = wy0 + 1.0, wx0 + 1.0                                      # 1-based, as MATLAB

    cx, cy, size = props["cx"], props["cy"], props["size"]
    if wx.size == 0:
        image_scale = 1.0
        print("Warning: no white ROI outlines found in the TIFF; assuming scale 1.")
    else:
        step = max(1, wx.size // 20000)
        sx, sy = wx[::step], wy[::step]

        def score(s):
            d2 = ((cx[:, None] + .5) * s + .5 - sx[None]) ** 2 + ((cy[:, None] + .5) * s + .5 - sy[None]) ** 2
            return np.median(np.sqrt(np.nanmin(d2, axis=0)))
        coarse = np.arange(0.5, 12 + 1e-9, 0.1)
        b = coarse[int(np.argmin([score(s) for s in coarse]))]
        fine = np.arange(max(0.5, b - 0.1), b + 0.1 + 1e-9, 0.01)
        image_scale = float(fine[int(np.argmin([score(s) for s in fine]))])
    if verbose:
        print(f"Image scale: {image_scale:.2f}x (cell-set pixels -> TIFF pixels)")
    cxI = (cx + 0.5) * image_scale + 0.5
    cyI = (cy + 0.5) * image_scale + 0.5

    owner = np.zeros(wx.size, dtype=int)                               # 1-based cell, 0 = none
    if wx.size:
        max_r = size * image_scale * CONTOUR_MAX_FRAC
        for s in range(0, wx.size, 20000):
            d2 = (cxI[:, None] - wx[None, s:s + 20000]) ** 2 + (cyI[:, None] - wy[None, s:s + 20000]) ** 2
            near = np.nanargmin(d2, axis=0)
            dmin = np.sqrt(d2[near, np.arange(near.size)])
            assigned = dmin < max_r[near]
            owner[s:s + 20000] = np.where(assigned, near + 1, 0)

    cell_map_data = {
        "bg": np.round(bg * 255).astype(np.uint8), "wy": wy, "wx": wx,
        "owner": owner.astype(float), "cxI": cxI, "cyI": cyI, "sizeAll": size,
        "imageScale": image_scale, "traceCol": (trace_col + 1).astype(float),
        "cellIdx": (ok_idx + 1).astype(float), "mapFile": map_file,
        "names": np.array(props["names"], dtype=object),
        "status": np.array(props["status"], dtype=object),
    }
    return {"t": t, "data": data, "traceNames": trace_names, "traceFile": trace_file,
            "propsFile": props_file, "mapFile": map_file, "okIdx": ok_idx,
            "cellMapData": cell_map_data, "nCells": n_all}
