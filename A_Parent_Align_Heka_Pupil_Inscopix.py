#!/usr/bin/env python
"""
A_Parent_Align_Heka_Pupil_Inscopix.py: Python version of A_Parent_Align_Heka_Pupil_Inscopix.m

Loads the pupil video data, the Inscopix cell traces and the HEKA recording from one
recording folder, puts the pupil on the HEKA time base, downsamples the HEKA data to one
row per cell-trace frame, computes heart rate and HRV from the ECG and labels every laser
pulse train keep / misfire / reject with the ECG burst model.

    python A_Parent_Align_Heka_Pupil_Inscopix.py "D:/data/m954/day1"
    python A_Parent_Align_Heka_Pupil_Inscopix.py          # current folder, or choose one
    python A_Parent_Align_Heka_Pupil_Inscopix.py FOLDER --no-viewer   # don't open isx_viewer

In Spyder: set FOLDER below (or leave it empty to be asked) and press Run (F5).

The folder must contain exactly one of each:
    *zoompup*.csv (DeepLabCut pupil), *celltrace.csv, *celltrace-props.csv, *cellmap.tif
    (cnmfe files preferred when there are several), and the HEKA export *L.mat.

Steps (as in the MATLAB script)
    1. pupil_circle_fit.py        pupil diameter per video frame
    2. cell_traces.py             cell traces, props and cell map outlines
    3. extract_heka_data_grin.py  HEKA data cropped to the GRIN + camera sync overlap
    4. pupil onto the HEKA time base (column 'pupil diameter')
    5. HEKA samples binned into the cell-trace frames
    6. heart rate and HRV ('nikMattia' or 'claude'), continuous_hrv_mouse
    6b. laser trains keep / misfire / reject (ECG burst model), opto / ctrl rule

Output: <traces name>_hekaAligned.mat in the folder, with the same variables as the
MATLAB script (hekaDS, runDS, hrDS, hrvDS, laserDS, laserDecisionDS, burstTable, pupilDS,
cellMapData, t, data, ...), readable by MATLAB's select_cells_gui and by isx_viewer.py,
plus <traces name>_laserTrains.csv (one row per train). At the end the results viewer
(isx_viewer.py, in this folder) opens on the folder.

Needs numpy, scipy, matplotlib and tifffile (or Pillow).

Laser model: the MATLAB model (ECGBurstModel.mat) is a TreeBagger object that Python cannot
read. Run export_burst_model_for_python.m (in OptoCardioInscopixAnalysisExtractCellsAndHeartRateMatlab) once in MATLAB to
write ECGBurstModel_python.mat; copy it into this folder or keep the two repositories side by side
(same trees as plain arrays); until then the laser trains are found but not classified.
"""
import csv
import os
import subprocess
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- settings
FOLDER = ""                # recording folder; "" = command line, else current folder / ask
DURATION_TOL = 0.02        # warn if GRIN-high time and trace length differ by more
SAVE_ALIGNED = True        # save <traces>_hekaAligned.mat in the folder
OPEN_CELL_VIEWER = True    # open isx_viewer.py (this folder) at the end
CELL_VIEWER = ""           # path to isx_viewer.py; "" = look next to this repository
SHOW_FIGURES = True        # HEKA crop check, laser block figures (and the HR check)
SHOW_HEKA_FIGURES = True   # the two figures of Extract_HekaData_GRIN

# Heart rate method
#   'nikMattia' : band-pass + findpeaks, no beat rejection; HR is the windowed HR from
#                 continuous_hrv_mouse (as in preprocessMultipleMice_2)
#   'claude'    : R peaks above a threshold, refined to sub-sample timing, missed /
#                 extra beats removed; HR is beat-to-beat
HR_METHOD = "nikMattia"
SHOW_HR_CHECK = False      # extra figure with the detected R peaks
HR_RANGE = (250, 900)      # bpm, plausible mouse heart rate

# 'claude'
HR_THRESH_FRAC = 0.5       # R-peak threshold as a fraction of the ECG 99.5th percentile
HR_BASELINE_WIN = 0.05     # s, moving mean removed from the ECG
HRV_WINDOW_SEC = 10        # s, HRV window
HRV_STEP_SEC = 0.25        # s, step between windows
IBI_REL_TOL = 0.3          # drop IBIs > 30% from the running median

# 'nikMattia'
NM_ECG_BAND = (8, 30)      # Hz, band-pass
NM_MIN_PROM = 0.15         # findpeaks MinPeakProminence (ECG units)
NM_MAX_WIDTH = 0.15        # s, findpeaks MaxPeakWidth
NM_MIN_PEAK_DISTANCE = 0.05  # s, findpeaks MinPeakDistance
NM_INVERT_ECG = False      # True = flip the ECG before peak detection
NM_HRV_WINDOW_SEC = 3      # s
NM_HRV_STEP_SEC = 0.25     # s

# Laser pulse trains: keep / misfire / reject with the ECG burst model
CLASSIFY_LASER = True
TREATMENT = ""             # 'opto', 'ctrl', or '' = from the HEKA file name ('ctrl' in the
                           # name -> ctrl, otherwise opto)
BURST_MODEL_FILE = ""      # "" = ECGBurstModel_python.mat in this folder, else in
                           # ../OptoCardioInscopixAnalysisExtractCellsAndHeartRateMatlab
BLOCK_GAP_SEC = 5          # s, laser off for longer starts a new block
BURST_GAP_SEC = 0.3        # s, a longer gap between pulses ends a train
PRE_BLOCK_SEC = 10         # s of ECG before each block given to the model
POST_BLOCK_SEC = 10        # s of ECG after each block given to the model
TRAIN_WINDOW_SEC = 5       # s shown before the first and after the last train of a block
DECISION_NAMES = ["keep", "misfire", "reject"]
DECISION_CODES = [1, 2, 0]
DECISION_COLOUR = [(0, 0.8, 0), (1, 0.6, 0), (1, 0.2, 0.2)]

# How each HEKA column is combined within one trace frame
ALIGN_METHOD = ["time", "mean", "sum", "mean", "mean", "mean", "mean", "mean"]
#               time    ECG     run    Laser   piezo   GRIN    Cam     pupil


# the MATLAB repository, looked for next to this one (for ECGBurstModel_python.mat)
MATLAB_REPOS = ("OptoCardioInscopixAnalysisExtractCellsAndHeartRateMatlab",
                "OptoCardioInscopixAnalysisExtractCellsAndHeartRate")


def warn(msg):
    print("Warning: " + msg)


def choose_folder():
    if FOLDER:
        return FOLDER
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        return args[0]
    cwd = os.getcwd()
    if any("zoompup" in f for f in os.listdir(cwd)):
        return cwd
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        folder = filedialog.askdirectory(title="Recording folder (pupil, Inscopix and HEKA files)")
        root.destroy()
        if folder:
            return folder
    except Exception:  # noqa: BLE001 - no display
        pass
    return cwd


def find_cell_viewer():
    cands = [CELL_VIEWER] if CELL_VIEWER else []
    cands += [os.path.join(HERE, "isx_viewer.py")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def main():
    from cell_traces import read_cell_data
    from ecg_burst_model import classify_ecg_bursts, load_burst_model
    from extract_heka_data_grin import align_pupil_to_heka, extract_heka_data_grin, find_heka_file
    from heart_rate import (continuous_hrv_mouse, dfa_alpha1_local, flag_bad_ibi, interp_nan,
                            r_peaks_claude, r_peaks_nik_mattia)
    from matlab_compat import discretize, mode_smallest, mround_int
    from pupil_circle_fit import find_pupil_file, pupil_circle_fit

    folder = os.path.abspath(choose_folder())
    pupil_path = find_pupil_file(folder)
    heka_path = find_heka_file(folder)

    burst_model = None
    if CLASSIFY_LASER:
        model_file = BURST_MODEL_FILE or next(
            (p for p in [os.path.join(HERE, "ECGBurstModel_python.mat")]
             + [os.path.join(os.path.dirname(HERE), repo, "ECGBurstModel_python.mat")
                for repo in MATLAB_REPOS] if os.path.isfile(p)), "")
        if model_file and os.path.isfile(model_file):
            try:
                burst_model = load_burst_model(model_file)
                print(f"Loaded the ECG burst model from {model_file}")
            except Exception as e:  # noqa: BLE001
                warn(f"ECG burst model not usable ({e}); laser trains will not be classified.")
        else:
            warn("ECGBurstModel_python.mat not found (here or in ../OptoCardioInscopixAnalysisExtractCellsAndHeartRateMatlab): run "
                 "export_burst_model_for_python.m once in MATLAB to create it. Laser trains will be found but not classified.")

    # ---------------------------------------------------------- 1. pupil
    pupil_diameter, _ = pupil_circle_fit(pupil_path)
    pupil_file = pupil_path

    # ---------------------------------------------------------- 2. cell traces + map
    cells = read_cell_data(folder)
    t, data, trace_names = cells["t"], cells["data"], cells["traceNames"]
    trace_file = cells["traceFile"]

    # ---------------------------------------------------------- 3. HEKA
    heka = extract_heka_data_grin(heka_path, plot=SHOW_FIGURES and SHOW_HEKA_FIGURES)
    file_name = heka["fileName"]
    print(f"HEKA file: {file_name}")

    # ---------------------------------------------------------- 4. pupil onto HEKA time
    heka = align_pupil_to_heka(heka, pupil_diameter)
    full, crop, out_titles = heka["extractedMatGRIN"], heka["extractedMatGRINcrop"], heka["outTitles"]

    # ---------------------------------------------------------- 5. align and downsample
    heka_ms = full[:, 0]
    heka_dt_ms = float(np.median(np.diff(heka_ms)))
    grin_on_s = heka_ms[heka["grinRise"]] / 1000
    grin_off_s = (heka_ms[heka["grinFall"]] + heka_dt_ms) / 1000
    grin_dur = grin_off_s - grin_on_s

    n_frames = t.size
    dt_frame = float(np.median(np.diff(t)))
    trace_dur = (t[-1] - t[0]) + dt_frame
    stretch = grin_dur / trace_dur
    print(f"GRIN synch high: {grin_dur:.2f} s; cell traces: {n_frames} frames, {trace_dur:.2f} s "
          f"(stretch {stretch:.4f})")
    if abs(stretch - 1) > DURATION_TOL:
        warn(f"GRIN synch ({grin_dur:.2f} s) and cell traces ({trace_dur:.2f} s) differ by "
             f"{100 * abs(stretch - 1):.1f}%. Check that the traces and the HEKA file are from "
             "the same recording.")

    bin_start = grin_on_s + (t - t[0]) * stretch
    bin_end = grin_off_s
    heka_t = crop[:, 0] / 1000
    bin_idx = discretize(heka_t, np.r_[bin_start, bin_end])        # 0-based, -1 outside
    n_cols = crop.shape[1]
    heka_ds = np.full((n_frames, n_cols), np.nan)
    heka_ds[:, 0] = t
    for c in range(1, n_cols):
        x = crop[:, c]
        ok = (bin_idx >= 0) & ~np.isnan(x)
        n = np.bincount(bin_idx[ok], minlength=n_frames).astype(float)
        method = ALIGN_METHOD[c]
        if method == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                v = np.bincount(bin_idx[ok], weights=x[ok], minlength=n_frames) / n
        elif method == "sum":
            v = np.bincount(bin_idx[ok], weights=x[ok], minlength=n_frames)
        elif method == "max":
            v = np.full(n_frames, -np.inf)
            np.maximum.at(v, bin_idx[ok], x[ok])
        else:
            raise ValueError(f"Unknown ALIGN_METHOD '{method}' for column {c + 1}.")
        v[n == 0] = np.nan
        heka_ds[:, c] = v
    heka_ds_titles = ["time (s)"] + out_titles[1:]
    n_empty = int(np.isnan(heka_ds[:, 1]).sum())
    if n_empty:
        warn(f"{n_empty} of {n_frames} trace frames have no HEKA samples: they fall outside "
             "extractedMatGRINcrop (camera sync shorter than GRIN synch).")

    # ---------------------------------------------------------- 6. heart rate and HRV
    heka_fs = 1000 / heka_dt_ms
    ecg = crop[:, out_titles.index("ECG")]
    n_crop = heka_t.size
    ibi_range = tuple(sorted(60 / np.asarray(HR_RANGE, float)))
    if HR_METHOD == "claude":
        r_idx, r_t, ecg_hp, hr_thresh = r_peaks_claude(ecg, heka_t, heka_fs, HR_RANGE,
                                                       HR_THRESH_FRAC, HR_BASELINE_WIN)
        ok_hr = ~flag_bad_ibi(np.diff(r_t), ibi_range, IBI_REL_TOL, 21)
        hrv_win, hrv_step, hrv_args = HRV_WINDOW_SEC, HRV_STEP_SEC, (ibi_range, IBI_REL_TOL)
    elif HR_METHOD == "nikMattia":
        r_idx, r_t, ecg_hp = r_peaks_nik_mattia(ecg, heka_t, heka_fs, NM_ECG_BAND, NM_MIN_PROM,
                                                NM_MAX_WIDTH, NM_MIN_PEAK_DISTANCE, NM_INVERT_ECG)
        hr_thresh = np.nan
        ok_hr = np.ones(max(r_t.size - 1, 0), bool)
        hrv_win, hrv_step, hrv_args = NM_HRV_WINDOW_SEC, NM_HRV_STEP_SEC, ()
    else:
        raise ValueError(f"Unknown HR_METHOD '{HR_METHOD}'. Use 'claude' or 'nikMattia'.")
    n_r = r_t.size
    beat_t = (r_t[:-1] + r_t[1:]) / 2
    beat_hr = 60 / np.diff(r_t)

    frame_end = np.r_[bin_start[1:], bin_end]
    frame_mid = (bin_start + frame_end) / 2
    outside = np.isnan(heka_ds[:, 1])
    hrv_fields = ["HR", "RMSSD", "CVSD", "CV_IBI", "HRV_resid", "nIBI"]
    hrv_ds = {k: np.full(n_frames, np.nan) for k in hrv_fields}
    hrv_metrics = {}
    if n_r >= 3 and r_t[-1] - r_t[0] > hrv_win:
        hrv_metrics = continuous_hrv_mouse(r_t, hrv_win, hrv_step, *hrv_args)
        for k in hrv_fields:
            v = interp_nan(frame_mid, hrv_metrics["t"], hrv_metrics[k])
            v[outside] = np.nan
            hrv_ds[k] = v
        hrv_ds["RMSSD"] = 1000 * hrv_ds["RMSSD"]
    else:
        warn(f"Recording shorter than the HRV window ({hrv_win:g} s); HRV not computed.")

    if HR_METHOD == "claude":
        if ok_hr.sum() >= 2:
            hr_ds = interp_nan(frame_mid, beat_t[ok_hr], beat_hr[ok_hr])
            hr_crop = interp_nan(heka_t, beat_t[ok_hr], beat_hr[ok_hr])
        else:
            hr_ds, hr_crop = np.full(n_frames, np.nan), np.full(n_crop, np.nan)
            warn("Fewer than 2 heart beats detected; check HR_THRESH_FRAC / HR_RANGE.")
    else:
        hr_ds = hrv_ds["HR"].copy()
        hr_crop = (interp_nan(heka_t, hrv_metrics["t"], hrv_metrics["HR"]) if hrv_metrics
                   else np.full(n_crop, np.nan))
    hr_ds[outside] = np.nan
    med_hr = np.median(beat_hr[ok_hr]) if ok_hr.any() else np.nan
    print(f"Heart rate ({HR_METHOD}): {n_r} R peaks, median {med_hr:.0f} bpm "
          f"({int((~ok_hr).sum())} IBIs dropped)")
    alpha1_whole = dfa_alpha1_local(np.diff(r_t)[ok_hr])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_rmssd = np.nanmedian(hrv_ds["RMSSD"])
    print(f"HRV: {hrv_win:g} s windows, median RMSSD {med_rmssd:.2f} ms; DFA alpha1 (whole crop) "
          f"{alpha1_whole:.2f}")

    # ---------------------------------------------------------- 6b. laser trains
    burst_rows = []
    laser_decision_crop = np.full(n_crop, np.nan)
    laser_decision_ds = np.full(n_frames, np.nan)
    laser_treatment = ""
    figures = []
    if CLASSIFY_LASER:
        sample_sec = heka_dt_ms / 1000
        laser_treatment = TREATMENT
        if not laser_treatment:
            laser_treatment = "ctrl" if "ctrl" in file_name.lower() else "opto"
            print(f"Laser treatment from {file_name}: {laser_treatment}")
        if laser_treatment not in ("opto", "ctrl"):
            raise ValueError(f"Unknown TREATMENT '{laser_treatment}'. Use 'opto' or 'ctrl'.")

        laser_crop = crop[:, out_titles.index("Laser")]
        edges = np.diff(laser_crop)
        pulse_rise = np.flatnonzero(edges == 1) + 1
        pulse_fall = np.flatnonzero(edges == -1)
        if pulse_rise.size:
            pulse_fall = pulse_fall[pulse_fall >= pulse_rise[0]]
            if pulse_fall.size < pulse_rise.size:
                pulse_fall = np.r_[pulse_fall, n_crop - 1]
            pulse_fall = pulse_fall[:pulse_rise.size]

        if pulse_rise.size == 0:
            warn("No laser pulses in the crop; trains not classified.")
        else:
            gap = (pulse_rise[1:] - pulse_fall[:-1]) * sample_sec
            new_block = np.r_[True, gap > BLOCK_GAP_SEC]
            last_of_block = np.r_[new_block[1:], True]
            block_on = pulse_rise[new_block]
            block_off = pulse_fall[last_of_block]
            n_blocks = block_on.size
            block_dur = (block_off - block_on + 1) * sample_sec
            first_pulse, last_pulse = np.flatnonzero(new_block), np.flatnonzero(last_of_block)
            onset_s, start_idx, end_idx = [], [], []
            for b in range(n_blocks):
                nums = np.arange(first_pulse[b], last_pulse[b] + 1)
                b_start = np.r_[True, gap[nums[:-1]] > BURST_GAP_SEC]
                b_end = np.r_[b_start[1:], True]
                start_idx.append(pulse_rise[nums[b_start]])
                end_idx.append(pulse_fall[nums[b_end]])
                onset_s.append((start_idx[b] - block_on[b]) * sample_sec)
            print(f"Laser ({laser_treatment}): {pulse_rise.size} pulses, {n_blocks} blocks, "
                  f"trains per block {[len(o) for o in onset_s]}")

            pre = mround_int(PRE_BLOCK_SEC / sample_sec)
            post = mround_int((block_dur.max() + POST_BLOCK_SEC) / sample_sec)
            offs = np.arange(-pre, post + 1)
            block_time = offs * sample_sec
            signals = {"ecg": ecg, "laser": laser_crop, "HR": hr_crop}
            blocks = []
            for b in range(n_blocks):
                blk = {"block": b + 1, "burstOnsetS": onset_s[b]}
                w = block_on[b] + offs
                inr = (w >= 0) & (w < n_crop)
                for name, sig in signals.items():
                    cut = np.full(offs.size, np.nan)
                    cut[inr] = sig[w[inr]]
                    blk[name] = cut
                blocks.append(blk)
            labels = classify_ecg_bursts(blocks, block_time, burst_model) if burst_model else []
            lab_by = {(lb["block"], lb["burst"]): lb for lb in labels}

            for b in range(n_blocks):
                for k in range(len(onset_s[b])):
                    s0, e0 = int(start_idx[b][k]), int(end_idx[b][k])
                    lb = lab_by.get((b + 1, k + 1))
                    if lb is None:
                        model_label = "reject" if burst_model else ""
                        reason = ("train not classified by the model" if burst_model
                                  else "no ECG burst model (run export_burst_model_for_python.m)")
                        conf, review = np.nan, False
                    else:
                        model_label, reason = lb["predLabel"], lb["reason"]
                        conf, review = lb["confidence"], lb["needsReview"]
                    decision = model_label
                    if laser_treatment == "ctrl" and model_label == "misfire":
                        decision = "keep"
                        reason = "ctrl day, misfire counted as keep: " + reason
                    elif laser_treatment == "ctrl" and model_label == "keep":
                        decision = "reject"
                        reason = "ctrl day, laser-locked ECG change (likely artefact) rejected: " + reason
                    if decision:
                        laser_decision_crop[s0:e0 + 1] = {"keep": 1, "misfire": 2}.get(decision, 0)
                    burst_rows.append({
                        "block": b + 1, "train": k + 1,
                        "onsetTraceS": t[0] + (heka_t[s0] - grin_on_s) / stretch,
                        "onsetHekaS": heka_t[s0], "durationS": (e0 - s0 + 1) * sample_sec,
                        "modelLabel": model_label, "decision": decision, "confidence": conf,
                        "needsReview": review, "reason": reason, "_start": s0, "_end": e0})
            dec = [r["decision"] for r in burst_rows]
            if not burst_model:
                print(f"Trains: {len(dec)} found, not classified (no ECG burst model)")
            else:
                print(f"Trains: {dec.count('keep')} keep, {dec.count('misfire')} misfire, "
                      f"{dec.count('reject')} reject ({sum(r['needsReview'] for r in burst_rows)} "
                      "flagged for review)")

            in_train = (bin_idx >= 0) & ~np.isnan(laser_decision_crop)
            for f in np.unique(bin_idx[in_train]):
                laser_decision_ds[f] = mode_smallest(laser_decision_crop[in_train & (bin_idx == f)])

            if SHOW_FIGURES:
                figures += plot_laser_blocks(burst_rows, n_blocks, ecg, hr_crop, laser_crop,
                                             sample_sec, n_crop, laser_treatment)

    run_ds = heka_ds[:, 2] / ((frame_end - bin_start) / stretch)    # encoder ticks per s
    laser_ds = heka_ds[:, 3]
    pupil_ds = heka_ds[:, out_titles.index("pupil diameter")]

    if SHOW_FIGURES and SHOW_HR_CHECK:
        import matplotlib.pyplot as plt
        fig = plt.figure("ECG R-peak detection", figsize=(12, 4))
        plt.plot(heka_t - grin_on_s, ecg_hp, "k", lw=0.5)
        plt.plot(r_t - grin_on_s, ecg_hp[r_idx], "r.", ms=6)
        if np.isfinite(hr_thresh):
            plt.axhline(hr_thresh, color="b", ls="--")
        plt.xlabel("Time from GRIN start (s)")
        plt.ylabel(f"ECG ({HR_METHOD} filtered)")
        figures.append(fig)

    # ---------------------------------------------------------- save
    trace_base = os.path.splitext(os.path.basename(trace_file))[0]
    if burst_rows:
        csv_path = os.path.join(folder, trace_base + "_laserTrains.csv")
        cols = ["block", "train", "onsetTraceS", "onsetHekaS", "durationS", "modelLabel",
                "decision", "confidence", "needsReview", "reason"]
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in burst_rows:
                w.writerow([r[c] for c in cols])
        print(f"Saved {csv_path}")
    if SAVE_ALIGNED:
        import scipy.io as sio
        obj = lambda v: np.array(list(v), dtype=object)               # noqa: E731 -> cell array
        burst_table = {c: (obj(r[c] for r in burst_rows) if c in ("modelLabel", "decision", "reason")
                           else np.array([r[c] for r in burst_rows], dtype=float))
                       for c in ["block", "train", "onsetTraceS", "onsetHekaS", "durationS",
                                 "modelLabel", "decision", "confidence", "needsReview", "reason"]}
        aligned_file = os.path.join(folder, trace_base + "_hekaAligned.mat")
        sio.savemat(aligned_file, {
            "hekaDS": heka_ds, "hekaDSTitles": obj(heka_ds_titles), "runDS": run_ds,
            "hrDS": hr_ds, "laserDS": laser_ds, "pupilDS": pupil_ds, "hrvDS": hrv_ds,
            "hrvMetrics": hrv_metrics or {"t": np.array([])}, "alpha1Whole": alpha1_whole,
            "hrMethod": HR_METHOD, "hrvWinUsed": float(hrv_win), "burstTable": burst_table,
            "laserDecisionDS": laser_decision_ds, "laserTreatment": laser_treatment,
            "decisionNames": obj(DECISION_NAMES), "decisionCodes": np.array(DECISION_CODES, float),
            "decisionColour": obj(np.array(c, float) for c in DECISION_COLOUR),
            "cellMapData": cells["cellMapData"], "t": t, "data": data,
            "traceNames": obj(trace_names), "binStart": bin_start, "stretch": stretch,
            "alignMethod": obj(ALIGN_METHOD), "rT": r_t, "pupilHekaT": heka["pupilHekaT"],
            "hekaFile": file_name, "traceFile": trace_file, "pupilFile": pupil_file,
            "madeBy": "A_Parent_Align_Heka_Pupil_Inscopix.py",
        }, do_compression=True, oned_as="column")
        print(f"Saved {aligned_file}")

    # ---------------------------------------------------------- viewer and figures
    if OPEN_CELL_VIEWER and "--no-viewer" not in sys.argv[1:]:
        viewer = find_cell_viewer()
        if viewer:
            subprocess.Popen([sys.executable, viewer, folder, "--no-merge-prompt"], cwd=os.path.dirname(viewer))
            print(f"Opened {os.path.basename(viewer)} on {folder}")
        else:
            print("isx_viewer.py not found (set CELL_VIEWER, or keep this script next to it "
                  "next to this repository); the results are in the saved files.")
    if SHOW_FIGURES:
        import matplotlib.pyplot as plt
        if plt.get_fignums():
            plt.show()
    return {"hekaDS": heka_ds, "hrDS": hr_ds, "runDS": run_ds, "laserDS": laser_ds,
            "pupilDS": pupil_ds, "laserDecisionDS": laser_decision_ds, "burstRows": burst_rows,
            "hrvDS": hrv_ds, "rT": r_t, "t": t, "stretch": stretch}


def plot_laser_blocks(rows, n_blocks, ecg, hr_crop, laser_crop, sample_sec, n_crop, treatment):
    """One figure per block: ECG and HR from TRAIN_WINDOW_SEC before the first train to
    TRAIN_WINDOW_SEC after the last, each train in its decision colour and labelled,
    laser pulses shaded; the same y axes for every block."""
    import matplotlib.pyplot as plt
    win = mround_int_local(TRAIN_WINDOW_SEC / sample_sec)
    traces, names = [ecg, hr_crop], ["ECG", "HR (bpm)"]
    win_idx = {}
    for b in range(1, n_blocks + 1):
        br = [r for r in rows if r["block"] == b]
        win_idx[b] = np.arange(max(0, min(r["_start"] for r in br) - win),
                               min(n_crop - 1, max(r["_end"] for r in br) + win) + 1)
    allw = np.unique(np.concatenate(list(win_idx.values())))
    lims = []
    for tr in traces:
        v = tr[allw]
        lo, hi = (np.nanmin(v), np.nanmax(v)) if np.isfinite(v).any() else (-1, 1)
        lims.append((lo - 1, hi + 1) if hi == lo else (lo, hi))
    colour = dict(zip(DECISION_NAMES, DECISION_COLOUR))
    figs = []
    for b in range(1, n_blocks + 1):
        br = [r for r in rows if r["block"] == b]
        w = win_idx[b]
        start = min(r["_start"] for r in br)
        wt = (w - start) * sample_sec
        fig, axs = plt.subplots(2, 1, figsize=(14, 4), sharex=True, num=f"Laser block {b} ({treatment})")
        fig.suptitle(f"Block {b} ({treatment}): keep green, misfire orange, reject red; "
                     f"{TRAIN_WINDOW_SEC:g} s either side", fontsize=10)
        on = laser_crop[w] > 0
        e = np.diff(np.r_[0, on.astype(int), 0])
        for ax, tr, name, lim in zip(axs, traces, names, lims):
            for s0, e0 in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1) - 1):
                ax.axvspan(wt[s0], wt[e0], color=(0.3, 0.6, 1), alpha=0.25, lw=0)
            ax.plot(wt, tr[w], "-", color=(0.45, 0.45, 0.45), lw=0.6)
            for r in br:
                m = (w >= r["_start"]) & (w <= r["_end"])
                col = colour.get(r["decision"], (0.2, 0.2, 0.2))
                ax.plot(wt, np.where(m, tr[w], np.nan), "-", color=col, lw=1.2)
                if ax is axs[0]:
                    ax.text(wt[m].mean(), lim[1], f"T{r['train']} {r['decision'] or 'unclassified'}",
                            color=col, fontsize=8, fontweight="bold", ha="center", va="bottom",
                            clip_on=False)
            ax.set_xlim(wt[0], wt[-1])
            ax.set_ylim(*lim)
            ax.set_ylabel(name, fontsize=8)
            ax.tick_params(labelsize=8)
        axs[-1].set_xlabel("Time from first train (s)")
        fig.tight_layout()
        figs.append(fig)
    return figs


def mround_int_local(x):
    from matlab_compat import mround_int
    return mround_int(x)


if __name__ == "__main__":
    main()
