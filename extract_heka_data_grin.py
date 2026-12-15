"""
Extract_HekaData_GRIN.m in Python: load the HEKA export (*L.mat), join the sweeps into
one continuous record (time in ms), binarise the digital channels, turn the run channel
into edge events, drop the photometry channels and crop to the period where both the
GRIN and camera sync signals are high.

Columns of extractedMatGRIN / extractedMatGRINcrop:
    0 time (ms)  1 ECG  2 run (edge events)  3 Laser  4 piezo  5 GRIN synch  6 Cam Synch
"""
import os

import numpy as np

N_CHANNELS = 9            # channels per sweep in the HEKA export
SAMPLE_INTERVAL_MS = 2.5  # expected sample interval (tells s from ms timestamps)
RAW_TITLES = ["time", "ECG", "run", "Laser", "phot1 Raw", "phot2 Raw", "piezo",
              "GRIN synch", "Cam Synch"]
COL = {name: i for i, name in enumerate(RAW_TITLES)}
KEEP = [COL["time"], COL["ECG"], COL["run"], COL["Laser"], COL["piezo"],
        COL["GRIN synch"], COL["Cam Synch"]]
OUT_TITLES = [RAW_TITLES[c] for c in KEEP]
OUT_GRIN = KEEP.index(COL["GRIN synch"])
OUT_CAM = KEEP.index(COL["Cam Synch"])


def find_heka_file(folder):
    names = [f for f in sorted(os.listdir(folder)) if f.endswith("L.mat") and not f.startswith("._")]
    if not names:
        raise FileNotFoundError(f"No HEKA export (*L.mat) found in:\n  {folder}")
    if len(names) > 1:
        raise RuntimeError(f"Found {len(names)} HEKA exports (*L.mat) in:\n  {folder}\n"
                           "Keep only one of:\n  " + "\n  ".join(names))
    return os.path.join(folder, names[0])


def _load_sweeps(path):
    """The export's variables in file order (one array per channel per sweep)."""
    import scipy.io as sio
    try:
        m = sio.loadmat(path)
    except NotImplementedError:                       # -v7.3 (HDF5)
        import h5py
        with h5py.File(path, "r") as f:
            return [np.asarray(f[k]).T for k in f.keys() if not k.startswith("#")]
    return [np.atleast_2d(v) for k, v in m.items() if not k.startswith("__")]


def sync_on_off(trace, name):
    """First sample of the first rising edge and last high sample before the last
    falling edge (0-based)."""
    steps = np.diff(trace)
    rise = np.flatnonzero(steps == 1)
    fall = np.flatnonzero(steps == -1)
    if rise.size == 0 or fall.size == 0:
        raise RuntimeError(f"{name} has no complete rise and fall")
    return int(rise[0] + 1), int(fall[-1])


def extract_heka_data_grin(path, cut_front=0, limit_length=0, plot=True, verbose=True):
    file_name = os.path.basename(path)
    if verbose:
        print(f"Processing file 1: {file_name}")
    sweeps = _load_sweeps(path)
    if sweeps[-1].shape[0] != sweeps[0].shape[0]:
        sweeps = sweeps[:-N_CHANNELS]                 # incomplete last sweep

    time_cols = [s[:, 0].astype(float) for s in sweeps[0::N_CHANNELS]]
    native_dt = float(np.median(np.diff(time_cols[0])))
    if abs(native_dt * 1000 - SAMPLE_INTERVAL_MS) <= 0.1 * SAMPLE_INTERVAL_MS:
        to_ms = 1000.0
        if verbose:
            print(f"  HEKA timestamps are in s ({native_dt:.4g} s per sample); converted to ms")
    elif abs(native_dt - SAMPLE_INTERVAL_MS) <= 0.1 * SAMPLE_INTERVAL_MS:
        to_ms = 1.0
        if verbose:
            print(f"  HEKA timestamps are in ms ({native_dt:.4g} ms per sample)")
    else:
        raise RuntimeError(f"{file_name}: timestamps are {native_dt:.4g} apart, which is neither "
                           f"{SAMPLE_INTERVAL_MS:g} ms nor {SAMPLE_INTERVAL_MS / 1000:g} s.")
    for k in range(1, len(time_cols)):
        time_cols[k] = time_cols[k] - time_cols[k][0] + time_cols[k - 1][-1] + native_dt
    time_ms = np.concatenate(time_cols) * to_ms
    channels = [np.concatenate([s[:, 1:] for s in sweeps[ch::N_CHANNELS]]) for ch in range(N_CHANNELS)]
    master = np.column_stack([time_ms] + channels)

    if limit_length:
        master = master[:limit_length]
    if "absLevelCheck" in file_name or cut_front:
        print("Cutting first section")
        master = master[cut_front or 5000:]
    time_vec = master[:, 0]

    processed = master[:, :len(RAW_TITLES)].copy()
    digital = [COL["run"], COL["Laser"], COL["GRIN synch"], COL["Cam Synch"]]
    raw_dig = master[:, digital]
    thresh = (raw_dig.max(0) - raw_dig.min(0)) / 2     # half the range (as in MATLAB)
    processed[:, digital] = (raw_dig > thresh).astype(float)
    processed[:, COL["run"]] = np.r_[np.abs(np.diff(processed[:, COL["run"]])), np.nan]
    full = processed[:, KEEP]

    grin_rise, grin_fall = sync_on_off(full[:, OUT_GRIN], "GRIN synch")
    cam_rise, cam_fall = sync_on_off(full[:, OUT_CAM], "Cam Synch")
    crop_start, crop_end = max(grin_rise, cam_rise), min(grin_fall, cam_fall)
    if crop_start >= crop_end:
        raise RuntimeError(f"GRIN and camera sync signals do not overlap in {file_name}")
    if verbose:
        print(f"  Crop: samples {crop_start + 1} to {crop_end + 1} ({crop_end - crop_start + 1} samples)")
    crop = full[crop_start:crop_end + 1]

    if plot:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(N_CHANNELS, 1, figsize=(4, 7), sharex=True, num="HEKA raw channels")
        for ch in range(N_CHANNELS):
            axs[ch].plot(time_vec, master[:, ch + 1], "-k", lw=0.5)
        axs[-1].set_xlabel("Time (ms)")
        cols = [c for c in range(full.shape[1]) if c != 0]
        fig2, axs2 = plt.subplots(len(cols), 1, sharex=True, num="HEKA crop")
        for a, c in zip(axs2, cols):
            a.plot(time_vec, full[:, c], "-k", lw=0.5)
            a.plot(crop[:, 0], crop[:, c], "-b", lw=0.5)
            a.set_ylabel(OUT_TITLES[c], fontsize=7)
        axs2[-1].set_xlabel("Time (ms)")

    return {"extractedMatGRIN": full, "extractedMatGRINcrop": crop, "outTitles": list(OUT_TITLES),
            "grinRise": grin_rise, "grinFall": grin_fall, "camRise": cam_rise,
            "camFall": cam_fall, "cropStart": crop_start, "cropEnd": crop_end,
            "fileName": file_name}


def align_pupil_to_heka(heka, pupil_diameter, verbose=True):
    """alignPupilToHeka.m: every HEKA sample takes the diameter of the video frame it
    falls in (frames spread evenly over the camera sync high period). Adds the column
    'pupil diameter' to extractedMatGRIN and extractedMatGRINcrop."""
    full = heka["extractedMatGRIN"]
    if "pupil diameter" in heka["outTitles"]:
        raise RuntimeError("extractedMatGRIN already has a pupil column.")
    ms = full[:, 0]
    dt = float(np.median(np.diff(ms)))
    cam_on = ms[heka["camRise"]]
    cam_off = ms[heka["camFall"]] + dt
    d = np.asarray(pupil_diameter, float).ravel()
    n = d.size
    period = (cam_off - cam_on) / n
    pupil_t = cam_on + (np.arange(1, n + 1) - 0.5) * period
    idx = np.floor((ms - cam_on) / period).astype(int)                # 0-based frame
    inside = (idx >= 0) & (idx < n)
    col = np.full(ms.size, np.nan)
    col[inside] = d[idx[inside]]
    heka["extractedMatGRIN"] = np.column_stack([full, col])
    heka["extractedMatGRINcrop"] = heka["extractedMatGRIN"][heka["cropStart"]:heka["cropEnd"] + 1]
    heka["outTitles"].append("pupil diameter")
    heka["pupilHekaT"] = pupil_t
    heka["pupilPeriodMs"] = period
    cam = full[heka["camRise"]:heka["camFall"] + 1, OUT_CAM]
    pulses = int(np.sum(np.diff(cam) == 1)) + 1
    if verbose:
        print(f"Pupil: {n} video frames over {(cam_off - cam_on) / 1000:.2f} s of camera sync -> "
              f"{1000 / period:.2f} Hz ({pulses} camera sync pulses)")
    return heka
