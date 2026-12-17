# OptoCardioInscopixCellFinderPYTHON: Inscopix batch processing (Python)

Processes raw Inscopix `.isxd` movies with the steps of Inscopix Data Processing (IDPS)
1.9.x, for any number of files:

preprocess → spatial filter → motion correction (mean-image reference) → crop
to the valid area → DF/F → PCA-ICA or CNMFe → event detection → auto
accept/reject → export.

The exports are named so that [OptoCardioInscopixAnalysisExtractCellsAndHeartRateMATLAB](https://github.com/BurdakovNeuroBiolLab/OptoCardioInscopixAnalysisExtractCellsAndHeartRateMATLAB)
(`A_Parent_Align_Heka_Pupil_Inscopix` / `plot_cellmap_and_traces`) finds them:
copy them into the recording folder next to the HEKA and pupil files. The same
alignment in Python, `A_Parent_Align_Heka_Pupil_Inscopix.py`, is in this
repository (see "Alignment with HEKA and pupil (Python)" below).

## Files

All files are in this folder and must stay together.

| File | Contents |
|---|---|
| `isx_batch_gui.py` | GUI: select `.isxd` files, set parameters, batch process |
| `isx_batch_process.py` | Batch pipeline (command line), IDPS 1.9.x steps |
| `isx_cnmfe_dff.py` | CNMFe only, on existing DF/F `.isxd` movies, with the same exports |
| `track_cells_across_days.py` | Tracks each mouse's CNMFe cells across days (IDPS longitudinal registration) and plots them side by side |
| `plot_tracked_laser_responses.py` | Laser-train responses (keep / misfire) of the tracked cells, with heart rate, pupil and running |
| `plot_pooled_laser_responses.py` | The same responses pooled over every session and mouse, with the whole-field signal and the ON / OFF split |
| `plot_continuous_laser.py` | ECG and heart rate through long continuous laser trains, from the HEKA file alone |
| `classify_pulses.py` | Every individual laser pulse scored keep / misfire / reject |
| `isxd_numpy.py` | Reads/writes `.isxd` and re-implements the IDPS steps in NumPy/SciPy |
| `isx_viewer.py` | Viewer for processed results: cell map (or field of view) and traces |
| `cell_quality.py` | Cell likelihood score and duplicate-ROI rejection (viewer and pipeline) |
| `A_Parent_Align_Heka_Pupil_Inscopix.py` | Alignment of the HEKA (ECG, running, laser) and pupil data to the cell traces: Python version of the MATLAB parent script |
| `pupil_circle_fit.py` | `pupilCircleFit.m` |
| `cell_traces.py` | Reading the cell traces, props and cell map (as `plot_cellmap_and_traces.m`) |
| `extract_heka_data_grin.py` | `Extract_HekaData_GRIN.m` and `alignPupilToHeka.m` |
| `heart_rate.py` | R-peak detection (`nikMattia`, `claude`), `continuous_hrv_mouse`, `dfa_alpha1_local`, `flag_bad_ibi` |
| `ecg_burst_model.py` | `extractBurstFeatures`, `decideBurstLabel`, `classifyECGBursts` and the forest from `ECGBurstModel_python.mat` |
| `export_burst_model_python.py` | Writes `ECGBurstModel_python.mat` from the MATLAB `ECGBurstModel.mat` without MATLAB (needs mat-io) |
| `ECGBurstModel_python.mat` | The ECG burst model's 500 trees as plain arrays, used for the laser keep / misfire / reject labels |
| `matlab_compat.py` | MATLAB behaviour the alignment relies on (round, moving windows, prctile, findpeaks, bandpass, ...) |

## Outputs

| Output | Contents |
|---|---|
| `<name>_celltrace.csv` | Cell traces (IDPS format: names row, status row, time + one column per cell) |
| `<name>_celltrace-props.csv` | Cell props (Name, Status, ColorR/G/B, CentroidX/Y, NumComponents, Size) |
| `<name>_cellmap.tif` | Cell map with the ROI outlines in white |
| `<name>_cellmap-fov.tif` | The same outlines on the standard-deviation projection of the movie (whole field of view) |
| `<name>_cellimage_C00.tif` … | One image per cell |
| `<name>_events.csv` | Detected events |

`<name>` is the movie's file name (independent mode) or the series name.

Defaults are the IDPS defaults, except spatial downsampling (2) and the
CNMFe seed settings: cell diameter 11 and minimum peak-to-noise ratio 5
(IDPS: 7 and 10). These were tuned on nVista3 test recordings at spatial
downsampling 2, where the IDPS defaults found no cells; use 6 for a stricter
cell set, and scale the diameter with the downsampling factor (about 22 at 1).

**GUI**

```
python isx_batch_gui.py
```

In Spyder, open `isx_batch_gui.py` (or `isx_viewer.py`) and press Run (F5):
started from Spyder's console or Jupyter, the window opens as its own process,
so no "Execute in an external system terminal" setting is needed and the
console stays free. If the window cannot start, the error is printed in the
console.

Add files or folders, choose an output folder, set any parameter (every IDPS
1.9.x parameter has a field with an explanation) and press Run. Settings can be
saved/loaded as JSON; each run also saves its parameters as
`params_<date-time>.json` in the output folder. Cancel stops at once; the
interrupted step is redone on the next run.

**Rerunning with changed settings** only redoes what changed. Each output
folder keeps `<name>_steps.json`, recording which settings and earlier results
produced each step's output. A step runs again when its own settings changed,
an earlier step was redone, or its output is missing; otherwise the existing
output is reused. For example, a new number of ICs or cell diameter reruns
cell identification, event detection, accept/reject and export only; a new
spatial downsampling reruns everything. Unticked steps reuse their existing
output (the log warns if it was made with other settings). "Overwrite" redoes
every ticked step.

**Viewing results**

"View results…" in the GUI (or `python isx_viewer.py <folder>`) opens every
`*_celltrace.csv` found in the folder and its subfolders, with its props and
cell map; IDPS exports work too. The "Result" menu lists the CNMFe results
(`cnmfe` in the name, e.g. from `isx_cnmfe_dff.py`) first, then the rest, each
newest first, and opens the first one (`PREFER_PATTERN` in `isx_viewer.py`, as
`preferPattern` in the MATLAB scripts); results made with the NumPy backend's
old PCA-ICA (before traces were the IC time courses) are flagged in red.

- Left: the cell map with all ROI outlines in yellow. Click anywhere inside an
  ROI to select or deselect it; mouse wheel zooms around the cursor, dragging pans, and
  +/−/Fit above the map do the same. "Show unselected ROIs" off leaves only
  the selected outlines. "Image: Cell map / FOV" switches the picture behind
  the outlines between the cell map and the field of view
  (`<name>_cellmap-fov.tif` from `isx_cnmfe_dff.py`; FOV is greyed out when
  there is none).
- Right: the traces, most likely cell first, 10 at a time (scroll for more),
  each with a check box that selects the cell: its trace and outline get their
  own colour (several cells at once). "Select all" above the check boxes
  selects every cell listed (untick it, or "Clear selection", to clear).
- Right, below the traces: pupil, running, heart rate and laser on the same
  time axis, laser trains shaded keep (green) / misfire (orange) / reject
  (red), as in the MATLAB cell selector. They come from
  `<name>_celltrace_hekaAligned.mat`, written next to the traces by
  `A_Parent_Align_Heka_Pupil_Inscopix.py` (this repository) or the `.m` in
  [OptoCardioInscopixAnalysisExtractCellsAndHeartRateMATLAB](https://github.com/BurdakovNeuroBiolLab/OptoCardioInscopixAnalysisExtractCellsAndHeartRateMATLAB),
  and need SciPy. Without that file a one-line hint is shown instead.
- Merge with pupil and heart rate: when the viewer opens a folder that holds
  the HEKA export (`*L.mat`) and the pupil file (`*zoompup*.csv`), it asks
  whether to add the merge (or redo it, if `_hekaAligned.mat` already
  exists). Yes runs `A_Parent_Align_Heka_Pupil_Inscopix.py` on that folder and
  reloads the panels when it has saved. The script is the one in this folder
  (or `ALIGN_SCRIPT` in `isx_viewer.py`) and needs SciPy and matplotlib.
  "Merge pupil / HR…" asks again at any time;
  `--no-merge-prompt` (or `ASK_MERGE = False`) skips the question at the start.
- "Hide rejected cells" hides rejected traces and outlines, except cells you
  selected. "Reject duplicates" (on by default) rejects duplicate ROIs, marked
  "dup" (see below).
- "Save cellTraceECGPupilRunning…" (needs the pupil / HR merge) writes
  `<name>_cellTraceECGPupilRunning.mat` (and the full matrix as `.csv`) for the
  selected cells, on the trace frames:
  - `cellTraceECGPupilRunning`: frames × columns over the whole recording:
    time, each selected cell, HR, RMSSD, pupil, running, laser, laser decision
    (names in `cellTraceECGPupilRunningColumns`).
  - `cellTraceECGPupilRunningKEEP`, `…MISFIRE`, `…REJECT`: a window around
    every laser train with that decision, frames × the same columns × trains
    (column 1 = s from train onset, also in `eventTimeS`); from `EVENT_PRE_S`
    (5 s) before the train starts to `EVENT_POST_S` (5 s) after the longest
    train of the recording ends. `…KEEPTrains` etc. give each train's block,
    number, onset, duration and confidence.
  - `exptInfo`: from the experiment folder the recording is in, e.g.
    `Expt4_Opto_15Hz_intermittent_5min_Anaethesia/<day>/<mouse>/`: experiment,
    number, condition, laser frequency, intermittent / continuous, stimulation
    duration (s), anaesthesia, the sub-folders (day / mouse) and the mouse ID.
- "Save traces…" writes the trace matrix of all cells with the selection:
  CSV (header rows: cell names, software status, software rejected 1/0,
  rejection reason, likelihood rank, user selected 1/0, selection colour; then
  time + one column per cell) or, with
  SciPy installed, a MATLAB `.mat` file (`t`, `traces`, `cellNames`,
  `softwareStatus`, `softwareRejected`, `rejectReason`, `likelihoodRank`,
  `likelihoodScore`, `userSelected`, `selectionColour`, `centroidX`, `centroidY`). The default name,
  `<name>_celltrace-selection.csv`, does not clash with the `*celltrace.csv`
  the MATLAB scripts look for.

**Matching IDPS 1.9** (NumPy backend). The default parameters (`Params` in
`isx_batch_process.py`, also used by the GUI and CLI) reproduce the lab's IDPS
processing: on m945, m949 and m954, 19-33 components per recording match an
IDPS cell (trace r > 0.5, centroid within 10 px), and almost none lie on the
lens border. Defaults that differ from the IDPS GUI defaults are marked there.

- "Fix defective pixels" is a 3×3 median filter over every pixel, as in IDPS
  (the PP movie equals IDPS's exactly).
- "Subtract global minimum" adds one constant (the input movie's mean
  intensity) to the band-passed movie instead of shifting its minimum to 0.
  IDPS output also keeps a large baseline (about 1155 on nVista data); with a
  baseline near 0, dF/F divides by a small, uneven F0 and PCA-ICA finds dim
  lens-edge pixels instead of cells.
- Spatial-filter cutoffs are entered as in IDPS (for the full-resolution
  movie). Internally they are multiplied by 2 × the spatial downsample factor,
  which reproduces IDPS's filtered movie (r ≈ 0.96 on nVista data). Before this,
  0.005 at downsampling 2 left the vignetting in and the lens border dominated.
  Motion-correction band-pass cutoffs are used as given.

**DF/F baseline floor**: F0 is kept at or above 20% of its median
(`DFF_F0_FLOOR_FRAC` in `isxd_numpy.py`) so pixels with a baseline near 0 do
not dominate; the log reports how many pixels this affects.

**Cell likelihood and duplicate ROIs** (`cell_quality.py`)

Each ROI gets a score: log(1 + SNR) of its trace (slow drift removed; SNR =
99.9th percentile minus median, over the frame-to-frame noise), minus 0.5 per
extra component, minus 0.5 × |log(Size / median Size)|, plus 1 if accepted or
minus 3 if rejected. Two ROIs whose centroids are closer than 0.25 × the
average cell diameter (mean props Size) are the same cell unless their traces
correlate less than 0.5 (substantially different firing): the higher-scoring
one is kept, the other rejected as "duplicate of Cxx". The pipeline applies
this to the exported `*_celltrace-props.csv` (Status, new RejectReason column)
and the status row of `*_celltrace.csv`, so the MATLAB scripts see it; the
distance fraction and correlation are in the GUI's Accept/reject section.

**Command line**

```
python isx_batch_process.py data/*.isxd -o processed
python isx_batch_process.py seg1.isxd seg2.isxd -o out --mode series
python isx_batch_process.py data/ -o out --config params.json
python isx_batch_process.py --help
```

**Several files**

- `independent` (default): each file is its own session, in its own output folder.
- `series`: the files are segments of one recording (same field of view); they
  share the motion-correction reference, F0, the cell set and accept/reject
  decisions, and export to one CSV with real time gaps.

**Backends**

- `isx`: the Python API shipped with IDPS 1.9.x. Results identical to IDPS.
  Run the GUI from that environment, or set its "Python" field to that
  environment's interpreter.
- `numpy`: no Inscopix software needed (`pip install numpy scipy tifffile`).
  Reads the binary `.isxd` format directly and re-implements the steps, so
  results are close to, but not identical with, IDPS. No CNMFe; event sets
  are written in this code's own format (use the CSV export).
- `auto` (default): `isx` if installed, otherwise `numpy`.

**CNMFe on existing DF/F movies** (`isx_cnmfe_dff.py`)

For movies already processed up to DF/F (e.g. `<rec>_video-PP-BP-MC-DFF.isxd`
from IDPS), this runs only cell finding: 2×2 spatial binning, CNMFe, event
detection, auto accept/reject, and the same exports as the pipeline, with
`cnmfe` in every name (`<name>_cnmfe_celltrace.csv`,
`<name>_cnmfe_celltrace-props.csv`, `<name>_cnmfe_cellmap.tif`, plus the cell
set `<name>-CNMFE.isxd` and events `<name>-CNMFE-ED.isxd`; duplicate ROIs
rejected), written next to each movie unless `-o` is given. The MATLAB scripts
still find them, since they match on the endings.
`<name>` is the movie's file name with the mouse ID in front: the `m` + digits
that occurs most often in the names of the other files in the movie's folder
(e.g. `m946` from `2026-12-03-m946_Baseline_t45L.mat`), giving
`m946_2026-12-03-14-18-21_video-PP-BP-MC-DFF_cnmfe_cellmap-fov.tif`. Nothing is
added if the movie name already contains a mouse ID (`m945_2026-…`) or no single
ID is found (a warning says so). An ID that differs from the folder name is
flagged in the log and the settings form (`[files say m950]`). Exports saved
earlier without the ID are renamed when the movie is run, so each folder keeps
one set. A folder argument takes the `*.isxd` files
with `DFF` in the name from the folder itself and from every mouse subfolder
(name `m` + digits, e.g. `m945`) at any depth, so a whole experiment can be
run at once:

```
experiment/
    day 1/  m943/ <rec>-DFF.isxd   -> exports in experiment/day 1/m943/
            m945/ <rec>-DFF.isxd
    day 2/  m945/ <rec>-DFF.isxd
```

The folder can be a single mouse folder, a day folder, an experiment folder
holding several days, or any level above. Mouse folders without a DFF movie are
reported in the console, in the settings form and in the final message box, and
skipped; the other movies still run. `-PCA-ICA.isxd` cell sets are not taken as
movies. Other subfolders are ignored (`--recursive` searches all of them,
`--mouse-pattern` changes the folder-name rule). `--dry-run` lists the movies and output folders without running. With
`-o`, the day/mouse subfolders are recreated under that folder. Movies that
already have exports are skipped unless `--overwrite`, so an interrupted run
can be restarted; a movie that fails is reported in the summary at the end and
the others still run. The CNMFe settings are the `Params` defaults (cell diameter 11,
min corr 0.8, min PNR 5 at binning 2); `--min-pnr 6` gives a stricter cell set.
The settings used are saved as `<name>_cnmfe-params.json`. Needs the IDPS
1.9.x `isx` API; if it is not installed in the environment, the script loads
it from the default IDPS install folder. A 28-minute nVista3 recording took
about 30 minutes on the lab PC (32 cores).

Settings at the top of the script (edit and save before running):

- `REQUIRE_IN_NAME` (`"PP-BP-MC-DFF"`): CNMFe only runs on movies whose file
  name contains this, so it is never run on a raw or half-processed movie.
  Others are reported and skipped. `""` allows any DF/F movie.
- `ED_THRESHOLD` (3), `ED_TAU` (0.2 s): event detection. A transient counts as
  an event above `ED_THRESHOLD` median absolute deviations of its trace.
- `AUTO_ACCEPT_REJECT`, `NUM_COMPONENTS` (1), `MIN_CELL_SIZE` (0),
  `MIN_SNR` (2.75): a cell is accepted only if its ROI is one piece, it is
  larger than the minimum size and its SNR is above `MIN_SNR`. Otherwise its
  status is `rejected`; it stays in the exports, and
  `plot_cellmap_and_traces.m` draws it grey with no trace. Set a test to `None`
  to drop it, or `AUTO_ACCEPT_REJECT = False` to skip the step.

  IDPS computes SNR as the median amplitude of the detected events divided by
  the MAD of the trace, so it depends on `ED_THRESHOLD`, and the two settings
  have to be chosen together. With `ED_THRESHOLD = 5` every event is at least
  5 MAD by construction, so `MIN_SNR = 3` only asks whether the cell has any
  event at all, and a cell whose transients never reach 5 MAD is rejected
  however clean its trace looks. With `ED_THRESHOLD = 3` the test is a real one
  about transient size and the cutoff belongs just below 3. On the test data
  (397 cells, 18 recordings) threshold 5 with SNR > 3 accepts 163, threshold 3
  with SNR > 3 accepts 127, and threshold 3 with SNR > 2.75 accepts 227;
  below about 2.5 it accepts nearly every cell that has an event.
  `isx_batch_process.py` (the full pipeline) has the same defaults, so
  `--ed-threshold 3` and `--min-snr 2.75` need not be given.
- `CELLMAP_BACKGROUND` (`"standard_deviation"`): two cell maps are saved,
  `<name>_cnmfe_cellmap.tif` (the cells only, black elsewhere) and
  `<name>_cnmfe_cellmap-fov.tif` (the same outlines on this projection of the
  movie, so the whole field of view shows); `"max"` or `"mean"` give other
  projections, `None` saves only the cells-only map.

`isx_batch_process.py` likewise saves `<name>_cellmap.tif` and
`<name>_cellmap-fov.tif` (standard-deviation projection of the movie it found
the cells in). `plot_cellmap_and_traces.m` shows the `-fov` map when there is
one; set `showFieldOfView = false` at its top (or in a parent script) for the
cells-only map.

Started without a folder (Spyder Run/F5, or `python isx_cnmfe_dff.py`), it
opens a folder-selection dialog, then a form listing the movies it found with
every run setting editable (binning, cell diameter, min corr, min PNR, merge
threshold, threads, the auto accept/reject tests, duplicate rejection, the
field-of-view map and overwrite); Run starts with those values, Cancel stops; progress is printed in the console and a message box reports the
result per movie at the end.

```
python isx_cnmfe_dff.py
python isx_cnmfe_dff.py "D:/experiment" --dry-run
python isx_cnmfe_dff.py "D:/experiment"
python isx_cnmfe_dff.py testData
python isx_cnmfe_dff.py rec1-DFF.isxd rec2-DFF.isxd -o cnmfe_out --min-pnr 6
python isx_cnmfe_dff.py --help
```

**Tracking cells across days** (`track_cells_across_days.py`)

Matches each mouse's CNMFe cells between recording days, using the outputs of
`isx_cnmfe_dff.py` (`-CNMFE.isxd` cell set, props, traces and cell map). Pick
any folder: every cell set below it is grouped by mouse and day, so one run
covers a whole experiment (`experiment > day > mouse`, e.g. `Expt1/d10/m946`,
`day 1/m946`) or one mouse (`m946/d10`, `m946/d11`). The mouse is the `mXXX` in
the file names, else the mouse folder name; the day is the nearest folder named
like `d10`, `day1` or `day 1`, else the mouse folder's parent. Days are ordered
by number.

The IDPS longitudinal registration aligns every day's field of view to the
first day and matches accepted cells (duplicate rejections from the props CSV
included) whose footprints correlate by at least 0.5. For each mouse with two
or more days it writes, into the chosen folder (or `-o`):

| File | Contents |
|---|---|
| `<mouse>_tracked_cells.png` | One column per day: field of view with the tracked cells in colour (same colour and number on every day) and the other accepted cells dashed; below, one row per tracked cell with its trace on each day |
| `<mouse>_tracked_cells.csv` | Each tracked cell's name on each day, lowest footprint correlation (NCC), largest centroid distance, weak flag |
| `<mouse>_registration-idps.csv` | The IDPS match table |
| `<mouse>_registration-transform.csv` | Affine transform from the first day to each day |

Matches with NCC below 0.7 are marked `?` (weak). Traces of different days are
separate sessions and are not expected to look alike; only the footprints
decide a match. The settings (`MIN_CORRELATION`, `WEAK_NCC`, `MIN_DAYS`,
`DAY_PATTERN`) are at the top of the script; `--min-days 3` plots only cells
found on at least 3 days, `--mouse m946` runs one mouse. Started without a
folder, it opens a folder dialog.

Registration (`METHOD`, `--method`): `auto` (default) aligns each later day to
the first in five ways (a cell search, none, a field-of-view shift, a
field-of-view shift + rotation, and the IDPS transform). The cell search tries
shifts up to `MAX_SHIFT` (30 px), rotations up to `MAX_ROTATION` (5 deg) and a
stretch / squeeze in x and y up to `MAX_STRETCH` (5%) for the most overlapping
footprints (a stretch is only used when it adds real overlap). Of the five
it keeps the one under which the footprints match best, then pairs cells one
to one (footprint correlation >= 0.5, within
`MAX_DISTANCE` px). Neither image alone is always right: the tissue can move
against the lens edge between sessions (the field of view then misleads), and
with few cells the IDPS alignment can fail. `<mouse>_fov-alignment.png` shows
the alignment used. `fov` and `idps` use one method only.

Align by hand with `--manual` (or `MANUAL_ALIGN = True`; started from the
dialog, it asks): for every later day a window shows the first day (magenta)
over that day (green) as field of view, cell footprints or both. Shift and
rotate (and stretch) with the boxes, the arrow keys (1 px, Shift 0.25 px)
and `,` / `.` (0.1 deg, Shift 1 deg), or start from one of the automatic
alignments; the
number of cells that pair up updates as you go. Accepted alignments are saved
in `<mouse>_alignment-manual.csv` and reused on later runs (`--manual` opens
the window again, `--ignore-manual` ignores the file).

Cells that sit on top of each other (`MIN_SEPARATION`, `--min-separation`):
the median cell diameter is taken over every cell of every day of that mouse
(the props `Size`), and within each day any cell whose footprint centre is
closer than `MIN_SEPARATION` x that median (0.25, so about 2.2 px at binning 2)
to a better cell is left out of the tracking. "Better" is `cell_quality.py`'s
score: log(1 + trace SNR), minus penalties for an ROI in several pieces and for
an unusual size, plus the accept / reject decision. The log and the figure
titles say how many were dropped. This is the rule `isx_cnmfe_dff.py` already
applies to its exports, but over all days at once and over rejected cells too,
so it usually finds only a few more; raise it to about 0.5 to merge ROIs that
merely overlap.

`--include-rejected` (or `INCLUDE_REJECTED = True`) registers and tracks the
rejected cells too; they are drawn dashed and marked "(rejected)", and
`<mouse>_tracked_cells.csv` gives each cell's status on each day. When a
recording has been merged with HEKA and pupil
(`A_Parent_Align_Heka_Pupil_Inscopix.py`, `<traces>_hekaAligned.mat`), its
column ends with the heart rate (with the method of the merge, e.g.
nikMattia) and the laser trains, each shaded keep (green), misfire (orange) or
reject (red).

```
python track_cells_across_days.py
python track_cells_across_days.py testData/m946
python track_cells_across_days.py testData --include-rejected --manual
python track_cells_across_days.py "P:/.../Expt1_Opto_15Hz_intermittent_30s" --mouse m946 --min-days 3
```

**Laser-train responses of the tracked cells** (`plot_tracked_laser_responses.py`)

After tracking, one figure per mouse covering every day that has a
`_hekaAligned.mat` with laser trains. Each day gets one column per decision it
has trains for (misfire, then keep), so a day with no keep train takes a single
column instead of an empty pair, and a mouse with no keep train anywhere shows
misfire only. Each column is a window of 1000 ms before to 1000 ms after the
500 ms train. The cells are the tracked ones, so they are those matched on at
least `MIN_DAYS` days:

* **A** the field of view of each day (spanning that day's columns), its own
  ROIs solid and dashed in the same colour the first day's ROIs moved into that
  day's frame with the saved alignment (on the first day's own panel, the
  second day's), labelled with the tracked cell number and `r` when that cell
  was rejected on that day;
* **B** a heatmap, one row per tracked cell (accepted first, then rejected,
  then the cells not found on that day as a blank row marked `-`), of its
  average response to that column's trains, baseline subtracted;
* **C** the average over the cells accepted on that day and, in the row below,
  over the rejected ones; each panel also draws its own cells thin in the ROI
  colours behind the mean;
* **D** heart rate, pupil and running, every train thin and the average thick.

The heart rate is `60 / interval` from the R peaks, not `hrDS` of the merge:
`hrDS` averages over a 3 s window (nikMattia), and because trains repeat every
2 s that window turns the pacing during a keep train into an apparent dip of
about 20 bpm.

Needs `<mouse>_tracked_cells.csv` and `<mouse>_registration-transform.csv` from
`track_cells_across_days.py`, and the HEKA / pupil merge in each recording
folder.

```
python plot_tracked_laser_responses.py testData --mouse m949 --tracking testData/tracking_auto
```

**All mice and sessions in one figure** (`plot_pooled_laser_responses.py`)

Three columns of cells over the same window: misfire trains, keep trains, and
running events. Where the DF/F movies are next to the exports, a second figure,
`pooled_whole_field.png`, gives the whole-field signal in the same three
columns.

* **A** a heatmap with one row per cell and session, mouse by mouse from the
  top and day by day within a mouse (a thick line between mice, a thin one
  between days, a blank block where that session has no event of that kind);
* **B** the mean of the ON, the no-change and the OFF cells, each with SEM,
  every cell thin behind them;
* **C** heart rate, pupil and running: each session's own average thin and the
  average over sessions thick, so a session with many trains does not outweigh
  the others.

A running event is running rising above `RUN_THRESHOLD` (2 a.u.) after at least
`RUN_QUIET_S` (2 s) below it. They are taken only from stretches of the
recording with no laser train within `LASER_PAD_S` (5 s) of the quiet period or
of the window, so the laser cannot have driven them.

`--first-in-block` keeps only the first misfire and the first keep train of each
block (a gap over `BLOCK_GAP_S`, 10 s, starts a new block) and writes
`pooled_laser_responses_first.png` and `pooled_whole_field_first.png`.

The whole-field figure is the mean of the DF/F movie **before CNMFe** inside a
disc centred on the image, of radius `RING_RADIUS` (0.25) x its height, so it
says how much of the cells' response is in the field as a whole. Its layout is
the cell figure's, with the same three columns, except that a row of **A** is
one session and not one cell, because there is one whole-field trace per
session. Its colour scale and its **B** limits are its own: one trace over the
whole image has no reason to spread like a cell, and sharing the cells' scale
would flatten it.

The movie is read once per session and cached next to it as
`<movie>_ring0.25.csv`; that first pass is slow (a frame at a time), later runs
read the cache. Sessions without a DF/F movie are reported, and with none at
all the second figure is not drawn. `--no-ring` skips it, and with it the
reading of the movies, which is the slow part of a run.

Every trace is z-scored to the `Z_BASE` window, -750 to -250 ms before the
onset: the cells, the pupil and the whole field alike, so eyes, camera
distances and CNMFe amplitudes can be pooled. The SD is that of the *averaged*
baseline, which is what an averaged trace has to be judged against: the
single-trial SD over all the trains at once, divided by the square root of
their number. Taking it from the five baseline samples of the one averaged
trace would be the same quantity from far too few samples, and gave z of 15 to
20. A column with more trains therefore has a smaller SD and so larger z, so
compare within a column, not between columns. The session averages use
`nanmean`, so one blink no longer breaks a session's line.

Each cell is then called **ON** when its mean z over `RESP_WIN` (0 to 500 ms)
is at least `CLASS_SD` (1) SD, **OFF** at or below minus that, and **no change**
between, judged on that column's own response. The strip at the left of each
heatmap row gives the class, the counts are printed as the script runs, and a
cell whose session has no train of that kind is left unclassified.

The cells are those the tracking kept (matched on at least `MIN_DAYS` days)
that are also accepted on the day; `--with-rejected` adds the ones rejected on
the day and `--all-cells` takes every cell of the session, tracked or not.
`--raw` keeps the CNMFe units and only subtracts the baseline, with no
z-scoring and so no ON / OFF split.

```
python plot_pooled_laser_responses.py testData --tracking testData/tracking_4days
```

Left out, the experiment folder is asked for in a folder picker, as in
`track_cells_across_days.py`. This script needs two folders and not one, so the
picker asks twice: the experiment folder, then the folder holding
`<mouse>_tracked_cells.csv`; cancelling the second uses the experiment folder
itself, and cancelling the first does nothing and stops.

The heart rate is `60 / interval` from the R peaks, not `hrDS` of the merge:
`hrDS` averages over a 3 s window (nikMattia), and because trains repeat every
2 s that window turns the pacing during a keep train into an apparent dip of
about 20 bpm.

**Long continuous laser trains** (`plot_continuous_laser.py`)

For a protocol whose laser runs for tens of seconds at a time rather than in
500 ms bursts. It finds every block, detects the R peaks the way the merge does
(`nikMattia`), and draws per block the ECG over the window, the first 2 s close
up with the pulses marked, and the beat-by-beat heart rate; underneath, every
block and their mean.

The laser adds its own artefact to the ECG, which costs and invents R peaks,
and every invented one shortens an interval and so raises the rate. Intervals
failing the merge's own plausibility test (`flag_bad_ibi`) are therefore drawn
in grey, left out of every number quoted, and their share is printed per block:
**when it rises inside the train, read the median, not the mean**. A train that
looks faster only because 10% of its intervals were rejected has not sped up.

It needs the HEKA `.mat` and nothing else: no merge, no cell traces.

```
python plot_continuous_laser.py testData/expt2_Opto14Hz_30s/m949
```

**Every pulse scored** (`classify_pulses.py`)

The burst model labels a whole train of 8 pulses. This applies the same test to
each pulse on its own, so a train that captures only part way through is not
scored as one thing. On the median high-passed ECG (the ECG minus a 200 ms
moving median), the segment of one pulse period after each pulse is

* **reject** when the raw segment is clipped or flat past the model's
  thresholds, or the burst has no usable pre/post baseline;
* **keep** when its correlation with the median of the burst's other segments
  is over `CAP_CORR` (0.6) and its peak-to-peak is over `CAP_AMP` (1.2) x the
  baseline - the rule behind "captured N/8 pulses" in the merge;
* **misfire** otherwise: scorable, and it did not capture.

Bursts are pulses closer together than `BURST_GAP_S`; runs are bursts more than
`RUN_GAP_S` apart, which has to be well above the interval at which bursts
repeat. The figure gives, per mouse, every burst over the recording, the shares
per run, and the keep rate against the pulse's place in its burst; a CSV carries
every pulse with its amplitude ratio and template correlation. Where the GRIN
sync is missing the whole recording is used instead of the cropped part, and
that is reported.

```
python classify_pulses.py testData/expt3_Opto15Hz_Intermittent_5mins
```

A caveat on the absolute rates: when the pulse period is close to the RR
interval, a beat lands in the scored window often enough by chance that the keep
rate carries a large chance component. The gradient over the pulse's place in
the burst, and changes between runs, are the sounder comparisons, since chance
is the same on both sides of them.

Load an `.isxd` file in Python:

```python
import isxd_numpy as ix
mov = ix.IsxdMovie("rec.isxd")       # mov.shape, mov.period
frames = mov.get_frames(0, 100)      # float32 (frames, height, width)
```

## Alignment with HEKA and pupil (Python)

Needs Python 3 with numpy, scipy, matplotlib and tifffile (or Pillow):

```bash
pip install numpy scipy matplotlib tifffile
```

```bash
python A_Parent_Align_Heka_Pupil_Inscopix.py "D:/data/m954/day1"
```

The recording folder holds one each of `*celltrace.csv`,
`*celltrace-props.csv`, `*cellmap.tif`, the HEKA export `*L.mat` and the
DeepLabCut `*zoompup*.csv` (cnmfe files preferred when there are several).
Without a folder it uses the current folder if it holds a `*zoompup*.csv`,
otherwise it asks for one. Settings are at the top of the script (same names
as the `.m`, in capitals). It saves the same `<traces>_hekaAligned.mat`
(readable by the MATLAB `select_cells_gui` and by `isx_viewer.py`), plus
`<traces>_laserTrains.csv`, and opens `isx_viewer.py`.

The laser classification uses `ECGBurstModel_python.mat` (in this folder):
the trees of the trained MATLAB model `ECGBurstModel.mat` (a TreeBagger
object, which scipy cannot read) as plain arrays. When the model is
retrained, remake it without MATLAB:

```bash
pip install mat-io
python export_burst_model_python.py path/to/ECGBurstModel.mat
```

(without a path it looks in this folder and in the MATLAB repository cloned
next to this one). It checks every tree before saving. In MATLAB,
`export_burst_model_for_python.m` writes the same file and also stores
MATLAB's own scores for test inputs, which the Python loader then compares
against.

The Python version follows the MATLAB code step by step, but the ECG
band-pass filter (`bandpass`) and `findpeaks` are re-implementations, so
R-peak times and burst features can differ slightly from MATLAB.
