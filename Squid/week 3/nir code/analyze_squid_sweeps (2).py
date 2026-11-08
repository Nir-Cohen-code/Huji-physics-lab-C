# -*- coding: utf-8 -*-
"""Run this file with F5 in Spyder. No command-line arguments needed.

Install once in the Spyder IPython console:
    %pip install numpy pandas scipy matplotlib pillow imageio-ffmpeg

Put this script above the two data directories, or edit DATA_FOLDERS below.
Each directory must contain sweep_log.csv and its waveform CSV files.
CH1 is current and CH2 is voltage in the supplied captures.
All internal analysis units are microamperes and microvolts, so uV/uA = ohms.

Two extraction methods: sustained voltage threshold and local empirical knee.
Knee model: V = V0 + R_local*max(I-I_knee, 0).
Knee window sensitivity is reported separately from statistical uncertainty.
Optional repeat filtering compares whole positive-current curves within each
direction. Exclusions are recorded in sweep_quality.csv and the raw-row index
files; no consistent group means unavailable Ic rather than a forced estimate.
"""
from pathlib import Path
from itertools import combinations
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import median_filter

# ---------------- Edit these settings ----------------
DATA_ROOT = Path(r"C:\Users\Nir\Documents\Courses\year 3 semester a\Lab c1\Squid\week 3\SQUID_coil_sweeps_batch_1")
DATA_FOLDERS = [
    DATA_ROOT / "step size 0.0001",
    DATA_ROOT / "step size 0.041",
]
OUTPUT_FOLDER = DATA_ROOT / "analysis_output2"
COIL_CURRENT_COLUMN = "set_current_A"  # Or "measured_current_A"
CURRENT_COLUMN = 4          # Zero-based: CH1 voltage values
VOLTAGE_COLUMN = 10         # Zero-based: CH2 voltage values
CURRENT_UA_PER_V = 100.0    # Manual: 1 V current monitor = 100 uA
VOLTAGE_GAIN = 10000.0      # Actual SQUID volts = monitor volts / gain
CURRENT_ZERO_MONITOR_V = 0.0  # Enter a measured zero-current monitor offset
VOLTAGE_ZERO_MONITOR_V = None # None: median voltage near zero SQUID current
BASELINE_WINDOW_UA = 2.0     # Use |I| <= this half-width for the voltage reference
VOLTAGE_POLARITY = 1        # Use -1 only if voltage cable polarity is reversed

V_THRESHOLD_UV = 2.0       # Lower this to obtain a lower threshold Ic
THRESHOLD_CONSECUTIVE_BINS = 3
BIN_WIDTH_UA = 1.0
ROLLING_WINDOW = 3         # 1 disables smoothing; threshold/display only
DIRECTION_WINDOW = 31      # Odd Savitzky-Golay window, raw samples
TURNAROUND_GUARD = 8       # Exclude raw samples around maxima/minima
MIN_SWEEP_FRACTION = 0.8   # Reject incomplete sweeps spanning less than this
FILTER_BAD_SWEEPS = True
SWEEP_RMS_TOL_UV = 3.0    # Whole-curve difference allowed between repeated sweeps
SWEEP_LOCAL_TOL_UV = 5.0  # Sustained local difference allowed (larger = more lenient)
MIN_GOOD_SWEEPS = 2       # Require this many mutually agreeing repeats
# Local plateau/line intersection: V = V0 + R_local*max(I-I_knee, 0).
KNEE_LEFT_FACTOR = 0.5    # Lower local fit limit / threshold Ic
KNEE_RIGHT_FACTOR = 1.25  # Upper local fit limit / threshold Ic
KNEE_I_MIN_UA = None     # Optional absolute overrides
KNEE_I_MAX_UA = None
KNEE_RANGE_FACTORS = (1.15, 1.25, 1.35)  # Check upper-limit sensitivity

POINT_SIZE = 4
LINE_WIDTH = 2
TEXT_SIZE = 12
VIDEO_SAMPLES_PER_SECOND = 20.0  # Higher = faster playback; 1 = one sample/second
VIDEO_DPI = 110
MAKE_VIDEOS = True
VIDEO_METHODS = ("threshold", "knee")  # Or ("knee",) for one video
# -----------------------------------------------------


def discover_measurements():
    """Combine the logs; rounded filenames are never used as current values."""
    if COIL_CURRENT_COLUMN not in ("set_current_A", "measured_current_A"):
        raise ValueError("COIL_CURRENT_COLUMN must be set_current_A or measured_current_A")
    measurements, seen_folders = [], set()
    for folder_number, folder in enumerate(DATA_FOLDERS, 1):
        folder = Path(folder).expanduser().resolve()
        if folder in seen_folders:
            raise ValueError(f"Directory listed more than once: {folder}")
        seen_folders.add(folder)
        log_path = folder / "sweep_log.csv"
        if not log_path.is_file():
            raise FileNotFoundError(f"Missing {log_path}; edit DATA_FOLDERS at the top")
        log = pd.read_csv(log_path)
        required = {"waveform_file", "set_current_A", "measured_current_A"}
        if not required.issubset(log.columns):
            raise ValueError(f"{log_path}: missing columns {sorted(required-set(log.columns))}")
        seen_files = set()
        count = 0
        for log_row, row in log.iterrows():
            filename = str(row.waveform_file).strip() if pd.notna(row.waveform_file) else ""
            if not filename:
                continue  # Interrupted acquisitions can log a row without a waveform.
            filename = Path(filename.replace("\\", "/")).name
            if filename.casefold() in seen_files:
                raise ValueError(f"Repeated waveform filename in {log_path}: {filename}")
            seen_files.add(filename.casefold())
            path = folder / filename
            if not path.is_file():
                raise FileNotFoundError(f"Logged waveform is missing: {path}")
            set_i = float(row.set_current_A)
            measured_i = float(row.measured_current_A)
            coil_i = float(row[COIL_CURRENT_COLUMN])
            if not np.isfinite(coil_i):
                raise ValueError(f"Invalid {COIL_CURRENT_COLUMN} in {log_path}, row {log_row+2}")
            measurements.append(dict(path=path, coil_A=coil_i,
                set_current_A=set_i, measured_current_A=measured_i,
                folder_number=folder_number, source_folder=str(folder),
                measurement_id=f"d{folder_number:02d}_{path.stem}",
                log_row=int(log_row), timestamp=row.get("timestamp", ""),
                CC_mode=row.get("CC_mode", "")))
            count += 1
        if not count:
            raise ValueError(f"No waveform entries in {log_path}")
        currents = [m["coil_A"] for m in measurements if m["folder_number"] == folder_number]
        print(f"{folder.name}: {count} captures, coil {min(currents):.6f} to "
              f"{max(currents):.6f} A", flush=True)
    if not measurements:
        raise ValueError("DATA_FOLDERS is empty")
    # Equal-current captures remain separate; folder/log order breaks ties.
    measurements.sort(key=lambda m: (m["coil_A"], m["folder_number"], m["log_row"]))
    return measurements


def read_file(path):
    # OpenChoice metadata lives in other columns; the waveform starts at row 0.
    df = pd.read_csv(path, header=None)
    raw_i = pd.to_numeric(df[CURRENT_COLUMN], errors="coerce").to_numpy()
    raw_v = pd.to_numeric(df[VOLTAGE_COLUMN], errors="coerce").to_numpy()
    good = np.isfinite(raw_i) & np.isfinite(raw_v)
    rows = np.flatnonzero(good)
    current = (raw_i[good]-CURRENT_ZERO_MONITOR_V)*CURRENT_UA_PER_V
    voltage = VOLTAGE_POLARITY*raw_v[good]*1e6/VOLTAGE_GAIN
    if len(current) < 100 or np.ptp(current) == 0:
        raise ValueError("Too few samples or no current sweep")
    # Keep the measured current zero; the sweep can include both polarities.
    if VOLTAGE_ZERO_MONITOR_V is None:
        near_zero = np.abs(current) <= BASELINE_WINDOW_UA
        if np.count_nonzero(near_zero) >= 20:
            # A voltage reference at I~0 does not require a flat negative branch.
            # The median reduces the influence of isolated transient samples.
            voltage_zero = np.median(voltage[near_zero])
        else:
            # Older positive-only captures may never reach zero. Their closest
            # current region is usable only when it contains a flat plateau.
            nearest = np.abs(current) <= np.quantile(np.abs(current), 0.15)
            if np.ptp(np.percentile(voltage[nearest], [5, 95])) > 2*V_THRESHOLD_UV:
                raise ValueError("No reliable zero-current voltage reference: set a measured "
                                 "VOLTAGE_ZERO_MONITOR_V or check CURRENT_ZERO_MONITOR_V")
            voltage_zero = np.median(voltage[nearest])
    else:
        voltage_zero = VOLTAGE_POLARITY*VOLTAGE_ZERO_MONITOR_V*1e6/VOLTAGE_GAIN
    return rows, current, voltage-voltage_zero, voltage_zero, len(df)


def separate_sweeps(current):
    w = min(DIRECTION_WINDOW, len(current)//2*2-1)
    w = max(5, w if w % 2 else w-1)
    smooth_i = savgol_filter(current, w, 2)
    span = np.ptp(smooth_i)
    maxima = find_peaks(smooth_i, prominence=0.4*span, distance=w)[0]
    minima = find_peaks(-smooth_i, prominence=0.4*span, distance=w)[0]
    edges = np.unique(np.r_[0, maxima, minima, len(current)-1])
    direction = np.full(len(current), "excluded", dtype=object)
    sweep_id = np.full(len(current), -1, dtype=int)
    sweeps = {"up": [], "down": []}
    for start, stop in zip(edges[:-1], edges[1:]):
        delta = smooth_i[stop]-smooth_i[start]
        if abs(delta) < MIN_SWEEP_FRACTION*span:
            continue
        name = "up" if delta > 0 else "down"
        ix = np.arange(start+TURNAROUND_GUARD, stop-TURNAROUND_GUARD+1)
        if len(ix) < 10:
            continue
        sid = len(sweeps[name])
        sweeps[name].append(ix)
        direction[ix] = name
        sweep_id[ix] = sid
    if any(len(sweeps[k]) == 0 for k in sweeps):
        raise ValueError("No complete up/down sweeps; check channel mapping/direction settings")
    return sweeps, direction, sweep_id


def average_sweeps(current, voltage, sweeps):
    pieces = []
    for sid, ix in enumerate(sweeps):
        part = pd.DataFrame({"I_uA": current[ix], "V_uV": voltage[ix]})
        part["bin"] = np.floor(part.I_uA/BIN_WIDTH_UA).astype(int)
        # First average within each sweep, then give repeated sweeps equal weight.
        binned = part.groupby("bin").agg(I_uA=("I_uA", "mean"),
                                          V_uV=("V_uV", "mean"),
                                          n_raw=("V_uV", "size"))
        pieces.append(binned.assign(sweep=sid).reset_index())
    out = pd.concat(pieces).groupby("bin").agg(
        I_uA=("I_uA", "mean"), V_uV=("V_uV", "mean"),
        V_sem_uV=("V_uV", "sem"), n_sweeps=("sweep", "nunique"),
        n_raw=("n_raw", "sum")).reset_index(drop=True)
    out = out.sort_values("I_uA").reset_index(drop=True)
    out["V_smooth_uV"] = out.V_uV.rolling(ROLLING_WINDOW, center=True,
                                           min_periods=1).mean()
    return out


def threshold_ic(avg):
    # Extract the positive-current onset, even when the sweep includes I < 0.
    avg = avg.loc[avg.I_uA >= 0].reset_index(drop=True)
    i, v = avg.I_uA.to_numpy(), avg.V_smooth_uV.to_numpy()
    above = v >= V_THRESHOLD_UV
    n = THRESHOLD_CONSECUTIVE_BINS
    for k in range(len(i)-n+1):
        if not above[k:k+n].all():
            continue
        if k == 0:
            return np.nan, np.nan, "already above threshold at smallest current"
        # Sustained first crossing, interpolated between the adjacent bins.
        if v[k] <= v[k-1]:
            continue
        ic = np.interp(V_THRESHOLD_UV, v[k-1:k+1], i[k-1:k+1])
        slope = (v[k]-v[k-1])/(i[k]-i[k-1])
        sem = np.nanmax(np.r_[avg.V_sem_uV.iloc[k-1:k+1], 0.0])
        uncertainty = np.hypot((i[k]-i[k-1])/2, sem/abs(slope))
        status = "ok"
        if uncertainty > max(BIN_WIDTH_UA, 0.1*abs(ic)):
            status = "large threshold uncertainty; inspect repeated sweeps"
        return ic, uncertainty, status
    return np.nan, np.nan, "no sustained threshold crossing"


def select_good_sweeps(current, voltage, sweeps):
    """Select a unique largest agreeing group, within ONE capture/direction.

    Pairwise comparisons use the common positive-current range, not Ic values.
    Local error is a three-grid-point median of absolute differences, so a
    single isolated grid spike does not by itself reject a whole sweep.
    Ambiguous equally large groups, or no group of MIN_GOOD_SWEEPS, give no Ic.
    Agreement is a repeatability check; it cannot establish absolute accuracy.
    """
    count = len(sweeps)
    audit = pd.DataFrame({"sweep_id": range(count),
        "raw_samples": [len(ix) for ix in sweeps], "kept": False,
        "rms_to_reference_uV": np.nan, "local_to_reference_uV": np.nan,
        "reason": ""})
    if not FILTER_BAD_SWEEPS:
        audit["kept"], audit["reason"] = True, "filter disabled"
        return list(range(count)), audit, "filter disabled"
    if count < MIN_GOOD_SWEEPS:
        audit["reason"] = "too few repeats to establish agreement"
        return [], audit, "too few repeats to establish agreement"
    curves = [average_sweeps(current, voltage, [ix]) for ix in sweeps]
    lower = max(0.0, max(c.I_uA.min() for c in curves))
    upper = min(c.I_uA.max() for c in curves)
    if upper-lower < 12*BIN_WIDTH_UA:
        audit["reason"] = "too little common positive-current range"
        return [], audit, audit.reason.iloc[0]
    grid = np.linspace(lower, upper, 160)
    values = np.array([np.interp(grid, c.I_uA, c.V_uV) for c in curves])
    agrees = np.eye(count, dtype=bool)
    for a, b in combinations(range(count), 2):
        difference = np.abs(values[a]-values[b])
        rms = np.sqrt(np.mean(difference**2))
        local = np.max(median_filter(difference, size=3, mode="nearest"))
        agrees[a, b] = agrees[b, a] = (rms <= SWEEP_RMS_TOL_UV
                                      and local <= SWEEP_LOCAL_TOL_UV)
    groups = []
    for size in range(count, MIN_GOOD_SWEEPS-1, -1):
        for group in combinations(range(count), size):
            if agrees[np.ix_(group, group)].all():
                groups.append(group)
                if len(groups) == 2:
                    break  # A tie is ambiguous; do not choose the nicer Ic.
        if groups:
            break
    kept = list(groups[0]) if len(groups) == 1 else []
    if not groups:
        status = "no consistent group of repeated sweeps"
    elif len(groups) > 1:
        status = "ambiguous equally large sweep groups"
    else:
        status = f"kept {len(kept)}/{count} mutually agreeing sweeps"
    reference = np.median(values[kept] if kept else values, axis=0)
    difference = np.abs(values-reference)
    audit["rms_to_reference_uV"] = np.sqrt(np.mean(difference**2, axis=1))
    audit["local_to_reference_uV"] = np.max(
        median_filter(difference, size=(1, 3), mode="nearest"), axis=1)
    audit["reason"] = "outside the agreeing group" if kept else status
    if kept:
        audit.loc[kept, "kept"] = True
        audit.loc[kept, "reason"] = "within the agreeing group"
    return kept, audit, status


def knee_model(current, resistance, knee_current, offset):
    return offset + resistance*np.maximum(current-knee_current, 0)


def fit_knee_range(avg, lower, upper):
    mask = (avg.I_uA >= lower) & (avg.I_uA <= upper)
    x, y = avg.I_uA[mask].to_numpy(), avg.V_uV[mask].to_numpy()
    if len(x) < 12 or np.ptp(y) < V_THRESHOLD_UV:
        raise ValueError("Local knee range has too few bins or too little voltage rise")
    # Search every possible plateau/rising split. This avoids local minima at
    # the hinge that a single nonlinear optimizer initial guess can produce.
    candidates = list(x[1:-1])
    for cut in range(2, len(x)-1):
        slope, intercept = np.polyfit(x[cut:], y[cut:], 1)
        if slope > 0:
            knee = (np.mean(y[:cut])-intercept)/slope
            if x[cut-1] <= knee <= x[cut]:
                candidates.append(knee)
    best = None
    for knee in candidates:
        design = np.column_stack([np.maximum(x-knee, 0), np.ones(len(x))])
        resistance, offset = np.linalg.lstsq(design, y, rcond=None)[0]
        if resistance <= 0:
            continue
        par = np.array([resistance, knee, offset])
        sse = np.sum((y-knee_model(x, *par))**2)
        if best is None or sse < best[0]:
            best = sse, par
    if best is None:
        raise ValueError("Local knee fit failed")
    sse, par = best
    if min(np.sum(x < par[1]), np.sum(x > par[1])) < 4:
        raise ValueError("Knee is not bracketed by enough plateau/rising bins")
    jacobian = np.column_stack([np.maximum(x-par[1], 0),
                               -par[0]*(x > par[1]), np.ones(len(x))])
    if np.linalg.matrix_rank(jacobian) < 3:
        raise ValueError("Local knee parameters are not identifiable")
    cov = np.linalg.pinv(jacobian.T@jacobian)*sse/(len(x)-3)
    errors = np.sqrt(np.maximum(np.diag(cov), 0))
    if not np.isfinite(errors).all():
        raise ValueError("Local knee covariance is not finite")
    return dict(par=par, err=errors, low=x.min(), high=x.max(),
                rmse=np.sqrt(sse/len(x)), r2=1-sse/np.sum((y-y.mean())**2), status="ok")


def fit_knee(avg, threshold):
    if not np.isfinite(threshold) and (KNEE_I_MIN_UA is None or KNEE_I_MAX_UA is None):
        raise ValueError("No threshold seed: provide absolute KNEE_I_MIN_UA / KNEE_I_MAX_UA")
    lower = KNEE_LEFT_FACTOR*threshold if KNEE_I_MIN_UA is None else KNEE_I_MIN_UA
    upper = KNEE_RIGHT_FACTOR*threshold if KNEE_I_MAX_UA is None else KNEE_I_MAX_UA
    fit = fit_knee_range(avg, lower, upper)
    # This spread is a range-sensitivity diagnostic, NOT a statistical error.
    variants = []
    if KNEE_I_MAX_UA is None and np.isfinite(threshold):
        for factor in KNEE_RANGE_FACTORS:
            try:
                trial = fit_knee_range(avg, lower, factor*threshold)
                variants.append((factor, trial["par"][1]))
            except ValueError:
                pass
    fit["variants"] = variants
    values = [fit["par"][1]] + [v for _, v in variants]
    fit["range_min"], fit["range_max"] = min(values), max(values)
    if fit["range_max"]-fit["range_min"] > 2*fit["err"][1]:
        fit["status"] = "fit-range sensitivity exceeds statistical error"
    return fit


def make_frame(axes, sample, method, limits):
    for ax, name in zip(axes, ("up", "down")):
        ax.clear()
        data = sample["directions"][name]
        avg = data["average"]
        ax.plot(avg.I_uA, avg.V_uV, ".", ms=POINT_SIZE, color="tab:blue",
                label="Mean of repeated sweeps")
        if ROLLING_WINDOW > 1:
            ax.plot(avg.I_uA, avg.V_smooth_uV, color="tab:blue", lw=1,
                    alpha=0.6, label=f"Rolling mean ({ROLLING_WINDOW} bins)")
        if method == "threshold":
            ax.axhline(V_THRESHOLD_UV, color="green", ls="--", lw=LINE_WIDTH,
                       label=f"Voltage threshold = {V_THRESHOLD_UV:g} uV")
            ic, err = data["threshold"]
            if np.isfinite(ic):
                ax.plot(ic, V_THRESHOLD_UV, "ro", ms=POINT_SIZE+3)
                ax.axvline(ic, color="red", ls="--", lw=LINE_WIDTH,
                           label=f"Ic = {ic:.2f} uA")
                label = f"Threshold Ic = {ic:.2f} +/- {err:.2f} uA"
                if data["threshold_status"] != "ok":
                    label += "\n" + data["threshold_status"]
            else:
                label = data["threshold_status"]
        elif method == "knee":
            fit = data["knee"]
            if fit is not None:
                xx = np.linspace(fit["low"], fit["high"], 700)
                ax.plot(xx, knee_model(xx, *fit["par"]), "r-", lw=LINE_WIDTH,
                        label="Local knee fit (fitted range only)")
                resistance, ic, v0 = fit["par"]
                er, ei, ev = fit["err"]
                ax.plot(ic, v0, "ro", ms=POINT_SIZE+3)
                label = (f"Local knee Ic = {ic:.2f} +/- {ei:.2f} uA\n"
                         f"R_local = {resistance:.3f} +/- {er:.3f} ohm\n"
                         f"RMSE = {fit['rmse']:.2f} uV\n"
                         f"Range check: {fit['range_min']:.2f} to {fit['range_max']:.2f} uA")
            else:
                label = data["knee_status"]
        else:
            raise ValueError(f"Unknown video method: {method}")
        if "sweeps_kept" in data:
            label += f"\nSweeps kept: {data['sweeps_kept']}/{data['sweeps_total']}"
        ax.text(0.03, 0.97, label, transform=ax.transAxes, va="top", fontsize=TEXT_SIZE-1,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        ax.set(xlim=limits[0], ylim=limits[1], xlabel="SQUID current I (uA)",
               ylabel="Baseline-subtracted voltage V (uV)",
               title=f"V-I graph: current going {name}")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=TEXT_SIZE-2)
    axes[0].figure.suptitle(f"Coil current = {sample['coil']:.6f} A | {sample['file']}")


def save_video(samples, method, limits):
    if not samples:
        raise ValueError("No samples to render")
    if not np.isfinite(VIDEO_SAMPLES_PER_SECOND) or VIDEO_SAMPLES_PER_SECOND <= 0 or VIDEO_DPI <= 0:
        raise ValueError("Video samples per second and DPI must be positive")
    # A noninteractive canvas avoids repeated Spyder GUI/Plots-pane updates.
    fig = Figure(figsize=(13, 5.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.85, wspace=0.24)
    # One video frame per capture: exact sample rate, with every capture included.
    if not shutil.which("ffmpeg"):
        try:
            import imageio_ffmpeg
            plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if FFMpegWriter.isAvailable():
        path = OUTPUT_FOLDER / f"iv_{method}.mp4"
        writer = FFMpegWriter(fps=VIDEO_SAMPLES_PER_SECOND, codec="libx264",
            extra_args=["-preset", "fast", "-pix_fmt", "yuv420p"])
    else:
        path = OUTPUT_FOLDER / f"iv_{method}.gif"
        writer = PillowWriter(fps=VIDEO_SAMPLES_PER_SECOND)
        print("FFmpeg unavailable: saving GIF. Install imageio-ffmpeg for MP4.")
    print(f"Rendering {method}: {len(samples)} samples at {VIDEO_SAMPLES_PER_SECOND:g}/s "
          f"(~{len(samples)/VIDEO_SAMPLES_PER_SECOND:.1f} s playback)", flush=True)
    started = perf_counter()
    try:
        with writer.saving(fig, str(path), dpi=VIDEO_DPI):
            for index, sample in enumerate(samples, 1):
                make_frame(axes, sample, method, limits)
                writer.grab_frame()
                if index == 1 or index == len(samples) or index % max(1, len(samples)//10) == 0:
                    print(f"  {method}: {index}/{len(samples)} samples "
                          f"({perf_counter()-started:.1f} s elapsed)", flush=True)
    finally:
        fig.clear()
    print(f"Saved {path} ({perf_counter()-started:.1f} s)", flush=True)


def main():
    if CURRENT_UA_PER_V <= 0 or VOLTAGE_GAIN <= 0 or BIN_WIDTH_UA <= 0:
        raise ValueError("Calibration factors and bin width must be positive")
    if BASELINE_WINDOW_UA <= 0:
        raise ValueError("BASELINE_WINDOW_UA must be positive")
    if ROLLING_WINDOW < 1 or V_THRESHOLD_UV <= 0 or THRESHOLD_CONSECUTIVE_BINS < 1:
        raise ValueError("Rolling window, threshold and consecutive bins must be positive")
    if SWEEP_RMS_TOL_UV <= 0 or SWEEP_LOCAL_TOL_UV <= 0 or MIN_GOOD_SWEEPS < 2:
        raise ValueError("Sweep tolerances must be positive; MIN_GOOD_SWEEPS must be >= 2")
    measurements = discover_measurements()
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": TEXT_SIZE})
    samples, summary, quality_records, raw_bounds = [], [], [], []
    for number, record in enumerate(measurements, 1):
        coil, path = record["coil_A"], record["path"]
        output_stem = record["measurement_id"]
        rows, current, voltage, v_zero, nrows = read_file(path)
        raw_bounds.append((current.min(), current.max(), voltage.min(), voltage.max()))
        sweeps, direction, ids = separate_sweeps(current)
        # Raw CSV row indices are zero-based, matching df.iloc[index].
        indices = pd.DataFrame({"row_index": np.arange(nrows), "direction": "excluded",
                                "sweep_id": -1})
        indices.loc[rows, "direction"] = direction
        indices.loc[rows, "sweep_id"] = ids
        included = np.zeros(len(current), dtype=bool)
        sample = dict(coil=coil, file=path.name, directions={})
        print(f"\n{number}/{len(measurements)} {path.parent.name}/{path.name}, "
              f"coil = {coil:.6f} A: {len(sweeps['up'])} up / {len(sweeps['down'])} down sweeps; "
              f"subtracted voltage baseline = {v_zero:.4g} uV")
        for name in ("up", "down"):
            kept_ids, quality, quality_status = select_good_sweeps(current, voltage, sweeps[name])
            accepted = [sweeps[name][sid] for sid in kept_ids]
            for ix in accepted:
                included[ix] = True
            quality = quality.assign(file=path.name, measurement_id=output_stem,
                source_folder=record["source_folder"], coil_A=coil, direction=name)
            quality_records.append(quality)
            print(f"  {name}: {quality_status}")
            if accepted:
                avg = average_sweeps(current, voltage, accepted)
            else:
                avg = pd.DataFrame(columns=["I_uA", "V_uV", "V_sem_uV", "n_sweeps",
                                            "n_raw", "V_smooth_uV"], dtype=float)
            avg.to_csv(OUTPUT_FOLDER/f"{output_stem}_{name}_averaged.csv", index=False)
            if accepted:
                ic_t, err_t, status_t = threshold_ic(avg)
                try:
                    knee = fit_knee(avg, ic_t)
                    knee_status = knee["status"]
                except ValueError as exc:
                    knee, knee_status = None, str(exc)
            else:
                ic_t, err_t, status_t = np.nan, np.nan, quality_status
                knee, knee_status = None, quality_status
            sample["directions"][name] = dict(average=avg, threshold=(ic_t, err_t),
                threshold_status=status_t,
                knee=knee, knee_status=knee_status,
                sweeps_kept=len(accepted), sweeps_total=len(sweeps[name]))
            result = dict(file=path.name, coil_A=coil, direction=name,
                measurement_id=output_stem, source_folder=record["source_folder"],
                set_current_A=record["set_current_A"], measured_current_A=record["measured_current_A"],
                coil_current_column=COIL_CURRENT_COLUMN, timestamp=record["timestamp"],
                CC_mode=record["CC_mode"],
                sweeps=len(accepted), sweeps_total=len(sweeps[name]),
                sweeps_rejected=len(sweeps[name])-len(accepted), sweep_quality=quality_status,
                voltage_baseline_uV=v_zero,
                Ic_threshold_uA=ic_t, Ic_threshold_error_uA=err_t, threshold_status=status_t)
            print(f"  {name}: threshold Ic = {ic_t:.4g} +/- {err_t:.2g} uA ({status_t})")
            result.update(Ic_knee_uA=np.nan, Ic_knee_error_uA=np.nan,
                R_local_ohm=np.nan, R_local_error_ohm=np.nan,
                V0_knee_uV=np.nan, V0_knee_error_uV=np.nan,
                knee_I_min_uA=np.nan, knee_I_max_uA=np.nan,
                knee_RMSE_uV=np.nan, knee_R2=np.nan,
                knee_range_min_uA=np.nan, knee_range_max_uA=np.nan, knee_status=knee_status)
            if knee is not None:
                r, ik, v0 = knee["par"]
                er, ei, ev = knee["err"]
                result.update(Ic_knee_uA=ik, Ic_knee_error_uA=ei,
                    R_local_ohm=r, R_local_error_ohm=er, V0_knee_uV=v0,
                    V0_knee_error_uV=ev, knee_I_min_uA=knee["low"],
                    knee_I_max_uA=knee["high"], knee_RMSE_uV=knee["rmse"],
                    knee_R2=knee["r2"], knee_range_min_uA=knee["range_min"],
                    knee_range_max_uA=knee["range_max"])
                print(f"       Local knee Ic = {ik:.4g} +/- {ei:.2g} uA; "
                      f"R_local = {r:.4g} +/- {er:.2g} ohm; "
                      f"V0 = {v0:.4g} +/- {ev:.2g} uV\n"
                      f"       Fit I = [{knee['low']:.2f}, {knee['high']:.2f}] uA; "
                      f"RMSE = {knee['rmse']:.3g} uV; R2 = {knee['r2']:.5f}\n"
                      f"       Range-check knee Ic = {knee['range_min']:.3f} to "
                      f"{knee['range_max']:.3f} uA; {knee_status}")
                for factor, value in knee["variants"]:
                    result[f"knee_upper_factor_{factor:g}_Ic_uA"] = value
            else:
                print("       Local knee:", knee_status)
            summary.append(result)
        indices["included_in_average"] = False
        indices.loc[rows, "included_in_average"] = included
        indices.to_csv(OUTPUT_FOLDER/f"{output_stem}_indices.csv", index=False)
        samples.append(sample)
    table = pd.DataFrame(summary)
    table.to_csv(OUTPUT_FOLDER/"critical_currents.csv", index=False)
    pd.concat(quality_records, ignore_index=True).to_csv(OUTPUT_FOLDER/"sweep_quality.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    # Related hues group each method; markers/line styles distinguish directions.
    for method, direction, color, style, label in (
            ("threshold", "up", "#0072B2", "o-", "Threshold: current up"),
            ("threshold", "down", "#56B4E9", "v--", "Threshold: current down"),
            ("knee", "up", "#D55E00", "s-", "Local knee: current up"),
            ("knee", "down", "#E69F00", "^--", "Local knee: current down")):
        part = table[table.direction == direction]
        if not np.isfinite(part[f"Ic_{method}_uA"]).any():
            ax.plot([], [], style, color=color, label=label)
            continue
        ax.errorbar(part.coil_A, part[f"Ic_{method}_uA"],
                    yerr=part[f"Ic_{method}_error_uA"], fmt=style, color=color,
                    capsize=4, ms=POINT_SIZE+1, lw=LINE_WIDTH, label=label)
    ax.set(xlabel="Coil current (A)", ylabel="Critical current Ic (uA)",
           title="Critical current vs coil current: up/down comparison")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_FOLDER/"Ic_coil_comparison.png", dpi=180)
    all_avg = [d["average"] for s in samples for d in s["directions"].values()
               if not d["average"].empty]
    xmin = min(a.I_uA.min() for a in all_avg) if all_avg else min(b[0] for b in raw_bounds)
    xmax = max(a.I_uA.max() for a in all_avg) if all_avg else max(b[1] for b in raw_bounds)
    ymin = min(a.V_uV.min() for a in all_avg) if all_avg else min(b[2] for b in raw_bounds)
    ymax = max(a.V_uV.max() for a in all_avg) if all_avg else max(b[3] for b in raw_bounds)
    limits = ((xmin-0.03*(xmax-xmin), xmax+0.03*(xmax-xmin)),
              (min(ymin, -V_THRESHOLD_UV)-0.03*ymax, ymax*1.08))
    if MAKE_VIDEOS:
        for method in VIDEO_METHODS:
            if method not in ("threshold", "knee"):
                raise ValueError(f"Unknown video method: {method}")
            save_video(samples, method, limits)
    print("\nDone:", OUTPUT_FOLDER)
    print("Errors are approximate statistical/resolution errors, not calibration or model errors.")
    print("Up/down refer to SQUID bias current within each capture, not coil sweep direction.")
    plt.show()
    return table, samples


if __name__ == "__main__":
    results, processed_samples = main()
