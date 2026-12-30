"""
quED-HOM: plot Hong-Ou-Mandel dips from quCR linear scans.

Reads   every linear-scan-data_*.txt in the HOM folder and its subfolders.
        The subfolder name ("data filter", "data no filter") becomes the label.
Writes  figures/hom_dip_<number>.png for each scan, figures/hom_comparison.png (filter vs
        no filter), figures/hom_13_and_14.png (the two scans in PAIR) and
        figures/hom_repeatability.png (the filtered scans)

A scan split over several files ("..._16.txt", "..._16 part2.txt") is joined into one.

Run:    python hom_dip.py
Needs:  pip install numpy matplotlib
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures"
WINDOW_S = 30e-9        # coincidence window, from the HBT manual
SHOW = True

# Optional position ranges [mm], chosen by eye, for scans that need them:
#   baseline: flat part of the scan, away from the dip and from any side structure
#   bottom:   flat bottom of the dip. The visibility then uses the average there,
#             which is fairer than picking the single lowest point.
RANGES = {
    "13": dict(bottom=(0.2918, 0.2936)),
    "14": dict(baseline=(0.2590, 0.2666), bottom=(0.2732, 0.2770)),
    "15": dict(baseline=(0.2550, 0.2566), bottom=(0.2815, 0.2829)),   # two dips: width is not reliable
    "16": dict(baseline=(0.2497, 0.2840), bottom=(0.2940, 0.3010)),   # dip falls at the join of two files
}
AVERAGE = {"16": 3}             # short integration time: join this many neighbouring points
# Scans to draw together
COMPARE = ["12", "13", "14"]    # effect of the filter
PAIR = ["13", "14"]             # one scan without and one with the filter, in a single graph
REPEAT = ["14", "15", "16"]     # same filter, repeated scans

INK, MUTED, GRID, BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SCAN_COLOURS = {"12": BLUE, "13": ORANGE, "14": AQUA, "15": YELLOW, "16": MAGENTA}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
})


# ------------------------------------------------------------------ functions
def read_file(path):
    """Columns: position [mm], singles 0, 1, 2, 3, coincidences 01, ... [1/s]."""
    text = path.read_text()
    T = float(re.search(r"Integration Time:\s*([\d.]+)", text).group(1))
    d = np.array([line.split() for line in text.splitlines() if line.strip() and line[0] not in "#="], dtype=float)
    # A scan that is stopped early leaves junk rows: random positions with zero counts
    good = (d[:, 1] > 0) & (d[:, 2] > 0)
    return d[good], T, int(np.sum(~good))


def load_scan(name, paths):
    """Read one scan, joining its parts if it was split over several files."""
    parts = [read_file(p) for p in paths]
    if len({T for _, T, _ in parts}) > 1:
        raise ValueError(f"Scan {name}: the parts have different integration times")
    T = parts[0][1]
    direction = 1 if parts[0][0][-1, 0] > parts[0][0][0, 0] else -1
    parts.sort(key=lambda p: p[0][:, 0].min())
    joins = [(p[0][:, 0].max() + q[0][:, 0].min()) / 2 for p, q in zip(parts, parts[1:])]
    d = np.vstack([p[0] for p in parts])
    d = d[np.argsort(d[:, 0])]
    folder = paths[0].parent
    label = folder.name.replace("data ", "") if folder != HERE.parent else ""
    s = dict(name=name, label=label, x=d[:, 0], S0=d[:, 1], S1=d[:, 2], C=d[:, 5], T=T,
             err=np.sqrt(d[:, 5] * T) / T, direction=direction, junk=sum(p[2] for p in parts), joins=joins)
    # Averaged copy (xa, Ca, erra) for drawing and for the width
    n = AVERAGE.get(name, 1)
    m = len(d) // n * n
    s["xa"], s["Ca"] = d[:m, 0].reshape(-1, n).mean(1), d[:m, 5].reshape(-1, n).mean(1)
    s["erra"] = np.sqrt(s["Ca"] / (T * n))
    s["n_avg"] = n
    return s


def crossings(x, C, level):
    """Where the measured points, joined by straight lines, cross a level on each side of the minimum."""
    i = j = int(np.argmin(C))
    while C[i] < level:
        i -= 1
    while C[j] < level:
        j += 1
    return (np.interp(level, [C[i + 1], C[i]], [x[i + 1], x[i]]),
            np.interp(level, [C[j - 1], C[j]], [x[j - 1], x[j]]))


def average(s, mask):
    """Mean rate over the chosen points, with its Poisson error."""
    n = mask.sum()
    return s["C"][mask].mean(), np.sqrt(s["C"][mask].sum() * s["T"]) / s["T"] / n


def analyse(s):
    x, C = s["x"], s["C"]
    ranges = RANGES.get(s["name"], {})
    inside = lambda r: (x >= r[0]) & (x <= r[1])
    if "baseline" in ranges:
        flat = inside(ranges["baseline"])
    else:
        left, right = crossings(x, C, 0.95 * np.median(C))
        flat = (x < left - 0.0010) | (x > right + 0.0010)
    base, base_err = average(s, flat)
    i = int(np.argmin(C))
    bottom = inside(ranges["bottom"]) if "bottom" in ranges else np.arange(len(x)) == i
    low, low_err = average(s, bottom)
    V = 1 - low / base
    V_err = np.hypot(low_err / base, low * base_err / base**2)
    acc = s["S0"].mean() * s["S1"].mean() * WINDOW_S
    half = crossings(s["xa"], s["Ca"], (base + low) / 2)
    s.update(base=base, low=low, x_low=x[bottom].mean(), V=V, V_err=V_err, acc=acc, half=half)

    print(f"\nScan {s['name']} ({s['label']}): {len(x)} points, {s['T']:g} s each, "
          f"{'increasing' if s['direction'] > 0 else 'decreasing'} position, {s['junk']} junk rows skipped")
    print(f"  Singles                {s['S0'].mean():.0f} and {s['S1'].mean():.0f} 1/s")
    print(f"  Baseline               {base:.1f} +- {base_err:.1f} 1/s")
    print(f"  Bottom of the dip      {low:.1f} +- {low_err:.1f} 1/s ({bottom.sum()} points averaged)")
    print(f"  Visibility, raw        {100 * V:.1f} +- {100 * V_err:.1f} %")
    print(f"  Accidentals (S0 S1 dt) {acc:.1f} 1/s -> corrected visibility {100 * (base - low) / (base - acc):.0f} %")
    print(f"  Dip centre             {np.mean(half):.4f} mm")
    print(f"  Width at half depth    {1000 * (half[1] - half[0]):.1f} um")
    return s


def plot_scan(s):
    x, C, base = s["x"], s["C"], s["base"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained",
                                  gridspec_kw={"height_ratios": [3.4, 1]})
    if s["n_avg"] > 1:
        ax.plot(x, C, "o", ms=3, color=BLUE, alpha=0.3, mew=0)
    ax.errorbar(s["xa"], s["Ca"], yerr=s["erra"], fmt="o-", ms=4.5, lw=1.2, color=BLUE)
    for j in s["joins"]:
        ax.axvline(j, ymax=0.85, color=MUTED, lw=1, ls=":")
        ax.text(j, 0.02 * base, " two files joined here", color=MUTED, fontsize=10)
    for level, text in ((base / 2, "Classical limit (V = 50%)"), (s["acc"], "Expected accidentals")):
        ax.axhline(level, color=MUTED, lw=1, ls="--")
        ax.text(x[0], level + 0.015 * base, text, color=MUTED, va="bottom", fontsize=10)
    ax.text(s["half"][1] + 0.03 * np.ptp(x), 0.27 * base, f"V = ({100 * s['V']:.0f} ± {100 * s['V_err']:.0f})%",
            color=INK, va="center", fontsize=12)
    ax.set(ylabel="Coincidences 01 [1/s]", ylim=(0, max(1.25 * base, 1.12 * C.max())))
    ax.text(0.01, 0.98, f"Scan {s['name']}, {s['label']}, {'increasing' if s['direction'] > 0 else 'decreasing'} "
            f"position, {s['T']:g} s per point. Error bars: ±1σ (Poisson)"
            + (f"\nPale: single points. Dark: averages of {s['n_avg']}" if s["n_avg"] > 1 else ""), transform=ax.transAxes, va="top", color=INK)
    for S, colour, name in ((s["S0"], BLUE, "Detector 0"), (s["S1"], AQUA, "Detector 1")):
        ax2.plot(x, 100 * (S / S.mean() - 1), "o-", ms=3, lw=1, color=colour,
                 label=f"{name} ({S.mean() / 1000:.1f}k/s)")
    ax2.set(xlabel="Stage position [mm]", ylabel="Singles: change\nfrom mean [%]", ylim=(-7, 7))
    ax2.legend(loc="upper left", ncols=2, fontsize=10)
    return fig


def draw_scans(ax, scans, centred):
    for s in scans:
        pos = 1000 * (s["xa"] - np.mean(s["half"])) if centred else s["xa"]
        ax.errorbar(pos, s["Ca"] / s["base"], yerr=s["erra"] / s["base"], fmt="o-", ms=4.5, lw=1.2,
                    color=SCAN_COLOURS.get(s["name"], INK),
                    label=f"Scan {s['name']}, {s['label']} {'(→)' if s['direction'] > 0 else '(←)'}")
    ax.set(ylabel="Coincidences / baseline", ylim=(0, 1.4),
           xlabel="Position from the dip centre [µm]" if centred else "Stage position [mm]")
    if centred:
        ax.set_xlim(-13, 13)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(ax.get_xlim()[0], 0.515, "  Classical limit", color=MUTED, fontsize=10)


def plot_comparison(scans):
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), layout="constrained")
    axes[0].set_xlim(0.254, 0.302)
    draw_scans(axes[0], scans, centred=False)
    draw_scans(axes[1], scans, centred=True)
    axes[0].set_title("As recorded", color=INK)
    axes[1].set_title("Dips lined up at their centres", color=INK)
    axes[0].legend(loc="upper left", ncols=3)
    return fig


def plot_pair(scans):
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    draw_scans(ax, scans, centred=True)
    ax.texts[-1].remove()
    ax.set(xlim=(-20, 19), ylim=(0, 1.35))
    ax.text(-19.5, 0.515, "Classical limit", color=MUTED, fontsize=10)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, [f"Scan {s['name']}, {s['label']}: V = ({100 * s['V']:.0f} ± {100 * s['V_err']:.0f})%"
                        for s in scans], loc="upper left", ncols=2)
    return fig


def plot_repeat(scans):
    fig, axes = plt.subplots(len(scans), 1, figsize=(9, 2.9 * len(scans)), sharex=True, layout="constrained")
    for ax, s in zip(axes, scans):
        ax.set_xlim(0.248, 0.352)
        draw_scans(ax, [s], centred=False)
        ax.legend(loc="upper left")
    for ax in axes[:-1]:
        ax.set_xlabel("")
    return fig


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    groups = {}
    for f in sorted(HERE.parent.rglob("linear-scan-data_*.txt")):
        groups.setdefault(re.search(r"data_(\d+)", f.stem).group(1), []).append(f)
    if not groups:
        raise SystemExit(f"No linear-scan-data_*.txt files in {HERE.parent}")
    scans = [analyse(load_scan(name, groups[name])) for name in sorted(groups, key=int)]
    FIGS.mkdir(exist_ok=True)
    for s in scans:
        plot_scan(s).savefig(FIGS / f"hom_dip_{s['name']}.png", dpi=200)
    by_name = {s["name"]: s for s in scans}
    for names, plot, file in ((COMPARE, plot_comparison, "hom_comparison"),
                              (PAIR, plot_pair, "hom_" + "_and_".join(PAIR)), (REPEAT, plot_repeat, "hom_repeatability")):
        chosen = [by_name[n] for n in names if n in by_name]
        if len(chosen) > 1:
            plot(chosen).savefig(FIGS / f"{file}.png", dpi=200)
    print(f"\nSaved figures to {FIGS}")
    if SHOW:
        plt.show()
