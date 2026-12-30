"""
quED-MI Michelson interferometer: interferogram -> wavelength spectrum.

Reads   ../Michelson.xlsx   (column A: wedge position, column B: coincidences N(01))
Writes  figures/interferogram.png, figures/spectrum.png, spectrum.csv

Run:    python michelson_spectrum.py
Needs:  pip install numpy scipy matplotlib openpyxl

Method
  1. Wedge position x -> optical path difference D = 2 x tan(alpha) (n - 1)   [manual eq. 1.3]
  2. Fit a cosine with a Gaussian envelope: gives the background, the central
     wavelength and the zero-path-difference (ZPD) point.
  3. Fourier transform of (N - background):
         S(k) = integral (N - bg) cos(2 pi k u) du,   k = 1/wavelength,  u = |D - ZPD|
     The scan covers only ONE side of the ZPD, so this must be a COSINE transform
     about the ZPD. The magnitude of a plain FFT of one-sided data is far too wide.
     The steps are unequal (0.005 / 0.01 / 0.02), so the integral is done directly
     instead of with np.fft, which assumes equal spacing.
  4. Convert to wavelength: S(lambda) = S(k) / lambda^2.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from scipy.optimize import brentq, curve_fit

# ------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Michelson.xlsx"
FIGS = HERE / "figures"

# Size of one unit of column A, in mm. The column header says 0.1 mm, but that
# would give a wavelength near 82 nm. 1 mm gives about 820 nm, as expected.
X_UNIT_MM = 1.0

# Wedge, from the quED-MI manual (Table 1.2)
WEDGE_RISE_MM = 0.44        # change of thickness ...
WEDGE_LENGTH_MM = 25.0      # ... over this length
N_GLASS = 1.511             # BK7 at 810 nm
WEDGE_RISE_ERR_MM = 0.005   # assumed: half of the last digit quoted

LAMBDA_NM = np.arange(650, 1050, 0.5)   # wavelengths at which to compute the spectrum
N_MONTE_CARLO = 300                     # simulated scans for the error band
SHOW = True                             # open the plot windows at the end

# D [um] per mm of wedge travel (tan(alpha) = rise / length)
UM_PER_MM = 1000 * 2 * (WEDGE_RISE_MM / WEDGE_LENGTH_MM) * (N_GLASS - 1)


# ------------------------------------------------------------------ functions
def load_data(path):
    rows = load_workbook(path, data_only=True).active.iter_rows(min_row=2, max_col=2, values_only=True)
    data = np.array([r for r in rows if None not in r], dtype=float)
    data = data[np.argsort(data[:, 0])]
    return data[:, 0], data[:, 1]


def model(D, bg, slope, amp, centre, width, lam, phase):
    """Linear background + Gaussian envelope * cosine. All lengths in um."""
    envelope = amp * np.exp(-((D - centre) / width) ** 2)
    return bg + slope * D + envelope * np.cos(2 * np.pi * D / lam + phase)


def fit(D, N, sigma, start=None):
    """Weighted least squares, with the parameters kept in a physical range.
    amp > 0 ensures that the cosine peaks at the bright fringes."""
    L = np.ptp(D)
    #          bg         slope    amp        centre       width  lam  phase
    lower = [0,          -np.inf, 0,         D[0] - L/2,  0.5,   0.6, -np.inf]
    upper = [2 * N.max(), np.inf, 2*N.max(), D[-1] + L/2, 5 * L, 1.1, np.inf]
    options = dict(sigma=sigma, absolute_sigma=True, bounds=(lower, upper), x_scale="jac", max_nfev=2000)
    if start is not None:
        return curve_fit(model, D, N, p0=start, **options)

    # Try several starting phases and envelope widths, and keep the best fit
    best = None
    for phase in np.arange(0, 2 * np.pi, np.pi / 2):
        for width in (L / 4, L / 2):
            p0 = [np.median(N), 0, np.ptp(N) / 2, D[np.argmax(N)], width, 0.81, phase]
            try:
                p, cov = curve_fit(model, D, N, p0=p0, **options)
            except RuntimeError:
                continue
            chi2 = np.sum(((N - model(D, *p)) / sigma) ** 2)
            if best is None or chi2 < best[0]:
                best = chi2, p, cov
    if best is None:
        raise RuntimeError("The fit did not converge. Check X_UNIT_MM and the data.")
    return best[1], best[2]


def fringe_slope(D, p):
    """|dN/dD| of the fitted curve."""
    h = 1e-4
    return np.abs(model(D + h, *p) - model(D - h, *p)) / (2 * h)


def fit_with_position_error(D, N):
    """Fit with two noise sources: counting (sqrt N) and an error in reading the
    position, which matters most on the steep sides of the fringes. The position
    error is chosen so that the reduced chi^2 is 1."""
    shot = np.sqrt(np.maximum(N, 1))
    p, cov = fit(D, N, shot)
    pos_err = 0.0
    for _ in range(10):
        steep = fringe_slope(D, p)
        res2, dof = (N - model(D, *p)) ** 2, len(N) - len(p)
        excess = lambda s: np.sum(res2 / (shot**2 + (steep * s) ** 2)) / dof - 1
        if excess(0) <= 0:
            pos_err = 0.0            # counting noise alone explains the scatter
        elif excess(0.2) >= 0:
            pos_err = 0.2            # um; cap, the model does not describe the data well
        else:
            pos_err = brentq(excess, 0, 0.2)
        try:
            p, cov = fit(D, N, np.hypot(shot, steep * pos_err), start=p)
        except RuntimeError:
            print("Warning: the envelope is not well described by a Gaussian; "
                  "treat the fit values and errors with care.")
            break
    return p, cov, pos_err


def zpd_position(D, p):
    """The bright fringe closest to the centre of the envelope, but inside the scan.

    If the scan starts just after the envelope centre, using a fringe before the
    first point would leave a gap at u = 0 and distort the spectrum."""
    _, _, _, centre, _, lam, phase = p
    orders = np.arange(np.ceil(D.min() / lam + phase / (2 * np.pi)),
                       np.floor(D.max() / lam + phase / (2 * np.pi)) + 1)
    bright = (orders - phase / (2 * np.pi)) * lam
    return bright[np.argmin(np.abs(bright - centre))]


def spectrum(D, signal, zpd, lam_um):
    """Cosine transform about the ZPD, per unit wavelength (arbitrary units)."""
    u = np.abs(D - zpd)
    order = np.argsort(u)
    u, signal = u[order], signal[order]
    integrand = signal * np.cos(2 * np.pi * u / lam_um[:, None])
    integral = np.sum((integrand[:, 1:] + integrand[:, :-1]) / 2 * np.diff(u), axis=1)
    return integral / lam_um**2


def peak_and_fwhm(lam, S):
    i = np.argmax(S)
    half = S[i] / 2
    left = i - np.argmax(S[i::-1] < half)
    right = i + np.argmax(S[i:] < half)
    lo = np.interp(half, [S[left], S[left + 1]], [lam[left], lam[left + 1]])
    hi = np.interp(half, [S[right], S[right - 1]], [lam[right], lam[right - 1]])
    return lam[i], lo, hi


def analyse(D, N, p):
    """Data and fit parameters -> normalised spectrum."""
    S = spectrum(D, N - p[0] - p[1] * D, zpd_position(D, p), LAMBDA_NM / 1000)
    return S / S.max()


# ------------------------------------------------------------------ plots
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0", "#f47230"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.right": False, "legend.frameon": False,
})


def plot_interferogram(x, D, N, p):
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    fine = np.linspace(D.min(), D.max(), 5000)
    x_fine = np.interp(fine, D, x)
    ax.plot(x_fine, model(fine, *p), color=ORANGE, lw=1.6, label="Fit: cosine with Gaussian envelope")
    ax.errorbar(x, N, yerr=np.sqrt(N), fmt="o", ms=4, lw=1, color=BLUE, label=r"Data ($\pm\sqrt{N}$)")
    ax.set(xlabel="Wedge position x [mm]", ylabel="Coincidences N(01)")
    ax.set_ylim(0, 1.18 * N.max())
    ax.legend(loc="upper right", ncols=2)
    um_per_x = X_UNIT_MM * UM_PER_MM
    top = ax.secondary_xaxis("top", functions=(lambda v: (v - x[0]) * um_per_x, lambda d: d / um_per_x + x[0]))
    top.set_xlabel("Optical path difference, from the first point [µm]")
    return fig


def plot_spectrum(S, S_err, peak, lo, hi):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.fill_between(LAMBDA_NM, S - S_err, S + S_err, color=BLUE, alpha=0.2, lw=0, label="±1σ (simulated scans)")
    ax.plot(LAMBDA_NM, S, color=BLUE, lw=2, label="Fourier transform of the data")
    ax.axvline(810, color=MUTED, lw=1, ls="--")
    ax.text(806, 1.1, "810 nm\n(nominal)", color=MUTED, ha="right", va="center", fontsize=10)
    ax.annotate("", (lo, 0.5), (hi, 0.5), arrowprops=dict(arrowstyle="<->", color=INK, shrinkA=0, shrinkB=0))
    ax.text(hi + 8, 0.5, f"FWHM {hi - lo:.0f} nm", color=INK, va="center")
    ax.text(peak + 22, 0.97, f"Peak {peak:.0f} nm", color=INK, va="center")
    ax.set(xlabel="Wavelength [nm]", ylabel="Spectral density (normalised)",
           xlim=(LAMBDA_NM[0], LAMBDA_NM[-1]), ylim=(-0.35, 1.2))
    ax.legend(loc="upper right", fontsize=10)
    return fig


# ------------------------------------------------------------------ main
def main():
    x, N = load_data(DATA)
    D = (x - x[0]) * X_UNIT_MM * UM_PER_MM      # um, measured from the first point

    p, cov, pos_err = fit_with_position_error(D, N)
    err = np.sqrt(np.diag(cov))
    S = analyse(D, N, p)
    peak, lo, hi = peak_and_fwhm(LAMBDA_NM, S)

    # Error band: simulate the scan many times with the same noise, analyse each one
    rng = np.random.default_rng(1)
    sims, stats = [], []
    for _ in range(N_MONTE_CARLO):
        N_sim = rng.poisson(np.maximum(model(D + rng.normal(0, pos_err, D.size), *p), 0)).astype(float)
        sigma = np.hypot(np.sqrt(np.maximum(N_sim, 1)), fringe_slope(D, p) * pos_err)
        try:
            S_sim = analyse(D, N_sim, fit(D, N_sim, sigma, start=p)[0])
        except RuntimeError:
            continue
        a, b, c = peak_and_fwhm(LAMBDA_NM, S_sim)
        sims.append(S_sim)
        stats.append((a, c - b))
    S_err = np.std(sims, axis=0)
    peak_err, fwhm_err = np.std(stats, axis=0)

    lam_fit, lam_err = 1000 * p[5], 1000 * err[5]
    calib = WEDGE_RISE_ERR_MM / WEDGE_RISE_MM
    fringe_um = p[5] / UM_PER_MM * 1000
    zpd = zpd_position(D, p)
    visibility = abs(p[2]) * np.exp(-((zpd - p[3]) / p[4]) ** 2) / p[0]

    print(f"Points                       {len(N)}")
    print(f"Wedge travel per fringe      {fringe_um:.1f} um")
    print(f"Fitted central wavelength    {lam_fit:.1f} +- {lam_err:.1f} (fit) +- {lam_fit * calib:.0f} (wedge) nm")
    print(f"Spectrum peak (FT)           {peak:.1f} +- {peak_err:.1f} nm, plus the same wedge error")
    print(f"Spectrum FWHM (FT)           {hi - lo:.0f} +- {fwhm_err:.0f} nm")
    print(f"Envelope FWHM (path diff.)   {2 * np.sqrt(np.log(2)) * p[4]:.1f} +- {2 * np.sqrt(np.log(2)) * err[4]:.1f} um")
    print(f"Visibility at that fringe    {visibility:.2f}")
    print(f"ZPD fringe used, at x =      {x[0] + zpd / UM_PER_MM / X_UNIT_MM:.3f}")
    print(f"Envelope centre at x =       {x[0] + p[3] / UM_PER_MM / X_UNIT_MM:.3f} +- {err[3] / UM_PER_MM / X_UNIT_MM:.3f}")
    print(f"Position error per point     {pos_err / UM_PER_MM * 1000:.1f} um of wedge travel")

    FIGS.mkdir(exist_ok=True)
    plot_interferogram(x * X_UNIT_MM, D, N, p).savefig(FIGS / "interferogram.png", dpi=200)
    plot_spectrum(S, S_err, peak, lo, hi).savefig(FIGS / "spectrum.png", dpi=200)
    np.savetxt(HERE / "spectrum.csv", np.column_stack([LAMBDA_NM, S, S_err]), delimiter=",",
               fmt="%.5g", header="wavelength_nm,spectral_density_norm,sigma", comments="")
    print(f"Saved figures to {FIGS}")
    if SHOW:
        plt.show()


if __name__ == "__main__":
    main()
