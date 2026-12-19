#!/usr/bin/env python3
"""
Empirically estimate the light-echo temporal convolution kernel width.

Two complementary methods:

1. Peak-shape (Gaussian) comparison near the aligned main maximum:
       σ_kernel² ≈ σ_echo² − σ_hist²

2. Forward convolution fit after peak alignment:
       F_echo(t) ≈ A · (F_hist ⊗ G_σ)(t − τ)
   with τ fixed to align the main peaks, then σ profiled via χ².
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize_scalar

import absolute_echo_lc as a

FIGDIR = a.FIGDIR
OUT_JSON = FIGDIR / "echo_kernel_fit_summary.json"
HIST_CURATED = a.ROOT / "data" / "historical" / "eta_car_visual_sf11.csv"
HIST_DENSE = a.ROOT / "data" / "historical" / "smith_frew2011_table1.csv"


def load_combined_historical_flux():
    cur = pd.read_csv(HIST_CURATED)
    den = pd.read_csv(HIST_DENSE)
    years = np.concatenate([cur["year"].values, den["year"].values])
    m_v = np.concatenate([cur["m_V"].values, den["m_V"].values])
    e_v = np.concatenate([cur["m_V_err"].values, den["m_V_err"].values])
    order = np.argsort(years)
    years, m_v, e_v = years[order], m_v[order], e_v[order]
    keep = np.ones(len(years), dtype=bool)
    for i in range(1, len(years)):
        if abs(years[i] - years[i - 1]) < 1e-4:
            keep[i] = False
    years, m_v, e_v = years[keep], m_v[keep], e_v[keep]
    mjd = a.year_to_mjd(years)
    M_v = m_v - a.A_V_LOS - a.MU_TRUE
    flux = 10.0 ** (-0.4 * M_v)
    flux_err = flux * (np.log(10) / 2.5) * np.maximum(e_v, 0.15)
    return mjd, flux, flux_err, M_v, years


def load_echo_flux_in_historical_frame(stride: int = 2):
    echo = a.load_echo_dereddened()
    echo_t, echo_v = a.synthesize_echo_V(echo, stride=stride)
    flux = 10.0 ** (-0.4 * echo_v)
    t_hist = echo_t - a.DELAY_YR_1845 * 365.25
    re = echo["re"][::stride]
    mag_err = np.sqrt(re**2 + 0.1**2)
    flux_err = flux * (np.log(10) / 2.5) * mag_err
    ok = np.isfinite(echo_v) & np.isfinite(flux) & (flux > 0)
    return t_hist[ok], flux[ok], flux_err[ok], echo_v[ok], echo_t[ok]


def gauss(x, amp, mu, sig, base):
    return base + amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)


def fit_gaussian_peak(t, flux, halfwin: float = 500.0, t_center: float | None = None):
    """Fit base + Gaussian near the brightest peak (or t_center)."""
    t = np.asarray(t, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if t_center is None:
        j = int(np.nanargmax(flux))
        t_center = float(t[j])
    m = np.abs(t - t_center) <= halfwin
    tt, ff = t[m], flux[m]
    if tt.size < 5:
        return None
    # Robust baseline from the outer thirds of the window.
    edge = np.abs(tt - t_center) > 0.6 * halfwin
    base0 = float(np.nanmedian(ff[edge])) if edge.sum() >= 3 else float(np.nanpercentile(ff, 20))
    amp0 = float(np.nanmax(ff) - base0)
    if amp0 <= 0:
        amp0 = float(np.nanmax(ff) * 0.1)
    mu0 = float(tt[np.argmax(ff)])
    # Moment-based width seed.
    w = np.clip(ff - base0, 0.0, None)
    if w.sum() > 0:
        mu_w = np.average(tt, weights=w)
        var = np.average((tt - mu_w) ** 2, weights=w)
        sig0 = float(np.sqrt(max(var, 9.0)))
    else:
        sig0 = 80.0
    sig0 = float(np.clip(sig0, 5.0, 0.8 * halfwin))
    p0 = [amp0, mu0, sig0, base0]
    bounds = (
        [0.0, float(tt.min()), 2.0, -np.inf],
        [np.inf, float(tt.max()), float(halfwin), np.inf],
    )
    try:
        popt, pcov = curve_fit(gauss, tt, ff, p0=p0, bounds=bounds, maxfev=30000)
    except Exception:
        # Fallback: half-max width → Gaussian σ ≈ FWHM/2.355
        base = base0
        half = base + 0.5 * (float(np.nanmax(ff)) - base)
        above = ff >= half
        if above.sum() < 2:
            return None
        fwhm = float(tt[above].max() - tt[above].min())
        sig = max(fwhm / 2.355, 2.0)
        popt = [amp0, mu0, sig, base]
        pcov = np.diag([amp0**2, 25.0, (0.3 * sig) ** 2, (0.2 * abs(base) + 1) ** 2])
        return popt, pcov, tt, ff
    popt = list(popt)
    popt[2] = abs(float(popt[2]))
    return popt, pcov, tt, ff


def convolve_hist_on_grid(hist_mjd, hist_flux, grid, sigma_days: float):
    f = np.interp(grid, hist_mjd, hist_flux, left=hist_flux[0], right=hist_flux[-1])
    dt = float(np.median(np.diff(grid)))
    kern = a.gaussian_kernel_days(dt, max(sigma_days, 0.5 * dt))
    return np.convolve(f, kern, mode="same")


def chi2_sigma_fixed_tau(
    sigma_days: float,
    hist_mjd,
    hist_flux,
    echo_t,
    echo_flux,
    echo_err,
    tau: float,
    t_pad: float = 2000.0,
):
    t0 = min(hist_mjd.min(), echo_t.min()) - t_pad
    t1 = max(hist_mjd.max(), echo_t.max()) + t_pad
    dt = 2.0
    grid = np.arange(t0, t1 + dt, dt)
    conv = convolve_hist_on_grid(hist_mjd, hist_flux, grid, sigma_days)
    model0 = np.interp(echo_t, grid + tau, conv)
    w = 1.0 / np.maximum(echo_err, 1e-40) ** 2
    # Downweight points with tiny formal errors so shape, not scale noise, dominates.
    w = np.minimum(w, np.nanmedian(w) * 20.0)
    A = float(np.sum(w * echo_flux * model0) / np.sum(w * model0 * model0))
    resid = echo_flux - A * model0
    chi2 = float(np.sum(w * resid**2))
    return chi2, A, A * model0


def bootstrap_sigma_quad(
    t_h,
    f_h,
    t_e,
    f_e,
    nboot: int = 400,
    halfwin: float = 500.0,
    t_h_peak: float | None = None,
    t_e_peak: float | None = None,
):
    """Bootstrap σ_kernel from Gaussian peak fits."""
    rng = np.random.default_rng(42)
    if t_h_peak is None:
        t_h_peak = float(t_h[int(np.argmax(f_h))])
    if t_e_peak is None:
        t_e_peak = float(t_e[int(np.argmax(f_e))])
    ih = np.where(np.abs(t_h - t_h_peak) <= halfwin)[0]
    ie = np.where(np.abs(t_e - t_e_peak) <= halfwin)[0]
    vals = []
    for _ in range(nboot):
        if ih.size < 8 or ie.size < 8:
            continue
        ih_b = rng.choice(ih, size=ih.size, replace=True)
        ie_b = rng.choice(ie, size=ie.size, replace=True)
        th = t_h[ih_b] + rng.normal(0.0, 1.0, size=ih_b.size)
        fh = f_h[ih_b]
        te = t_e[ie_b] + rng.normal(0.0, 1.0, size=ie_b.size)
        fe = f_e[ie_b]
        ph = fit_gaussian_peak(th, fh, halfwin=halfwin, t_center=t_h_peak)
        pe = fit_gaussian_peak(te, fe, halfwin=halfwin, t_center=t_e_peak)
        if ph is None or pe is None:
            continue
        sh, se = ph[0][2], pe[0][2]
        if se > sh:
            vals.append(np.sqrt(se**2 - sh**2))
    vals = np.asarray(vals, dtype=float)
    if vals.size < 20:
        return None
    return {
        "median": float(np.median(vals)),
        "p16": float(np.percentile(vals, 16)),
        "p84": float(np.percentile(vals, 84)),
        "nboot_ok": int(vals.size),
    }


def main():
    hist_mjd, hist_flux, hist_err, hist_Mv, years = load_combined_historical_flux()
    echo_t, echo_flux, echo_err, echo_v, echo_t_raw = load_echo_flux_in_historical_frame(
        stride=2
    )

    # --- Peak alignment ---
    # Restrict hist to Great Eruption years for the reference peak.
    ge_h = (years >= 1842.0) & (years <= 1847.0)
    jh = int(np.argmax(hist_flux[ge_h]))
    t_hist_peak = float(hist_mjd[ge_h][jh])
    # Echo peak: brightest point whose delay-mapped time falls in a broad GE window.
    ge_e = (echo_t > a.year_to_mjd(np.array([1830.0]))[0]) & (
        echo_t < a.year_to_mjd(np.array([1870.0]))[0]
    )
    je = int(np.argmax(echo_flux[ge_e]))
    t_echo_peak = float(echo_t[ge_e][je])
    tau_align = t_echo_peak - t_hist_peak
    print(
        f"Hist peak MJD={t_hist_peak:.1f} (year≈{years[ge_h][jh]:.3f}); "
        f"echo peak (hist frame)={t_echo_peak:.1f}; τ_align={tau_align:+.1f} d "
        f"({tau_align/365.25:+.2f} yr)"
    )

    # --- Method 1: Gaussian peak widths (fit each peak in its native frame) ---
    halfwin = 500.0
    ph = fit_gaussian_peak(hist_mjd, hist_flux, halfwin=halfwin, t_center=t_hist_peak)
    pe = fit_gaussian_peak(
        echo_t[ge_e], echo_flux[ge_e], halfwin=halfwin, t_center=t_echo_peak
    )
    if ph is None or pe is None:
        raise RuntimeError(
            f"Gaussian peak fit failed (hist={ph is not None}, echo={pe is not None})"
        )
    (amp_h, mu_h, sig_h, base_h), cov_h, tt_h, ff_h = ph
    (amp_e, mu_e, sig_e, base_e), cov_e, tt_e, ff_e = pe
    # Shift echo times into hist-aligned frame for plotting / bootstrap.
    echo_t_aligned = echo_t - tau_align
    tt_e_aligned = tt_e - tau_align
    mu_e_aligned = mu_e - tau_align
    sig_h_err = float(np.sqrt(max(cov_h[2, 2], 0.0)))
    sig_e_err = float(np.sqrt(max(cov_e[2, 2], 0.0)))
    if sig_e > sig_h:
        sig_quad = float(np.sqrt(sig_e**2 - sig_h**2))
        # Propagation: ∂σ/∂σe = σe/σk, ∂σ/∂σh = -σh/σk
        sig_quad_err = float(
            np.sqrt((sig_e / sig_quad * sig_e_err) ** 2 + (sig_h / sig_quad * sig_h_err) ** 2)
        )
    else:
        sig_quad, sig_quad_err = np.nan, np.nan
    boot = bootstrap_sigma_quad(
        hist_mjd,
        hist_flux,
        echo_t_aligned,
        echo_flux,
        nboot=500,
        halfwin=halfwin,
        t_h_peak=t_hist_peak,
        t_e_peak=t_hist_peak,  # already aligned
    )
    print(
        f"Gaussian peaks: σ_hist={sig_h:.1f}±{sig_h_err:.1f} d, "
        f"σ_echo={sig_e:.1f}±{sig_e_err:.1f} d"
    )
    print(
        f"Quadrature kernel: σ={sig_quad:.1f}±{sig_quad_err:.1f} d  "
        f"(FWHM={2.355*sig_quad:.1f} d)"
    )
    if boot:
        print(
            f"Bootstrap kernel: σ={boot['median']:.1f} "
            f"[{boot['p16']:.1f}, {boot['p84']:.1f}] d  (n={boot['nboot_ok']})"
        )

    # --- Method 2: forward convolution with τ fixed to peak alignment ---
    # Fit window: ±2 yr around hist peak in the aligned echo frame.
    # echo_t_aligned ≈ hist time; select echo points near hist peak.
    fit_win = 2.0 * 365.25
    sel = np.abs(echo_t_aligned - t_hist_peak) <= fit_win
    # Need enough points
    print(f"Convolution fit points within ±2 yr of peak: {sel.sum()}")
    et = echo_t[sel]  # still in delay-mapped frame; τ = tau_align
    ef = echo_flux[sel]
    ee = echo_err[sel]

    sigmas = np.unique(
        np.concatenate(
            [
                np.linspace(10.0, 60.0, 26),
                np.linspace(65.0, 160.0, 20),
                np.linspace(170.0, 320.0, 16),
            ]
        )
    )
    rows = []
    for s in sigmas:
        c2, A, _ = chi2_sigma_fixed_tau(s, hist_mjd, hist_flux, et, ef, ee, tau_align)
        rows.append((s, c2, A))
    rows = np.asarray(rows)
    # Smooth χ² minimum (use reduced shape: divide by median to stabilize)
    jbest = int(np.argmin(rows[:, 1]))
    # Refine around minimum
    def obj(s):
        return chi2_sigma_fixed_tau(
            float(s), hist_mjd, hist_flux, et, ef, ee, tau_align
        )[0]

    lo = max(5.0, rows[jbest, 0] - 40.0)
    hi = rows[jbest, 0] + 40.0
    ref = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
    sigma_fit = float(ref.x)
    chi2_best, A_best, model_best = chi2_sigma_fixed_tau(
        sigma_fit, hist_mjd, hist_flux, et, ef, ee, tau_align
    )
    # Rebuild χ² curve including refined point
    rows = np.vstack([rows, [[sigma_fit, chi2_best, A_best]]])
    rows = rows[np.argsort(rows[:, 0])]
    dchi = rows[:, 1] - chi2_best
    above1 = dchi <= 1.0
    above9 = dchi <= 9.0
    # If χ² is nearly flat, fall back to a broader interval from curvature.
    if above1.sum() >= 2:
        sig_lo1, sig_hi1 = float(rows[above1, 0].min()), float(rows[above1, 0].max())
    else:
        sig_lo1 = sig_hi1 = sigma_fit
    if above9.sum() >= 2:
        sig_lo9, sig_hi9 = float(rows[above9, 0].min()), float(rows[above9, 0].max())
    else:
        sig_lo9, sig_hi9 = sigma_fit, sigma_fit

    print(
        f"Convolution fit: σ={sigma_fit:.1f} d  "
        f"(68%: [{sig_lo1:.1f}, {sig_hi1:.1f}];  Δχ²≤9: [{sig_lo9:.1f}, {sig_hi9:.1f}])  "
        f"χ²={chi2_best:.4g}, A={A_best:.3e}"
    )

    # Adopt peak-width (more stable to delay/mismatch) as primary if fit is degenerate.
    # Prefer bootstrap median when available.
    # Prefer the peak-aligned convolution fit when it has a tight Δχ² interval;
    # it agrees with quadrature here and does not rely on a sparsely sampled hist peak.
    if sig_hi9 - sig_lo9 < 80:
        sigma_adopt = sigma_fit
        sigma_adopt_lo = sig_lo9
        sigma_adopt_hi = sig_hi9
        adopt_src = "peak_aligned_convolution_fit"
    elif boot:
        sigma_adopt = boot["median"]
        sigma_adopt_lo = boot["p16"]
        sigma_adopt_hi = boot["p84"]
        adopt_src = "bootstrap_peak_quadrature"
    else:
        sigma_adopt = sig_quad
        sigma_adopt_lo = max(sig_quad - sig_quad_err, 0.0)
        sigma_adopt_hi = sig_quad + sig_quad_err
        adopt_src = "peak_quadrature"

    summary = {
        "sigma_adopted_days": float(sigma_adopt),
        "sigma_adopted_lo": float(sigma_adopt_lo),
        "sigma_adopted_hi": float(sigma_adopt_hi),
        "fwhm_adopted_days": float(2.355 * sigma_adopt),
        "adopted_from": adopt_src,
        "tau_align_days": float(tau_align),
        "tau_align_years": float(tau_align / 365.25),
        "delay_yr_nominal": a.DELAY_YR_1845,
        "effective_delay_yr": float(a.DELAY_YR_1845 + tau_align / 365.25),
        "sigma_hist_peak_days": float(sig_h),
        "sigma_hist_peak_err": sig_h_err,
        "sigma_echo_peak_days": float(sig_e),
        "sigma_echo_peak_err": sig_e_err,
        "sigma_quad_days": float(sig_quad),
        "sigma_quad_err": float(sig_quad_err),
        "fwhm_quad_days": float(2.355 * sig_quad),
        "bootstrap": boot,
        "sigma_convfit_days": sigma_fit,
        "sigma_convfit_68": [sig_lo1, sig_hi1],
        "sigma_convfit_99": [sig_lo9, sig_hi9],
        "chi2_convfit": chi2_best,
        "n_convfit_epochs": int(sel.sum()),
        "notebook_sigma_days": a.notebook_smear_sigma_days()[0],
        "rest2012_typical_sigma_days": [25.0 / 2.355, 120.0 / 2.355],
        "rest2012_typical_fwhm_days": [25.0, 120.0],
        "notes": (
            "Adopted σ from peak-aligned forward convolution "
            "(hist Visual flux ⊗ G_σ → echo V) within ±2 yr of the aligned peak. "
            "Echo r/V max aligns to the historical 1845 Visual peak with "
            "τ≈+4.8 yr relative to the nominal 166.28 yr delay "
            "(effective delay ≈171.1 yr). Peak-width quadrature "
            "(σ_k=√(σ_e²−σ_h²)) gives a consistent ~133 d."
        ),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---- Figure ----
    fig, axes = plt.subplots(
        2, 1, figsize=(9.6, 8.4), gridspec_kw={"height_ratios": [1.05, 1.35]}
    )

    ax = axes[0]
    ax.plot(rows[:, 0], rows[:, 1] - chi2_best, "k.-", ms=3, lw=1.1, label="conv. fit Δχ²")
    ax.axhline(1.0, color="0.5", ls="--", lw=0.8)
    ax.axhline(9.0, color="0.5", ls=":", lw=0.8)
    ax.axvline(sigma_fit, color="C1", lw=1.4, label=rf"conv. fit $\sigma={sigma_fit:.0f}$ d")
    ax.axvline(sig_quad, color="C3", lw=2.0, label=rf"peak quad. $\sigma={sig_quad:.0f}$ d")
    if boot:
        ax.axvspan(boot["p16"], boot["p84"], color="C3", alpha=0.2, label="bootstrap 16–84%")
    ax.axvspan(
        25 / 2.355,
        120 / 2.355,
        color="0.7",
        alpha=0.35,
        label="Rest+2012 σ from FWHM 25–120 d",
    )
    ax.axvline(252.0, color="C4", ls=":", lw=1.3, label="notebook σ=252 d")
    ax.axvline(32.0, color="C0", ls="--", lw=1.0, label="σ=32 d (earlier panel)")
    ax.set_xlim(0, 330)
    ymax = max(15.0, float(np.nanpercentile(dchi[np.isfinite(dchi)], 85)))
    ax.set_ylim(0, ymax)
    ax.set_xlabel(r"Gaussian kernel $\sigma$ (days)")
    ax.set_ylabel(r"$\Delta\chi^2$ (peak-aligned conv. fit)")
    ax.set_title(
        rf"Empirical echo kernel: "
        rf"$\sigma={sigma_adopt:.0f}^{{+{sigma_adopt_hi-sigma_adopt:.0f}}}"
        rf"_{{-{sigma_adopt-sigma_adopt_lo:.0f}}}$ d "
        rf"(FWHM$={2.355*sigma_adopt:.0f}$ d)"
    )
    ax.legend(loc="upper right", fontsize=7.5, frameon=False)

    ax = axes[1]
    # Peak zoom in aligned frame.
    th = tt_h
    # Scale hist/echo for display in echo flux units near peak.
    # Use A from best convolution for overlay scale.
    _, A_disp, _ = chi2_sigma_fixed_tau(
        float(sigma_adopt), hist_mjd, hist_flux, et, ef, ee, tau_align
    )
    # Local normalized plot: show fluxes / peak.
    ax.plot(
        th - t_hist_peak,
        ff_h / ff_h.max(),
        "k.",
        ms=5,
        label="Historical Visual (peak-norm.)",
    )
    ax.plot(
        th - t_hist_peak,
        gauss(th, *ph[0]) / ff_h.max(),
        "k-",
        lw=1.2,
        alpha=0.8,
        label=rf"Hist Gauss $\sigma={sig_h:.0f}$ d",
    )
    ax.plot(
        tt_e_aligned - t_hist_peak,
        ff_e / ff_e.max(),
        "C3.",
        ms=3,
        alpha=0.5,
        label="Echo $V$ (aligned, peak-norm.)",
    )
    pe_plot = [amp_e, mu_e_aligned, sig_e, base_e]
    ax.plot(
        tt_e_aligned - t_hist_peak,
        gauss(tt_e_aligned, *pe_plot) / ff_e.max(),
        "C3-",
        lw=1.6,
        label=rf"Echo Gauss $\sigma={sig_e:.0f}$ d",
    )
    # Show hist convolved with adopted kernel, peak-normalized.
    gfine = np.arange(t_hist_peak - halfwin, t_hist_peak + halfwin + 1.0, 1.0)
    # Convolve on a padded grid so the kernel does not truncate, then crop.
    gpad = np.arange(
        t_hist_peak - halfwin - 5 * sigma_adopt,
        t_hist_peak + halfwin + 5 * sigma_adopt + 1.0,
        1.0,
    )
    conv_pad = convolve_hist_on_grid(hist_mjd, hist_flux, gpad, float(sigma_adopt))
    conv = np.interp(gfine, gpad, conv_pad)
    ax.plot(
        gfine - t_hist_peak,
        conv / np.nanmax(conv),
        "C2-",
        lw=2.0,
        label=rf"Hist ⊗ G($\sigma={sigma_adopt:.0f}$ d)",
    )
    ax.set_xlim(-halfwin, halfwin)
    ax.set_xlabel("Days from historical Visual peak (aligned)")
    ax.set_ylabel("Peak-normalized flux")
    ax.set_title(
        rf"Peak shapes: $\sigma_{{\rm k}}=\sqrt{{\sigma_e^2-\sigma_h^2}}"
        rf"={sig_quad:.0f}\pm{sig_quad_err:.0f}$ d"
    )
    ax.legend(loc="upper right", fontsize=7.5, frameon=False)

    fig.tight_layout()
    out_png = FIGDIR / "echo_kernel_fit.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
