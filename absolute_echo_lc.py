#!/usr/bin/env python3
"""
Absolute (dereddened) light-echo photometry calibrated to the historical
Visual light curve of η Carinae.

1. Historical Open/Visual curve (Smith & Frew 2011 + Frew 2004 key points)
   → absolute M_V with direct LOS extinction A_V=1.4 and distance 2.3 kpc
   (μ = 11.81). This is NOT the light-echo reddening.

2. At each light-echo epoch, synthesize a dereddened Visual magnitude from
   the Pickles I template at the g−i color temperature, scaled to the
   dereddened DECam photometry. The offset

        μ_eff = < m_V,echo_dered − M_V,hist >

   (after aligning the echo peak to the 1845 historical peak) is an
   effective modulus that folds in distance, scattering geometry, and
   echo surface brightness. Apply the same μ_eff to dereddened griz.

3. Plot absolute dereddened griz light curves.

4. Plot absolute r vs SN-impostor R/r light curves, phased to r-band maximum.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import photo_spec_teff as ps
import reconciled_photo_teff as rpt
import rest2012_joint_mcmc as jm

ROOT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures" / "rest2012_spectral_type"
HIST_PATH = ROOT / "data" / "historical" / "eta_car_visual_sf11.csv"
IMPOSTOR_DIR = ROOT / "data" / "other_transients" / "impostors"
BESSELL_V = ROOT / "data" / "filters" / "bessell" / "bessell_V.dat"
FIGDIR.mkdir(parents=True, exist_ok=True)

# Direct LOS to η Car (Smith 2006 / Smith & Frew 2011), NOT echo reddening.
DISTANCE_PC = 2300.0
MU_TRUE = 5.0 * np.log10(DISTANCE_PC) - 5.0  # 11.809
A_V_LOS = 1.4
# Echo continuum reddening from joint Mg+Ca fit.
EBV_ECHO = rpt.EBV
RV_ECHO = rpt.RV
# Rest+2012 delay that maps the modern echo LC onto the 1845 historical peak.
DELAY_YR_1845 = 166.28
# Echo temporal smearing (Xiaolong convolve_fit.ipynb): Gaussian σ=100 samples on
# the MCMC model grid (Δt≈2.52 d) → σ≈252 d, FWHM≈594 d. Rest+2012 literature
# for typical Galactic LE dust/PSF windows is FWHM ≈ 25–120 d (∼1–4 months).
MODEL_LC_PATH = ROOT / "emcee_fitting" / "LC_tables" / "models" / "rLC_mod2.csv"
NOTEBOOK_SIGMA_SAMPLES = 100.0


def year_to_mjd(year: np.ndarray) -> np.ndarray:
    """Fractional Gregorian year → MJD without going through astropy Time
    (avoids ERFA warnings for pre-1850 dates in the historical LC)."""
    year = np.asarray(year, dtype=float)
    # JD at year Y.0 (Gregorian): approx from Meeus; good to ~minutes.
    # MJD = JD − 2400000.5. Use days since J2000.0 = 2000.0 → MJD 51544.5.
    return 51544.5 + (year - 2000.0) * 365.25


def load_historical_absolute():
    df = pd.read_csv(HIST_PATH)
    mjd = year_to_mjd(df["year"].values)
    m_v = df["m_V"].values.astype(float)
    m_v_err = df["m_V_err"].values.astype(float)
    M_v = m_v - A_V_LOS - MU_TRUE
    return mjd, M_v, m_v_err, df


def load_echo_dereddened():
    filters = ps.load_filters()
    teffs, _, wave, flux = ps.template_library(filters)
    tgrid, gi0 = rpt.pickles_gi_calibration(filters, teffs, wave, flux)
    A = rpt.band_extinctions(filters, teffs, wave, flux, EBV_ECHO, RV_ECHO)
    t, g, ge, r, re, i, ie, z, ze = rpt.load_light_curves()
    g0, r0, i0, z0 = g - A["g"], r - A["r"], i - A["i"], z - A["z"]
    gi = g0 - i0
    teff = rpt.teff_from_gi(gi, tgrid, gi0)
    return {
        "t": t,
        "g0": g0,
        "r0": r0,
        "i0": i0,
        "z0": z0,
        "ge": ge,
        "re": re,
        "ie": ie,
        "ze": ze,
        "teff": teff,
        "filters": filters,
        "teffs": teffs,
        "wave": wave,
        "flux": flux,
        "A": A,
    }


def load_bessell_v():
    w, t = np.loadtxt(BESSELL_V).T
    return w, t


def ab_mag_through_filter(wave, flux, filt_w, filt_t):
    """AB magnitude for F_λ spectrum (erg/s/cm^2/Å)."""
    fi = np.interp(filt_w, wave, flux, left=0.0, right=0.0)
    # Photon-weighted for CCD-like: ∫ F_λ λ T dλ / ∫ λ T dλ
    # Convert F_λ to F_ν at pivot for AB: m_AB = -2.5 log10(F_ν) - 48.60
    # F_ν = F_λ * λ^2 / c with λ in Å, c=2.99792458e18 Å/s
    c_A = 2.99792458e18
    num = np.trapezoid(fi * filt_t * filt_w, filt_w)
    den = np.trapezoid(filt_t / filt_w, filt_w)
    if den <= 0 or num <= 0:
        return np.nan
    # Effective F_ν from photon-counting AB convention
    f_nu = (num / c_A) / den
    return -2.5 * np.log10(f_nu) - 48.60


def synthesize_echo_V(echo, stride: int = 20):
    """
    Dereddened Visual AB mag of the echo from Pickles I at the local Teff,
    scaled so the model matches dereddened DECam r (least line-contaminated
    band among g,r for continuum).
    """
    filt_v = load_bessell_v()
    filters = echo["filters"]
    teffs, wave, flux = echo["teffs"], echo["wave"], echo["flux"]
    t = echo["t"][::stride]
    teff = echo["teff"][::stride]
    r0 = echo["r0"][::stride]
    out_v = np.full(t.shape, np.nan)
    for j in range(len(t)):
        if not np.isfinite(teff[j]) or not np.isfinite(r0[j]):
            continue
        T = float(np.clip(teff[j], 4000.0, 9000.0))
        tmpl = jm.interp_template(T, teffs, flux)
        # Model r AB for unit-normalized template, then scale to observed r0.
        sig_r, _ = ps.band_signal(wave, tmpl, filters["r"], min_cov=0.7)
        if not np.isfinite(sig_r) or sig_r <= 0:
            continue
        # AB from F_λ: use same convention as band_signal ratio colors —
        # convert via zero-point relative to observed r0.
        # Synthetic r AB for template at arbitrary scale S: r = zp - 2.5 log10(S*sig_r)
        # We need V - r = -2.5 log10(sig_V/sig_r) so V = r0 + (V-r)_model.
        v_ab = ab_mag_through_filter(wave, tmpl, *filt_v)
        r_ab = ab_mag_through_filter(wave, tmpl, filters["r"][0], filters["r"][1])
        if not np.isfinite(v_ab) or not np.isfinite(r_ab):
            # Fallback: Lupton-like transform from dereddened g,r
            continue
        out_v[j] = r0[j] + (v_ab - r_ab)
    # Fill gaps with Jordi/Lupton-style V≈g−0.03−0.42(g−r) on dereddened mags
    g0 = echo["g0"][::stride]
    miss = ~np.isfinite(out_v)
    out_v[miss] = g0[miss] - 0.03 - 0.42 * (g0[miss] - r0[miss])
    return t, out_v


def effective_modulus(echo_t, echo_v, hist_mjd, hist_Mv, delay_yr=DELAY_YR_1845):
    delay_days = delay_yr * 365.25
    # Map echo epochs onto historical time.
    t_hist_of_echo = echo_t - delay_days
    # Interpolate historical absolute M_V onto those epochs.
    order = np.argsort(hist_mjd)
    M_interp = np.interp(t_hist_of_echo, hist_mjd[order], hist_Mv[order], left=np.nan, right=np.nan)
    ok = np.isfinite(echo_v) & np.isfinite(M_interp)
    # Prefer epochs near the historical peak (brightest).
    peak_mjd = hist_mjd[np.nanargmin(hist_Mv)]
    near = ok & (np.abs(t_hist_of_echo - peak_mjd) < 400.0)
    if near.sum() < 5:
        near = ok
    mu_eff = float(np.nanmedian(echo_v[near] - M_interp[near]))
    scatter = float(np.nanstd(echo_v[near] - M_interp[near]))
    return mu_eff, scatter, t_hist_of_echo, M_interp, near


def notebook_smear_sigma_days() -> tuple[float, float, float]:
    """Return (σ_days, FWHM_days, Δt_model) from Xiaolong convolve_fit.ipynb."""
    if MODEL_LC_PATH.exists():
        mjd = pd.read_csv(MODEL_LC_PATH)["mjd"].to_numpy(dtype=float)
        dt = float(np.median(np.diff(mjd)))
    else:
        dt = 2.52
    sigma_days = NOTEBOOK_SIGMA_SAMPLES * dt
    return sigma_days, 2.355 * sigma_days, dt


def gaussian_kernel_days(dt: float, sigma_days: float, nsig: float = 5.0) -> np.ndarray:
    half = max(1, int(np.ceil(nsig * sigma_days / dt)))
    x = np.arange(-half, half + 1, dtype=float) * dt
    kern = np.exp(-0.5 * (x / sigma_days) ** 2)
    return kern / kern.sum()


def smear_absolute_lc(phase, Mag, sigma_days: float, grid_dt: float = 1.0):
    """
    Convolve an absolute-mag light curve with a Gaussian of width sigma_days
    in flux space (echo-like temporal smearing). Returns (phase_grid, Mag_smeared)
    re-phased so the smeared peak is at phase=0.
    """
    phase = np.asarray(phase, dtype=float)
    Mag = np.asarray(Mag, dtype=float)
    ok = np.isfinite(phase) & np.isfinite(Mag)
    phase, Mag = phase[ok], Mag[ok]
    if phase.size < 5:
        return phase, Mag
    order = np.argsort(phase)
    phase, Mag = phase[order], Mag[order]
    # Pad edges with end values so convolution does not pull to zero flux.
    pmin, pmax = phase[0] - 5 * sigma_days, phase[-1] + 5 * sigma_days
    grid = np.arange(pmin, pmax + grid_dt, grid_dt)
    # Interpolate in flux; hold constant outside the observed window.
    flux = 10.0 ** (-0.4 * Mag)
    flux_g = np.interp(grid, phase, flux, left=flux[0], right=flux[-1])
    kern = gaussian_kernel_days(grid_dt, sigma_days)
    flux_s = np.convolve(flux_g, kern, mode="same")
    Mag_s = -2.5 * np.log10(np.clip(flux_s, 1e-40, None))
    # Trim to original phase coverage (avoid padded wings in the plot).
    keep = (grid >= phase[0]) & (grid <= phase[-1])
    grid, Mag_s = grid[keep], Mag_s[keep]
    k = int(np.nanargmin(Mag_s))
    return grid - grid[k], Mag_s


def load_impostor_R(
    path,
    band_prefer=("R", "r", "r'", "rs", "R_c", "Rc"),
    lumdist_mpc=None,
    ebv=0.0,
    rv=3.1,
    a_band=None,
):
    df = pd.read_csv(path)
    # Normalize column names
    cols = {c.lower(): c for c in df.columns}
    time_c = cols.get("time") or cols.get("mjd")
    mag_c = cols.get("magnitude") or cols.get("mag")
    band_c = cols.get("band") or cols.get("filter")
    err_c = cols.get("e_magnitude") or cols.get("magunc") or cols.get("err")
    if band_c is None:
        return np.array([]), np.array([]), np.array([])
    band = df[band_c].astype(str)
    keep = np.zeros(len(df), dtype=bool)
    for b in band_prefer:
        keep |= band.str.lower() == b.lower()
    d = df.loc[keep].copy()
    if d.empty:
        return np.array([]), np.array([]), np.array([])
    t = d[time_c].astype(float).values
    m = d[mag_c].astype(float).values
    e = d[err_c].astype(float).values if err_c and err_c in d else np.full_like(m, np.nan)
    # Drop limits / nonsense
    good = np.isfinite(t) & np.isfinite(m) & (m < 30) & (m > 5)
    t, m, e = t[good], m[good], e[good]
    if a_band is None:
        # CCM89-ish A_R/A_V ≈ 0.75 for R_V=3.1
        a_band = 0.75 * rv * ebv
    if lumdist_mpc is None:
        return t, m, e  # apparent
    mu = 5.0 * np.log10(lumdist_mpc * 1e6) - 5.0
    return t, m - a_band - mu, e


def main():
    hist_mjd, hist_Mv, hist_err, hist_df = load_historical_absolute()
    echo = load_echo_dereddened()
    echo_t, echo_v = synthesize_echo_V(echo, stride=10)

    mu_eff, mu_scat, t_mapped, M_interp, near = effective_modulus(
        echo_t, echo_v, hist_mjd, hist_Mv, DELAY_YR_1845
    )

    summary = {
        "distance_pc": DISTANCE_PC,
        "mu_true": MU_TRUE,
        "A_V_LOS": A_V_LOS,
        "ebv_echo": EBV_ECHO,
        "rv_echo": RV_ECHO,
        "delay_yr_1845": DELAY_YR_1845,
        "mu_eff": mu_eff,
        "mu_eff_scatter": mu_scat,
        "n_cal_epochs": int(near.sum()),
        "echo_V_at_cal_median": float(np.nanmedian(echo_v[near])),
        "hist_Mv_at_cal_median": float(np.nanmedian(M_interp[near])),
        "M_griz": "m_dered - mu_eff",
    }
    out_json = FIGDIR / "absolute_echo_lc_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(
        f"\nEffective modulus μ_eff = {mu_eff:.3f} ± {mu_scat:.3f} mag "
        f"(true μ={MU_TRUE:.3f}; A_V,LOS={A_V_LOS})"
    )

    # Absolute dereddened griz
    Mg = echo["g0"] - mu_eff
    Mr = echo["r0"] - mu_eff
    Mi = echo["i0"] - mu_eff
    Mz = echo["z0"] - mu_eff
    t = echo["t"]

    # ---- Figure 1: absolute griz ----
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for y, ye, c, lab in (
        (Mg, echo["ge"], "C0", "g"),
        (Mr, echo["re"], "C3", "r"),
        (Mi, echo["ie"], "C1", "i"),
        (Mz, echo["ze"], "C4", "z"),
    ):
        ax.fill_between(t, y - ye, y + ye, color=c, alpha=0.2, linewidth=0)
        ax.plot(t, y, color=c, lw=1.3, label=lab)
    ax.invert_yaxis()
    ax.set_xlabel("MJD")
    ax.set_ylabel("Absolute mag (dereddened)")
    ax.set_title(
        rf"EC1 absolute light curves  ($\mu_{{\rm eff}}={mu_eff:.2f}$, "
        rf"$E(B-V)_{{\rm echo}}={EBV_ECHO:.3f}$, $R_V={RV_ECHO}$)"
    )
    ax.legend(loc="upper right", ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "absolute_griz_lc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: r vs impostors ----
    # Literature distances / extinctions (R-like).
    # Each entry: name, path, D_L [Mpc], E(B−V), optional A_band override.
    impostors = [
        ("SN 2009ip", IMPOSTOR_DIR / "SN2009ip_phot.csv", 20.4, 0.019, 0.051),  # μ≈31.55; A_R Smith
        ("AT 2016jbu", IMPOSTOR_DIR / "AT2016jbu_r_sample.csv", 20.9, 0.179, None),  # Brennan+22 μ=31.60, A_V=0.556
        ("SN 1997bs", IMPOSTOR_DIR / "SN1997bs_phot.csv", 8.55, 0.029, None),
        ("SN 2008S", IMPOSTOR_DIR / "SN2008S_phot.csv", 5.7, 0.288, None),  # NGC 6946; OSC dist wrong
        ("SN 2015bh", IMPOSTOR_DIR / "SN2015bh_phot.csv", 28.5, 0.019, None),
    ]

    # Phase to r maximum for Eta Car echo
    jpeak = int(np.nanargmin(Mr))
    t_peak = t[jpeak]
    phase_eta = t - t_peak
    Mr_peak = Mr[jpeak]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.fill_between(
        phase_eta, Mr - echo["re"], Mr + echo["re"], color="C3", alpha=0.25, linewidth=0
    )
    ax.plot(phase_eta, Mr, color="C3", lw=2.0, label=rf"η Car EC1 $r$  ($M_r^{{\rm peak}}={Mr_peak:.1f}$)")

    colors = ["C0", "C2", "C4", "C5", "C6", "C1"]
    for (name, path, d_mpc, ebv, a_r), col in zip(impostors, colors):
        if not path.exists():
            continue
        ti, Mi_abs, ei = load_impostor_R(path, lumdist_mpc=d_mpc, ebv=ebv, a_band=a_r)
        if ti.size < 5:
            continue
        # Use brightest point as maximum
        k = int(np.nanargmin(Mi_abs))
        ax.plot(
            ti - ti[k],
            Mi_abs,
            ".",
            ms=3,
            color=col,
            alpha=0.7,
            label=rf"{name}  ($M_{{\rm peak}}={Mi_abs[k]:.1f}$)",
        )
        print(f"{name}: n={ti.size}, M_peak={Mi_abs[k]:.2f}")

    # UGC 2773-OT unfiltered (relative luminosity scale via published peak ~−14)
    ugc_path = ROOT / "data" / "other_transients" / "UGC2773_unfiltered.csv"
    if ugc_path.exists():
        ugc = pd.read_csv(ugc_path, sep=r"\s+")
        # Smith et al.: peak M ≈ −14; shift unfiltered LC to that peak absolute.
        tu = ugc["MJD"].values
        mu = ugc["mag"].values
        k = int(np.nanargmin(mu))
        Mu = mu - mu[k] - 14.0
        ax.plot(tu - tu[k], Mu, ".-", ms=4, color="0.3", alpha=0.8, label="UGC 2773-OT (unfilt.)")

    ax.axvline(0, color="0.6", ls="--", lw=0.8)
    ax.invert_yaxis()
    # Full EC1 baseline (~−9 to +15 yr) so pre-/post-peak η Car structure is visible;
    # impostors still cluster near day 0.
    ax.set_xlim(float(np.nanmin(phase_eta)) - 100, float(np.nanmax(phase_eta)) + 100)
    ax.set_xlabel("Time from $r$-band maximum (days)")
    ax.set_ylabel(r"Absolute magnitude ($r$ / $R$)")
    ax.set_title("η Car light echo vs SN impostors")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "absolute_r_vs_impostors.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2b: impostors with echo-like temporal smearing ----
    sigma_nb, fwhm_nb, model_dt = notebook_smear_sigma_days()
    # Empirical kernel from estimate_echo_kernel.py when available.
    kern_json = FIGDIR / "echo_kernel_fit_summary.json"
    if kern_json.exists():
        kern = json.loads(kern_json.read_text())
        sigma_emp = float(kern["sigma_adopted_days"])
        fwhm_emp = float(kern["fwhm_adopted_days"])
        sigma_emp_lo = float(kern.get("sigma_adopted_lo", sigma_emp))
        sigma_emp_hi = float(kern.get("sigma_adopted_hi", sigma_emp))
    else:
        sigma_emp, fwhm_emp = 135.0, 2.355 * 135.0
        sigma_emp_lo, sigma_emp_hi = 120.0, 150.0
    # Rest+2012 typical LE window for Galactic echoes: FWHM ~25–120 d; use mid-range.
    fwhm_rest = 75.0
    sigma_rest = fwhm_rest / 2.355
    summary["echo_smear_sigma_days"] = sigma_emp
    summary["echo_smear_fwhm_days"] = fwhm_emp
    summary["echo_smear_sigma_lo"] = sigma_emp_lo
    summary["echo_smear_sigma_hi"] = sigma_emp_hi
    summary["echo_smear_notebook_sigma_days"] = sigma_nb
    summary["echo_smear_model_dt_days"] = model_dt
    summary["echo_smear_rest2012_fwhm_days"] = fwhm_rest
    summary["echo_smear_note"] = (
        "Adopted σ from empirical hist⊗G→echo fit (see echo_kernel_fit_summary.json). "
        "Notebook illustrative σ≈252 d; Rest+2012 typical FWHM ~25–120 d."
    )
    out_json.write_text(json.dumps(summary, indent=2))

    # Collect impostor absolute LCs once (phase relative to raw peak).
    impostor_lcs = []
    for (name, path, d_mpc, ebv, a_r), col in zip(impostors, colors):
        if not path.exists():
            continue
        ti, Mi_abs, ei = load_impostor_R(path, lumdist_mpc=d_mpc, ebv=ebv, a_band=a_r)
        if ti.size < 5:
            continue
        k = int(np.nanargmin(Mi_abs))
        impostor_lcs.append((name, ti - ti[k], Mi_abs, col))
    if ugc_path.exists():
        ugc = pd.read_csv(ugc_path, sep=r"\s+")
        tu = ugc["MJD"].values
        mu = ugc["mag"].values
        k = int(np.nanargmin(mu))
        impostor_lcs.append(("UGC 2773-OT", tu - tu[k], mu - mu[k] - 14.0, "0.3"))

    sig_p = sigma_emp_hi - sigma_emp
    sig_m = sigma_emp - sigma_emp_lo
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 9.0), sharex=True, sharey=True)

    # Top: raw (unconvolved) light curves as data points
    ax = axes[0]
    ax.fill_between(
        phase_eta, Mr - echo["re"], Mr + echo["re"], color="C3", alpha=0.25, linewidth=0
    )
    ax.plot(
        phase_eta,
        Mr,
        color="C3",
        lw=1.8,
        label=rf"η Car EC1 $r$  ($M_r^{{\rm peak}}={Mr_peak:.1f}$)",
    )
    for name, ph, Mag, col in impostor_lcs:
        ax.plot(
            ph,
            Mag,
            ".",
            ms=3.5,
            color=col,
            alpha=0.75,
            label=rf"{name}  ($M_{{\rm peak}}={np.nanmin(Mag):.1f}$)",
        )
    ax.axvline(0, color="0.6", ls="--", lw=0.8)
    ax.set_ylabel("Absolute magnitude")
    ax.set_title("Unconvolved")
    ax.legend(loc="lower left", frameon=False, fontsize=7)

    # Bottom: impostors convolved with empirical echo kernel
    ax = axes[1]
    ax.fill_between(
        phase_eta, Mr - echo["re"], Mr + echo["re"], color="C3", alpha=0.25, linewidth=0
    )
    ax.plot(
        phase_eta,
        Mr,
        color="C3",
        lw=1.8,
        label=rf"η Car EC1 $r$  ($M_r^{{\rm peak}}={Mr_peak:.1f}$)",
    )
    smeared_mags = [Mr]
    for name, ph, Mag, col in impostor_lcs:
        ph_s, M_s = smear_absolute_lc(ph, Mag, sigma_emp)
        smeared_mags.append(M_s)
        ax.plot(
            ph_s,
            M_s,
            "-",
            lw=1.4,
            color=col,
            alpha=0.9,
            label=rf"{name}  ($M_{{\rm peak}}={np.nanmin(M_s):.1f}$)",
        )
    ax.axvline(0, color="0.6", ls="--", lw=0.8)
    ax.set_xlim(float(np.nanmin(phase_eta)) - 100, float(np.nanmax(phase_eta)) + 100)
    # Shared y-range from unconvolved + convolved data (inverted magnitude axis).
    all_m = [Mr] + [Mag for _, _, Mag, _ in impostor_lcs] + smeared_mags
    y_lo = float(np.nanmin([np.nanmin(m) for m in all_m]))
    y_hi = float(np.nanmax([np.nanmax(m) for m in all_m]))
    pad = 0.05 * (y_hi - y_lo)
    for ax_ in axes:
        ax_.set_ylim(y_hi + pad, y_lo - pad)  # brighter (more negative) at top
    ax.set_ylabel("Absolute magnitude")
    ax.set_title(rf"Convolved ($\sigma={sigma_emp:.0f}^{{+{sig_p:.0f}}}_{{-{sig_m:.0f}}}$ d)")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    axes[1].set_xlabel("Time from $r$-band maximum (days)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "absolute_r_vs_impostors_smeared.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Echo temporal resolution — empirical: σ={sigma_emp:.1f} d "
        f"[{sigma_emp_lo:.1f}, {sigma_emp_hi:.1f}], FWHM={fwhm_emp:.1f} d; "
        f"notebook σ={sigma_nb:.1f} d; Rest+2012 typical FWHM~{fwhm_rest:.0f} d"
    )

    # Diagnostic: echo V vs historical M_V on aligned time
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.plot(hist_mjd, hist_Mv, "k.", ms=4, label=r"Historical $M_V$ (LOS $A_V=1.4$)")
    ax.plot(
        t_mapped[near],
        echo_v[near] - mu_eff,
        "C3.",
        ms=3,
        label=r"Echo $V_{\rm syn}-\mu_{\rm eff}$",
    )
    ax.invert_yaxis()
    ax.set_xlabel("MJD (historical frame)")
    ax.set_ylabel("Absolute $V$")
    ax.set_title(rf"Calibration check  ($\mu_{{\rm eff}}={mu_eff:.2f}$)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "absolute_V_calibration_check.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {FIGDIR / 'absolute_griz_lc.png'}")
    print(f"Wrote {FIGDIR / 'absolute_r_vs_impostors.png'}")
    print(f"Wrote {FIGDIR / 'absolute_r_vs_impostors_smeared.png'}")
    print(f"Wrote {FIGDIR / 'absolute_V_calibration_check.png'}")
    print(f"Wrote {out_json}")
    print(f"η Car EC1 peak M_r = {Mr_peak:.2f} at MJD {t_peak:.1f}")


if __name__ == "__main__":
    main()
