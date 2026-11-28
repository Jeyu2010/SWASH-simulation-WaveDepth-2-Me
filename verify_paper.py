"""
Paper Depth Inversion Verification
===================================
Verifies the shoaling-based depth inversion method against SWASH simulations.

Beach-experiment profile, T = 8 s, H = 0.5 m. Two cases (see case_config.py):
    jonswap → swash_run_T8s/          regular → swash_run_T8s_regular/
Run swash_run.py first. Every case whose output exists is verified.

Outputs per case (<wave> = jonswap | regular):
    paper_verification_T8s_<wave>.png, results_points_T8s_<wave>.csv,
    results_gauges_RML_T8s_<wave>.csv;  results_summary.csv (all cases)

Usage:  python verify_paper.py [--wave jonswap|regular|both]
"""
import argparse
import case_config as C

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import brentq
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────────
CSV      = C.CSV
BASE_DIR = C.BASE_DIR

# ── Constants ────────────────────────────────────────────────────────────────────
g      = 9.81
dx_reg = C.dx  # same grid as swash_run.py
REF_X  = 50.0  # reference point R (experiment)


# ════════════════════════════════════════════════════════════════════════════════
# Helper functions
# ════════════════════════════════════════════════════════════════════════════════

def load_bathymetry():
    df    = pd.read_csv(CSV).sort_values("XP_m")
    x_raw = df["XP_m"].values
    h_raw = df["Depth_m"].values
    x_grid = np.arange(x_raw[0], x_raw[-1] + 0.5*dx_reg, dx_reg)
    h_grid = np.interp(x_grid, x_raw, h_raw)
    return x_grid, h_grid


def wavenumber(h, omega):
    k0 = omega**2 / g
    return brentq(lambda k: omega**2 - g*k*np.tanh(k*h),
                  k0*0.001, k0*100, xtol=1e-12)


def group_velocity(h, omega):
    k  = wavenumber(max(h, 0.05), omega)
    kh = k * max(h, 0.05)
    n  = 0.5 * (1 + 2*kh / np.sinh(2*kh))
    return n * omega / k


def load_swash_watl(wave):
    run_dir = C.run_dir(wave)
    blk     = run_dir / "watl.blk"
    if not blk.exists():
        raise FileNotFoundError(
            f"SWASH output not found: {blk}\n"
            f"Run:  python swash_run.py --wave {wave}"
        )
    with open(str(blk)) as f:
        flat = np.array(f.read().split(), dtype=float)
    return flat


def bandpass(watl, n_times, dt_out, f0, bw=0.25):
    freqs    = np.fft.rfftfreq(n_times, d=dt_out)
    band     = (freqs >= f0*(1-bw)) & (freqs <= f0*(1+bw))
    fft_all  = np.fft.rfft(watl, axis=0)
    fft_b    = fft_all.copy()
    fft_b[~band, :] = 0
    return np.fft.irfft(fft_b, n=n_times, axis=0), band, freqs


def invert_depth(A_ref, A_t, nTanh_s, T):
    """Returns (h_recovered, P). h_recovered=NaN when P not in (0, 0.5)."""
    if A_t <= 0 or A_ref <= 0:
        return np.nan, np.nan
    P = (A_ref / A_t)**2 * nTanh_s
    if not (0 < P < 0.5):
        return np.nan, P
    try:
        z = brentq(lambda z: 0.5*(1 + 2*z/np.sinh(min(2*z, 700.)))*np.tanh(z) - P,
                   1e-8, 15., xtol=1e-12)
        return z * g * T**2 * np.tanh(z) / (4 * np.pi**2), P
    except ValueError:
        return np.nan, P


def error_stats(h_rec, h_true, h_max_valid, label):
    mask = np.isfinite(h_rec) & (h_true > 0.5) & (h_true < h_max_valid)
    if not mask.sum():
        print(f"  {label}: no valid points")
        return None
    ae   = np.abs(h_rec[mask] - h_true[mask])
    re   = ae / h_true[mask] * 100
    rmse = np.sqrt(np.mean(ae**2))
    mre  = np.mean(re)
    ok5  = (re < 5).sum()
    ok20 = (re < 20).sum()
    n    = mask.sum()
    print(f"  {label}: N={n}  RMSE={rmse:.3f}m  mean_rel={mre:.1f}%  "
          f"<5%:{ok5}/{n}  <20%:{ok20}/{n}")
    return rmse, np.mean(ae), mre, ok5, ok20, n


# ════════════════════════════════════════════════════════════════════════════════
# Plotting style
# ════════════════════════════════════════════════════════════════════════════════

BG_DARK  = "#0d1117"
BG_PANEL = "#161b22"
BG_GRID  = "#21262d"
BORDER   = "#30363d"
TEXT     = "#c9d1d9"
MUTED    = "#8b949e"
ORANGE   = "#ffa657"
RED      = "#ff6b6b"
GREEN    = "#56d364"
BLUE     = "#58a6ff"
PURPLE   = "#d2a8ff"


def style_ax(ax, ylabel, title=None):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ax.spines.values(): s.set_edgecolor(BORDER)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, pad=5)
    ax.grid(True, color=BG_GRID, lw=0.6, ls="--")


def legend(ax, **kwargs):
    ax.legend(fontsize=8, framealpha=0.5, labelcolor=TEXT,
              facecolor=BG_PANEL, edgecolor=BORDER, **kwargs)


# ════════════════════════════════════════════════════════════════════════════════
# Main verification function — runs for one period T
# ════════════════════════════════════════════════════════════════════════════════

def verify(T, x_raw, h_raw, wave):
    print(f"\n{'='*60}")
    print(f"  Verification  T={T}s  case={wave}")
    print(f"{'='*60}")

    omega  = 2 * np.pi / T
    dt_out = C.STAT_DT
    n_pts  = len(x_raw)
    Hfac   = 4.0 if wave == "jonswap" else 2*np.sqrt(2)     # Hs = 4σ ; regular H = 2√2σ
    Hname  = "Hs_swash_m" if wave == "jonswap" else "H_swash_m"
    tag    = f"T{int(T)}s_{wave}"

    # ── Load SWASH ──────────────────────────────────────────────────────────────
    flat    = load_swash_watl(wave)
    n_times = len(flat) // n_pts
    watl    = flat[:n_times * n_pts].reshape(n_times, n_pts)
    x_sw    = np.linspace(float(x_raw[0]), float(x_raw[-1]), n_pts)
    h_true  = np.interp(x_sw, x_raw, h_raw) + C.WATER_LEVEL    # depth below still water
    print(f"  SWASH: {n_times} timesteps × {n_pts} pts  dt={dt_out}s")

    # ── Amplitude estimates ─────────────────────────────────────────────────────
    A_broad = np.std(watl, axis=0)

    f0 = 1.0 / T
    watl_b, band, freqs = bandpass(watl, n_times, dt_out, f0)
    A_band  = np.std(watl_b, axis=0)
    print(f"  Bandpass: {band.sum()} bins  "
          f"[{freqs[band][0]:.4f}–{freqs[band][-1]:.4f} Hz]")

    # ── Linear Ks profile ───────────────────────────────────────────────────────
    print("  Computing kh and Cg profiles...")
    kh_sw  = np.array([wavenumber(max(h, 0.05), omega) * max(h, 0.05)
                        for h in h_true])
    Cg_sw  = np.array([group_velocity(h, omega) for h in h_true])

    # ── Reference point: R (experiment reference gauge) ────────────────────────
    idx_ref = int(np.argmin(np.abs(x_sw - REF_X)))

    x_s  = x_sw[idx_ref]
    h_s  = float(h_true[idx_ref])
    z_s  = float(kh_sw[idx_ref])
    Cg_s = float(Cg_sw[idx_ref])
    n_s  = 0.5 * (1 + 2*z_s / np.sinh(2*z_s))
    nTanh_s = n_s * np.tanh(z_s)
    Ks_sw   = np.sqrt(Cg_s / Cg_sw)          # linear shoaling coefficient

    print(f"  Reference: x={x_s:.0f}m  h={h_s:.1f}m  kh={z_s:.2f}  Cg={Cg_s:.2f}m/s")

    # ── Reference amplitudes ────────────────────────────────────────────────────
    A_s_broad = A_broad[idx_ref]
    A_s_band  = A_band[idx_ref]

    # ── Inversion ───────────────────────────────────────────────────────────────
    print("  Running inversions...")
    h_lin = np.full(n_pts, np.nan); P_lin = np.full(n_pts, np.nan)
    h_brd = np.full(n_pts, np.nan)
    h_bnd = np.full(n_pts, np.nan)

    for i in range(idx_ref, n_pts):
        h_lin[i], P_lin[i] = invert_depth(Ks_sw[idx_ref], Ks_sw[i],  nTanh_s, T)
        h_brd[i], _        = invert_depth(A_s_broad,       A_broad[i], nTanh_s, T)
        h_bnd[i], _        = invert_depth(A_s_band,        A_band[i],  nTanh_s, T)

    # ── Valid zone ──────────────────────────────────────────────────────────────
    valid_mask    = np.isfinite(h_lin) & (h_true > 0.5)
    x_valid_start = x_sw[valid_mask][0]  if valid_mask.sum() else x_sw[-1]
    h_valid_max   = h_true[valid_mask].max() if valid_mask.sum() else 1.0

    print(f"  Valid zone: x≥{x_valid_start:.0f}m  h<{h_valid_max:.1f}m")

    # ── Error stats ─────────────────────────────────────────────────────────────
    print(f"\n  Error stats (0.5m < h < {h_valid_max:.1f}m):")
    s_lin = error_stats(h_lin, h_true, h_valid_max, "Linear Ks (algorithm test)")
    s_brd = error_stats(h_brd, h_true, h_valid_max, "SWASH broadband std(η)    ")
    s_bnd = error_stats(h_bnd, h_true, h_valid_max, "SWASH bandpass ±25% f0    ")

    # ── Plot ────────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 14))
    fig.patch.set_facecolor(BG_DARK)
    gs  = gridspec.GridSpec(4, 1, hspace=0.14,
                             left=0.09, right=0.97, top=0.94, bottom=0.06)

    # Panel 1 — Bathymetry & valid/invalid zone
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1, "Depth (m)",
             f"Paper Depth Inversion Verification  |  " +
             (f"SWASH JONSWAP Tp={T:g}s, Hs={C.H_BOUND[wave]}m" if wave == "jonswap"
              else f"SWASH regular waves T={T:g}s, H={C.H_BOUND[wave]}m") + f", {C.NLAYERS} layers")
    ax1.fill_between(x_sw, 0, -h_true, color="#1e4d7a", alpha=0.35)
    ax1.plot(x_sw, -h_true, color=BLUE, lw=1.2, label="True bathymetry")
    ax1.fill_between(x_sw, 0, -h_true,
                     where=(P_lin >= 0.5) | ~np.isfinite(P_lin),
                     alpha=0.25, color=RED,
                     label="P≥0.5: INVALID (Cg too high — kh intermediate)")
    ax1.fill_between(x_sw, 0, -h_true,
                     where=(P_lin < 0.5),
                     alpha=0.30, color=GREEN,
                     label="P<0.5: VALID (wave has amplified above reference)")
    ax1.axvline(x_s, color=ORANGE, lw=1.0, ls=":",
                label=f"Reference  x={x_s:.0f}m, h={h_s:.1f}m, kh={z_s:.2f}")
    ax1.set_ylim((-h_true).max() + 0.2, -(max(h_true) + 0.3))
    legend(ax1, loc="lower right")
    ax1.tick_params(labelbottom=False)

    # Panel 2 — Normalised amplitude
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    style_ax(ax2, "Normalised amplitude  A(x) / A_s")
    ax2_r = ax2.twinx()
    ax2_r.set_facecolor(BG_PANEL)
    ax2_r.tick_params(colors=MUTED, labelsize=9)
    ax2_r.yaxis.label.set_color(PURPLE)
    for s in ax2_r.spines.values(): s.set_edgecolor(BORDER)

    ax2.plot(x_sw, Ks_sw,              color=ORANGE, lw=1.8,
             label="Ks linear theory (H/H_s)")
    ax2.plot(x_sw, A_broad/A_s_broad,  color=RED,    lw=1.3, alpha=0.7, ls="--",
             label="SWASH broadband std(η)/A_s")
    ax2.plot(x_sw, A_band/A_s_band,    color=GREEN,  lw=1.5, ls="-.",
             label="SWASH bandpass ±25% f0")
    ax2.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    ax2.axvline(x_s, color=ORANGE, lw=1.0, ls=":", alpha=0.9)
    ax2.set_ylim(0.7, 2.2)

    ax2_r.plot(x_sw, Cg_sw, color=PURPLE, lw=1.2, alpha=0.6, ls=":")
    ax2_r.axhline(Cg_s, color=PURPLE, lw=0.7, ls="--", alpha=0.5)
    ax2_r.set_ylabel("Cg (m/s)", fontsize=8)
    ax2_r.set_ylim(0, 10)

    legend(ax2, loc="upper left")
    ax2.tick_params(labelbottom=False)

    # Panel 3 — Recovered depth
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    style_ax(ax3, "Recovered depth (m)")
    ax3.plot(x_sw, -h_true, color=BLUE,   lw=1.5, label="True depth")
    if s_lin:
        ax3.plot(x_sw, -h_lin,  color=ORANGE, lw=1.8, ls="--",
                 label=f"Linear Ks — RMSE={s_lin[0]:.3f}m  (algorithm test)")
    if s_brd:
        ax3.plot(x_sw, -h_brd, color=RED,   lw=1.3, ls="--", alpha=0.7,
                 label=f"SWASH broadband — RMSE={s_brd[0]:.2f}m")
    if s_bnd:
        ax3.plot(x_sw, -h_bnd, color=GREEN, lw=1.5, ls="-.",
                 label=f"SWASH bandpass — RMSE={s_bnd[0]:.2f}m")
    ax3.axvline(x_valid_start, color=GREEN, lw=1.0, ls=":", alpha=0.8,
                label=f"Valid zone starts x={x_valid_start:.1f}m (h<{h_valid_max:.2f}m)")
    ax3.set_ylim(0.2, -(h_valid_max + 0.5))
    legend(ax3, loc="lower right")
    ax3.tick_params(labelbottom=False)

    # Panel 4 — Relative error
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    style_ax(ax4, "Relative depth error (%)")

    def relerr(h_rec):
        return np.where(np.isfinite(h_rec),
                        np.abs(h_rec - h_true) / h_true * 100, np.nan)

    ax4.plot(x_sw, relerr(h_lin), color=ORANGE, lw=1.8, ls="--",
             label="Linear Ks (algorithm test)")
    ax4.plot(x_sw, relerr(h_brd), color=RED,    lw=1.3, ls="--", alpha=0.7,
             label="SWASH broadband")
    ax4.plot(x_sw, relerr(h_bnd), color=GREEN,  lw=1.5, ls="-.",
             label="SWASH bandpass")
    ax4.axhline(5,  color=MUTED, lw=0.8, ls="--", label="5% threshold")
    ax4.axhline(20, color=MUTED, lw=0.6, ls=":")
    ax4.fill_between(x_sw, 0, 200,
                     where=(h_true > h_valid_max) | (h_true < 0.5),
                     alpha=0.1, color=RED, label="Outside valid zone")
    ax4.axvline(x_valid_start, color=GREEN, lw=1.0, ls=":", alpha=0.8)
    ax4.set_ylim(0, 60)
    legend(ax4, loc="upper right")
    ax4.set_xlabel("Cross-shore position (m)", fontsize=10)

    # Stats annotation
    if s_lin and s_brd and s_bnd:
        lines = [
            f"Verification results in valid zone (0.5 m < h < {h_valid_max:.1f} m):",
            f"  Linear Ks (algorithm test) : RMSE={s_lin[0]:.3f}m  "
            f"mean_rel={s_lin[2]:.1f}%  pts<5%: {s_lin[3]}/{s_lin[5]}",
            f"  SWASH broadband std(η)     : RMSE={s_brd[0]:.2f}m  "
            f"mean_rel={s_brd[2]:.1f}%  pts<5%: {s_brd[3]}/{s_brd[5]}",
            f"  SWASH bandpass ±25% of f0  : RMSE={s_bnd[0]:.2f}m  "
            f"mean_rel={s_bnd[2]:.1f}%  pts<5%: {s_bnd[3]}/{s_bnd[5]}",
        ]
        ax4.text(0.01, 0.97, "\n".join(lines), transform=ax4.transAxes,
                 color=TEXT, fontsize=7.5, va="top", family="monospace",
                 bbox=dict(facecolor="#21262d", edgecolor=BORDER, alpha=0.85, pad=4))

    for ax in [ax1, ax2, ax3]:
        plt.setp(ax.get_xticklabels(), visible=False)

    out = BASE_DIR / f"paper_verification_{tag}.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  Figure saved → {out}")

    # ── Numerical data export ───────────────────────────────────────────────────
    def _relerr(h_rec):
        return np.where(np.isfinite(h_rec), np.abs(h_rec - h_true) / h_true * 100, np.nan)
    pts_csv = BASE_DIR / f"results_points_{tag}.csv"
    pd.DataFrame({
        "x_m": x_sw, "h_true_m": h_true, "kh": kh_sw, "Cg_m_s": Cg_sw,
        "Ks_linear": Ks_sw,
        "A_broad_m": A_broad, "A_broad_norm": A_broad / A_s_broad,
        "A_band_m": A_band, "A_band_norm": A_band / A_s_band,
        Hname: Hfac * A_broad, "P_linear": P_lin,
        "h_rec_linear_m": h_lin, "h_rec_broad_m": h_brd, "h_rec_band_m": h_bnd,
        "relerr_linear_pct": _relerr(h_lin), "relerr_broad_pct": _relerr(h_brd),
        "relerr_band_pct": _relerr(h_bnd),
    }).to_csv(pts_csv, index=False, float_format="%.6g")
    print(f"  Point data saved → {pts_csv}")

    rows = []
    for name, s in [("Linear Ks (algorithm test)", s_lin),
                    ("SWASH broadband", s_brd), ("SWASH bandpass ±25% f0", s_bnd)]:
        if s:
            rows.append({"wave": wave, "T_s": T, "case": name, "N_valid": s[5], "RMSE_m": s[0],
                         "MAE_m": s[1], "mean_rel_err_pct": s[2],
                         "pts_within_5pct": s[3], "pts_within_20pct": s[4]})
    meta = {"x_ref_m": x_s, "h_ref_m": h_s, "kh_ref": z_s, "Cg_ref_m_s": Cg_s,
            "x_valid_start_m": x_valid_start, "h_valid_max_m": h_valid_max,
            "n_timesteps": n_times, "dt_out_s": dt_out}
    for r in rows:
        r.update(meta)

    # ── R / M / L (experiment points) from the gauge time series ───────────────
    gdir   = C.run_dir(wave)
    gnames = pd.read_csv(gdir / "gauges_names.csv")
    gnames["Depth_m"] = gnames["Depth_m"] + C.WATER_LEVEL        # depth below still water
    gtab   = np.loadtxt(gdir / "gauges.tab")
    ng     = len(gnames)
    eta_g  = gtab[:, 1].reshape(-1, ng)                 # (time, gauge), dt = 0.1 s
    dtg    = float(gtab[ng, 0] - gtab[0, 0])
    eta_gb, _, _ = bandpass(eta_g - eta_g.mean(0), eta_g.shape[0], dtg, f0)
    iR = int(np.where(gnames["Point"] == "R")[0][0])
    hR = float(gnames["Depth_m"][iR]); zR = wavenumber(hR, omega) * hR
    nTanh_R = 0.5*(1 + 2*zR/np.sinh(2*zR)) * np.tanh(zR); CgR = group_velocity(hR, omega)
    AbR, AnR = eta_g[:, iR].std(), eta_gb[:, iR].std()
    rml = []
    for j, row in gnames.iterrows():
        h_t = float(row["Depth_m"])
        if h_t <= 0:
            continue
        Ab, An = eta_g[:, j].std(), eta_gb[:, j].std()
        Ks_t = np.sqrt(CgR / group_velocity(h_t, omega))
        hl, Pl = invert_depth(1.0, Ks_t, nTanh_R, T)
        hb, Pb = invert_depth(AbR, Ab, nTanh_R, T)
        hn, Pn = invert_depth(AnR, An, nTanh_R, T)
        rml.append({"Point": row["Point"] if isinstance(row["Point"], str) else "",
                    "x_m": row["XP_m"], "h_true_m": h_t, Hname: Hfac*Ab,
                    "Ks_linear": Ks_t, "A_broad_over_A_R": Ab/AbR, "A_band_over_A_R": An/AnR,
                    "P_broad": Pb, "P_band": Pn,
                    "h_rec_linear_m": hl, "h_rec_broad_m": hb, "h_rec_band_m": hn,
                    "relerr_broad_pct": abs(hb-h_t)/h_t*100 if np.isfinite(hb) else np.nan,
                    "relerr_band_pct": abs(hn-h_t)/h_t*100 if np.isfinite(hn) else np.nan})
    rml = pd.DataFrame(rml)
    rml.to_csv(BASE_DIR / f"results_gauges_RML_{tag}.csv", index=False, float_format="%.6g")
    print("\n  Gauge-based inversion (reference R):")
    print(rml[["Point", "x_m", "h_true_m", Hname, "A_broad_over_A_R", "h_rec_broad_m",
               "h_rec_band_m", "relerr_broad_pct", "relerr_band_pct"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return rows


# ════════════════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading beach bathymetry...")
    x_raw, h_raw = load_bathymetry()
    print(f"  {len(x_raw)} pts  x={x_raw[0]:.0f}–{x_raw[-1]:.0f}m  "
          f"h={h_raw.min():.2f}–{h_raw.max():.2f}m")

    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=list(C.WAVES) + ["both"], default="both")
    waves = C.WAVES if ap.parse_args().wave == "both" else (ap.parse_args().wave,)

    all_rows, done = [], []
    for wave in waves:
        if not (C.run_dir(wave) / "watl.blk").exists():
            print(f"\n  (skipping '{wave}': no SWASH output yet)")
            continue
        all_rows += verify(C.T, x_raw, h_raw, wave); done.append(wave)
    if all_rows:
        summary_csv = BASE_DIR / "results_summary.csv"
        pd.DataFrame(all_rows).to_csv(summary_csv, index=False, float_format="%.6g")
        print(f"\nSummary saved → {summary_csv}")
    print("\nDone. Figures:")
    for wave in done:
        print(f"  paper_verification_T{int(C.T)}s_{wave}.png")
