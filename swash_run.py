"""
SWASH Wave Simulation — 1D cross-shore, non-hydrostatic, beach experiment profile
(1.8 m flat, 1:24 slope, shoreline x = 93.82 m, dry beach to x = 110 m).

Two cases, identical except for the wavemaker signal (settings in case_config.py):
    jonswap : JONSWAP spectrum, Hs = 0.5 m, Tp = 8 s, γ = 3.3   → swash_run_T8s/
    regular : regular (monochromatic) waves, H = 0.5 m, T = 8 s  → swash_run_T8s_regular/

Usage:
    python swash_run.py                       # run both cases
    python swash_run.py --wave jonswap        # one case
    python swash_run.py --write-only          # write INPUT/bathymetry/gauges, do NOT start SWASH
"""

import subprocess
import shutil
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import brentq

import case_config as C

# ── Fixed paths ─────────────────────────────────────────────────────────────────
HOME       = Path.home()
SWASH_BIN  = HOME / "swash_narrabeen/SWASH-11.01-macOS-Silicon/bin/swash.exe"
SWASHINIT  = HOME / "swash_narrabeen/swashinit"
CSV        = C.CSV
BASE_DIR   = C.BASE_DIR

H0, T, g, dx = C.H0, C.T, 9.81, C.dx
spin_up_s, total_s, dt_compute_s = C.spin_up_s, C.total_s, C.dt_compute_s


def sec_to_swash(t):
    hh = int(t) // 3600
    mm = (int(t) % 3600) // 60
    ss = t % 60
    return f"{hh:02d}{mm:02d}{ss:06.3f}"


def load_bathymetry():
    df    = pd.read_csv(CSV).sort_values("XP_m")
    x_raw = df["XP_m"].values
    h_raw = df["Depth_m"].values
    x_grid = np.arange(x_raw[0], x_raw[-1] + 0.5*dx, dx)
    h_grid = np.interp(x_grid, x_raw, h_raw)
    return x_grid, h_grid


def boundary_block(wave, smooth_s, H0):
    if wave == "jonswap":
        return f"""BOUND SHAPESPEC JONSWAP {C.GAMMA:.1f} SIG PEAK DSPR POWER

BOUNDCOND SIDE W CCW BTYPE WEAKREFL &
    SMOOTHING {smooth_s:.1f} SEC &
    CON SPECTRUM {H0:.4f} {T:.3f} 0.0 30.0 {total_s:.1f} SEC"""
    if wave == "regular":
        return f"""BOUNDCOND SIDE W CCW BTYPE WEAKREFL &
    SMOOTHING {smooth_s:.1f} SEC &
    CON REGULAR {H0:.4f} {T:.3f}"""
    raise ValueError(wave)


def write_input(wave, x_grid, h_grid):
    """Write INPUT, bathymetry and gauge files for one case. Returns run_dir."""
    run_dir = C.run_dir(wave)
    run_dir.mkdir(parents=True, exist_ok=True)

    xstart  = float(x_grid[0])
    xend    = float(x_grid[-1])
    xlength = xend - xstart
    Nx      = len(x_grid) - 1

    print(f"\n{'='*60}")
    print(f"  SWASH case '{wave}'  T={T}s  H={C.H_BOUND[wave]}m  layers={C.NLAYERS}  level={C.WATER_LEVEL:+.3f}m")
    print(f"  Domain: x={xstart:.0f}–{xend:.0f}m  Nx={Nx}  dx={dx}m")
    print(f"  Depth range: {h_grid.min():.2f}–{h_grid.max():.2f}m (relative to datum)")
    print(f"  Run dir: {run_dir}")
    print(f"{'='*60}")

    # dry beach must stay above the run-up limit
    top = -h_grid.min()                       # crest of dry-beach extension above datum
    if C.WATER_LEVEL + 0.6 > top:
        print(f"  WARNING: dry beach top ({top:.2f} m) < level + ~0.6 m run-up; extend the profile")

    shutil.copy(SWASHINIT, run_dir / "swashinit")

    with open(run_dir / "bathy.bot", "w") as f:
        for i in range(0, len(h_grid), 10):
            f.write("  ".join(f"{v:.4f}" for v in h_grid[i:i+10]) + "\n")

    prof = pd.read_csv(CSV)
    wet = prof["Depth_m"] >= 0
    gauges_x = prof.loc[wet, "XP_m"].tolist()           # 13 measured points incl. R, M, L
    (run_dir / "gauges_names.csv").write_text(prof.loc[wet, ["XP_m", "Depth_m", "Point"]].to_csv(index=False))
    with open(run_dir / "gauges.loc", "w") as f:
        for gx in gauges_x:
            f.write(f"{gx:.3f}  0.0\n")

    t0, tsp, t1 = sec_to_swash(0), sec_to_swash(spin_up_s), sec_to_swash(total_s)
    thr = sec_to_swash(C.HIRES_START)

    input_text = f"""PROJECT 'WaveShoa' '01'
        'T={T}s H={C.H_BOUND[wave]}m {wave} 1DH non-hydrostatic SWASH, {C.NLAYERS} layers'

MODE DYNAMIC ONEDIMENSIONAL
COORDINATES CARTESIAN

CGRID REGULAR {xstart:.1f} 0.0 0.0 {xlength:.1f} 0.0 {Nx} 0

VERTICAL {C.NLAYERS}

INPGRID BOTTOM REGULAR {xstart:.1f} 0.0 0.0 {Nx} 0 {dx:.1f} {dx:.1f}
READINP BOTTOM 1.0 'bathy.bot' 3 0 FREE

SET LEVEL {C.WATER_LEVEL:.3f} DEPMIN 0.01
NONHYDROSTATIC BOX
BREAKING 0.6 0.3
FRICTION MANNING 0.019

INITIAL ZERO

{boundary_block(wave, 5*T, C.H_BOUND[wave])}

$ east end is dry beach (h<0): closed boundary by default, waves run up on the slope

TIMEI METH EXPL 0.1 0.5

FRAME 'FULLDOM' {xstart:.1f} 0.0 0.0 {xlength:.1f} 0.0 {Nx} 0

$ statistics: water level over the whole window
BLOCK 'FULLDOM' NOHEAD 'watl.blk' LAY-OUT 3 WATL &
      OUTPUT {tsp} {C.STAT_DT:.2f} SEC

$ high-resolution steady-state window: eta, u per layer, w at layer interfaces
BLOCK 'FULLDOM' NOHEAD 'hires.mat' LAY-OUT 3 {' '.join(C.HIRES_QUANT)} &
      OUTPUT {thr} {C.HIRES_DT:.3f} SEC

POINTS 'GAUGES' FILE 'gauges.loc'

TABLE 'GAUGES' NOHEAD 'gauges.tab' TSEC WATL VEL &
      OUTPUT {tsp} {C.GAUGE_DT:.3f} SEC

COMPUTE {t0} {dt_compute_s:.3f} SEC {t1}

STOP
"""
    (run_dir / "INPUT").write_text(input_text)
    print(f"  Wrote INPUT, bathy.bot ({len(h_grid)} pts), gauges.loc ({len(gauges_x)} gauges)")
    return run_dir


def run_swash(wave, x_grid, h_grid):
    run_dir = write_input(wave, x_grid, h_grid)
    print("  Running SWASH...")
    result = subprocess.run([str(SWASH_BIN)], cwd=str(run_dir), capture_output=True,
                            text=True, timeout=4*3600)
    print_file = run_dir / "PRINT"
    if print_file.exists():
        print_text = print_file.read_text()
        if "Terminating error" in print_text or "no start of computation because of error" in print_text:
            for l in [l for l in print_text.splitlines() if "** Error" in l or "** Severe" in l][-10:]:
                print(f"    {l}")
            raise RuntimeError(f"SWASH '{wave}' terminated with error — check {run_dir}/PRINT")
        time_lines = [l for l in print_text.splitlines() if "Time of simulation" in l]
        print(f"  SWASH completed  t_end={time_lines[-1].split('in sec:')[-1].strip() if time_lines else '?'}s")
    else:
        print("  WARNING: PRINT file not found")
        if result.stderr:
            print("  stderr:", result.stderr[:500])
    _plot_swash_diagnostic(wave, run_dir, x_grid, h_grid)
    return run_dir


def _plot_swash_diagnostic(wave, run_dir, x_grid, h_grid):
    block_path = run_dir / "watl.blk"
    if not block_path.exists():
        print("  WARNING: watl.blk not found, skipping diagnostic plot")
        return
    flat = np.fromfile(str(block_path), sep=" ")
    n_pts = len(x_grid); n_times = len(flat) // n_pts
    watl = flat[:n_times * n_pts].reshape(n_times, n_pts)
    depth = h_grid + C.WATER_LEVEL

    omega = 2*np.pi/T; k_deep = omega**2/g
    def cg(h):
        h = max(h, 0.05)
        k = brentq(lambda k: omega**2 - g*k*np.tanh(k*h), k_deep*0.001, k_deep*100, xtol=1e-10)
        return 0.5*(1 + 2*k*h/np.sinh(2*k*h)) * omega / k
    Cg0 = cg(depth[0])
    H0 = C.H_BOUND[wave]
    H_lin = np.array([H0*np.sqrt(Cg0/cg(h)) for h in depth])
    fac = 4.0 if wave == "jonswap" else 2*np.sqrt(2)        # Hs = 4σ ; H = 2√2σ (sinusoid)
    H_sw = fac*np.std(watl, axis=0)
    H_sw[depth <= 0.02] = np.nan

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(x_grid, -depth, lw=1.2); axes[0].set_ylabel("Bed level rel. to SWL (m)")
    axes[0].set_title(f"SWASH diagnostic — {wave}, T={T}s, H={H0}m, {C.NLAYERS} layers")
    axes[1].plot(x_grid, H_lin, label="linear shoaling (from boundary)")
    axes[1].plot(x_grid, H_sw, label=("Hs = 4σ" if wave == "jonswap" else "H = 2√2σ") + " (SWASH)")
    axes[1].axhline(H0, ls="--", lw=.8, color="grey"); axes[1].set_ylim(0, 2*H0)
    axes[1].set_ylabel("Wave height (m)"); axes[1].set_xlabel("x (m)"); axes[1].legend()
    out = run_dir / f"diagnostic_{wave}.png"
    plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()
    print(f"  Diagnostic plot → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=list(C.WAVES) + ["both"], default="both")
    ap.add_argument("--write-only", action="store_true", help="write input files, do not start SWASH")
    args = ap.parse_args()
    waves = C.WAVES if args.wave == "both" else (args.wave,)

    print("Loading bathymetry (beach profile)...")
    x_grid, h_grid = load_bathymetry()
    print(f"  {len(x_grid)} pts  x={x_grid[0]:.0f}–{x_grid[-1]:.0f}m  h={h_grid.min():.2f}–{h_grid.max():.2f}m")
    for w in waves:
        (write_input if args.write_only else run_swash)(w, x_grid, h_grid)
    print("\nInput files written (SWASH not started)." if args.write_only else "\nAll SWASH runs complete.")
