"""
Shared settings for the beach-experiment SWASH case.
swash_run.py, verify_paper.py and physics_check.py all import this file,
so the JONSWAP and regular-wave cases can never get out of sync.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CSV      = BASE_DIR / "depth_profile_beach.csv"     # 13 measured points + dry-beach extension

# ── Waves: calibrated to the field measurements at R, M, L ───────────────────
T      = 7.9      # measured period (JONSWAP: peak period Tp; regular: wave period) [s]
GAMMA  = 3.3      # JONSWAP peak enhancement factor (SWASH: BOUND SHAPESPEC JONSWAP γ SIG PEAK)
# Boundary wave height per case [m]: JONSWAP = Hs, regular = H. Tuned so A_eff(R) matches.
H_BOUND = {"jonswap": 0.5472, "regular": 0.3681}   # calibrated: jonswap round 2, regular round 3
H0     = H_BOUND["jonswap"]

# Field targets: A_eff = sqrt(2 * mean(eta_res^2)), eta_res = eta minus 0.08 Hz local mean
A_EFF_HP_HZ  = 0.08
A_EFF_TARGET = {"R": 0.1887, "M": 0.1821, "L": 0.1937}

# ── Water level ──────────────────────────────────────────────────────────────
# Still-water level relative to the datum of the measured depths [m].
# 0.0  = depths in depth_profile_beach.csv were measured relative to the water level
#        during the wave experiment (consistent with the shoreline h=0 at x=93.82 m).
# If the depths refer to another datum (e.g. MSL / chart datum), set the tide level
# during the experiment here; SWASH adds it via SET LEVEL and the analysis uses h+level.
WATER_LEVEL = 0.0

# ── Numerics ─────────────────────────────────────────────────────────────────
NLAYERS      = 3      # 4 layers + BREAKING is unstable in SWASH 11.01 on this beach (NaN at t=0.1 s); 3 is stable
dx           = 0.1    # grid spacing [m]
spin_up_s    = 300.0  # discarded spin-up [s]
total_s      = 1700.0 # total simulated time [s] → 1400 s statistics window
dt_compute_s = 0.01   # initial time step [s]; adapted by TIMEI (Courant 0.1–0.5)
STAT_DT      = T / 10 # spatial water level for statistics, 300–1700 s [s]
GAUGE_DT     = 0.1    # gauge time series (13 measured points) [s]

# ── High-resolution output (shorter steady-state window) ─────────────────────
HIRES_START  = 1500.0 # start of high-res window [s]  → 1500–1700 s = 200 s = 25 periods
HIRES_DT     = 0.05   # interval [s] (160 samples per wave period)
HIRES_QUANT  = ["WATL", "VKSIK", "VZ"]   # surface elevation, u per layer, w at layer interfaces

WAVES = ("jonswap", "regular")

def run_dir(wave):
    return BASE_DIR / ("swash_run_T8s" if wave == "jonswap" else "swash_run_T8s_regular")
