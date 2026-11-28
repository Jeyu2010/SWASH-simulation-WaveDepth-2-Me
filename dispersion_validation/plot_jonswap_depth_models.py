"""
Beach run: true depth vs depth from the old linear-shoaling equation (SWASH broadband amplitude)
and the three new dispersion equations (ball tracking).
Dots = single ball tracks (JONSWAP: accepted individual waves; regular: ball windows outside the surf zone);
lines = median in 2.5 m bins. No known depths used by the new methods.
    python3 plot_jonswap_depth_models.py [jonswap|regular]
        -> results/fig6_jonswap_depth_models_ball.png / results/fig7_regular_depth_models_ball.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BEACH = HERE.parent
OUT = HERE / "results"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"h_linear": "#2a78d6", "h_cnoidal": "#eb6834", "h_sf": "#1baf7a"}
NAME = {"h_linear": "New linear dispersion", "h_cnoidal": "New cnoidal (KdV)", "h_sf": "New stream function"}
OLD = "#8a5cd6"
PTS = {"R": 50.0, "M": 53.71, "L": 57.36}
WAVE = sys.argv[1] if len(sys.argv) > 1 else "jonswap"
X0, BIN = 50.0, 2.5
XB = {"jonswap": 69.0, "regular": 72.8}[WAVE]
XMAX = {"jonswap": 70.0, "regular": 75.0}[WAVE]
FIG = {"jonswap": "fig6_jonswap_depth_models_ball.png", "regular": "fig7_regular_depth_models_ball.png"}[WAVE]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "legend.frameon": False, "savefig.dpi": 160})

p = pd.read_csv(BEACH / f"results_points_T7s_{WAVE}.csv")
if WAVE == "jonswap":
    b = pd.read_csv(OUT / "jonswap_ball_individual_waves.csv")
    b = b[b.accepted.astype(bool)]
else:
    b = pd.read_csv(OUT / "regular_ball_results.csv")
    b = b[~b.in_surf_zone.astype(bool)]

fig, ax = plt.subplots(figsize=(9.0, 5.2))
ax.axvspan(X0, XB, color="#f1efe9", zorder=0)
ax.text(X0 + 0.4, 0.62, f"slope start → breaking (x = 50–{XB:g} m)", color=INK2, fontsize=8)
ax.plot(p.x_m, p.h_true_m, color=INK, lw=2.4, label="True depth", zorder=5)

edges = np.arange(0, XMAX + 0.01, BIN)
mid = 0.5*(edges[1:] + edges[:-1])
for col in COL:
    ax.plot(b.x_mean, b[col], "o", ms=2.6, color=COL[col], alpha=0.22, mec="none", zorder=2)
    med = [b.loc[(b.x_mean >= lo) & (b.x_mean < hi), col].median() for lo, hi in zip(edges[:-1], edges[1:])]
    ax.plot(mid, med, "-o", color=COL[col], lw=2, ms=4.5, mec=SURF, mew=1, label=f"{NAME[col]} (ball tracking)",
            zorder=4)

s = p[(p.x_m >= X0) & (p.x_m <= XB)]
ax.plot(s.x_m, s.h_rec_broad_m, color=OLD, lw=2, label="Old linear shoaling (SWASH amplitude, R = reference)",
        zorder=3)

for k, xv in PTS.items():
    ax.axvline(xv, color=INK2, lw=0.8, ls=":", zorder=1)
    ax.text(xv, 2.62, k, ha="center", va="bottom", color=INK, fontsize=9, fontweight="bold")

ax.set_xlim(0, XMAX)
ax.set_ylim(0.6, 2.6)
ax.set_xlabel("x (m)")
ax.set_ylabel("Water depth h (m)")
ax.set_title(f"{WAVE.upper() if WAVE == 'jonswap' else 'Regular-wave'} beach run: true depth vs recovered depth "
             f"(dots = single {'waves' if WAVE == 'jonswap' else 'ball tracks'}, lines = 2.5 m-bin median)",
             loc="left", fontsize=10.5, color=INK, pad=16)
ax.legend(loc="lower left", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / FIG)
print(OUT / FIG, len(b), "tracks")
