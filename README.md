# WaveDepth: true vs recovered depth on a beach (SWASH, figs 6 & 7)

Recovers nearshore water depth from waves alone, and compares it with the true depth of a
real beach profile simulated in SWASH 11.01. Three dispersion inversions (linear, cnoidal/KdV,
stream function) use ball tracking and are plotted against the old linear-shoaling method.
The dispersion inversions use no known depths.

| figure | case |
|---|---|
| `dispersion_validation/results/fig6_jonswap_depth_models_ball.png` | JONSWAP, Tp = 7.9 s, Hs = 0.5472 m |
| `dispersion_validation/results/fig7_regular_depth_models_ball.png` | regular, T = 7.9 s, H = 0.3681 m |

Dots are single waves or ball tracks. Lines are medians in 2.5 m bins.

## Requirements

- Python ≥ 3.9, plus `pip install numpy scipy pandas matplotlib`
- Full reproduction only: the [SWASH 11.01](https://swash.sourceforge.io/) binary and `swashinit`.
  Set `SWASH_BIN` and `SWASHINIT` at the top of `swash_run.py`.

## Quick: redraw the figures from the saved results (seconds)

```bash
cd dispersion_validation
python plot_jonswap_depth_models.py jonswap    # fig 6
python plot_jonswap_depth_models.py regular    # fig 7
```

## Full: rerun SWASH and every step

```bash
python swash_run.py                 # both SWASH cases (all settings in case_config.py)
python load_hires.py jonswap        # hires.mat -> hires.npz
python load_hires.py regular
python verify_paper.py --wave both  # true depth + old linear-shoaling line -> results_points_T7s_*.csv

cd dispersion_validation
python jonswap.py                   # -> results/jonswap_ball_individual_waves.csv
python regular_fields.py            # -> results/regular_direct_fields.csv, regular_diagnostics_meta.csv
python regular_ball.py              # -> results/regular_ball_results.csv
python plot_jonswap_depth_models.py jonswap
python plot_jonswap_depth_models.py regular
```

SWASH run folders (`swash_run_T8s*/`) are not committed. `swash_run.py` regenerates them.

## Files

| file | role |
|---|---|
| `case_config.py` | all shared settings (waves, layers, grid, output windows) |
| `depth_profile_beach.csv` | measured bathymetry |
| `swash_run.py` | writes SWASH inputs and runs them |
| `load_hires.py` | converts high-res SWASH output for Python |
| `verify_paper.py` | linear-shoaling inversion (old method) |
| `dispersion_validation/wd_methods.py` | linear / cnoidal / stream-function inversions + ball pipeline |
| `dispersion_validation/common.py` | shared loading and field utilities |
| `dispersion_validation/jonswap.py` | JONSWAP: individual waves + ball tracking |
| `dispersion_validation/regular_fields.py`, `regular_ball.py` | regular case: fields, then ball tracking |
| `dispersion_validation/plot_jonswap_depth_models.py` | draws figs 6 and 7 |

## Notes

- Output files are tagged `T7s` because the scripts use `int(T)` with T = 7.9 s.
- Some docstrings still say T = 8 s and H = 0.5 m. `case_config.py` holds the values actually used.
- The tidal datum of the measured depths is unconfirmed (`WATER_LEVEL` in `case_config.py`).
- Method equations follow *WaveDepth: Depth Inversion Methods and Comparison* (§2 ball-track pipeline,
  §3 linear, §4 cnoidal/KdV, §5 stream function).

## Author

Song Jeyu
