"""
Step 4: full ball-tracking method on the regular-wave SWASH run.

1. Surface velocity u_s from the 3 SWASH layer velocities (quadratic profile through the
   layer averages, evaluated at the free surface). Accuracy checked two ways:
     a) kinematic free-surface condition  w_0 = d eta/dt + u_s d eta/dx   (SWASH w at the surface)
     b) exact stream-function wave at R: layer-average its u(z), reconstruct, compare with exact u_s
2. Ideal ball = surface water particle:  dx_b/dt = u_s(x_b, t),  y_b = eta(x_b, t)   (RK4, 20 Hz)
3. PDF Section 2 pipeline on 6-Lagrangian-period windows: Fourier fit (omega by min residual,
   K by BIC), drift term, Bernoulli regression -> c, H = max-min, lambda = (c - u_d) T_L
4. The three inversions.  True depth = mean water depth at the ball's mean position.
"""
import time
import multiprocessing as mp
import numpy as np
import pandas as pd

import wd_methods as M
from common import load_case, surface_u, W_AVG, OUT, G, POINTS

WIN_S = 48.0                     # ~6 Lagrangian periods (PDF Section 6.2)
WIN_STARTS = [0.0, 50.0, 100.0, 150.0]
X0 = np.arange(3.0, 86.01, 1.0)

d = load_case("regular")
t, x, eta, u, w = d["t"], d["x"], d["eta"], d["u"], d["w"]
h_st = d["h"]
tt = t - t[0]
dt = tt[1]-tt[0]; dx = x[1]-x[0]
meta = pd.read_csv(OUT/"regular_diagnostics_meta.csv", header=None, index_col=0)[1]
fields = pd.read_csv(OUT/"regular_direct_fields.csv")
eta_bar = eta.mean(0)
h_true = h_st + eta_bar
x_break = meta["x_break"]

us = {m: surface_u(u, m) for m in ("top", "average", "center")}
w0 = w[:, 0, :]

# ── 1a. kinematic free-surface check ────────────────────────────────────────
eta_t = np.gradient(eta, dt, axis=0)
eta_x = np.gradient(eta, dx, axis=1)
kin = []
for region, (xa, xb_) in {"flat 2–48 m": (2, 48), "slope 50–72 m": (50, 72), "surf zone 73–88 m": (73, 88)}.items():
    s = (x >= xa) & (x <= xb_)
    for m, U in us.items():
        r = w0[:, s] - (eta_t[:, s] + U[:, s]*eta_x[:, s])
        kin.append(dict(region=region, u_surface=m,
                        rms_resid_over_rms_w0=float(np.sqrt(np.mean(r**2))/np.sqrt(np.mean(w0[:, s]**2))),
                        rms_u_surface=float(np.sqrt(np.mean(U[:, s]**2)))))
kin = pd.DataFrame(kin)
kin.to_csv(OUT/"regular_surface_velocity_kinematic_check.csv", index=False, float_format="%.4g")
print(kin.to_string(index=False))

# ── 1b. exact stream-function wave at R ─────────────────────────────────────
rR = fields.iloc[(fields.x - POINTS["R"]).abs().argmin()]
hR, HR, lamR = rR.h_true, rR.H, rR.lam
_, sol = M.c_sf(hR, lamR, HR)
F = M.sf_fields(sol, lamR)
xi = np.linspace(0, lamR, 400, endpoint=False)
e_s = F["eta"](xi)
U_s, _ = F["UW"](xi, e_s)
u_exact = U_s + F["c"]                                     # ground frame
lay = np.zeros((3, xi.size))
for k in range(3):                                         # layer averages in sigma layers
    s_ = np.linspace(k/3, (k+1)/3, 41)
    z = e_s[None, :] - s_[:, None]*(hR + e_s[None, :])
    Uz, _ = F["UW"](np.broadcast_to(xi, z.shape), z)
    lay[k] = np.trapezoid(Uz + F["c"], s_, axis=0)/(1/3)
sf_chk = []
for m, est in {"top": lay[0], "average": W_AVG@lay}.items():
    err = est - u_exact
    sf_chk.append(dict(u_surface=m, rms_err_over_amp=float(np.sqrt(np.mean(err**2))/(0.5*np.ptp(u_exact))),
                       crest_err_pct=float(100*err[0]/u_exact[0])))
sf_chk = pd.DataFrame(sf_chk)
sf_chk.to_csv(OUT/"regular_surface_velocity_sf_check.csv", index=False, float_format="%.4g")
print(f"\nexact SF wave at R (h={hR:.3f}, H={HR:.3f}, lam={lamR:.2f}):\n{sf_chk.to_string(index=False)}")

# ── 2. ideal ball tracking ──────────────────────────────────────────────────
U_field = us["average"]


def at(Fd, tf, xb):
    i0 = np.clip(np.floor(tf).astype(int), 0, Fd.shape[0]-2); a = tf - i0
    j0 = np.clip(np.floor(xb/dx).astype(int), 0, Fd.shape[1]-2); b = xb/dx - j0
    return ((1-a)*((1-b)*Fd[i0, j0] + b*Fd[i0, j0+1]) + a*((1-b)*Fd[i0+1, j0] + b*Fd[i0+1, j0+1]))


nb = X0.size
XB = np.zeros((len(t), nb)); XB[0] = X0
for n in range(len(t)-1):
    xb = XB[n]; tf = np.full(nb, float(n))
    k1 = at(U_field, tf, xb)
    k2 = at(U_field, tf+0.5, xb+0.5*dt*k1)
    k3 = at(U_field, tf+0.5, xb+0.5*dt*k2)
    k4 = at(U_field, tf+1.0, xb+dt*k3)
    XB[n+1] = xb + dt/6*(k1+2*k2+2*k3+k4)
fr = np.repeat(np.arange(len(t), dtype=float)[:, None], nb, 1)
YB = at(eta, fr, XB)
UB = at(U_field, fr, XB)
WB = at(w0, fr, XB)
dyb = np.gradient(YB, dt, axis=0)
np.savez_compressed(OUT/"regular_ball_tracks.npz", t=t, x0=X0, xb=XB, yb=YB, ub=UB, wb=WB)
okb = (XB < x_break)
okb[:5] = okb[-5:] = False
print(f"\nball kinematics (outside surf zone): rms(dy_b/dt - w_0 at ball)/rms(w_0) = "
      f"{np.sqrt(np.mean((dyb-WB)[okb]**2))/np.sqrt(np.mean(WB[okb]**2)):.4f}")
pd.DataFrame([dict(check="ball dy_b/dt vs SWASH w_0 at ball, outside surf zone",
                   rms_resid_over_rms_w0=np.sqrt(np.mean((dyb-WB)[okb]**2))/np.sqrt(np.mean(WB[okb]**2)))]
             ).to_csv(OUT/"regular_ball_kinematic_check.csv", index=False, float_format="%.4g")

# ── 3+4. PDF pipeline per window, then inversions (parallel) ────────────────
def job(arg):
    b, ws = arg
    s = (tt >= ws) & (tt < ws + WIN_S)
    tw, xw, yw = tt[s], XB[s, b], YB[s, b]
    xm = xw.mean()
    in_surf = bool(xw.max() >= x_break or not np.all(np.isfinite(xw)))
    im = int(round(min(xm, x[-1])/dx))
    meas = M.measure_from_track(tw, xw, yw)
    hl, hc, hs = M.invert_all(meas["c"], meas["lam"], meas["H"])
    # ideal-velocity variant: Bernoulli regression with the particle's true u_s and w_0
    Lb = 0.5*(UB[s, b]**2 + WB[s, b]**2) + G*yw
    c_id = np.linalg.lstsq(np.column_stack([UB[s, b], np.ones(s.sum())]), Lb, rcond=None)[0][0]
    fx = fields.iloc[(fields.x - xm).abs().argmin()]
    return dict(x0=X0[b], win_start=ws+t[0], x_mean=xm, x_min=xw.min(), x_max=xw.max(),
                h_true=h_true[im], h_true_min=h_true[int(min(xw.max(), x[-1])/dx)], h_true_max=h_true[int(xw.min()/dx)],
                **{f"ball_{k}": v for k, v in meas.items()},
                c_ideal_velocities=c_id,
                c_direct=fx.c, lam_direct=fx.lam, H_direct=fx.H,
                h_linear=hl, h_cnoidal=hc, h_sf=hs,
                h_dir_linear=fx.h_linear, h_dir_cnoidal=fx.h_cnoidal, h_dir_sf=fx.h_sf,
                in_surf_zone=in_surf, field_point_accepted=bool(fx.accepted))


if __name__ == "__main__":
    t0 = time.time()
    with mp.get_context("fork").Pool(8) as pool:      # fork: workers inherit the tracks
        rows = pool.map(job, [(b, ws) for b in range(nb) for ws in WIN_STARTS], chunksize=4)
    df = pd.DataFrame(rows)
    df["accepted"] = ~df.in_surf_zone & df.field_point_accepted
    df.to_csv(OUT/"regular_ball_results.csv", index=False, float_format="%.6g")
    print(f"saved {OUT/'regular_ball_results.csv'}: {len(df)} windows, {df.accepted.sum()} accepted "
          f"({time.time()-t0:.0f}s)")
