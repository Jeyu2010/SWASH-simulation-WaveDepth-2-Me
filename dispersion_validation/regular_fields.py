"""
Step 1+3: regular-wave SWASH fields -> local c, lambda, H -> three PDF inversions.

Measurement (no depth information used):
  T      : period minimising the harmonic-fit residual (global)
  H      : crest-to-trough height of the phase-averaged wave (15 harmonics)
  c      : whole-profile celerity = 2*dx / lag that best maps the phase-averaged profile at x-dx
           onto x+dx (dx = 1 m); crest celerity and first-harmonic celerity kept as diagnostics
  lambda : c*T (steady-wave identity, same assumption as the PDF); snapshot crest spacing kept
           as a diagnostic
Checks before accepting a point: stationarity (two 100 s halves + residual), reflection
(incident/reflected split on the flat), breaking (SWASH criterion d eta/dt > 0.6 sqrt(g d)),
Eulerian mean current (closed beach -> return flow), permanent-form change.
"""
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import wd_methods as M
from common import load_case, harmonic_fit, eval_series, xcorr_lag, OUT, G, POINTS, C

K_H = 15            # harmonics for the phase-averaged wave
DX_C = 1.0          # half-baseline for celerity [m]
X_EVAL = np.round(np.arange(2.0, 90.01, 0.5), 2)

d = load_case("regular")
t, x, eta, u, w, h_st = d["t"], d["x"], d["eta"], d["u"], d["w"], d["h"]
dx = x[1]-x[0]
ix = lambda xx: int(round(xx/dx))
tt = t - t[0]

# ── period ──────────────────────────────────────────────────────────────────
def rss_omega(om):
    cols = [ix(10), ix(25), ix(40)]
    _, _, res = harmonic_fit(tt, eta[:, cols], om, K_H)
    return np.sum(res**2)
r = minimize_scalar(rss_omega, bounds=(2*np.pi/8.3, 2*np.pi/7.5), method="bounded", options={"xatol": 1e-12})
omega = r.x
T = 2*np.pi/omega
print(f"measured period T = {T:.4f} s (boundary {C.T} s)")

# ── harmonic analysis: full window and two halves ───────────────────────────
mean_f, A_f, res_f = harmonic_fit(tt, eta, omega, K_H)
half = tt < 100.0
mean_1, A_1, _ = harmonic_fit(tt[half], eta[half], omega, K_H)
mean_2, A_2, _ = harmonic_fit(tt[~half], eta[~half], omega, K_H)
var_eta = np.var(eta, axis=0)
resid_ratio = np.var(res_f, axis=0)/np.where(var_eta > 0, var_eta, np.nan)

phase_t = np.linspace(0, T, 1441)[:-1]
def heights(mean, A):
    prof = eval_series(mean, A, omega, phase_t)          # (nphase, nx)
    return prof.max(0) - prof.min(0), prof
H_f, prof_f = heights(mean_f, A_f)
H_1, _ = heights(mean_1, A_1)
H_2, _ = heights(mean_2, A_2)

# ── mean level, current, breaking ───────────────────────────────────────────
eta_bar = eta.mean(0)
wet = h_st + eta_bar > 0.02
h_true = h_st + eta_bar                                  # mean water depth (theory's h)
u_bot_mean = u[:, 2, :].mean(0)                          # bottom layer, always below trough
u_dav_mean = u.mean(1).mean(0)                           # depth-averaged Eulerian mean
deta_dt = np.gradient(eta, tt, axis=0)
brk_ratio = (deta_dt/np.sqrt(G*np.maximum(h_st + eta, 1e-3))).max(0)
wet_idx = np.where(wet)[0]
onset = [i for i in wet_idx if x[i] > 5 and brk_ratio[i] > 0.6]
x_break_swash = x[onset[0]] if onset else np.inf
H_tmp = harmonic_fit(tt, eta[:, wet_idx], omega, K_H)
prof_tmp = eval_series(H_tmp[0], H_tmp[1], omega, np.linspace(0, T, 721)[:-1])
x_Hmax = x[wet_idx][np.argmax(prof_tmp.max(0) - prof_tmp.min(0))]
x_break = min(x_break_swash, x_Hmax)
print(f"breaking: SWASH criterion (0.6 sqrt(gd)) at x = {x_break_swash:.1f} m; H maximum at x = {x_Hmax:.1f} m "
      f"-> surf zone x >= {x_break:.1f} m")

# ── reflection: first harmonic on the flat 3–47 m ───────────────────────────
sel = (x >= 3) & (x <= 47)
best = None
for k in np.linspace(0.12, 0.30, 1801):
    E = np.column_stack([np.exp(-1j*k*x[sel]), np.exp(1j*k*x[sel])])
    coef, *_ = np.linalg.lstsq(E, A_f[0, sel], rcond=None)
    rss = np.sum(np.abs(A_f[0, sel] - E@coef)**2)
    if best is None or rss < best[0]:
        best = (rss, k, coef)
_, k_refl, (a_inc, a_ref) = best
Kr = abs(a_ref)/abs(a_inc)
print(f"reflection (first harmonic, flat 3–47 m): Kr = {Kr:.3f}, k = {k_refl:.4f} rad/m "
      f"(lambda1 = {2*np.pi/k_refl:.2f} m)")

# ── snapshot crest spacing (diagnostic wavelength) ───────────────────────────
lam_snap_sum = np.zeros_like(x); lam_snap_n = np.zeros_like(x)
for f in range(0, len(t), 4):
    e = eta[f]
    pk = np.where((e[1:-1] > e[:-2]) & (e[1:-1] >= e[2:]) & wet[1:-1] & (e[1:-1] > eta_bar[1:-1] + 0.25*H_f[1:-1]))[0] + 1
    # keep the highest point per crest (crests separated by > 10 m)
    crests = []
    for p in pk:
        if crests and x[p] - x[crests[-1]] < 10:
            if e[p] > e[crests[-1]]:
                crests[-1] = p
        else:
            crests.append(p)
    for a, b in zip(crests[:-1], crests[1:]):
        mid = ix(0.5*(x[a]+x[b]))
        lam_snap_sum[mid] += x[b]-x[a]; lam_snap_n[mid] += 1
def lam_snap_at(xx, half_w=1.5):
    s = (x >= xx-half_w) & (x <= xx+half_w)
    n = lam_snap_n[s].sum()
    return lam_snap_sum[s].sum()/n if n > 0 else np.nan

# ── crest time per x (crest celerity) ───────────────────────────────────────
crest_t = phase_t[np.argmax(prof_f, axis=0)]
crest_t = np.unwrap(crest_t*omega)/omega

# ── per evaluation point ────────────────────────────────────────────────────
rows = []
t0 = time.time()
id_ = ix(DX_C)
for xe in X_EVAL:
    i = ix(xe)
    if i+id_ >= len(x) or not wet[i+id_]:
        continue
    im, ip = i-id_, i+id_
    ph_lag = np.angle(A_f[0, im]) - np.angle(A_f[0, ip])
    tau1 = (ph_lag % (2*np.pi))/omega
    c1 = 2*DX_C/tau1
    tau = xcorr_lag(A_f[:, im], A_f[:, ip], omega, tau1)
    c = 2*DX_C/tau
    tau_h1 = xcorr_lag(A_1[:, im], A_1[:, ip], omega, tau1)
    tau_h2 = xcorr_lag(A_2[:, im], A_2[:, ip], omega, tau1)
    dtc = crest_t[ip]-crest_t[im]
    c_crest = 2*DX_C/dtc if dtc > 0 else np.nan
    H = H_f[i]
    lam = c*T
    hl, hc, hs = M.invert_all(c, lam, H)
    # exact steady-theory speed at the TRUE mean depth with the same H and lambda
    c_ex, _ = M.c_sf(h_true[i], lam, H)
    if np.isfinite(c_ex):
        hl_ex = M.invert_linear(c_ex, lam, H); hc_ex = M.invert_cnoidal(c_ex, lam, H)
    else:
        hl_ex = hc_ex = np.nan
    # diagnostic only (not the PDF method): remove the measured Eulerian return current
    c_cur = c - u_bot_mean[i]
    hs_cur = M.invert_sf(c_cur, c_cur*T, H, h_start=hs)
    form = np.abs(A_f[1, ip])/np.abs(A_f[0, ip]) - np.abs(A_f[1, im])/np.abs(A_f[0, im])
    stationary = (resid_ratio[i] < 0.02) and abs(H_1[i]/H_2[i]-1) < 0.02 and abs(tau_h1/tau_h2-1) < 0.01
    rows.append(dict(
        x=xe, h_still=h_st[i], eta_mean=eta_bar[i], h_true=h_true[i],
        T=T, H=H, c=c, lam=lam, c_crest=c_crest, c_harm1=c1, lam_snapshot=lam_snap_at(xe),
        H_over_h=H/h_true[i], kh=2*np.pi/lam*h_true[i], ursell=H*lam**2/h_true[i]**3,
        h_linear=hl, h_cnoidal=hc, h_sf=hs,
        c_sf_at_true_h=c_ex, c_minus_csf_pct=100*(c/c_ex-1) if np.isfinite(c_ex) else np.nan,
        h_linear_exactinput=hl_ex, h_cnoidal_exactinput=hc_ex,
        u_eulerian_bottom=u_bot_mean[i], u_eulerian_depthavg=u_dav_mean[i], h_sf_current_removed=hs_cur,
        resid_ratio=resid_ratio[i], H_half_diff_pct=100*(H_1[i]/H_2[i]-1),
        c_half_diff_pct=100*(tau_h2/tau_h1-1), breaking_ratio=brk_ratio[i],
        dA2A1_per_2m=form, stationary=stationary, breaking=xe >= x_break))
    if len(rows) % 20 == 0:
        print(f"  x={xe:5.1f}  c={c:.3f}  H={H:.3f}  h_true={h_true[i]:.3f}  "
              f"lin={hl:.3f} cn={hc:.3f} sf={hs:.3f}   ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df["reflection_ok"] = Kr < 0.10
df["accepted"] = df.stationary & ~df.breaking & df.reflection_ok
df.to_csv(OUT/"regular_direct_fields.csv", index=False, float_format="%.6g")

meta = dict(T=T, omega=omega, Kr=Kr, k_refl=k_refl, x_break=x_break, x_break_swash=x_break_swash, x_Hmax=x_Hmax)
pd.Series(meta).to_csv(OUT/"regular_diagnostics_meta.csv", header=False)
np.savez_compressed(OUT/"regular_fields_profiles.npz", x=x, h_still=h_st, eta_bar=eta_bar, H=H_f,
                    resid_ratio=resid_ratio, brk_ratio=brk_ratio, u_bot_mean=u_bot_mean,
                    A1=A_f[0], A2=A_f[1], A3=A_f[2], omega=omega)
print(f"saved {OUT/'regular_direct_fields.csv'}  ({len(df)} points, {df.accepted.sum()} accepted)")
for k, v in POINTS.items():
    r_ = df.iloc[(df.x-v).abs().argmin()]
    print(f"  {k} x={r_.x:.2f}: H={r_.H:.4f} c={r_.c:.4f} lam={r_.lam:.2f}  true h={r_.h_true:.4f} | "
          f"lin {r_.h_linear:.4f} cn {r_.h_cnoidal:.4f} sf {r_.h_sf:.4f}")
