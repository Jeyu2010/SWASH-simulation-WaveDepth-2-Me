"""
Step 5: JONSWAP (irregular) waves — individual waves and spectral components, not one periodic wave.

A. Individual waves from the fields (Eulerian): zero-down-crossing waves at x; per wave
   T_i, H_i (crest-trough) and c_i = 2*dx / lag maximising the cross-correlation of that
   wave's record at x-dx and x+dx (dx = 1 m); lambda_i = c_i T_i; three inversions per wave.
B. Spectral components: c(f) = 2 pi f * 2dx / phase(f) from the cross-spectrum of x-dx, x+dx
   (dx = 2 m); linear inversion per component (amplitude-free); the three methods at the
   spectral peak with H = H_rms.
C. Ball tracking per individual wave: ideal surface particle (as for regular waves); the track is
   cut into Lagrangian zero-down-crossing waves; PDF Section 2 pipeline on each wave
   (omega from that wave's duration, K by BIC <= 8, drift term, Bernoulli regression).
D. Reference: the PDF pipeline applied to 48 s windows as if the sea were one periodic wave.
"""
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.signal import csd, welch

import wd_methods as M
from common import load_case, surface_u, OUT, G

DXC = 1.0
X_IND = np.arange(3.0, 85.01, 2.0)
X_SPEC = np.arange(4.0, 85.01, 1.0)
X0_BALL = np.arange(3.0, 79.01, 2.0)


def inv_row(args):
    c, lam, H = args
    if not (np.isfinite(c) and np.isfinite(lam) and np.isfinite(H)) or c <= 0 or H <= 0:
        return (np.nan, np.nan, np.nan)
    try:
        return M.invert_all(c, lam, H)
    except Exception:
        return (np.nan, np.nan, np.nan)


def zero_down(y):
    s = np.where((y[:-1] >= 0) & (y[1:] < 0))[0]
    # sub-sample crossing times (linear)
    return s + y[s]/(y[s]-y[s+1])


def lag_xcorr(a, b, dt, max_lag):
    """lag (s) of b behind a, sub-sample via parabolic peak of the normalised cross-correlation."""
    n = int(max_lag/dt)
    lags = np.arange(1, n+1)
    cc = np.array([np.dot(a[:-L] - a[:-L].mean(), b[L:] - b[L:].mean()) /
                   (np.std(a[:-L])*np.std(b[L:])*(a.size-L)) for L in lags])
    i = int(np.argmax(cc))
    if 0 < i < n-1:
        y0, y1, y2 = cc[i-1], cc[i], cc[i+1]
        off = 0.5*(y0-y2)/(y0-2*y1+y2)
    else:
        off = 0.0
    return (lags[i]+off)*dt, cc[i]


def main():
    d = load_case("jonswap")
    t, x, eta, u, w = d["t"], d["x"], d["eta"], d["u"], d["w"]
    h_st = d["h"]
    tt = t - t[0]; dt = tt[1]-tt[0]; dx = x[1]-x[0]
    ix = lambda xx: int(round(xx/dx))
    eta_bar = eta.mean(0); h_true = h_st + eta_bar
    wet = h_true > 0.02
    hm0 = 4*eta.std(0)
    hm0_1 = 4*eta[tt < 100].std(0); hm0_2 = 4*eta[tt >= 100].std(0)
    x_hmax = x[np.argmax(np.where(wet & (x < 92), hm0, -1))]
    deta_dt = np.gradient(eta, dt, axis=0)
    brk = deta_dt/np.sqrt(G*np.maximum(h_st+eta, 1e-3))
    print(f"JONSWAP: Hm0 max at x = {x_hmax:.1f} m (surf zone beyond); "
          f"Hm0 halves differ by {100*np.nanmedian(np.abs(hm0_1/hm0_2-1)[x<70]):.1f}% (median, x<70)")

    # spectrum at R for fp
    f, S = welch(eta[:, ix(50)] - eta_bar[ix(50)], fs=1/dt, nperseg=1024)
    fp = f[np.argmax(S)]
    print(f"fp at R = {fp:.4f} Hz (Tp = {1/fp:.2f} s), 200 s record = {200*fp:.0f} peak periods")

    # ── A. individual waves (Eulerian) ──────────────────────────────────────
    rowsA = []
    for xe in X_IND:
        i = ix(xe); im, ip = i-ix(DXC), i+ix(DXC)
        y = eta[:, i] - eta_bar[i]
        zc = zero_down(y)
        for a, b in zip(zc[:-1], zc[1:]):
            ia, ib = int(np.ceil(a)), int(np.floor(b))
            if ib - ia < 20:
                continue
            seg = slice(max(ia-10, 0), min(ib+10, len(t)))
            lag, cc = lag_xcorr(eta[seg, im], eta[seg, ip], dt, 1.2)
            Ti = (b-a)*dt
            Hi = y[ia:ib+1].max() - y[ia:ib+1].min()
            ci = 2*DXC/lag
            rowsA.append(dict(x=xe, t_start=t[0]+a*dt, T=Ti, H=Hi, c=ci, lam=ci*Ti, xcorr=cc,
                              h_true=h_true[i], breaking=bool(brk[ia:ib+1, i].max() > 0.6),
                              surf_zone=xe >= x_hmax))
    A = pd.DataFrame(rowsA)
    print(f"A: {len(A)} individual waves at {len(X_IND)} positions; inverting ...")
    t0 = time.time()
    with Pool(8) as pool:
        res = pool.map(inv_row, list(zip(A.c, A.lam, A.H)), chunksize=8)
    A[["h_linear", "h_cnoidal", "h_sf"]] = np.array(res)
    A["accepted"] = ~A.breaking & ~A.surf_zone & (A.xcorr > 0.9)
    A.to_csv(OUT/"jonswap_individual_waves.csv", index=False, float_format="%.6g")
    print(f"   done ({time.time()-t0:.0f}s), {A.accepted.sum()} accepted")

    # ── B. spectral components ──────────────────────────────────────────────
    rowsB, comp = [], []
    for xe in X_SPEC:
        i = ix(xe); im, ip = i-ix(2.0), i+ix(2.0)
        if not wet[ip]:
            continue
        fq, Pxy = csd(eta[:, im], eta[:, ip], fs=1/dt, nperseg=800, noverlap=400)
        _, Pxx = welch(eta[:, im], fs=1/dt, nperseg=800, noverlap=400)
        _, Pyy = welch(eta[:, ip], fs=1/dt, nperseg=800, noverlap=400)
        coh = np.abs(Pxy)**2/(Pxx*Pyy)
        ph = -np.angle(Pxy)                   # b lags a -> positive phase
        ph = np.mod(ph, 2*np.pi)
        cf = 2*np.pi*fq*4.0/np.where(ph > 0, ph, np.nan)
        kf = ph/4.0
        band = (fq >= 0.7*fp) & (fq <= 1.5*fp) & (coh > 0.9)
        hlin = np.array([M.invert_linear(cc_, 2*np.pi/k_) if np.isfinite(cc_) and k_ > 0 else np.nan
                         for cc_, k_ in zip(cf, kf)])
        Sx = 0.5*(Pxx+Pyy)
        for ff, cc_, hh, co, ss in zip(fq[band], cf[band], hlin[band], coh[band], Sx[band]):
            comp.append(dict(x=xe, f=ff, f_over_fp=ff/fp, c=cc_, h_linear=hh, coherence=co, S=ss, h_true=h_true[i]))
        wgt = np.where(np.isfinite(hlin) & band, Sx, 0)
        h_comp = np.sum(wgt*np.nan_to_num(hlin))/np.sum(wgt) if wgt.sum() > 0 else np.nan
        ipk = np.argmin(np.abs(fq - fp))
        c_p = cf[ipk]
        H_rms = hm0[i]/np.sqrt(2)
        rowsB.append(dict(x=xe, h_true=h_true[i], Hm0=hm0[i], c_peak=c_p, lam_peak=c_p/fq[ipk], f_peak=fq[ipk],
                          h_linear_components_weighted=h_comp, surf_zone=xe >= x_hmax, H_rms=H_rms))
    B = pd.DataFrame(rowsB)
    with Pool(8) as pool:
        res = pool.map(inv_row, list(zip(B.c_peak, B.lam_peak, B.H_rms)))
    B[["h_peak_linear", "h_peak_cnoidal", "h_peak_sf"]] = np.array(res)
    B.to_csv(OUT/"jonswap_spectral.csv", index=False, float_format="%.6g")
    pd.DataFrame(comp).to_csv(OUT/"jonswap_spectral_components.csv", index=False, float_format="%.6g")
    print(f"B: spectral at {len(B)} positions")

    # ── C. ball tracking per individual (Lagrangian) wave ───────────────────
    U = surface_u(u, "average"); w0 = w[:, 0, :]

    def at(Fd, tf, xb):
        i0 = np.clip(np.floor(tf).astype(int), 0, Fd.shape[0]-2); a = tf - i0
        j0 = np.clip(np.floor(xb/dx).astype(int), 0, Fd.shape[1]-2); b = xb/dx - j0
        return ((1-a)*((1-b)*Fd[i0, j0] + b*Fd[i0, j0+1]) + a*((1-b)*Fd[i0+1, j0] + b*Fd[i0+1, j0+1]))
    nb = X0_BALL.size
    XB = np.zeros((len(t), nb)); XB[0] = X0_BALL
    for n in range(len(t)-1):
        xb = XB[n]; tf = np.full(nb, float(n))
        k1 = at(U, tf, xb); k2 = at(U, tf+0.5, xb+0.5*dt*k1)
        k3 = at(U, tf+0.5, xb+0.5*dt*k2); k4 = at(U, tf+1.0, xb+dt*k3)
        XB[n+1] = xb + dt/6*(k1+2*k2+2*k3+k4)
    fr = np.repeat(np.arange(len(t), dtype=float)[:, None], nb, 1)
    YB = at(eta, fr, XB)
    np.savez_compressed(OUT/"jonswap_ball_tracks.npz", t=t, x0=X0_BALL, xb=XB, yb=YB)

    rowsC, jobs = [], []
    for b in range(nb):
        y = YB[:, b] - YB[:, b].mean()
        zc = zero_down(y)
        for a_, b_ in zip(zc[:-1], zc[1:]):
            ia, ib = int(np.ceil(a_)), int(np.floor(b_))
            if ib - ia < 40:
                continue
            xs = XB[ia:ib+1, b]
            if xs.max() >= x_hmax:
                continue
            seg = slice(ia, ib+1)
            try:
                m = M.measure_from_track(tt[seg], XB[seg, b], YB[seg, b], K_max=8,
                                         omega0=2*np.pi/((b_-a_)*dt))
            except Exception:
                continue
            im = ix(xs.mean())
            rowsC.append(dict(x0=X0_BALL[b], t_start=t[0]+a_*dt, x_mean=xs.mean(), h_true=h_true[im],
                              breaking=bool(brk[ia:ib+1, im].max() > 0.6),
                              **{f"ball_{k}": v for k, v in m.items()}))
    Cdf = pd.DataFrame(rowsC)
    with Pool(8) as pool:
        res = pool.map(inv_row, list(zip(Cdf.ball_c, Cdf.ball_lam, Cdf.ball_H)), chunksize=8)
    Cdf[["h_linear", "h_cnoidal", "h_sf"]] = np.array(res)
    Cdf["accepted"] = ~Cdf.breaking & (Cdf.ball_bern_r2 > 0.9)
    Cdf.to_csv(OUT/"jonswap_ball_individual_waves.csv", index=False, float_format="%.6g")
    print(f"C: {len(Cdf)} Lagrangian waves, {Cdf.accepted.sum()} accepted")

    # ── D. reference: whole sea treated as one periodic wave ────────────────
    rowsD = []
    for b in range(nb):
        for ws in (0.0, 50.0, 100.0, 150.0):
            s = (tt >= ws) & (tt < ws+48)
            if XB[s, b].max() >= x_hmax:
                continue
            m = M.measure_from_track(tt[s], XB[s, b], YB[s, b])
            rowsD.append(dict(x0=X0_BALL[b], win_start=t[0]+ws, x_mean=XB[s, b].mean(),
                              h_true=h_true[ix(XB[s, b].mean())], **{f"ball_{k}": v for k, v in m.items()}))
    D = pd.DataFrame(rowsD)
    with Pool(8) as pool:
        res = pool.map(inv_row, list(zip(D.ball_c, D.ball_lam, D.ball_H)))
    D[["h_linear", "h_cnoidal", "h_sf"]] = np.array(res)
    D.to_csv(OUT/"jonswap_ball_one_periodic_wave.csv", index=False, float_format="%.6g")
    pd.Series(dict(fp=fp, x_hm0max=x_hmax)).to_csv(OUT/"jonswap_meta.csv", header=False)
    print(f"D: {len(D)} windows treated as one periodic wave")


if __name__ == "__main__":
    main()
