"""
WaveDepth depth-inversion methods, implemented as written in
"WaveDepth: Depth Inversion Methods and Comparison" (Song, Nov 2026).

  Section 2  ball-track measurement of c, lambda, H   -> measure_from_track()
  Section 3  linear dispersion inversion             -> invert_linear()
  Section 4  first-order cnoidal (KdV) inversion     -> invert_cnoidal()
  Section 5  stream-function (Fourier approx.)       -> sf_solve(), invert_sf()

Nothing here uses a known depth: every inversion receives only (c, lambda, H).
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ellipk, ellipkm1, ellipe

G = 9.81


# ════════════════════════════════════════════════════════════════════════════
# Section 3 — linear dispersion
# ════════════════════════════════════════════════════════════════════════════
def c_linear(h, lam, g=G):
    k = 2*np.pi/lam
    return np.sqrt(g/k*np.tanh(k*h))


def invert_linear(c, lam, H=None, g=G):
    """h = artanh(c^2 k / g) / k ; no solution when c^2 k / g >= 1."""
    if not (np.isfinite(c) and np.isfinite(lam)) or lam <= 0:
        return np.nan
    k = 2*np.pi/lam
    r = c**2*k/g
    return np.arctanh(r)/k if 0 < r < 1 else np.nan


# ════════════════════════════════════════════════════════════════════════════
# Section 4 — first-order cnoidal (KdV) dispersion
# ════════════════════════════════════════════════════════════════════════════
def _m_from_ursell(U):
    """Solve (16/3) m K(m)^2 = U for m in (0,1). Parameterised by p = 1-m (log10)
    so that m extremely close to 1 (large Ursell) is represented exactly."""
    def f(s):
        p = 10.0**s
        K = ellipkm1(p)
        return (16/3)*(1-p)*K**2 - U
    if not np.isfinite(U) or U <= 0 or f(-300.0) < 0:
        return np.nan, np.nan                         # outside representable range: no solution
    s = brentq(f, -300.0, -1e-14, xtol=1e-14, rtol=1e-14, maxiter=500)
    p = 10.0**s
    return 1-p, p


def c_cnoidal(h, lam, H, g=G):
    """c = sqrt(gh) [1 + H/(m h) (1 - m/2 - 3E/(2K))], with m from (16/3) m K^2 = H lam^2/h^3.
    H/m is written as (16/3) K^2 h^3/lam^2 (identical, but finite as m -> 0)."""
    U = H*lam**2/h**3
    m, p = _m_from_ursell(U)
    if not np.isfinite(m):
        return np.nan
    K = ellipkm1(p)
    E = ellipe(m) if p > 1e-15 else 1.0
    H_over_mh = (16/3)*K**2*(h/lam)**2
    return np.sqrt(g*h)*(1 + H_over_mh*(1 - m/2 - 1.5*E/K))


def invert_cnoidal(c, lam, H, g=G, n_scan=600):
    """Section 4.4: search h in [0.2, 3] c^2/g, Brent on each sign change,
    keep the root closest to c^2/g. Returns nan if no root (theory not applicable)."""
    h0 = c**2/g
    if not (np.isfinite(c) and np.isfinite(lam) and np.isfinite(H)) or c <= 0 or lam <= 0 or H <= 0:
        return np.nan
    hs = np.geomspace(0.2*h0, 3*h0, n_scan)
    f = np.array([c_cnoidal(h, lam, H, g) - c for h in hs])
    roots = []
    for i in np.where(np.sign(f[:-1])*np.sign(f[1:]) < 0)[0]:
        try:
            roots.append(brentq(lambda h: c_cnoidal(h, lam, H, g) - c, hs[i], hs[i+1], xtol=1e-12))
        except ValueError:
            pass
    if not roots:
        return np.nan
    return min(roots, key=lambda r: abs(r - h0))


# ════════════════════════════════════════════════════════════════════════════
# Section 5 — stream-function (Rienecker & Fenton 1981 Fourier approximation)
# Solved non-dimensionally with g = k = 1:  h* = kh, H* = kH, c* = c / sqrt(g/k)
# unknowns  z = [c, Q, R, B_1..B_N, eta_0..eta_N]   (2N+4)
# ════════════════════════════════════════════════════════════════════════════
class SFSolution:
    def __init__(self, z, N, kh, kH):
        self.z, self.N, self.kh, self.kH = z, N, kh, kH

    @property
    def c(self):   return self.z[0]
    @property
    def Q(self):   return self.z[1]
    @property
    def R(self):   return self.z[2]
    @property
    def B(self):   return self.z[3:3+self.N]
    @property
    def eta(self): return self.z[3+self.N:]


def _ratios(j, zz, hh):
    """sinh(j(zz+hh))/cosh(j hh), cosh(j(zz+hh))/cosh(j hh) without overflow."""
    a, b = j*(zz+hh), j*hh
    den = 1 + np.exp(-2*b)
    return (np.exp(a-b) - np.exp(-a-b))/den, (np.exp(a-b) + np.exp(-a-b))/den


def _residual(z, N, kh, kH):
    with np.errstate(over="ignore", invalid="ignore"):
        return _residual_raw(z, N, kh, kH)


def _residual_raw(z, N, kh, kH):
    c, Q, R = z[0], z[1], z[2]
    B, eta = z[3:3+N], z[3+N:]
    j = np.arange(1, N+1)[None, :]
    xi = (np.arange(N+1)*np.pi/N)[:, None]           # k xi_m = m pi / N
    S, Cc = _ratios(j, eta[:, None], kh)
    cs, sn = np.cos(j*xi), np.sin(j*xi)
    psi = -c*(eta+kh) + (B*S*cs).sum(1)
    U = -c + (j*B*Cc*cs).sum(1)
    W = (j*B*S*sn).sum(1)
    r1 = psi + Q
    r2 = 0.5*(U**2 + W**2) + eta - R
    r3 = (0.5*eta[0] + eta[1:-1].sum() + 0.5*eta[-1])/N
    r4 = eta[0] - eta[-1] - kH
    return np.concatenate([r1, r2, [r3, r4]])


def _newton(z, N, kh, kH, tol=1e-12, maxit=60):
    for _ in range(maxit):
        r = _residual(z, N, kh, kH)
        if not np.all(np.isfinite(r)):
            return None
        if np.max(np.abs(r)) < tol:
            return z
        J = np.empty((r.size, z.size))
        for i in range(z.size):                     # central-difference Jacobian (Section 5.3)
            d = 1e-7*max(1.0, abs(z[i]))
            zp, zm = z.copy(), z.copy()
            zp[i] += d; zm[i] -= d
            J[:, i] = (_residual(zp, N, kh, kH) - _residual(zm, N, kh, kH))/(2*d)
        try:
            dz = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return None
        z = z + dz
    r = _residual(z, N, kh, kH)
    return z if np.max(np.abs(r)) < 1e-9 else None


def _linear_guess(N, kh, kH):
    c = np.sqrt(np.tanh(kh))
    a = kH/2
    z = np.zeros(2*N+4)
    z[0], z[1], z[2] = c, c*kh, 0.5*c**2
    z[3] = a/c                                         # B1 = g a / (c k)  with g = k = 1
    z[3+N:] = a*np.cos(np.arange(N+1)*np.pi/N)
    return z


def sf_solve(h, lam, H, N=32, guess=None, n_steps=8):
    """Steady wave of height H, length lam on depth h (zero Eulerian mean current).
    Returns SFSolution (non-dimensional) or None if Newton fails (e.g. H above the limit).
    Without a guess: start from linear theory at H/8 and raise H in n_steps steps."""
    k = 2*np.pi/lam
    kh, kH = k*h, k*H
    if guess is not None:
        z = _newton(guess.z.copy(), N, kh, kH)
        if z is not None:
            return SFSolution(z, N, kh, kH)
    z = _linear_guess(N, kh, kH/n_steps)
    for s in range(1, n_steps+1):
        z = _newton(z, N, kh, kH*s/n_steps)
        if z is None:
            return None
    return SFSolution(z, N, kh, kH)


def c_sf(h, lam, H, N=32, guess=None, g=G):
    sol = sf_solve(h, lam, H, N, guess)
    if sol is None:
        return np.nan, None
    return sol.c*np.sqrt(g*lam/(2*np.pi)), sol


def invert_sf(c, lam, H, h_start=None, N=32, g=G, step=1.12, max_steps=40):
    """Section 5.4: start from cnoidal (else linear) estimate, step h by x1.12 until
    c_SF - c changes sign, then Brent, reusing each converged solution as the next guess.
    If a start depth has no steady wave of height H (H above the limit), the next start
    candidate is tried; if a step lands beyond the limit the step is halved (log scale)."""
    if not (np.isfinite(c) and np.isfinite(lam) and np.isfinite(H)) or c <= 0 or lam <= 0 or H <= 0:
        return np.nan
    starts = [h_start, invert_cnoidal(c, lam, H, g), invert_linear(c, lam, H, g), c**2/g]
    cache = {"sol": None}

    def f(h):
        cc, sol = c_sf(h, lam, H, N, cache["sol"], g)
        if sol is not None:
            cache["sol"] = sol
        return cc - c

    for h_a in starts:
        if h_a is None or not np.isfinite(h_a) or h_a <= 0:
            continue
        cache["sol"] = None
        f_a = f(h_a)
        if not np.isfinite(f_a):
            continue
        direction = -1 if f_a > 0 else +1             # too fast -> shallower
        fac = np.log(step)
        for _ in range(max_steps):
            h_b = h_a*np.exp(direction*fac)
            f_b = f(h_b)
            if not np.isfinite(f_b):                  # beyond the height limit: smaller step
                fac /= 2
                if fac < 1e-6:
                    return np.nan                     # speed not reachable: no solution
                continue
            if np.sign(f_b) != np.sign(f_a):
                lo, hi = sorted([h_a, h_b])
                try:
                    return brentq(f, lo, hi, xtol=1e-10, rtol=1e-12)
                except ValueError:
                    return np.nan
            h_a, f_a = h_b, f_b
        return np.nan
    return np.nan


def sf_fields(sol, lam, g=G, n_xi=256):
    """Dimensional surface profile and moving-frame surface/sub-surface velocity functions."""
    k = 2*np.pi/lam
    vs = np.sqrt(g/k)
    N, kh = sol.N, sol.kh
    j = np.arange(1, N+1)
    # surface elevation as cosine series: fit eta_m (m=0..N on half wavelength) -> E_j
    m = np.arange(N+1)
    w = np.ones(N+1); w[0] = w[-1] = 0.5
    Ej = np.array([2/N*np.sum(w*sol.eta*np.cos(jj*m*np.pi/N)) for jj in range(N+1)])
    Ej[0] /= 2; Ej[-1] /= 2

    def eta(kxi):
        return sum(Ej[jj]*np.cos(jj*kxi) for jj in range(N+1))

    def UW(kxi, kz):          # moving-frame U, W at (k xi, k z), non-dimensional
        kxi, kz = np.broadcast_arrays(np.asarray(kxi, float), np.asarray(kz, float))
        S, Cc = _ratios(j[None, :], kz.ravel()[:, None], kh)
        cs, sn = np.cos(j[None, :]*kxi.ravel()[:, None]), np.sin(j[None, :]*kxi.ravel()[:, None])
        U = -sol.c + (j*sol.B*Cc*cs).sum(1)
        W = (j*sol.B*S*sn).sum(1)
        return U.reshape(kxi.shape), W.reshape(kxi.shape)
    return {"eta": lambda xi: eta(k*np.asarray(xi))/k,
            "UW": lambda xi, z: tuple(v*vs for v in UW(k*np.asarray(xi), k*np.asarray(z))),
            "c": sol.c*vs, "k": k}


# ════════════════════════════════════════════════════════════════════════════
# Section 2 — measuring c, lambda, H from a ball track
# ════════════════════════════════════════════════════════════════════════════
def _design(t, omega, K, drift=False):
    cols = [np.ones_like(t)]
    if drift:
        cols.append(t)
    for n in range(1, K+1):
        cols += [np.cos(n*omega*t), np.sin(n*omega*t)]
    return np.column_stack(cols)


def _fit(t, y, omega, K, drift=False):
    A = _design(t, omega, K, drift)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rss = float(np.sum((y - A@coef)**2))
    return coef, rss


def _best_omega(t, y, omega0, K, rel=0.08):
    """omega minimising the residual of the K-harmonic fit, searched near omega0."""
    grid = omega0*np.linspace(1-rel, 1+rel, 81)
    rss = [_fit(t, y, om, K)[1] for om in grid]
    i = int(np.argmin(rss))
    lo, hi = grid[max(i-1, 0)], grid[min(i+1, len(grid)-1)]
    res = minimize_scalar(lambda om: _fit(t, y, om, K)[1], bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-10})
    return res.x, res.fun


def _deriv_series(coef, omega, K, t, drift=False):
    off = 2 if drift else 1
    val = np.full_like(t, coef[0]) + (coef[1]*t if drift else 0)
    der = np.full_like(t, coef[1] if drift else 0.0)
    for n in range(1, K+1):
        a, b = coef[off+2*(n-1)], coef[off+2*(n-1)+1]
        val = val + a*np.cos(n*omega*t) + b*np.sin(n*omega*t)
        der = der + n*omega*(-a*np.sin(n*omega*t) + b*np.cos(n*omega*t))
    return val, der


def measure_from_track(t, xb, yb, K_max=20, g=G, omega0=None):
    """PDF Section 2: Fourier fit of y_b (omega by min residual, K by BIC), x_b = same series
    + linear drift; u, w = derivatives of the fits; Bernoulli regression
    1/2(u^2+w^2) + g y = c u + K0 ; H = max-min of fitted y_b ; lambda = (c - u_d) T_L."""
    t = np.asarray(t, float) - t[0]
    n = t.size
    if omega0 is None:                     # spectral peak (zero-padded)
        yy = yb - yb.mean()
        nf = 16*n
        F = np.abs(np.fft.rfft(yy*np.hanning(n), nf))
        f = np.fft.rfftfreq(nf, t[1]-t[0])
        omega0 = 2*np.pi*f[1+np.argmax(F[1:])]
    best = None
    om_prev = omega0
    for K in range(1, K_max+1):
        # K = 1: search +-8 % around the spectral peak; higher K: refine near the previous omega
        om, rss = _best_omega(t, yb, om_prev, K, rel=0.08 if K == 1 else 0.005)
        om_prev = om
        bic = n*np.log(max(rss, 1e-300)/n) + (2*K+2)*np.log(n)
        if best is None or bic < best[0]:
            best = (bic, K, om, rss)
    _, K, om, _ = best
    cy, _ = _fit(t, yb, om, K)
    cx, _ = _fit(t, xb, om, K, drift=True)
    y_f, w = _deriv_series(cy, om, K, t)
    x_f, u = _deriv_series(cx, om, K, t, drift=True)
    L = 0.5*(u**2 + w**2) + g*y_f
    A = np.column_stack([u, np.ones_like(u)])
    (c, K0), *_ = np.linalg.lstsq(A, L, rcond=None)
    TL = 2*np.pi/om
    tt = np.linspace(0, TL, 2000)
    yy, _ = _deriv_series(cy, om, K, tt)
    H = yy.max() - yy.min()
    ud = cx[1]
    lam = (c - ud)*TL
    return {"c": c, "lam": lam, "H": H, "T_L": TL, "u_d": ud, "K": K,
            "rms_fit_y": float(np.sqrt(np.mean((yb - y_f)**2))),
            "rms_fit_x": float(np.sqrt(np.mean((xb - x_f)**2))),
            "bern_r2": float(1 - np.sum((L - A@np.array([c, K0]))**2)/np.sum((L-L.mean())**2))}


# ════════════════════════════════════════════════════════════════════════════
def invert_all(c, lam, H, g=G):
    hl = invert_linear(c, lam, H, g)
    hc = invert_cnoidal(c, lam, H, g)
    hs = invert_sf(c, lam, H, h_start=hc if np.isfinite(hc) else hl, g=g)
    return hl, hc, hs
