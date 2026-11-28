"""Shared loading / field utilities for the WaveDepth dispersion validation."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import case_config as C          # noqa: E402

G = 9.81
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

# names of the field-experiment points
POINTS = {"R": 50.0, "M": 53.71, "L": 57.36}


def load_case(wave):
    rd = C.run_dir(wave)
    d = np.load(rd / "hires.npz")
    h_still = np.array((rd / "bathy.bot").read_text().split(), float)[:d["x"].size]
    return {"t": d["t"].astype(float), "x": d["x"].astype(float), "eta": d["eta"].astype(float),
            "u": d["u"].astype(float), "w": d["w"].astype(float), "h": h_still}


# ── surface velocity from the 3 layer velocities ────────────────────────────────
def _layer_weights(K=3, mode="average"):
    """Row vector r so that u_surface = r @ [u_1..u_K]  (layer 1 = top).
    Fits u(s) = sum_p a_p s^p (p < K), s = depth below surface / total depth, through the
    K layer values, evaluated at s = 0.
      mode = 'average': u_k is the layer average of u(s) over s in [(k-1)/K, k/K]  (SWASH)
      mode = 'center' : u_k is the point value at the layer centre (sensitivity check)"""
    A = np.zeros((K, K))
    for k in range(K):
        s1, s2 = k/K, (k+1)/K
        for p in range(K):
            A[k, p] = (s2**(p+1) - s1**(p+1))/((p+1)*(s2-s1)) if mode == "average" else ((s1+s2)/2)**p
    return np.linalg.inv(A)[0]


W_AVG = _layer_weights(3, "average")
W_CEN = _layer_weights(3, "center")


def surface_u(u_layers, mode="average"):
    """u_layers (..., 3, nx) -> u at the free surface (..., nx)."""
    w = {"average": W_AVG, "center": W_CEN}.get(mode)
    if mode == "top":
        return u_layers[..., 0, :]
    return np.tensordot(w, u_layers, axes=([0], [-2]))


# ── harmonic analysis of a periodic record ─────────────────────────────────────
def harmonic_design(t, omega, K):
    cols = [np.ones_like(t)]
    for n in range(1, K+1):
        cols += [np.cos(n*omega*t), np.sin(n*omega*t)]
    return np.column_stack(cols)


def harmonic_fit(t, Y, omega, K):
    """Least-squares Fourier series at fixed omega for every column of Y (nt, nx).
    Returns mean (nx,), complex amplitudes A_n (K, nx) with eta = Re sum A_n e^{i n w t}, residual."""
    A = harmonic_design(t, omega, K)
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = Y - A@coef
    a, b = coef[1::2], coef[2::2]
    return coef[0], a - 1j*b, res


def eval_series(mean, An, omega, tt):
    n = np.arange(1, An.shape[0]+1)
    ph = np.exp(1j*np.outer(tt, n)*omega)          # (nt, K)
    return mean[None, :] + np.real(ph@An)


def xcorr_lag(Am, Ap, omega, tau0):
    """Time lag tau that best maps the periodic profile at x- onto x+ (whole-profile celerity).
    Maximises sum_n Re[A+_n conj(A-_n) e^{i n w tau}] near tau0."""
    from scipy.optimize import minimize_scalar
    n = np.arange(1, Am.size+1)
    F = lambda tau: -np.sum(np.real(Ap*np.conj(Am)*np.exp(1j*n*omega*tau)))
    grid = np.linspace(0.3*tau0, 1.7*tau0, 141)
    i = int(np.argmin([F(g) for g in grid]))
    r = minimize_scalar(F, bounds=(grid[max(i-1, 0)], grid[min(i+1, 140)]), method="bounded",
                        options={"xatol": 1e-9})
    return r.x
