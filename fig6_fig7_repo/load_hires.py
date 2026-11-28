"""
Load SWASH high-resolution output (hires.mat: WATL, VKSIK, VZ snapshots) into arrays.

SWASH writes one MATLAB variable per quantity, layer and time, named
    <Quantity>[_k<layer>]_<HHMMSS>_<mmm>      e.g.  Watlev_002500_050,  Vksi_k2_002500_050
    VZ is written per layer interface as  w<j>_<HHMMSS>_<mmm>, j = 0 (free surface) … K (bed)
This loader groups them by quantity/layer and sorts by time, so it does not depend on
the exact prefixes; unrecognised names are reported.

    python load_hires.py jonswap|regular      → swash_run_*/hires.npz
Returns / saves:
    t   (nt,)          time [s]
    x   (nx,)          cross-shore position [m]
    eta (nt, nx)       surface elevation [m]
    u   (nt, K, nx)    horizontal velocity per layer, layer 1 = top [m/s]
    w   (nt, K+1, nx)  vertical velocity at layer interfaces, index 0 = free surface, K = bed [m/s]
    Layer interfaces are not saved (no ZK output) but SWASH layers are equidistant
    (VERTICAL K without thicknesses), so z_j = eta - j*(h+eta)/K, j = 0..K.
"""
import re, sys
from collections import defaultdict
import numpy as np
from scipy.io import loadmat, whosmat

import case_config as C

PAT = re.compile(r"^(?P<q>[A-Za-z]+?)(?:_k(?P<k>\d+)|(?P<j>\d+))?_(?P<hms>\d{6})_(?P<ms>\d{3})$")


def _sec(hms, ms):
    return int(hms[:2])*3600 + int(hms[2:4])*60 + int(hms[4:6]) + int(ms)/1000


def load_hires(run_dir):
    f = run_dir / "hires.mat"
    names = [n for n, *_ in whosmat(str(f))]
    groups, unknown = defaultdict(dict), []
    for n in names:
        m = PAT.match(n)
        if not m:
            unknown.append(n); continue
        lev = m["k"] if m["k"] is not None else m["j"]
        groups[(m["q"].lower(), int(lev) if lev is not None else None)][_sec(m["hms"], m["ms"])] = n
    if not groups:
        raise ValueError(f"no time-stamped variables in {f}; names seen: {names[:10]}")

    def pick(test):
        return sorted(key for key in groups if test(key[0]))

    k_eta = pick(lambda q: q.startswith("watl"))
    k_u   = pick(lambda q: "ksi" in q or q.startswith("vel") or q == "vx")
    k_w   = pick(lambda q: q in ("vz", "w", "wz") or q.startswith("vz"))   # sorted: w0 (surface) … wK (bed)
    if not k_eta:
        raise ValueError(f"surface elevation not found; groups: {sorted(groups)}")

    times = sorted(groups[k_eta[0]])
    data = loadmat(str(f), variable_names=names, squeeze_me=True)
    stack = lambda key: np.array([np.ravel(data[groups[key][t]]) for t in times], dtype=np.float32)
    out = {"t": np.array(times), "eta": stack(k_eta[0])}
    out["u"] = np.stack([stack(k) for k in k_u], axis=1) if k_u else np.empty((len(times), 0, out["eta"].shape[1]))
    out["w"] = np.stack([stack(k) for k in k_w], axis=1) if k_w else np.empty((len(times), 0, out["eta"].shape[1]))
    out["x"] = C.dx*np.arange(out["eta"].shape[1])
    out["groups"] = {"eta": k_eta, "u": k_u, "w": k_w, "unrecognised": unknown[:20]}
    return out


if __name__ == "__main__":
    wave = sys.argv[1] if len(sys.argv) > 1 else "jonswap"
    rd = C.run_dir(wave)
    d = load_hires(rd)
    np.savez_compressed(rd / "hires.npz", t=d["t"], x=d["x"], eta=d["eta"], u=d["u"], w=d["w"])
    print(f"{wave}: {len(d['t'])} frames, t={d['t'][0]:.2f}–{d['t'][-1]:.2f} s, "
          f"dt≈{np.median(np.diff(d['t'])):.3f} s, eta{d['eta'].shape}, u{d['u'].shape}, w{d['w'].shape}")
    print("variable groups:", d["groups"])
    print(f"saved → {rd/'hires.npz'}")
