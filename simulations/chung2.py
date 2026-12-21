# -*- coding: utf-8 -*-
"""Hàm dùng chung cho Bài này (một tiến trình, BLAS một luồng).
Thống kê AR theo véc-tơ con với phương sai phần dư tính TẠI GIẢ THUYẾT và có chặn trên:
  T̃_ρ(ρ0)   = inf_{β0,θ0∈R} AR(ρ0,β0,θ0)
  T̃_ATI(a0) = inf_{ρ0,β0∈R} AR(ρ0,β0,a0(1−ρ0)−β0)
  T_id      = inf_{b∈R²} (Ĝ_ρ − Ĝ_s b)' Ω̂_a(b)^{-1} (Ĝ_ρ − Ĝ_s b)
Cận dưới trên R² = min(lưới tan + Nelder–Mead từ hai tâm, giới hạn theo tia ở vô cùng)."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import chi2, f as fdist, ncx2
from scipy.optimize import minimize, minimize_scalar
from g3_v2 import Geo, draw, build, estimate, sigma2_U, omega, T_rho, T_ati, _min2, _tan_grid
from g3_sigma_h import T_rho_h, T_theta_h, cap, _ar, _quad

K = 4
C2 = chi2.ppf(.95, K - 2); C1 = chi2.ppf(.95, K - 1)


def hot(nl, p=K - 2):
    return p * (nl - 1) / (nl - p) * fdist.ppf(.95, p, nl - p)


def _ray_ati(S, a0, N=721):
    """giới hạn của AR khi (ρ0,β0) = s(cos φ, sin φ), s→∞, với phương sai có chặn (s^-2 σ̃²_c → 0)."""
    Gm = S["G"]

    def f(ph):
        ph = np.atleast_1d(ph); c, s = np.cos(ph), np.sin(ph)
        bb, tt = s, -(a0 * c + s)
        g = -(c[:, None] * Gm[None, :, 0] + bb[:, None] * Gm[None, :, 1] + tt[:, None] * Gm[None, :, 2])
        v = np.full(len(ph), np.inf); ok = np.abs(bb) + np.abs(tt) > 1e-9
        with np.errstate(all="ignore"):
            v[ok] = _quad(S, g[ok], np.full(ok.sum(), 1e-300), bb[ok], tt[ok])
        v[~np.isfinite(v)] = np.inf
        return v
    grid = np.linspace(0, np.pi, N, endpoint=False); vals = f(grid); best = float(vals.min())
    for j in np.argsort(vals)[:3]:
        r = minimize_scalar(lambda p: f(p)[0] if np.isfinite(f(p)[0]) else 1e300,
                            bounds=(grid[j] - np.pi / N, grid[j] + np.pi / N), method="bounded")
        best = min(best, float(r.fun))
    return best


def T_ati_h(S, a0, d, scales, cbar):
    """T̃_ATI với σ̃²_c tại giả thuyết (cbar hữu hạn)."""
    fun = lambda r, b: _ar(S, r, b, a0 * (1 - r) - b, cbar)
    w = 1 + abs(a0)
    inner = min(_min2(fun, (d[0], d[1]), scales), _min2(fun, (0.0, 0.0), (w, w)))
    return min(inner, _ray_ati(S, a0))


def tid(S, d):
    """T_id: cột ρ có nằm trong không gian sinh của hai cột (β,θ) không; trọng số chỉ gồm phần mẫu kiểm tra."""
    Gr, Gs = S["G"][:, 0], S["G"][:, 1:]

    def f(b, t):
        g = Gr[None, :] - b[:, None] * Gs[None, :, 0] - t[:, None] * Gs[None, :, 1]
        return _quad(S, g, np.full(len(b), 1e-300), b, t)
    b0 = np.linalg.lstsq(Gs, Gr, rcond=None)[0]
    return float(min(_min2(f, (b0[0], b0[1]), (max(abs(b0[0]), .5), max(abs(b0[1]), .5))),
                     _min2(f, (0.0, 0.0), (1.0, 1.0))))


# ------------------------------------------------------------------ địa lý
def geo(tag):
    if tag == "L30":
        return Geo(Geo.rook(30))
    if tag == "L50":
        return Geo(Geo.rook(50))
    if tag == "VN":
        return Geo(sp.load_npz(os.path.join(HERE, "..", "data", "simulation_inputs", "W.npz")).tocsr())
    raise ValueError(tag)


_G = {}
MAP_W = os.path.join(HERE, "..", "data", "simulation_inputs", "W.npz")
HAS_MAP = os.path.exists(MAP_W)


def skip_map(tag, name=""):
    """True for a district-map design when data/simulation_inputs/W.npz is absent. The Supplement reports only the
    lattice designs; seeds are tied to the design index (or the map designs come last), so skipping leaves the
    lattice results unchanged."""
    if tag == "VN" and not HAS_MAP:
        print(f"skip {name or tag}: district-map design, {MAP_W} not found", flush=True)
        return True
    return False


def G_of(tag):
    if tag not in _G:
        g = geo(tag); _G[tag] = (g, float(np.linalg.norm(g.W.toarray(), 2)))
    return _G[tag]


def vn_data():
    """Dữ liệu 659 đơn vị cấp huyện: x = log mật độ dân số chuẩn hóa, hai dự báo (GHSL, CAMS)
    ước lượng trên cùng 131 đơn vị huấn luyện."""
    d = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "don_vi.csv"))
    cams = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "cams_eac4_2020.csv")).sort_values("row")
    G, Wn = G_of("VN"); n = G.n
    x = d.log_mat_do.values; xc = (x - x.mean()) / x.std()
    tr = np.where(d.train.values)[0]; rest = np.where(~d.train.values)[0]

    def fit(F):
        X = np.column_stack([np.ones(n), F]); cf, *_ = np.linalg.lstsq(X[tr], xc[tr], rcond=None); return X @ cf
    Z = d.log_built_2020.values
    VC = ["pm2p5", "aod550", "bcaod550", "omaod550", "suaod550", "duaod550", "tcno2", "tcco", "tcso2", "tchcho"]
    pred = {"GHSL": fit(np.column_stack([Z, Z ** 2])), "CAMS": fit(np.log(cams[VC].values))}
    return dict(d=d, G=G, Wn=Wn, n=n, x=xc, tr=tr, rest=rest, pred=pred, province=d.province.values)


def build_tr(G, y, xh, x, tr, rest, L):
    """mẫu kiểm tra L (ngẫu nhiên đơn giản trong `rest`) + đơn vị huấn luyện với π=1."""
    from g3_design import build_design
    lab = np.r_[tr, L]; pi = np.r_[np.ones(len(tr)), np.full(len(L), len(L) / len(rest))]
    return build_design(G, y, xh, lab, x[lab], pi, np.zeros(len(lab), int), lab, var="two_stage", M={0: len(rest)})


def reliab(x, xh, idx):
    return float(np.corrcoef(x[idx], xh[idx])[0, 1] ** 2)


def hinh_dang(acc):
    """phân loại tập chấp nhận trên lưới: 'chan' (bị chặn), 'hai_tia', 'mot_tia', 'R' (cả lưới), 'rong'."""
    acc = np.asarray(acc, bool)
    if not acc.any():
        return "rong"
    if acc.all():
        return "R"
    if acc[0] and acc[-1]:
        return "hai_tia"
    if acc[0] or acc[-1]:
        return "mot_tia"
    return "chan"


def du_bao_tong_quat(S, sig2_eps_cov, R=20000, seed=0):
    """P(T_id > c) xấp xỉ khi tính cả nhiễu cú sốc kết quả trong cột ρ:
    T_id ≈ ||M (L z + d)||², làm trắng bằng Ω_a(b*), nhiễu có hiệp phương sai I + Ω_a^{-1/2} V_ε Ω_a^{-1/2}."""
    Gr, Gs = S["G"][:, 0], S["G"][:, 1:]
    def f(b, t):
        g = Gr[None, :] - b[:, None] * Gs[None, :, 0] - t[:, None] * Gs[None, :, 1]
        return _quad(S, g, np.full(len(b), 1e-300), b, t)
    b0 = np.linalg.lstsq(Gs, Gr, rcond=None)[0]
    best = (np.inf, None)
    from scipy.optimize import minimize as _mn
    for st in (b0, np.zeros(2)):
        r = _mn(lambda z: f(np.array([z[0]]), np.array([z[1]]))[0], st, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000))
        if r.fun < best[0]:
            best = (r.fun, r.x)
    b = best[1]
    Om = b[0] ** 2 * S["Chh"] + b[0] * b[1] * S["Chw"] + b[1] ** 2 * S["Cww"]
    w, U = np.linalg.eigh(Om); Ai = U @ np.diag(w ** -0.5) @ U.T
    X = Ai @ Gs; M = np.eye(len(Gr)) - X @ np.linalg.pinv(X); d = M @ Ai @ (Gr - Gs @ b)
    Cn = np.eye(len(Gr)) + Ai @ sig2_eps_cov @ Ai; L = np.linalg.cholesky(Cn)
    z = np.random.default_rng(seed).standard_normal((R, len(Gr))) @ L.T
    T = np.sum(((z @ M.T) + d) ** 2, 1)
    return float(np.mean(T > C2)), float(d @ d)
