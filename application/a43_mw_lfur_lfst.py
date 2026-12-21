# -*- coding: utf-8 -*-
"""a43: kiểm định LFUR (giả thuyết: nghiệm đơn vị không gian, I(1) kiểu chuyển động
Brown Lévy) và LFST (giả thuyết: I(0)) của Müller và Watson (2024, Econometrica 92(5)), q = 15, cho y = log NO2, x̂ = log ánh
sáng, x̃ = log thu nhập điều tra và phần dư của đặc tả cơ sở tại cực tiểu J (HAC 100 km), trên các huyện có hộ.
Cài đặt chép từ bản chuyển sang Python đã đối chiếu với bảng của MW (bản chuyển sang Python của các tác giả,
không kèm trong gói này). Một tiến trình."""
import os, json, numpy as np, pandas as pd
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[k] = "1"
UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2")


def dist(S):
    q = (S ** 2).sum(1); return np.sqrt(np.maximum(q[:, None] + q[None] - 2 * S @ S.T, 0))


def lbm_cov(S):
    r = np.sqrt((S ** 2).sum(1)); D = dist(S); np.fill_diagonal(D, 0); return .5 * (r[:, None] + r[None] - D)


def chuan_bi(P):
    S01 = (P - P.min(0)) / (P - P.min(0)).max(); D = dist(S01); np.fill_diagonal(D, 0); SL = lbm_cov(S01 + .5); return D, SL


def lfur(v, D, SL, rng, q=15, B=20000):
    n = len(v); Q = np.linalg.qr(np.ones((n, 1)))[0]
    M = lambda K: (lambda T: T - Q @ (Q.T @ T))((K - (K @ Q) @ Q.T)); w, R = np.linalg.eigh(M(SL)); R = R[:, -q:] * n ** .5
    O0 = R.T @ SL @ R; e = rng.normal(size=(B, q)); Z0 = e @ np.linalg.cholesky(O0).T

    def power(c):
        Oa = R.T @ (np.exp(-c * D) / (2 * c)) @ R
        st = lambda Z: np.einsum('bi,bi->b', Z @ np.linalg.inv(O0), Z) / np.einsum('bi,bi->b', Z @ np.linalg.inv(Oa), Z)
        s0 = st(Z0); cv = np.quantile(s0, .95); return np.mean(st(e @ np.linalg.cholesky(Oa).T) > cv), st, s0, cv
    a, b = .1, 200.
    for _ in range(14):
        c = (a * b) ** .5; pw, *_ = power(c); a, b = (c, b) if pw < .5 else (a, c)
    pw, st, s0, cv = power(c); s = st((R.T @ v)[None])[0]
    return dict(thong_ke=float(s), gt_toi_han_5=float(cv), p=float(np.mean(s0 >= s)), c_a=float(c))


def lfst(v, D, SL, rng, q=15, B=50000):
    n = len(v); iu = np.triu_indices(n, 1); dd = D[iu][::50]

    def crho(r):
        a, b = .01, 1e5
        for _ in range(50): c = (a * b) ** .5; a, b = (c, b) if np.exp(-c * dd).mean() > r else (a, c)
        return c
    c1, c3 = crho(.001), crho(.03); CG = np.r_[np.geomspace(c3, c1, 12), np.geomspace(c1, 20 * c1, 8)[1:]]
    SG = [np.exp(-c * D) / (2 * c) for c in CG]; S1 = np.exp(-c1 * D) / (2 * c1)
    Q = np.linalg.qr(np.ones((n, 1)))[0]; M = lambda K: (lambda T: T - Q @ (Q.T @ T))((K - (K @ Q) @ Q.T))
    w, Rr = np.linalg.eigh(M(SL)); Rr = Rr[:, -q:] * n ** .5
    O0, OL = Rr.T @ S1 @ Rr, Rr.T @ SL @ Rr; e = rng.normal(size=(B, q)); ch = np.linalg.cholesky
    qf = lambda Z, A: np.einsum('bi,bi->b', Z @ np.linalg.inv(A), Z); z0 = e @ ch(O0).T; a, b = 1e-6, 1e6
    for _ in range(40):
        g = (a * b) ** .5; A = O0 + g * g * OL; st = lambda Z: qf(Z, O0) / qf(Z, A); cv = np.quantile(st(z0), .95)
        pw = np.mean(st(e @ ch(A).T) > cv); a, b = (g, b) if pw < .5 else (a, g)
    s = st((Rr.T @ v)[None])[0]; N = [st(e @ ch(Rr.T @ K @ Rr).T) for K in SG]
    return dict(thong_ke=float(s), gt_toi_han_5=float(max(np.quantile(N_, .95) for N_ in N)),
                p=float(max(np.mean(N_ >= s) for N_ in N)))


out = {}; cg = np.load(os.path.join(UD, "ket_qua_a22_duong_cong.npz"))
for Y in ("2022", "2024"):
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); dv = dv[dv.co_nhan == 1].reset_index(drop=True)
    D, SL = chuan_bi(dv[["cx", "cy"]].values); u = cg[f"{Y}_co_ban|hac100|u"]; assert len(u) == len(dv)
    bien = dict(y=dv.y.values, xhat=dv.xhat.values, x_tilde=dv.x_tilde.values, phan_du=u)
    out[Y] = {}
    for nm, v in bien.items():
        v = v - v.mean(); rng = np.random.default_rng(2024)
        out[Y][nm] = dict(LFUR=lfur(v, D, SL, rng), LFST=lfst(v, D, SL, rng))
        print(Y, nm, json.dumps(out[Y][nm]), flush=True)
json.dump(out, open(os.path.join(UD, "ket_qua_a43.json"), "w"), indent=1); print("xong a43")
