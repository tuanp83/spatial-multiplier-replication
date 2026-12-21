# -*- coding: utf-8 -*-
"""Ứng dụng: hàm dựng S (thống kê đủ) cho mọi huyện có nhãn từ VHLSS (π_i = 1, nhãn có sai số điều tra ξ_i),
phương sai Ω̂_a theo cụm tối hậu: PSU = địa bàn, tầng = tỉnh × thành thị/nông thôn, đóng góp tuyến tính hóa của
ước lượng tỷ số x̃_d. Một tiến trình."""
import os, sys, numpy as np, pandas as pd, scipy.sparse as sp
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(UD), "simulations"))
from chung2 import *
from scipy.spatial import cKDTree

def doc(nam="2022"):
    P = os.path.join(UD, "..", "data") if nam == "2022" else os.path.join(UD, "..", "data", nam)
    dv = pd.read_csv(os.path.join(P, "don_vi.csv")); hh = pd.read_csv(os.path.join(P, "ho.csv"))
    return dv, hh

def W_knn(dv, k=6, keep=None):
    P = dv[["cx", "cy"]].values if keep is None else dv[["cx", "cy"]].values[keep]
    _, ii = cKDTree(P).query(P, k=k + 1); n = len(P)
    M = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), ii[:, 1:].ravel())), shape=(n, n))
    return sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M

def W_ke(gdf, keep=None):
    g = gdf if keep is None else gdf[keep].reset_index(drop=True)
    nb = g.geometry.apply(lambda a: None); rows, cols = [], []
    sidx = g.sindex
    for i, geom in enumerate(g.geometry):
        for j in sidx.query(geom, predicate="touches"):
            if j != i: rows.append(i); cols.append(j)
    n = len(g); M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return M

def chieu(Z, n):
    """trả về hàm v ↦ M_Z v (Z mặc định = hằng số)."""
    Z = np.ones((n, 1)) if Z is None else Z; Q, _ = np.linalg.qr(Z)
    return lambda v: v - Q @ (Q.T @ v)


def tong_hop(W, y, xt, xh, hh, K=4, xt_phi=True, tam=0.0, Z=None):
    """tam: hằng số đã trừ khỏi x̃ (trừ cùng hằng số khỏi log thu nhập hộ).
    Z: các biến ngoại sinh quan sát đầy đủ (mặc định hằng số), được loại bằng phép chiếu M_Z lên công cụ và lên y, Wy, x̃, Wφ
    (tham số nhiễu tuyến tính γ được loại chính xác vì H̃'Z = 0)."""
    """S cho các thống kê của chung2. hh: bảng hộ (don_vi, ea, tang, om, z) đã đánh lại chỉ số theo W."""
    n = len(y); cols = [xh]; Mz = chieu(Z, n)
    for _ in range(K - 1): cols.append(W @ cols[-1])
    Hm = Mz(np.column_stack(cols)); WtH = W.T @ Hm; Wy = W @ y
    Gm = np.column_stack([Hm.T @ Wy, Hm.T @ xt, WtH.T @ xt])
    dvi = hh.don_vi.values; Nd = np.bincount(dvi, weights=hh.om.values, minlength=n)
    r = hh.om.values * (hh.z.values - tam - xt[dvi]) / Nd[dvi]                       # đóng góp tuyến tính hóa vào ξ_d
    Zr = np.column_stack([r[:, None] * Hm[dvi], r[:, None] * WtH[dvi]])
    ea = pd.factorize(hh.ea)[0]; T = np.zeros((ea.max() + 1, 2 * K)); np.add.at(T, ea, Zr)
    st = pd.Series(hh.tang.values).groupby(ea).first().values; V = np.zeros((2 * K, 2 * K)); df = 0
    for h in np.unique(st):
        Th = T[st == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C; df += m - 1
    phi = xt if xt_phi else xh
    return dict(G=Gm, hy=Hm.T @ y, A=Hm.T @ Hm, Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:], nl=n, n=n, K=K, df=df,
                yl=Mz(y), Wyl=Mz(Wy), xl=Mz(xt), Wphil=Mz(W @ phi), H=Hm, Mz=Mz)


def tong_hop_2pha(W, y, phi, hh, n, pi_d, K=4, tam=0.0, Z=None):
    """Mẫu con địa bàn (Bernoulli theo địa bàn, xác suất f): huyện d có nhãn nếu có ít nhất một địa bàn được giữ, với
    π_d = 1 − (1 − f)^{m_d}. hh: các hộ của địa bàn được giữ (đã có cột om = trọng số gốc / f). Ω̂_a = V1 + V2:
    V1 = Σ_lab (1−π_d)/π_d² a_d a_d' (chọn huyện, độc lập giữa huyện), V2 = cụm tối hậu theo địa bàn của sai số điều tra (trọng số 1/π_d)."""
    cols = [phi]; Mz = chieu(Z, n)
    for _ in range(K - 1): cols.append(W @ cols[-1])
    Hm = Mz(np.column_stack(cols)); WtH = W.T @ Hm; Wy = W @ y
    dvi = hh.don_vi.values; Nd = np.bincount(dvi, weights=hh.om.values, minlength=n); lab = np.where(Nd > 0)[0]
    xt = np.zeros(n); xt[lab] = np.bincount(dvi, weights=hh.om.values * (hh.z.values - tam), minlength=n)[lab] / Nd[lab]
    p = pi_d[lab]; dlt = xt[lab] - phi[lab]
    c0 = Hm.T @ phi + Hm[lab].T @ (dlt / p); c1 = WtH.T @ phi + WtH[lab].T @ (dlt / p)
    Gm = np.column_stack([Hm.T @ Wy, c0, c1])
    A_ = np.column_stack([Hm[lab], WtH[lab]]) * dlt[:, None]; V = (A_ * ((1 - p) / p ** 2)[:, None]).T @ A_
    r = hh.om.values * (hh.z.values - tam - xt[dvi]) / Nd[dvi] / pi_d[dvi]
    Zr = np.column_stack([r[:, None] * Hm[dvi], r[:, None] * WtH[dvi]])
    ea = pd.factorize(hh.ea)[0]; T = np.zeros((ea.max() + 1, 2 * K)); np.add.at(T, ea, Zr)
    st = pd.Series(hh.tang.values).groupby(ea).first().values
    for h in np.unique(st):
        Th = T[st == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    return dict(G=Gm, hy=Hm.T @ y, A=Hm.T @ Hm, Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:], nl=len(lab), n=n, K=K,
                w=1 / p, yl=Mz(y)[lab], Wyl=Mz(Wy)[lab], xl=(xt - (phi - Mz(phi)))[lab],   # x̃ trừ phần chiếu của φ lên Z (x chỉ biết trên mẫu có nhãn)
                Wphil=Mz(W @ phi)[lab], lab=lab)
