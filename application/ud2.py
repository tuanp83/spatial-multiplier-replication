# -*- coding: utf-8 -*-
"""Bộ tính dùng chung cho bản này: thống kê Anderson–Rubin véc-tơ con với ba cách tính
phương sai cú sốc TẠI GIẢ THUYẾT, đều có chặn trên C̄:
  'dong' : σ̃²_c(δ0)·H'H                                   (cú sốc cùng phương sai, Định lý 1)
  'vung' : c(δ0)·Σ_i H_i H_i' u_i(δ0)²                     (vững với phương sai thay đổi)
  'hac'  : c(δ0)·Σ_ij k(d_ij/h) H_i u_i(δ0) u_j(δ0) H_j'   (HAC không gian, Định lý 1′; nhân Bartlett tích theo hai
           tọa độ km của Conley (1999), nửa xác định dương), với c(δ0) = min{1, C̄ λ_max(K_h)/s(δ0)},
           s(δ0) = λ_max(Â^{-1/2} Σ̂(δ0) Â^{-1/2}) (λ_max(K_h) = 1 cho 'vung'); phần cú sốc vì vậy luôn ≤ C̄ λ_max(K_h) Â.
Vì u(δ0) = U p, p = (1, −ρ0, −β0, −θ0), mọi ma trận phương sai là dạng toàn phương theo p và được tính trước một lần.
Phần sai số điều tra Ω̂_a(β0, θ0) (cụm tối hậu) cộng thêm ở cả ba cách; với 'vung' và 'hac' phần dư đã chứa sai số
điều tra nên phép cộng này bảo thủ. Một tiến trình, BLAS một luồng."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import numpy as np, scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2


def nhan_bartlett(cx, cy, h):
    """k_ij = (1 − |Δx|/h)_+ (1 − |Δy|/h)_+ (tọa độ km). Trả về ma trận thưa."""
    from scipy.spatial import cKDTree
    P = np.column_stack([cx, cy]); T = cKDTree(P)
    pr = T.query_pairs(h * np.sqrt(2), output_type="ndarray"); i, j = pr[:, 0], pr[:, 1]
    k = np.clip(1 - np.abs(cx[i] - cx[j]) / h, 0, None) * np.clip(1 - np.abs(cy[i] - cy[j]) / h, 0, None)
    m = k > 0; n = len(cx)
    Kh = sp.coo_matrix((np.r_[k[m], k[m], np.ones(n)], (np.r_[i[m], j[m], np.arange(n)], np.r_[j[m], i[m], np.arange(n)])), shape=(n, n)).tocsr()
    return Kh


class AR:
    """S: G (K×3), hy (K), A = H'H, Chh, Chw, Cww (khối phương sai điều tra), H (n×K sau M_Z),
    U (n×4) = [M_Z y, M_Z Wy, M_Z x̌, M_Z Wx̌], w (n, trọng số cho σ̃²; 0 ở đơn vị không có thông tin), nz."""

    def __init__(self, S, kieu="dong", Kh=None, Wnorm=1.0, rho_bar=0.99):
        self.G, self.hy, self.A = S["G"], S["hy"], S["A"]; self.K = len(S["hy"])
        self.Cs = (S["Chh"], S["Chw"], S["Cww"]); U = S["U"]; H = S["H"]; w = S["w"]; n = len(w)
        f = n / max(n - S.get("nz", 1), 1)
        self.Q = (U * w[:, None]).T @ U / w.sum() * f
        self.cbar = 2 * (1 + rho_bar * Wnorm) ** 2 * float(np.sum(w * U[:, 0] ** 2) / w.sum())
        self.kieu = kieu; K = self.K
        # chặn trên dạng phổ cho 'vung'/'hac': c(δ0) = min{1, C̄·λ_max(K_h)/s(δ0)}, s = λ_max(Â^{-1/2} Σ̂(δ0) Â^{-1/2})
        if kieu == "hac":
            import scipy.sparse.linalg as spl
            self.lamK = float(spl.eigsh(Kh.astype(float), k=1, which="LA", return_eigenvectors=False)[0])
        else:
            self.lamK = 1.0
        ev, Ev = np.linalg.eigh(self.A); self.Ais = Ev @ np.diag(ev ** -0.5) @ Ev.T
        if kieu == "dong":
            self.T = None
        else:
            T = np.zeros((4, 4, K, K))
            for a in range(4):
                Ha = H * U[:, [a]]
                KHa = Ha if kieu == "vung" else None
                for b in range(a, 4):
                    Hb = H * U[:, [b]]
                    M = Ha.T @ Hb if kieu == "vung" else Ha.T @ (Kh @ Hb)
                    M = (M + M.T) / 2 if a == b else M
                    if a == b: T[a, a] = M
                    else: T[a, b] = M; T[b, a] = M.T
            self.T = T

    def omega(self, P):
        """P: (m×4) các véc-tơ p. Trả về (m×K×K) phương sai cú sốc có chặn, và σ̃²."""
        s2 = np.einsum("ma,ab,mb->m", P, self.Q, P)
        if self.kieu == "dong":
            return np.minimum(s2, self.cbar)[:, None, None] * self.A[None], s2
        V = np.einsum("ma,mb,abkl->mkl", P, P, self.T)
        sv = np.linalg.eigvalsh(self.Ais[None] @ V @ self.Ais[None])[:, -1]; lim = self.cbar * self.lamK
        c = np.where(sv > lim, lim / np.maximum(sv, 1e-300), 1.0)
        return c[:, None, None] * V, s2

    def chan_rang_buoc(self, p):
        """chặn trên có hiệu lực tại véc-tơ p không."""
        p = np.asarray(p, float)[None]; s2 = float(np.einsum("ma,ab,mb->m", p, self.Q, p)[0])
        if self.kieu == "dong": return s2 > self.cbar
        V = np.einsum("ma,mb,abkl->mkl", p, p, self.T)[0]; sv = float(np.linalg.eigvalsh(self.Ais @ V @ self.Ais)[-1])
        return sv > self.cbar * self.lamK

    def val(self, r, b, t):
        r, b, t = np.atleast_1d(r).astype(float), np.atleast_1d(b).astype(float), np.atleast_1d(t).astype(float)
        m = max(len(r), len(b), len(t)); r, b, t = [np.broadcast_to(v, (m,)) for v in (r, b, t)]
        g = self.hy[None] - r[:, None] * self.G[None, :, 0] - b[:, None] * self.G[None, :, 1] - t[:, None] * self.G[None, :, 2]
        P = np.column_stack([np.ones(m), -r, -b, -t]); Om, _ = self.omega(P)
        Om = Om + (b ** 2)[:, None, None] * self.Cs[0] + (b * t)[:, None, None] * self.Cs[1] + (t ** 2)[:, None, None] * self.Cs[2]
        return np.einsum("mk,mk->m", g, np.linalg.solve(Om, g[..., None])[..., 0])

    def _quad_a(self, g, b, t):
        Om = (b ** 2)[:, None, None] * self.Cs[0] + (b * t)[:, None, None] * self.Cs[1] + (t ** 2)[:, None, None] * self.Cs[2]
        out = np.full(len(b), np.inf); ok = np.abs(b) + np.abs(t) > 1e-9
        if not np.any(np.abs(np.asarray(self.Cs)) > 0):   # Ω̂_a = 0 (a47): phương sai theo hướng ra vô cùng bằng 0 nên thống kê → ∞
            return out
        with np.errstate(all="ignore"):
            out[ok] = np.einsum("mk,mk->m", g[ok], np.linalg.solve(Om[ok], g[ok][..., None])[..., 0])
        out[~np.isfinite(out)] = np.inf
        return out

    def _ray(self, ham, N=1441):
        ph = np.linspace(0, np.pi, N, endpoint=False); v = ham(ph); best = float(v.min())
        for j in np.argsort(v)[:3]:
            rr = minimize_scalar(lambda p: min(float(ham(np.array([p]))[0]), 1e300), bounds=(ph[j] - np.pi / N, ph[j] + np.pi / N), method="bounded")
            best = min(best, float(rr.fun))
        return best

    def _min2(self, f, tam, thang, them=(), warm=None):
        """cực tiểu trên R² của f(z1, z2) véc-tơ hóa (bản 2, 20/12: a30 cho thấy bản 1 có thể kẹt ở cực tiểu địa phương):
        lưới tan 41×41 ở ba thang (0,2; 1; 4 lần 'thang') quanh 'tam', quanh các tâm phụ 'them' và quanh điểm khởi đầu nóng
        'warm'; Nelder–Mead từ ba điểm lưới tốt nhất và từ 'warm'."""
        u = np.tan(np.linspace(-np.pi / 2, np.pi / 2, 43)[1:-1]); P = []
        for c in [tuple(tam)] + list(them) + ([tuple(warm)] if warm is not None else []):
            for k in (0.2, 1.0, 4.0):
                Z1, Z2 = np.meshgrid(c[0] + k * thang[0] * u, c[1] + k * thang[1] * u); P.append(np.column_stack([Z1.ravel(), Z2.ravel()]))
        P = np.vstack(P); v = f(P[:, 0], P[:, 1]); o = np.argsort(v); best = float(v[o[0]]); arg = tuple(P[o[0]])
        st = [P[j] for j in o[:3]] + ([np.asarray(warm, float)] if warm is not None else [])
        for s0 in st:
            rr = minimize(lambda z: float(f(np.array([z[0]]), np.array([z[1]]))[0]), s0, method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
            if rr.fun < best: best, arg = float(rr.fun), tuple(rr.x)
        return best, arg

    def T_rho(self, r0, tam=(0.5, 0.0), thang=(1.0, 1.0), warm=None):
        f = lambda b, t: self.val(np.full(len(b), r0), b, t)
        inner, arg = self._min2(f, tam, thang, them=((0.0, 0.0),), warm=warm)
        G = self.G; g0 = lambda ph: -(np.cos(ph)[:, None] * G[None, :, 1] + np.sin(ph)[:, None] * G[None, :, 2])
        ray = self._ray(lambda ph: self._quad_a(g0(ph), np.cos(ph), np.sin(ph)))
        return min(inner, ray), arg

    def T_ati(self, a0, tam=(0.5, 0.5), thang=(0.5, 1.0), warm=None):
        f = lambda r, b: self.val(r, b, a0 * (1 - r) - b)
        inner, arg = self._min2(f, tam, thang, them=((0.9, 0.0), (0.99, tam[1]), (0.0, 0.0)), warm=warm)
        G = self.G

        def h(ph):
            c, s = np.cos(ph), np.sin(ph); bb, tt = s, -(a0 * c + s)
            g = -(c[:, None] * G[None, :, 0] + bb[:, None] * G[None, :, 1] + tt[:, None] * G[None, :, 2])
            return self._quad_a(g, bb, tt)
        return min(inner, self._ray(h)), arg

    @staticmethod
    def _quet(fn, grid):
        """quét hai chiều trên lưới, khởi đầu nóng từ nghiệm của điểm kề; giữ giá trị nhỏ nhất (mọi giá trị là cận trên)."""
        v = np.full(len(grid), np.inf); a = [None] * len(grid)
        for order in (range(len(grid)), range(len(grid) - 1, -1, -1)):
            prev = None
            for i in order:
                val, arg = fn(grid[i], prev)
                if val < v[i]: v[i], a[i] = val, arg
                prev = a[i]
        return v

    def duong_cong(self, RG, AG, m=None, tam_bt=(0.5, 0.0)):
        """Tρ trên lưới RG, T_ATI trên lưới AG; J, tập tin cậy, T̃ρ(1)."""
        m = m or self.K
        Tr = self._quet(lambda g, w: self.T_rho(g, tam_bt, warm=w), RG)
        Ta = self._quet(lambda g, w: self.T_ati(g, warm=w), AG)
        c2, c1 = chi2.ppf(.95, m - 2), chi2.ppf(.95, m - 1); acc = Tr <= c2
        o = dict(J=float(Tr.min()), pJ=float(chi2.sf(Tr.min(), m - 3)) if m > 3 else None, rho_J=float(RG[int(np.argmin(Tr))]),
                 tr1=float(self.T_rho(1.0, tam_bt)[0]), cs_rho=[float(RG[acc].min()), float(RG[acc].max())] if acc.any() else None,
                 rho_cham_bien=bool(acc[0] or acc[-1]))
        for c, k in ((c2, "m2"), (c1, "m1")):
            ac = Ta <= c; o["cs_ati_" + k] = [float(AG[ac].min()), float(AG[ac].max())] if ac.any() else None
            o["cham_bien_" + k] = bool(ac.any() and (ac[0] or ac[-1]))
            o["ati_ro_" + k] = bool(ac.any() and not np.all(ac[np.argmax(ac):len(ac) - np.argmax(ac[::-1])]))
        o["Tr"] = Tr.round(4).tolist(); o["Ta"] = Ta.round(4).tolist()
        return o


def chuan_bi(W, y, xchk, H, Mz, Cs, w, nz, phi_ray=None):
    """Gói S cho lớp AR. xchk: giá trị quan sát của x (x̃ ở đơn vị có thông tin, φ ở nơi khác)."""
    Wy = W @ y; Wx = W @ xchk
    U = np.column_stack([Mz(y), Mz(Wy), Mz(xchk), Mz(Wx)])
    return dict(G=np.column_stack([H.T @ Wy, Cs["c0"], Cs["c1"]]), hy=H.T @ y, A=H.T @ H, H=H, U=U, w=w, nz=nz,
                Chh=Cs["Chh"], Chw=Cs["Chw"], Cww=Cs["Cww"])
