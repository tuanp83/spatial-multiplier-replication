# -*- coding: utf-8 -*-
"""a32: gộp mô-men hai năm 2022 và 2024.
(1) Kiểm định ổn định: H0 ρ chung, (β, θ) riêng theo năm; S(r) = min theo 4 tham số nhiễu của AR xếp chồng; so với χ²_{2K−4}.
(2) Nếu không bác bỏ ở cấu hình cơ sở: (ρ, β, θ) chung, dùng lớp ud2.AR trên mô-men xếp chồng (2K mô-men).
Phương sai: HAC Bartlett tích trên tọa độ huyện của cả hai năm (cùng huyện hai năm trọng số 1). Sai số điều tra: cụm tối hậu
CHUNG theo mã địa bàn (địa bàn có ở cả hai vòng gộp làm một cụm), tầng theo năm 2022 nếu có. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett
from scipy.optimize import minimize
from scipy.stats import chi2

V2 = os.path.join(UD, "..", "data", "v2"); F = os.path.join(UD, "ket_qua_a32.json")
RG = np.round(np.arange(-1, 1.5001, 0.02), 2); AG = np.round(np.arange(-10, 10.0001, 0.05), 2); K = 4


def mot_nam(Y, mat_do):
    dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); hh = pd.read_csv(os.path.join(V2, f"ho_{Y}.csv"))
    keep = dv.co_nhan.values == 1; mp = -np.ones(len(dv), int); dv = dv[keep].reset_index(drop=True); n = len(dv)
    mp[np.where(keep)[0]] = np.arange(n); hh = hh.copy(); hh["don_vi"] = mp[hh.don_vi.values]; assert (hh.don_vi >= 0).all()
    W = W_knn(dv, 6); Wd = W.toarray(); tam = dv.x_tilde.mean()
    y = dv.y.values - dv.y.mean(); xh = dv.xhat.values - dv.xhat.mean(); xt = dv.x_tilde.values - tam
    Z = np.ones((n, 1))
    if mat_do: z = dv.mat_do.values - dv.mat_do.mean(); Z = np.column_stack([np.ones(n), z, Wd @ z])
    Mz = chieu(Z, n); H = []; h = xh
    for _ in range(K): H.append(h); h = W @ h
    H = Mz(np.column_stack(H)); WtH = W.T @ H
    Wy = W @ y; Wx = W @ xt; U = np.column_stack([Mz(y), Mz(Wy), Mz(xt), Mz(Wx)])
    # tổng theo địa bàn của phần sai số điều tra (như khoi_dieu_tra trong a22)
    dvi = hh.don_vi.values; Nd = np.bincount(dvi, weights=hh.om.values, minlength=n)
    r = hh.om.values * (hh.z.values - tam - xt[dvi]) / Nd[dvi]
    Zr = np.column_stack([r[:, None] * H[dvi], r[:, None] * WtH[dvi]])
    T = pd.DataFrame(Zr).groupby(hh.ea.values).sum(); st = hh.groupby("ea").tang.first().loc[T.index]
    return dict(n=n, H=H, WtH=WtH, U=U, y=y, xt=xt, Wy=Wy, Wx=Wx, cx=dv.cx.values, cy=dv.cy.values, nz=Z.shape[1],
                Wn=float(np.linalg.norm(Wd, 2)), T=T, st=st, GID=dv.GID_2.values)


def sai_so_chung(a, b):
    """phương sai cụm tối hậu chung: véc-tơ địa bàn [a-phần(2K), b-phần(2K)]; địa bàn thiếu một năm có phần đó bằng 0."""
    TA, TB = a["T"], b["T"]; idx = TA.index.union(TB.index)
    M = np.hstack([TA.reindex(idx).fillna(0).values, TB.reindex(idx).fillna(0).values])
    st = a["st"].reindex(idx).fillna(b["st"].reindex(idx)).values; V = np.zeros((M.shape[1], M.shape[1]))
    for h in np.unique(st):
        Th = M[st == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    # thứ tự cột: [H22 (K), WtH22 (K), H24 (K), WtH24 (K)] -> phần H xếp chồng và phần W'H xếp chồng
    ih = np.r_[0:K, 2 * K:3 * K]; iw = np.r_[K:2 * K, 3 * K:4 * K]
    return dict(Cac=V[np.ix_(ih, iw)], Chh=V[np.ix_(ih, ih)], Chw=V[np.ix_(ih, iw)] + V[np.ix_(iw, ih)], Cww=V[np.ix_(iw, iw)], n_dia_ban=len(idx),
                n_chung=int(len(TA.index.intersection(TB.index))))


def xep_chong(a, b, Cs):
    n1, n2 = a["n"], b["n"]; H = np.zeros((n1 + n2, 2 * K)); H[:n1, :K] = a["H"]; H[n1:, K:] = b["H"]
    U = np.vstack([a["U"], b["U"]])
    G = np.column_stack([np.r_[a["H"].T @ a["Wy"], b["H"].T @ b["Wy"]], np.r_[a["H"].T @ a["xt"], b["H"].T @ b["xt"]],
                         np.r_[a["WtH"].T @ a["xt"], b["WtH"].T @ b["xt"]]])
    hy = np.r_[a["H"].T @ a["y"], b["H"].T @ b["y"]]
    return dict(G=G, hy=hy, A=H.T @ H, H=H, U=U, w=np.ones(n1 + n2), nz=a["nz"] + b["nz"], **{k: Cs[k] for k in ("Chh", "Chw", "Cww", "Cac")})


class OnDinh:
    """AR xếp chồng với ρ chung và (β, θ) riêng theo năm: u = U8 p, p = (1, −r, −β22, −θ22, 1, −r, −β24, −θ24)."""

    def __init__(self, S, a, Kh, A_cls):
        n1 = a["n"]; U = S["U"]; n = len(U); U8 = np.zeros((n, 8)); U8[:n1, :4] = U[:n1]; U8[n1:, 4:] = U[n1:]
        H = S["H"]; self.K2 = H.shape[1]; T = np.zeros((8, 8, self.K2, self.K2))
        for i in range(8):
            Hi = H * U8[:, [i]]
            for j in range(i, 8):
                M = Hi.T @ (Kh @ (H * U8[:, [j]])); T[i, j] = M; T[j, i] = M.T
        self.T = T; self.A = A_cls; self.hy = S["hy"]; self.n1K = K
        # G theo năm: cột ρ chung, (β, θ) riêng
        G = S["G"]; self.G0 = G[:, 0]; self.G1 = G[:, 1]; self.G2 = G[:, 2]; m1 = np.r_[np.ones(K), np.zeros(K)]; self.m = (m1, 1 - m1)
        self.Cs = (S["Chh"], S["Cac"], S["Cww"])

    def val(self, r, d):
        b1, t1, b2, t2 = d; m1, m2 = self.m; bb = b1 * m1 + b2 * m2; tt = t1 * m1 + t2 * m2
        g = self.hy - r * self.G0 - bb * self.G1 - tt * self.G2
        p = np.array([1, -r, -b1, -t1, 1, -r, -b2, -t2]); V = np.einsum("a,b,abkl->kl", p, p, self.T)
        A = self.A; sv = float(np.linalg.eigvalsh(A.Ais @ V @ A.Ais)[-1]); lim = A.cbar * A.lamK
        if sv > lim: V = V * lim / sv
        Ch, Cac, Cw = self.Cs   # phần sai số điều tra: Var(D_b a + D_t c), a = H'e, c = (W'H)'e xếp chồng
        X = np.outer(bb, tt) * Cac
        Om = V + np.outer(bb, bb) * Ch + X + X.T + np.outer(tt, tt) * Cw
        return float(g @ np.linalg.solve(Om, g))

    def S(self, r, warm):
        best = None
        for s0 in warm:
            rr = minimize(lambda d: self.val(r, d), s0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=6000))
            if best is None or rr.fun < best.fun: best = rr
        return float(best.fun), best.x


def mot_nam_AR(a, h):
    """AR của riêng một năm (để lấy nghiệm khởi đầu theo năm cho kiểm định ổn định)."""
    V = np.zeros((2 * K, 2 * K))
    for hs in np.unique(a["st"].values):
        Th = a["T"].values[a["st"].values == hs]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    S = dict(G=np.column_stack([a["H"].T @ a["Wy"], a["H"].T @ a["xt"], a["WtH"].T @ a["xt"]]), hy=a["H"].T @ a["y"], A=a["H"].T @ a["H"],
             H=a["H"], U=a["U"], w=np.ones(a["n"]), nz=a["nz"], Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:])
    return AR(S, "hac", nhan_bartlett(a["cx"], a["cy"], h), Wnorm=a["Wn"])


def chay(mat_do, h):
    a, b = mot_nam("2022", mat_do), mot_nam("2024", mat_do); Cs = sai_so_chung(a, b); S = xep_chong(a, b, Cs)
    Kh = nhan_bartlett(np.r_[a["cx"], b["cx"]], np.r_[a["cy"], b["cy"]], h)
    A = AR(S, "hac", Kh, Wnorm=max(a["Wn"], b["Wn"])); o = dict(n=[a["n"], b["n"]], n_dia_ban=Cs["n_dia_ban"], n_dia_ban_chung=Cs["n_chung"], h=h, mat_do=mat_do)
    # (1) ổn định: ρ chung, (β, θ) riêng
    A1, A2 = mot_nam_AR(a, h), mot_nam_AR(b, h)
    od = OnDinh(S, a, Kh, A); Sv = np.full(len(RG), np.inf); arg = [None] * len(RG)
    for order in (range(len(RG)), range(len(RG) - 1, -1, -1)):
        prev = None
        for i in order:
            _, (b0, t0) = A.T_rho(RG[i]); _, (b1, t1) = A1.T_rho(RG[i]); _, (b2, t2) = A2.T_rho(RG[i])
            st = [np.array([b0, t0, b0, t0]), np.array([b1, t1, b2, t2])] + ([prev] if prev is not None else []) + [np.zeros(4)]
            v, x = od.S(RG[i], st)
            if v < Sv[i]: Sv[i], arg[i] = v, x
            prev = arg[i]
    c4 = chi2.ppf(.95, 2 * K - 4); acc = Sv <= c4
    o["on_dinh"] = dict(S_min=float(Sv.min()), r_min=float(RG[int(np.argmin(Sv))]), tg=float(c4),
                        tap_rho_chung=[float(RG[acc].min()), float(RG[acc].max())] if acc.any() else None, bac_bo=bool(not acc.any()),
                        S=Sv.round(4).tolist())
    print(mat_do, h, "on dinh", json.dumps({k: v for k, v in o["on_dinh"].items() if k != "S"}), flush=True)
    # (2) gộp hoàn toàn
    q = A.duong_cong(RG, AG); q.pop("Tr"); q.pop("Ta"); o["gop"] = q
    print(mat_do, h, "gop", json.dumps(q), flush=True)
    return o


if __name__ == "__main__":
    out = json.load(open(F)) if os.path.exists(F) else {}
    for md in (False, True):
        for h in (100, 50):
            nm = f"{'mat_do' if md else 'co_ban'}_hac{h}"
            if nm in out: print("da co", nm); continue
            t0 = time.time(); out[nm] = chay(md, h); out[nm]["giay"] = round(time.time() - t0)
            json.dump(out, open(F, "w"), indent=1)
    print("xong a32")
