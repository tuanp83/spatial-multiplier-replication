# -*- coding: utf-8 -*-
"""a25: SDM sai phân 2022–2024 trên các huyện có hộ điều tra ở cả hai năm.
Δy = Δ log NO2 (v2), Δx̃ = x̃_2024 − x̃_2022, công cụ H = [W^k Δx̂], K = 4, W 6 láng giềng.
Phương sai điều tra của Δx̃: đóng góp tuyến tính hóa của hộ năm 2024 (dấu +) và năm 2022 (dấu −) được cộng theo MÃ ĐỊA BÀN
(1.491 địa bàn có mặt ở cả hai vòng), rồi ước lượng cụm tối hậu trong tầng (tỉnh × thành thị/nông thôn); phần chồng lấn giữa
hai vòng vì vậy đi vào phương sai. Z: hằng số (Z0) hoặc hiệu ứng cố định tỉnh (Z1, xu hướng riêng từng tỉnh, gồm phục hồi sau
COVID-19 khác nhau giữa các tỉnh). Phương sai cú sốc 'dong', 'vung', HAC 50 km. Một tiến trình."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
V2 = os.path.join(UD, "..", "data", "v2")
d2, d4 = [pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")) for Y in ("2022", "2024")]
h2, h4 = [pd.read_csv(os.path.join(V2, f"ho_{Y}.csv")) for Y in ("2022", "2024")]
assert (d2.GID_2 == d4.GID_2).all()
keep = (d2.co_nhan.values == 1) & (d4.co_nhan.values == 1); dv = d2[keep].reset_index(drop=True); n = len(dv)
mp = -np.ones(len(d2), int); mp[np.where(keep)[0]] = np.arange(n)
dy = (d4.y - d2.y).values[keep]; dxh = (d4.xhat - d2.xhat).values[keep]
x2, x4 = d2.x_tilde.values[keep], d4.x_tilde.values[keep]; t2, t4 = np.nanmean(x2), np.nanmean(x4); dxt = (x4 - t4) - (x2 - t2)
W = W_knn(dv, 6); Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2))
y = dy - dy.mean(); xh = dxh - dxh.mean(); xt = dxt - dxt.mean()
tinh = pd.get_dummies(dv.tinh).values.astype(float)
out = dict(n=n, tuong_quan=dict(dy_dx=float(np.corrcoef(dy, dxt)[0, 1]), dxh_dx=float(np.corrcoef(dxh, dxt)[0, 1]), dy_dxh=float(np.corrcoef(dy, dxh)[0, 1])),
           sd=dict(dy=float(dy.std()), dxt=float(dxt.std()), dxh=float(dxh.std())))
RG = np.round(np.arange(-1, 1.5001, 0.02), 2); AG = np.round(np.arange(-10, 10.0001, 0.05), 2); Kh = nhan_bartlett(dv.cx.values, dv.cy.values, 50)
for zn, Z in (("Z0", np.ones((n, 1))), ("Z1", tinh)):
    Mz = chieu(Z, n); cols = [xh]
    for _ in range(3): cols.append(W @ cols[-1])
    H = Mz(np.column_stack(cols)); K = 4; WtH = W.T @ H; T = {}; st = {}
    for hh, xv, tm, sg in ((h4, x4, t4, 1.0), (h2, x2, t2, -1.0)):
        hh = hh.copy(); hh["don_vi"] = mp[hh.don_vi.values]; hh = hh[hh.don_vi >= 0]; dvi = hh.don_vi.values
        Nd = np.bincount(dvi, weights=hh.om.values, minlength=n); r = sg * hh.om.values * (hh.z.values - tm - (xv[dvi] - tm)) / Nd[dvi]
        Zr = np.column_stack([r[:, None] * H[dvi], r[:, None] * WtH[dvi]])
        for e, s_, z in zip(hh.ea.values, hh.tang.values, Zr):
            T[e] = T.get(e, 0) + z; st[e] = s_
    E = list(T); TT = np.array([T[e] for e in E]); SS = np.array([st[e] for e in E]); V = np.zeros((2 * K, 2 * K))
    for h in np.unique(SS):
        Th = TT[SS == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    Cs = dict(c0=H.T @ xt, c1=WtH.T @ xt, Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:])
    S = chuan_bi(W, y, xt, H, Mz, Cs, np.ones(n), Z.shape[1]); o = dict(so_dia_ban=len(E))
    for kv in ("dong", "vung", "hac50"):
        t0 = time.time(); A = AR(S, "hac" if kv == "hac50" else kv, Kh, Wnorm=Wn); q = A.duong_cong(RG, AG); q.pop("Tr"); q.pop("Ta")
        q["giay"] = round(time.time() - t0); o[kv] = q; print(zn, kv, json.dumps(q), flush=True)
    # T_id (chỉ phần điều tra)
    from scipy.optimize import minimize as mn
    Gr, Gs = S["G"][:, 0], S["G"][:, 1:]
    f = lambda b: float((Gr - Gs @ b) @ np.linalg.solve(b[0] ** 2 * Cs["Chh"] + b[0] * b[1] * Cs["Chw"] + b[1] ** 2 * Cs["Cww"], Gr - Gs @ b))
    b0 = np.linalg.lstsq(Gs, Gr, rcond=None)[0]; o["T_id"] = float(min(mn(f, b0, method="Nelder-Mead").fun, mn(f, [1.0, 1.0], method="Nelder-Mead").fun))
    out[zn] = o; json.dump(out, open(os.path.join(UD, "ket_qua_a25.json"), "w"), indent=1)
print(json.dumps(out["tuong_quan"]), "xong a25")
