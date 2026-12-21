# -*- coding: utf-8 -*-
"""a22 (chạy lại toàn bộ trên dữ liệu v2 (a20) với ba cách tính phương sai cú sốc (ud2.AR).
Nhóm cấu hình (tham số dòng lệnh chọn nhóm; mặc định tất cả):
  chinh  : cơ sở (không/có mật độ TĐT 2019), 'dong', 'vung', HAC 25/50/100 km; lưu đường cong và phần dư; LQ + QML
  vung   : độ vững (W 4/8/10 láng giềng, kề, nghịch đảo khoảng cách 50 km; K = 3, 5; NO2 mùa khô/mưa; NO2 cách gán cũ),
           không/có mật độ, 'dong' và HAC 50
  gio    : W xuôi gió, ngược gió, đối xứng (a24), không/có mật độ, 'dong' và HAC 50
  loai_tru: ánh sáng che nguồn điểm; công cụ ngoài (độ cao, độ gồ ghề + trễ W); gộp hai họ (J); độ nhạy Conley–Hansen–Rossi
  ht708  : cả 708 huyện, Ví dụ 2 + 3 (π_d theo thiết kế, φ chia chéo theo tỉnh)
Một tiến trình. Ra ket_qua_a22.json (tóm tắt) và ket_qua_a22_duong_cong.npz (đường cong, phần dư)."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ud_chung import *
from ud2 import AR, nhan_bartlett, chuan_bi
from scipy.stats import chi2 as c2d
import geopandas as gpd

V2 = os.path.join(UD, "..", "data", "v2"); F = os.path.join(UD, "ket_qua_a22.json"); FN = os.path.join(UD, "ket_qua_a22_duong_cong.npz")
# bản 2 (20/12 tối): ud2._min2 bản 2 (tối ưu kỹ). Kết quả bản 1 lưu ở ket_qua_a22_v1.json. Cấu hình độ vững chỉ tính phương sai cơ sở
# HAC 100 km; T̃_ρ(1) của bản 1 với HAC 50 km không bị ảnh hưởng (a30) và được dùng cho biểu đồ đặc tả.
KV_BS = ("hac100",)
NHOM = sys.argv[1:] or ["chinh", "vung", "gio", "loai_tru", "ht708", "gop"]
out = json.load(open(F)) if os.path.exists(F) else {}; cong = dict(np.load(FN)) if os.path.exists(FN) else {}
RG = np.round(np.arange(-1, 1.5001, 0.02), 2); AG = np.round(np.arange(-10, 10.0001, 0.05), 2)
GDF = gpd.read_file(os.path.join(V2, "don_vi.gpkg"))


def doc2(Y, tien_to=""):
    dv = pd.read_csv(os.path.join(V2, f"{tien_to}don_vi_{Y}.csv")); hh = pd.read_csv(os.path.join(V2, f"{tien_to}ho_{Y}.csv")); return dv, hh


def W_kd(dv, h=50.0):
    from scipy.spatial import cKDTree
    P = dv[["cx", "cy"]].values; T = cKDTree(P); pr = T.query_pairs(h, output_type="ndarray"); i, j = pr[:, 0], pr[:, 1]
    d = np.linalg.norm(P[i] - P[j], axis=1); n = len(P)
    M = sp.csr_matrix((np.r_[1 / d, 1 / d], (np.r_[i, j], np.r_[j, i])), shape=(n, n)); rs = np.asarray(M.sum(1)).ravel()
    iso = rs == 0
    if iso.any():   # đơn vị không có láng giềng trong 50 km: nối với láng giềng gần nhất
        _, nn = T.query(P[iso], k=2); M = M.tolil()
        for a, b in zip(np.where(iso)[0], nn[:, 1]): M[a, b] = 1.0
        M = M.tocsr(); rs = np.asarray(M.sum(1)).ravel()
    return sp.diags(1 / rs) @ M


def W_gio(Y, kieu, gid):
    z = np.load(os.path.join(V2, f"W_gio_{Y}.npz"), allow_pickle=True); pos = {k: i for i, k in enumerate(z["GID_2"])}
    idx = np.array([pos[k] for k in gid]); inv = -np.ones(len(z["GID_2"]), int); inv[idx] = np.arange(len(idx))
    I, J, f = inv[z["I"]], inv[z["J"]], z[kieu]; ok = (I >= 0) & (J >= 0); n = len(idx)
    M = sp.csr_matrix((f[ok], (I[ok], J[ok])), shape=(n, n)); rs = np.asarray(M.sum(1)).ravel(); assert (rs > 0).all()
    return sp.diags(1 / rs) @ M


def dung_W(dv, spec, Y):
    if spec.startswith("knn"): return W_knn(dv, int(spec[3:]))
    if spec == "ke":
        g = GDF.set_index("GID_2").loc[dv.GID_2].reset_index(); M = W_ke(g); rs = np.asarray(M.sum(1)).ravel()
        if (rs == 0).any():
            from scipy.spatial import cKDTree
            P = dv[["cx", "cy"]].values; _, nn = cKDTree(P).query(P, k=2); M = M.tolil()
            for a in np.where(rs == 0)[0]: M[a, nn[a, 1]] = 1.0
            M = M.tocsr(); rs = np.asarray(M.sum(1)).ravel()
        return sp.diags(1 / rs) @ M
    if spec == "kd50": return W_kd(dv, 50.0)
    if spec.startswith("gio_"): return W_gio(Y, spec[4:], dv.GID_2.values)
    raise ValueError(spec)


def cong_cu(W, cols, K, names):
    """ánh sáng ban đêm: K trễ (W^0..W^{K−1}); biến ngoài (độ cao, độ gồ ghề): hai trễ (W^0, W^1)."""
    H = []
    for v, nmc in zip(cols, names):
        h = np.where(np.isfinite(v), v, 0.0)
        for k in range(K if nmc.startswith("xhat") else 2): H.append(h); h = W @ h
    return np.column_stack(H)


def khoi_ht(W, H, phi, hh, n, pi_d, tam):
    """Ví dụ 2 + 3 với H cho trước: c = H'φ + Σ_lab H_d (x̃_d − φ_d)/π_d; Ω̂_a = phương sai chọn huyện + cụm tối hậu (trọng số 1/π_d)."""
    K = H.shape[1]; WtH = W.T @ H; dvi = hh.don_vi.values; Nd = np.bincount(dvi, weights=hh.om.values, minlength=n); lab = np.where(Nd > 0)[0]
    xt = np.zeros(n); xt[lab] = np.bincount(dvi, weights=hh.om.values * (hh.z.values - tam), minlength=n)[lab] / Nd[lab]
    p = pi_d[lab]; dlt = xt[lab] - phi[lab]
    c0 = H.T @ phi + H[lab].T @ (dlt / p); c1 = WtH.T @ phi + WtH[lab].T @ (dlt / p)
    A_ = np.column_stack([H[lab], WtH[lab]]) * dlt[:, None]; V = (A_ * ((1 - p) / p ** 2)[:, None]).T @ A_
    r = hh.om.values * (hh.z.values - tam - xt[dvi]) / Nd[dvi] / pi_d[dvi]
    Zr = np.column_stack([r[:, None] * H[dvi], r[:, None] * WtH[dvi]])
    ea = pd.factorize(hh.ea)[0]; T = np.zeros((ea.max() + 1, 2 * K)); np.add.at(T, ea, Zr)
    st = pd.Series(hh.tang.values).groupby(ea).first().values
    for h in np.unique(st):
        Th = T[st == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    return dict(c0=c0, c1=c1, Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:])


def khoi_dieu_tra(W, H, xt, hh, n, tam):
    """như tong_hop: c0 = H'x̃, c1 = (W'H)'x̃, Ω̂_a cụm tối hậu (H đã chiếu M_Z)."""
    K = H.shape[1]; WtH = W.T @ H; dvi = hh.don_vi.values; Nd = np.bincount(dvi, weights=hh.om.values, minlength=n)
    r = hh.om.values * (hh.z.values - tam - xt[dvi]) / Nd[dvi]
    Zr = np.column_stack([r[:, None] * H[dvi], r[:, None] * WtH[dvi]])
    ea = pd.factorize(hh.ea)[0]; T = np.zeros((ea.max() + 1, 2 * K)); np.add.at(T, ea, Zr)
    st = pd.Series(hh.tang.values).groupby(ea).first().values; V = np.zeros((2 * K, 2 * K))
    for h in np.unique(st):
        Th = T[st == h]; m = len(Th)
        if m < 2: continue
        C = Th - Th.mean(0); V += m / (m - 1) * C.T @ C
    return dict(c0=H.T @ xt, c1=WtH.T @ xt, Chh=V[:K, :K], Chw=V[:K, K:] + V[K:, :K], Cww=V[K:, K:])


def lq_qml(W, y, xt, H, Mz, Cs, Z):
    """LQ_vung (tuyến tính vững phương sai thay đổi + hai mô-men bậc hai, Lin–Lee 2010) và QML, như a10."""
    n = len(y); Wd = W.toarray(); Wy = Wd @ y; Wxt = Wd @ xt; W2 = Wd @ Wd; Ps = [Wd, W2 - np.diag(np.diag(W2))]
    Pss = [[Pi * (Pj + Pj.T) for Pj in Ps] for Pi in Ps]; Cd = lambda b, t: b * b * Cs["Chh"] + b * t * Cs["Chw"] + t * t * Cs["Cww"]

    def AR_(r, b, t):
        u = Mz(y - r * Wy - b * xt - t * Wxt); g = H.T @ u; V = (H * (u ** 2)[:, None]).T @ H
        v = g @ np.linalg.solve(V + Cd(b, t), g); u2 = u ** 2; g2 = np.array([u @ P @ u for P in Ps])
        V2 = np.array([[u2 @ Pss[i][j] @ u2 for j in range(2)] for i in range(2)]); return float(v + g2 @ np.linalg.solve(V2, g2))

    def prof(f, x0s):
        best = min((f(z), z) for z in x0s); return min(best[0], minimize(f, best[1], method="Nelder-Mead").fun)
    BT = [np.array([b, t]) for b in np.linspace(-0.5, 1.5, 9) for t in np.linspace(-1.5, 1.5, 9)]
    RGq = np.round(np.arange(-1, 1.5001, 0.02), 2); mm = H.shape[1] + 2
    Tr = np.array([prof(lambda z: AR_(r, z[0], z[1]), BT) for r in RGq]); acc = Tr <= c2d.ppf(.95, mm - 2)
    o = dict(m=mm, J=float(Tr.min()), pJ=float(c2d.sf(Tr.min(), mm - 3)), tr1=float(Tr[RGq == 1.0][0]),
             cs_rho=[float(RGq[acc].min()), float(RGq[acc].max())] if acc.any() else None)
    lam = np.linalg.eigvals(Wd).real; X = np.column_stack([np.ones(n), xt, Wxt, Z[:, 1:]])

    def pl(r):
        ys = y - r * Wy; b = np.linalg.lstsq(X, ys, rcond=None)[0]; u = ys - X @ b
        return -n / 2 * np.log(u @ u / n) + float(np.sum(np.log(np.abs(1 - r * lam)))), b
    RQ = np.linspace(max(1 / lam.min() + 1e-3, -0.99), 1 - 1e-3, 1201); L = np.array([pl(r)[0] for r in RQ]); j = int(np.argmax(L)); b = pl(RQ[j])[1]
    a = RQ[L >= L[j] - c2d.ppf(.95, 1) / 2]
    q = dict(rho=float(RQ[j]), beta=float(b[1]), theta=float(b[2]), ati=float((b[1] + b[2]) / (1 - RQ[j])), cs_rho=[float(a.min()), float(a.max())])
    return o, q


KH = {}; TV = {}


def chay(nm, Y, W_spec="knn6", K=4, mat_do=False, ycol="y", xcols=("xhat",), kieu=("dong", "hac50", "hac100"), gamma=0.0, ht=False,
         luu=False, lq=False, tien_to="", z_them=None, bo_dieu_tra=False, cbar_nhan=1.0, them_cot=None, tra_ve=False):
    """21/12 đêm: z_them(dv, Wd) → các cột kiểm soát thêm vào Z; bo_dieu_tra: Ω̂_a = 0;
    cbar_nhan: nhân chặn trên C̄; them_cot(dv) thêm cột (biến đổi ánh sáng); tra_ve: trả về (dv, W, y, xchk, H, Mz, Cs, Z, S)."""
    if nm in out and not luu:
        kieu = tuple(k for k in kieu if k not in out[nm])
        if not kieu: print("da co", nm, flush=True); return
        lq = False; print("bo sung", nm, kieu, flush=True)
    t0 = time.time(); dv0, hh0 = doc2(Y, tien_to)
    if them_cot is not None: dv0 = them_cot(dv0)
    keep = np.ones(len(dv0), bool) if ht else (dv0.co_nhan.values == 1)
    dv = dv0[keep].reset_index(drop=True); n = len(dv); mp = -np.ones(len(dv0), int); mp[np.where(keep)[0]] = np.arange(n)
    hh = hh0.copy(); hh["don_vi"] = mp[hh.don_vi.values]; assert (hh.don_vi >= 0).all()
    W = dung_W(dv, W_spec, Y); Wd = W.toarray(); Wn = float(np.linalg.norm(Wd, 2))
    lab = dv.co_nhan.values == 1; tam = dv.x_tilde[lab].mean()
    y = dv[ycol].values - dv[ycol].mean()
    xs = [(dv[c].values - np.nanmean(dv[c].values)) / (1.0 if c.startswith("xhat") else np.nanstd(dv[c].values)) for c in xcols]
    if gamma: y = y - gamma * (dv.xhat.values - dv.xhat.mean())
    Z = np.ones((n, 1))
    if mat_do: z = dv.mat_do.values - dv.mat_do.mean(); Z = np.column_stack([np.ones(n), z, Wd @ z])
    if z_them is not None: Z = np.column_stack([Z, z_them(dv, Wd)])
    Mz = chieu(Z, n); H = Mz(cong_cu(W, xs, K, xcols))
    if not ht:
        xt = dv.x_tilde.values - tam; Cs = khoi_dieu_tra(W, H, xt, hh, n, tam); w = np.ones(n); xchk = xt
    else:   # Ví dụ 2 + 3: φ chia chéo theo tỉnh (5 nhóm), hiệu chỉnh Horvitz–Thompson với π_d
        pi = dv.pi_d.values; rng = np.random.default_rng(708); tinh = dv.tinh.values; ut = np.unique(tinh); fold = dict(zip(ut, rng.integers(0, 5, len(ut))))
        fo = np.array([fold[t] for t in tinh]); xh0 = dv.xhat.values; xt_full = dv.x_tilde.values - tam; phi = np.zeros(n)
        for k in range(5):
            tr = lab & (fo != k); X = np.column_stack([np.ones(tr.sum()), xh0[tr]]); ww = 1 / pi[tr]
            al = np.linalg.solve(X.T @ (X * ww[:, None]), X.T @ (ww * xt_full[tr])); phi[fo == k] = al[0] + al[1] * xh0[fo == k]
        Cs = khoi_ht(W, H, phi, hh, n, pi, tam); xchk = np.where(lab, xt_full, phi); w = np.where(lab, 1 / pi, 0.0)
        o_ht = dict(pi_min_nhan=float(pi[lab].min()), so_khong_nhan=int((~lab).sum()))
    if bo_dieu_tra: Cs = dict(Cs, Chh=0 * Cs["Chh"], Chw=0 * Cs["Chw"], Cww=0 * Cs["Cww"])
    S = chuan_bi(W, y, xchk, H, Mz, Cs, w, Z.shape[1]); o = out.get(nm, {}) if not luu else {}; o.update(n=n, K=H.shape[1], W=W_spec, mat_do=mat_do, y=ycol, x=list(xcols), gamma=gamma)
    if ht: o.update(o_ht)
    for kv in kieu:
        h = int(kv[3:]) if kv.startswith("hac") else None
        if h and (Y, W_spec, h, ht, tien_to) not in KH: KH[(Y, W_spec, h, ht, tien_to)] = nhan_bartlett(dv.cx.values, dv.cy.values, h)
        A = AR(S, kv[:3] if h else kv, KH.get((Y, W_spec, h, ht, tien_to)), Wnorm=Wn); A.cbar *= cbar_nhan; q = A.duong_cong(RG, AG)
        Tr, Ta = q.pop("Tr"), q.pop("Ta"); o[kv] = q
        # 21/12 (λ_max(K_h) và T_∞ của Mệnh đề 2(ii)
        G_ = A.G; g0_ = lambda ph: -(np.cos(ph)[:, None] * G_[None, :, 1] + np.sin(ph)[:, None] * G_[None, :, 2])
        q["lamK"] = float(A.lamK); q["T_inf"] = float(A._ray(lambda ph: A._quad_a(g0_(ph), np.cos(ph), np.sin(ph))))
        if luu:
            cong[f"{nm}|{kv}|Tr"] = np.array(Tr); cong[f"{nm}|{kv}|Ta"] = np.array(Ta)
            r0 = q["rho_J"]; _, (b0, t0_) = A.T_rho(r0); p = np.array([1, -r0, -b0, -t0_]); cong[f"{nm}|{kv}|u"] = S["U"] @ p
            o[kv]["delta_J"] = [r0, float(b0), float(t0_)]; o[kv]["chan_hieu_luc_J"] = bool(A.chan_rang_buoc(p))
        print(nm, kv, json.dumps(q), flush=True)
    if lq and not ht: o["LQ_vung"], o["qml"] = lq_qml(W, y, xchk, H, Mz, Cs, Z); print(nm, "lq/qml", json.dumps(o["LQ_vung"]), json.dumps(o["qml"]), flush=True)
    o["giay"] = round(time.time() - t0); out[nm] = o
    if tra_ve: TV[nm] = (dv, W, y, xchk, H, Mz, Cs, Z, S)
    json.dump(out, open(F, "w"), indent=1)
    if luu: np.savez_compressed(FN, **cong); np.save(os.path.join(UD, f"ket_qua_a22_{nm}_gid.npy"), dv.GID_2.values.astype(str))


TAT = ("dong", "vung", "hac25", "hac50", "hac100")
for Y in ("2022", "2024"):
    if "chinh" in NHOM:
        chay(f"{Y}_co_ban", Y, kieu=TAT, luu=True, lq=True); chay(f"{Y}_mat_do", Y, mat_do=True, kieu=TAT, luu=True, lq=True)
    if "gio" in NHOM:
        for wk in ("xuoi", "nguoc", "doi_xung"):
            for md in (False, True): chay(f"{Y}_gio_{wk}{'_md' if md else ''}", Y, W_spec="gio_" + wk, mat_do=md, luu=True, kieu=("hac50", "hac100"))
    if "loai_tru" in NHOM:
        for md in (False, True):
            s = "_md" if md else ""
            chay(f"{Y}_che{s}", Y, xcols=("xhat_che",), mat_do=md, kieu=KV_BS)
            chay(f"{Y}_ngoai{s}", Y, xcols=("do_cao", "go_ghe"), mat_do=md, kieu=KV_BS)
            chay(f"{Y}_hai_ho{s}", Y, xcols=("xhat", "do_cao", "go_ghe"), mat_do=md, kieu=KV_BS)
            if not md:
                for gm in (-0.05, 0.05, 0.1, 0.15): chay(f"{Y}_chr{gm:+.2f}{s}", Y, gamma=gm, mat_do=md, kieu=("hac50", "hac100"))
    if "vung" in NHOM:
        for md in (False, True):
            s = "_md" if md else ""
            for ws in ("knn4", "knn8", "knn10", "ke", "kd50"): chay(f"{Y}_{ws}{s}", Y, W_spec=ws, mat_do=md, kieu=KV_BS)
            for K in (3, 5): chay(f"{Y}_K{K}{s}", Y, K=K, mat_do=md, kieu=KV_BS)
            # 21/12: khi phép đo cơ sở là cấp 2 (a35), chuỗi theo diện tích cấp 3 (y_L3) vào nhóm độ vững
            yc_bs = ("y_kho", "y_mua", "y_cu") + (("y_L3",) if "y_L3" in doc2(Y)[0].columns else ())
            for yc in yc_bs: chay(f"{Y}_{yc}{s}", Y, ycol=yc, mat_do=md, kieu=KV_BS)
    if "diem_gay" in NHOM:   # điểm gãy của điều kiện loại trừ
        for gm in np.round(np.arange(-0.2, 0.2001, 0.01), 2):
            if abs(gm) < 1e-9: continue
            chay(f"{Y}_dg{gm:+.2f}", Y, gamma=float(gm), kieu=("hac50", "hac100"))
    if "gop" in NHOM:        # đơn vị gộp
        for md in (False, True): chay(f"{Y}_gop{'_md' if md else ''}", Y, mat_do=md, tien_to="gop_", kieu=KV_BS, lq=not md)
    if "ht708" in NHOM:
        for md in (False, True): chay(f"{Y}_ht708{'_md' if md else ''}", Y, ht=True, mat_do=md, kieu=KV_BS)
print("xong a22")
