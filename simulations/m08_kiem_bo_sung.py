# -*- coding: utf-8 -*-
"""Bài này, kiểm tra bổ sung (chạy sau m07, một tiến trình, BLAS một luồng).
(A) Tái tạo đúng các mẫu của m02 (cùng hạt giống): T_id; CS_ρ bác bỏ hai đầu lưới ±3, ±10, ±30; khoảng Wald của ATI:
    tỷ lệ |ρ̂| ≥ 1 (không có khoảng), mức phủ có điều kiện |ρ̂| < 1, độ rộng trung vị của các khoảng hữu hạn.
(B) NO_x: tái tạo các mẫu kiểm tra của m04 (cùng hạt giống) với n_L ∈ {30, 60, 120}: CS_ρ bác bỏ ±3, ±10, ±30;
    và trường hợp mọi đơn vị có nhãn (L = toàn bộ 528 đơn vị ngoài mẫu huấn luyện): T_id, T̃_ρ(1), CS_ρ trên lưới, hình dạng CS_ATI."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from thiet_ke_mc import DESIGNS
OUT = os.path.join(HERE, "ket_qua", "m08_kiem_bo_sung.json"); out = {}
names = ["base_fixedpi", "base_audit", "smooth_k9_audit", "vn_base", "nonid_audit"]; A = {}
for i, nm in enumerate(names):
    g, psi, kap, rho, beta, theta, nl, phn, eps = DESIGNS[nm]
    if skip_map(g, nm): continue
    G, Wn = G_of(g); rng = np.random.default_rng(7000 + i)
    ati = (beta + theta) / (1 - rho); r = dict(tid=[], b3=[], b10=[], b30=[], rout=[], wc=[], wl=[]); t0 = time.time()
    for _ in range(200):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, nl, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, P = estimate(S); s2 = sigma2_U(S, d); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        f = lambda r0: T_rho_h(S, r0, d, (sc[1], sc[2]), cb) > C2
        r["tid"].append(tid(S, d))
        for L_, k in ((3, "b3"), (10, "b10"), (30, "b30")):
            r[k].append(bool(f(-L_) and f(L_)))
        if abs(d[0]) < 1:
            V = P @ omega(S, d[1], d[2], s2) @ P.T; gr = np.array([(d[1] + d[2]) / (1 - d[0]) ** 2, 1 / (1 - d[0]), 1 / (1 - d[0])])
            se = float(np.sqrt(gr @ V @ gr)); ah = (d[1] + d[2]) / (1 - d[0])
            r["rout"].append(False); r["wc"].append(bool(abs(ah - ati) <= 1.96 * se)); r["wl"].append(2 * 1.96 * se)
        else:
            r["rout"].append(True)
    tids = np.array(r["tid"])
    A[nm] = dict(tid_vuot=float(np.mean(tids > C2)), bac_bo_pm3=float(np.mean(r["b3"])), bac_bo_pm10=float(np.mean(r["b10"])),
                 bac_bo_pm30=float(np.mean(r["b30"])), wald_khong_co=float(np.mean(r["rout"])),
                 wald_phu_co_dk=float(np.mean(r["wc"])) if r["wc"] else None,
                 wald_rong_trung_vi_huu_han=float(np.median(r["wl"])) if r["wl"] else None, giay=round(time.time() - t0))
    print(nm, json.dumps(A[nm]), flush=True)
out["m02_lap_lai"] = A; json.dump(out, open(OUT, "w"), indent=1)
if not HAS_MAP:
    print("part (B) needs the district-map inputs; stopping after part (A)"); sys.exit(0)

# (B) NO_x
V = vn_data(); G, Wn, n, x, tr, rest = V["G"], V["Wn"], V["n"], V["x"], V["tr"], V["rest"]; W = G.W; dm = lambda v: v - v.mean()
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
y = dm(np.log(E + 0.01 * np.median(E[E > 0]))); xh = dm(V["pred"]["GHSL"]); xc = dm(x)
AG = np.round(np.arange(-10, 10.001, 0.25), 2); RG = np.round(np.arange(-3, 3.001, 0.1), 2)
rng = np.random.default_rng(20261218); B = {}
for nl in (30, 60, 120):
    r = dict(b3=[], b10=[], b30=[]); t0 = time.time()
    for _ in range(200):
        L = rng.choice(rest, nl, replace=False); S = build_tr(G, y, xh, xc, tr, rest, L); d, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        f = lambda r0: T_rho_h(S, r0, d, (sc[1], sc[2]), cb) > C2
        for L_, k in ((3, "b3"), (10, "b10"), (30, "b30")):
            r[k].append(bool(f(-L_) and f(L_)))
        if nl == 30 or nl == 60 or nl == 120:
            pass
    B[f"nl{nl}"] = {k: float(np.mean(v)) for k, v in r.items()}; B[f"nl{nl}"]["giay"] = round(time.time() - t0)
    print("NOx", nl, json.dumps(B[f"nl{nl}"]), flush=True)
S = build_tr(G, y, xh, xc, tr, rest, rest.copy()); d, _ = estimate(S); cb = cap(S, Wn)
sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
Tr = np.array([T_rho_h(S, r0, d, (sc[1], sc[2]), cb) for r0 in RG]); Ta = np.array([T_ati_h(S, a0, d, (sc[0], sc[1]), cb) for a0 in AG])
acc = Tr <= C2
B["day_du"] = dict(delta=d.tolist(), tid=float(tid(S, d)), tr1=float(T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb)),
                   cs_rho_tren_luoi=[float(RG[acc].min()), float(RG[acc].max())] if acc.any() else None, cs_rho_so_diem=int(acc.sum()),
                   cs_rho_bac_bo_pm10=bool(T_rho_h(S, -10, d, (sc[1], sc[2]), cb) > C2 and T_rho_h(S, 10, d, (sc[1], sc[2]), cb) > C2),
                   hinh_dang_ati=hinh_dang(Ta <= C1), tr1_min_tren_luoi_ati=float(Ta.min()))
print("NOx day du", json.dumps(B["day_du"]), flush=True)
out["NOx"] = B; json.dump(out, open(OUT, "w"), indent=1)
print("xong")
