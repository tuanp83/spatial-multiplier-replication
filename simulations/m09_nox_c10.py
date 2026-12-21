# -*- coding: utf-8 -*-
"""Bài này, độ nhạy NO_x theo hằng số trong log: c = 10% trung vị (A1 bị bác bỏ ở mức 5% với c này).
Cùng thủ tục m04 (A) và m08 (B), một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
V = vn_data(); G, Wn, n, x, tr, rest = V["G"], V["Wn"], V["n"], V["x"], V["tr"], V["rest"]; W = G.W; dm = lambda v: v - v.mean()
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
y = dm(np.log(E + 0.10 * np.median(E[E > 0]))); xh = dm(V["pred"]["GHSL"]); xc = dm(x)
AG = np.round(np.arange(-10, 10.001, 0.25), 2); out = {}
rng = np.random.default_rng(20261218)
for nl in (30, 60, 120):
    r = dict(tid=[], tr1=[], R=[]); t0 = time.time()
    for _ in range(200):
        L = rng.choice(rest, nl, replace=False); S = build_tr(G, y, xh, xc, tr, rest, L); d, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        r["tid"].append(tid(S, d)); r["tr1"].append(T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb))
    t = np.array(r["tid"]); t1 = np.array(r["tr1"])
    out[f"nl{nl}"] = dict(tid_trung_vi=float(np.median(t)), tid_vuot=float(np.mean(t > C2)), tr1_trung_vi=float(np.median(t1)),
                          bac_bo_rho1=float(np.mean(t1 > C1)), giay=round(time.time() - t0))
    print(nl, json.dumps(out[f"nl{nl}"]), flush=True)
S = build_tr(G, y, xh, xc, tr, rest, rest.copy()); d, _ = estimate(S); cb = cap(S, Wn)
sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
Ta = np.array([T_ati_h(S, a0, d, (sc[0], sc[1]), cb) for a0 in AG])
out["day_du"] = dict(delta=d.tolist(), tid=float(tid(S, d)), tr1=float(T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb)), hinh_dang_ati=hinh_dang(Ta <= C1))
print("day du", json.dumps(out["day_du"]), flush=True)
# mẫu thử 30 nhãn với dự báo CAMS trên y bán tổng hợp (ρ,β,θ) = (0,4;1;0,5), cùng cách sinh như m04 (B)
xcm = V["pred"]["CAMS"]; rng = np.random.default_rng(20261220); st = []; tl = []
for _ in range(200):
    yy = G.solve(0.4, 1.0 * x + 0.5 * (W @ x) + rng.standard_normal(n))
    L = rng.choice(rest, 30, replace=False); S = build_tr(G, yy, xcm, x, tr, rest, L); d, _ = estimate(S)
    t = tid(S, d); tl.append(t); st.append(max((t - (K - 2)) / 30, 1e-9))
st = np.array(st); tl = np.array(tl)
out["CAMS_mau_thu"] = dict(do_manh_trung_vi=float(np.median(st)), ty_le_tid_duoi_2=float(np.mean(tl <= K - 2)),
                           nl_can_80_trung_vi=float(np.median(9.63 / st)), nl_can_80_tu_phan_vi=[float(np.percentile(9.63 / st, 25)), float(np.percentile(9.63 / st, 75))])
print("CAMS mau thu", json.dumps(out["CAMS_mau_thu"]), flush=True)
json.dump(out, open(os.path.join(HERE, "ket_qua", "m09_nox_c10.json"), "w"), indent=1); print("xong")
