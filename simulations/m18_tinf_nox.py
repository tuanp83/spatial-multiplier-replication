# -*- coding: utf-8 -*-
"""Bài này, Mệnh đề 3(iii)-(iv) và T_inf và kiểm định quá định danh J = min_δ T̃ (χ²_{K−3}); T_inf = min_{|w|=1} (G_s w)' Ω_a(w)^{-1} (G_s w) trên ví dụ NO_x (c = 1%),
200 mẫu kiểm tra cho mỗi n_L, cùng cách chọn mẫu như m04. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
V = vn_data(); G, n, x, tr, rest = V["G"], V["n"], V["x"], V["tr"], V["rest"]; dm = lambda v: v - v.mean()
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
y = dm(np.log(E + 0.01 * np.median(E[E > 0]))); xh = dm(V["pred"]["GHSL"]); xc = dm(x)
ang = np.linspace(0, np.pi, 3601); Wv = np.column_stack([np.cos(ang), np.sin(ang)])


def tinf(S):
    Gs = S["G"][:, 1:]; g = Wv @ Gs.T
    Om = (Wv[:, 0] ** 2)[:, None, None] * S["Chh"] + (Wv[:, 0] * Wv[:, 1])[:, None, None] * S["Chw"] + (Wv[:, 1] ** 2)[:, None, None] * S["Cww"]
    return float(np.min(np.einsum("nk,nk->n", g, np.linalg.solve(Om, g[..., None])[..., 0])))


out = {}; rng = np.random.default_rng(20261219)
for nl in (30, 60, 120):
    t0 = time.time(); v = []
    for _ in range(200):
        L = rng.choice(rest, nl, replace=False); v.append(tinf(build_tr(G, y, xh, xc, tr, rest, L)))
    v = np.array(v)
    out[f"nl{nl}"] = dict(trung_vi=float(np.median(v)), min=float(v.min()), ty_le_vuot_C1=float(np.mean(v > C1)), giay=round(time.time() - t0))
    print(nl, json.dumps(out[f"nl{nl}"]), flush=True)
from scipy.stats import chi2 as _c2
CJ = _c2.ppf(.95, K - 3); RG = np.linspace(-3, 3, 121)
def Jstat(S):
    d, _ = estimate(S); cb = cap(S, Wn); sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
    return float(min(T_rho_h(S, r0, d, (sc[1], sc[2]), cb) for r0 in np.r_[RG, d[0]]))
Wn = V["Wn"]
for cc in (0.01, 0.10):
    yy = dm(np.log(E + cc * np.median(E[E > 0]))); rng = np.random.default_rng(20261221); t0 = time.time(); v = []
    for _ in range(200):
        L = rng.choice(rest, 120, replace=False); v.append(Jstat(build_tr(G, yy, xh, xc, tr, rest, L)))
    v = np.array(v); jd = Jstat(build_tr(G, yy, xh, xc, tr, rest, rest.copy()))
    out[f"J_c{cc}"] = dict(nl120_trung_vi=float(np.median(v)), nl120_ty_le_bac_bo=float(np.mean(v > CJ)), day_du=jd, CJ=float(CJ), giay=round(time.time() - t0))
    print("J", cc, json.dumps(out[f"J_c{cc}"]), flush=True)
json.dump(out, open(os.path.join(HERE, "ket_qua", "m18_tinf_nox.json"), "w"), indent=1); print("xong")
