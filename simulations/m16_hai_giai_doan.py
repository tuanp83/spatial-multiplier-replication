# -*- coding: utf-8 -*-
"""quy tắc cỡ mẫu hai giai đoạn. Mẫu thử 30 nhãn → T_id → n_L theo (a) quy tắc điểm
12,65·30/(T_id − K + 2) và (b) quy tắc cận dưới: μ²_L là cận dưới tin cậy 90% của tham số phi tâm, nghiệm của
P{χ²_{K−2}(μ²) ≥ T_id} = 0,10, n_L = 12,65·30/μ²_L. n_L bị chặn trong [30, n_max]. Mẫu cuối = mẫu thử + phần bổ sung
ngẫu nhiên đơn giản. Báo cáo: phân phối n_L, kích thước T̃_ρ(ρ), T̃_ATI(ATI) (c_{K−1}) trên mẫu cuối, tỷ lệ T_id > c đạt được.
Thêm: NO_x, 200 mẫu thử 30 nhãn, n_L theo hai quy tắc. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from scipy.optimize import brentq
from thiet_ke_mc import DESIGNS
R = int(sys.argv[1]) if len(sys.argv) > 1 else 500; P0 = 30
def mu_lb(T, df=K - 2, q=0.10):
    if chi2.sf(T, df) >= q: return 0.0
    return brentq(lambda m: ncx2.sf(T, df, m) - q, 1e-8, 1e4)
def rules(T, nmax):
    pt = 12.65 * P0 / max(T - (K - 2), 1e-9); m = mu_lb(T); lb = 12.65 * P0 / m if m > 0 else np.inf
    return int(np.clip(np.ceil(pt), P0, nmax)), int(np.clip(np.ceil(lb), P0, nmax)) if np.isfinite(lb) else nmax
out = {}
for i, nm in enumerate(["base_audit", "vn_base"]):
    g, psi, kap, rho, beta, theta, _, phn, eps = DESIGNS[nm]; G, Wn = G_of(g); n = G.n; nmax = 400 if g == "L50" else 300
    rng = np.random.default_rng(16000 + i); ati = (beta + theta) / (1 - rho); rec = {k: [] for k in ("npt", "nlb", "rp", "ap", "ip", "rl", "al", "il")}; t0 = time.time()
    for _ in range(R):
        x, y, xh, lab = draw(G, psi, kap, rho, beta, theta, P0, rng, phn, eps)
        S = build(G, y, xh, x, lab); d, _ = estimate(S); T = tid(S, d); npt, nlb = rules(T, nmax); rec["npt"].append(npt); rec["nlb"].append(nlb)
        rest = np.setdiff1d(np.arange(n), lab)
        for nf, kr, ka, ki in ((npt, "rp", "ap", "ip"), (nlb, "rl", "al", "il")):
            L = np.r_[lab, rng.choice(rest, nf - P0, replace=False)] if nf > P0 else lab
            S2 = build(G, y, xh, x, L); d2, _ = estimate(S2); cb = cap(S2, Wn)
            sc = (max(abs(d2[0]), .5), max(abs(d2[1]), .5), max(abs(d2[2]), .5))
            rec[kr].append(T_rho_h(S2, rho, d2, (sc[1], sc[2]), cb) > C2); rec[ka].append(T_ati_h(S2, ati, d2, (sc[0], sc[1]), cb) > C1)
            rec[ki].append(tid(S2, d2) > C2)
    o = dict(R=R, nmax=nmax, n_diem_tv=float(np.median(rec["npt"])), n_diem_tq=np.percentile(rec["npt"], [25, 75]).tolist(),
             n_cd_tv=float(np.median(rec["nlb"])), n_cd_tq=np.percentile(rec["nlb"], [25, 75]).tolist(),
             kt_rho_diem=float(np.mean(rec["rp"])), kt_ati_diem=float(np.mean(rec["ap"])), dat_tid_diem=float(np.mean(rec["ip"])),
             kt_rho_cd=float(np.mean(rec["rl"])), kt_ati_cd=float(np.mean(rec["al"])), dat_tid_cd=float(np.mean(rec["il"])), giay=round(time.time() - t0))
    out[nm] = o; print(nm, json.dumps(o), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m16_hai_giai_doan.json"), "w"), indent=1)
# NO_x
V = vn_data(); G, n, x, tr, rest = V["G"], V["n"], V["x"], V["tr"], V["rest"]; W = G.W
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values; dmn = lambda v: v - v.mean()
y = dmn(np.log(E + 0.01 * np.median(E[E > 0]))); xh = dmn(V["pred"]["GHSL"]); xc = dmn(x)
rng = np.random.default_rng(20261218); T = []
for _ in range(200):
    L = rng.choice(rest, P0, replace=False); S = build_tr(G, y, xh, xc, tr, rest, L); d, _ = estimate(S); T.append(tid(S, d))
T = np.array(T); NP = np.array([rules(t, 10 ** 6)[0] for t in T]); NL = np.array([rules(t, 10 ** 6)[1] for t in T])
out["NOx"] = dict(n_diem_tv=float(np.median(NP)), n_diem_tq=np.percentile(NP, [25, 75]).tolist(), n_cd_tv=float(np.median(NL)),
                  n_cd_tq=np.percentile(NL, [25, 75]).tolist(), ty_le_cd_vo_han=float(np.mean(NL >= 10 ** 6)), mu_lb_tv=float(np.median([mu_lb(t) for t in T])))
print("NOx", json.dumps(out["NOx"]), flush=True); json.dump(out, open(os.path.join(HERE, "ket_qua", "m16_hai_giai_doan.json"), "w"), indent=1); print("xong")
