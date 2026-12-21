# -*- coding: utf-8 -*-
"""T_id và T_id* trên ví dụ NO_x (c = 1%), 200 mẫu kiểm tra cho mỗi n_L, cùng cách chọn mẫu như m18. Một tiến trình."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
src = open(os.path.join(HERE, "m17_tid_sao.py"), encoding="utf-8").read().split("out = {}")[0]
ns = {"__file__": os.path.join(HERE, "m17_tid_sao.py"), "__name__": "m17_def"}; exec(compile(src.replace("R = int(sys.argv[1]) if len(sys.argv) > 1 else 200", "R = 0"), "m17_def", "exec"), ns)
sigma_soc, tid_star = ns["sigma_soc"], ns["tid_star"]
V = vn_data(); G, n, x, tr, rest = V["G"], V["n"], V["x"], V["tr"], V["rest"]; dm = lambda v: v - v.mean()
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
y = dm(np.log(E + 0.01 * np.median(E[E > 0]))); xh = dm(V["pred"]["GHSL"]); xc = dm(x); Ss = sigma_soc(G, y, xh)
out = {}; rng = np.random.default_rng(20261220)
for nl in (30, 60, 120):
    a, b_ = [], []; t0 = time.time()
    for _ in range(200):
        L = rng.choice(rest, nl, replace=False); S = build_tr(G, y, xh, xc, tr, rest, L); d, _ = estimate(S)
        a.append(tid(S, d)); b_.append(tid_star(S, Ss))
    out[f"nl{nl}"] = dict(tid_vuot=float(np.mean(np.array(a) > C2)), tid_sao_vuot=float(np.mean(np.array(b_) > C2)),
                          tid_tv=float(np.median(a)), tid_sao_tv=float(np.median(b_)), giay=round(time.time() - t0))
    print(nl, json.dumps(out[f"nl{nl}"]), flush=True)
json.dump(out, open(os.path.join(HERE, "ket_qua", "m20_tid_sao_nox.json"), "w"), indent=1); print("xong")
