# -*- coding: utf-8 -*-
"""a43b (21/12 tối, kiểm tra vòng lập luận theo người soát): LFUR/LFST của MW (2024), như a43, trên phần dư tại ước lượng QML
u_QML = y − ρ̂Wy − β̂x̃ − θ̂Wx̃ (trừ trung bình), W sáu láng giềng cơ sở, đặc tả cơ sở (không mật độ). Một tiến trình."""
import os, sys, json, numpy as np, pandas as pd
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[k] = "1"
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
src = open(os.path.join(UD, "a43_mw_lfur_lfst.py"), encoding="utf-8").read(); exec(compile(src[:src.index("out = {}")], "a43", "exec"))
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
R = json.load(open(os.path.join(UD, "ket_qua_a22.json"))); out = {}
for Y in ("2022", "2024"):
    dv0, _ = A.doc2(Y); dv = dv0[dv0.co_nhan == 1].reset_index(drop=True); W = A.dung_W(dv, "knn6", Y)
    q = R[f"{Y}_co_ban"]["qml"]; y, x = dv.y.values, dv.x_tilde.values
    u = y - q["rho"] * (W @ y) - q["beta"] * x - q["theta"] * (W @ x); u = u - u.mean()
    D, SL = chuan_bi(dv[["cx", "cy"]].values); rng = np.random.default_rng(2024)
    out[Y] = dict(LFUR=lfur(u, D, SL, rng), LFST=lfst(u, D, SL, rng), rho_qml=q["rho"])
    print(Y, json.dumps(out[Y]), flush=True)
json.dump(out, open(os.path.join(UD, "ket_qua_a43b.json"), "w"), indent=1); print("xong a43b")
