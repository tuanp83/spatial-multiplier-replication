# a38 (21/12): mô tả, không quyết định gì. Biến đồ phần dư tại cực tiểu J (HAC 50, như a23) với chuỗi cấp 2, so với cấp 3 (lưu trữ).
import os, json, numpy as np, pandas as pd
from scipy.optimize import least_squares
UD = os.path.dirname(os.path.abspath(__file__)); V2 = os.path.join(UD, "..", "data", "v2"); out = {}
for nhan, npz in (("L2", "ket_qua_a22_duong_cong.npz"),):   # 21/12 sau a39: chuỗi cấp 3 lưu trữ có số huyện cũ, bỏ
    cg = np.load(os.path.join(UD, npz))
    for Y in ("2022", "2024"):
        dv = pd.read_csv(os.path.join(V2, f"don_vi_{Y}.csv")); dv = dv[dv.co_nhan == 1].reset_index(drop=True); n = len(dv)
        u = cg[f"{Y}_co_ban|hac50|u"]; P = dv[["cx", "cy"]].values; D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); iu = np.triu_indices(n, 1)
        bins = np.arange(0, 301, 15); db = D[iu]; gb = 0.5 * (u[iu[0]] - u[iu[1]]) ** 2; mids, gam = [], []
        for a, b in zip(bins[:-1], bins[1:]):
            s = (db > a) & (db <= b)
            if s.sum() > 30: mids.append(db[s].mean()); gam.append(gb[s].mean())
        mids, gam = np.array(mids), np.array(gam); s2u = float(u.var())
        fit = least_squares(lambda p: p[0] * (1 - (1 - p[2]) * np.exp(-mids / p[1])) - gam, [s2u, 50.0, 0.2], bounds=([1e-6, 1.0, 0.0], [10 * s2u, 2000.0, 1.0]))
        out[f"{nhan}_{Y}"] = dict(zip(("sigma2", "tam_km", "nugget"), map(float, fit.x)))
        print(nhan, Y, json.dumps(out[f"{nhan}_{Y}"]), flush=True)
json.dump(out, open(os.path.join(UD, "ket_qua_a38.json"), "w"), indent=1)
