# -*- coding: utf-8 -*-
"""a31: điểm gãy γ* của điều kiện loại trừ với bộ tối ưu bản 2 (ud2).
Với y − γ x̂ (Conley–Hansen–Rossi), γ ∈ [−0,2; 0,2] bước 0,01, cấu hình cơ sở (6 láng giềng, không mật độ), HAC 50 và 100 km:
tính T̃_ρ(1) và T̃_ATI tại hai đầu lưới a0 = ±10 (định nghĩa 'chạm biên' của bài). CS_ATI bị chặn trên lưới khi cả hai giá trị
vượt c_{K−1}. γ* mỗi phía = |γ| nhỏ nhất làm tập không còn bị chặn. Ra ket_qua_a31.json. Một tiến trình."""
import os, sys, json, time
sys.argv = [sys.argv[0], "khong_nhom"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a22_chay_v2 as A
from a22_chay_v2 import *
from scipy.stats import chi2


def S_gamma(Y, gm):
    dv0, hh0 = doc2(Y); keep = dv0.co_nhan.values == 1
    dv = dv0[keep].reset_index(drop=True); n = len(dv); mp = -np.ones(len(dv0), int); mp[np.where(keep)[0]] = np.arange(n)
    hh = hh0.copy(); hh["don_vi"] = mp[hh.don_vi.values]
    W = dung_W(dv, "knn6", Y); Wn = float(np.linalg.norm(W.toarray(), 2))
    tam = dv.x_tilde.mean(); y = dv.y.values - dv.y.mean() - gm * (dv.xhat.values - dv.xhat.mean())
    Mz = chieu(np.ones((n, 1)), n); H = Mz(cong_cu(W, [dv.xhat.values - dv.xhat.mean()], 4, ("xhat",)))
    xt = dv.x_tilde.values - tam; Cs = khoi_dieu_tra(W, H, xt, hh, n, tam)
    return chuan_bi(W, y, xt, H, Mz, Cs, np.ones(n), 1), dv, Wn


c1 = chi2.ppf(.95, 3); out = {}
for Y in ("2022", "2024"):
    KH = None
    for kv, h in (("hac50", 50), ("hac100", 100)):
        rows = []
        for gm in np.round(np.arange(-0.2, 0.2001, 0.01), 2):
            S, dv, Wn = S_gamma(Y, float(gm))
            Kh = nhan_bartlett(dv.cx.values, dv.cy.values, h); Ao = AR(S, "hac", Kh, Wnorm=Wn)
            tr1 = float(Ao.T_rho(1.0)[0]); tl = float(Ao.T_ati(-10.0)[0]); tr = float(Ao.T_ati(10.0)[0])
            rows.append(dict(gamma=float(gm), tr1=tr1, ta_m10=tl, ta_p10=tr, bi_chan=bool(tl > c1 and tr > c1)))
            print(Y, kv, rows[-1], flush=True)
        ch = {r["gamma"]: r["bi_chan"] for r in rows}
        def gay(dau):
            if not ch[0.0]: return 0.0
            for g in sorted([g for g in ch if g * dau > 0], key=abs):
                if not ch[g]: return g
            return None
        out[f"{Y}|{kv}"] = dict(luoi=rows, gay_duong=gay(1), gay_am=gay(-1), khoang_bi_chan=[min(g for g in ch if ch[g]), max(g for g in ch if ch[g])] if any(ch.values()) else None)
        json.dump(out, open(os.path.join(UD, "ket_qua_a31.json"), "w"), indent=1)
for k, v in out.items(): print(k, "gay+", v["gay_duong"], "gay-", v["gay_am"], "bi chan khi γ ∈", v["khoang_bi_chan"])
print("xong a31")
