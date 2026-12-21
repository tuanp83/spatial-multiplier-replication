# -*- coding: utf-8 -*-
"""Bài này, bước 5: mẫu kiểm tra theo thiết kế điều tra phức tạp trên 659 đơn vị (W kề cạnh–kề đỉnh). Một tiến trình.
x = log mật độ dân số (thật, chuẩn hóa), x̂ = dự báo GHSL, y = S(ρ)(βx+θWx+σε), (ρ,β,θ)=(0,4;1;0,5).
Khung mẫu = các đơn vị ngoài mẫu huấn luyện; đơn vị huấn luyện là đơn vị chắc chắn (π=1).
  D0 ngẫu nhiên đơn giản 120 đơn vị.
  D1 phân tầng theo tam phân vị x̂, chọn lệch về đô thị (25/35/60).
  D2 hai giai đoạn: 30 tỉnh (ngẫu nhiên đơn giản), 4 đơn vị mỗi tỉnh.
  D3 = D2 + nhãn có sai số điều tra, sd 0,3.
Biến thể: naive (coi như ngẫu nhiên đơn giản), ht_unit (HT, bỏ qua cụm), ht_design (HT + phương sai hai giai đoạn
không chệch), ht_ultimate (cụm cuối cùng). Báo cáo: E[V̂]/Var(ζ), kích thước T̃_ρ (χ²_2, Hotelling ν = m − J),
kích thước T̃_ATI (χ²_3), tỷ lệ CS_ρ bị chặn.
Chạy: python -I m05_thiet_ke.py [R] [sigma]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *
from g3_design import build_design

R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SIG = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
V = vn_data(); G, Wn, n, tr, rest = V["G"], V["Wn"], V["n"], V["tr"], V["rest"]; W = G.W
xc = V["x"] - V["x"].mean(); NF = len(rest); prov = V["province"]
P_ids = np.unique(prov[rest]); Nc = {c: int(np.sum(prov[rest] == c)) for c in P_ids}
rest_by = {c: rest[prov[rest] == c] for c in P_ids}; P_ok = np.array([c for c in P_ids if Nc[c] >= 4])
p = K - 2


def crit_hot(df):
    nu = max(df, p + 1); return p * nu / (nu - p + 1) * fdist.ppf(0.95, p, nu - p + 1)


def draw_design(D, xh, rng):
    if D == "D0":
        L = rng.choice(rest, 120, replace=False); pi = np.full(120, 120 / NF)
        return L, pi, np.zeros(120), L.copy(), {0: NF}, None, xc[L]
    if D == "D1":
        q = np.quantile(xh[rest], [1 / 3, 2 / 3]); st = np.digitize(xh[rest], q); L, pi, S = [], [], []
        for h, nh in zip((0, 1, 2), (25, 35, 60)):
            fr = rest[st == h]; Lh = rng.choice(fr, nh, replace=False); L += list(Lh); pi += [nh / len(fr)] * nh; S += [h] * nh
        L = np.array(L); return L, np.array(pi), np.array(S), L.copy(), {h: int(np.sum(st == h)) for h in (0, 1, 2)}, None, xc[L]
    ps = rng.choice(P_ok, 30, replace=False); L, pi, U = [], [], []
    for c in ps:
        Lc = rng.choice(rest_by[c], 4, replace=False); L += list(Lc); pi += [30 / len(P_ok) * 4 / Nc[c]] * 4; U += [c] * 4
    L = np.array(L); xo = xc[L] + (rng.normal(0, 0.3, len(L)) if D == "D3" else 0)
    return L, np.array(pi), np.zeros(len(L)), np.array(U), {0: len(P_ok)}, Nc, xo


VARIANTS = {"D0": ["ht_design"], "D1": ["naive", "ht_design"], "D2": ["naive", "ht_unit", "ht_design", "ht_ultimate"],
            "D3": ["ht_unit", "ht_design", "ht_ultimate"]}


def make_S(var, y, xh, L, pi, st, psu, M, Ncd, xo):
    lab = np.concatenate([tr, L]); xl = np.concatenate([xc[tr], xo]); k = len(tr)
    cs = np.full(k, -1); cp = np.arange(-k, 0)
    if var == "naive":
        return build_design(G, y, xh, lab, xl, np.r_[np.ones(k), np.full(len(L), len(L) / NF)], np.r_[cs, np.zeros(len(L))],
                            np.r_[cp, L], "two_stage", M={0: NF})
    if var == "ht_unit":
        return build_design(G, y, xh, lab, xl, np.r_[np.ones(k), pi], np.r_[cs, st], np.r_[cp, L], "ultimate")
    if var == "ht_design":
        return build_design(G, y, xh, lab, xl, np.r_[np.ones(k), pi], np.r_[cs, st], np.r_[cp, psu], "two_stage", M=M, Nc=Ncd)
    return build_design(G, y, xh, lab, xl, np.r_[np.ones(k), pi], np.r_[cs, st], np.r_[cp, psu], "ultimate")


rho, beta, theta = 0.4, 1.0, 0.5; ati = (beta + theta) / (1 - rho)
xh = V["pred"]["GHSL"]; xh = xh - xh.mean()
ymean = G.solve(rho, beta * xc + theta * (W @ xc))
cols = [xh]
for _ in range(K - 1):
    cols.append(W @ cols[-1])
H = np.column_stack(cols); WtH = W.T @ H
out = dict(R=R, sigma=SIG, so_tinh_khung=int(len(P_ok)), n_khung=int(NF))
for D, vars_ in VARIANTS.items():
    rng = np.random.default_rng(2026); t0 = time.time()
    rec = {v: dict(rh=[], rhh=[], at=[], bnd=[], zeta=[], Vd=[]) for v in vars_}
    for _ in range(R):
        y = ymean + G.solve(rho, SIG * rng.standard_normal(n)); y = y - y.mean()
        L, pi, st, psu, M, Ncd, xo = draw_design(D, xh, rng)
        for v in vars_:
            S = make_S(v, y, xh, L, pi, st, psu, M, Ncd, xo); d, _ = estimate(S); cb = cap(S, Wn)
            sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
            tr_ = T_rho_h(S, rho, d, (sc[1], sc[2]), cb); ta = T_ati_h(S, ati, d, (sc[0], sc[1]), cb)
            o = rec[v]; o["rh"].append(tr_ > C2); o["rhh"].append(tr_ > crit_hot(S["df"])); o["at"].append(ta > C1)
            o["bnd"].append(tid(S, d) > C2)
            corr = S["G"][:, 1:] @ np.array([beta, theta]) - (H.T @ xc * beta + WtH.T @ xc * theta)
            o["zeta"].append(corr); o["Vd"].append(np.diag(omega(S, beta, theta, 0.0)))
    res = {}
    for v, o in rec.items():
        Z_ = np.array(o["zeta"]); Vd = np.array(o["Vd"])
        res[v] = dict(kt_rho_chi2=float(np.mean(o["rh"])), kt_rho_hot=float(np.mean(o["rhh"])), kt_ati_K1=float(np.mean(o["at"])),
                      bi_chan=float(np.mean(o["bnd"])), EV_tren_Var=(Vd.mean(0) / Z_.var(0)).round(3).tolist())
    out[D] = dict(giay=round(time.time() - t0), **res)
    print(D, json.dumps(out[D]), flush=True)
    json.dump(out, open(os.path.join(HERE, "ket_qua", f"m05_thiet_ke_sig{SIG}.json"), "w"), indent=1, default=float)
print("xong")
