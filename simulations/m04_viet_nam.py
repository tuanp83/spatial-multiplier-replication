# -*- coding: utf-8 -*-
"""Bài này, bước 4: minh họa trên 659 đơn vị cấp huyện của Việt Nam. Một tiến trình, BLAS một luồng.
(A) Biến kết quả thật: phát thải NOx (phát điện + đường bộ, 2020), dự báo GHSL.
    Kiểm định (A1); SDM thông tin đầy đủ (2SLS, sai số chuẩn HC0) và Moran của phần dư;
    với 200 mẫu kiểm tra mỗi cỡ: T_id, tỷ lệ CS_ρ bị chặn, T̃_ρ(1), CS_ATI vững (χ²_{K−1}) trên lưới và hình dạng của nó;
    quy tắc mẫu thử 30 nhãn.
(B) Bán tổng hợp: giữ W, x, x̂ thật; sinh y theo SDM với cú sốc N(0,1); kích thước T̃_ρ, T̃_ATI; μ² tổng thể;
    tỷ lệ CS_ρ bị chặn dự báo (χ²_{K−2}(μ²) và bản có nhiễu cú sốc) / quan sát; tỷ lệ CS_ATI bị chặn (T̃_ρ(1) > c_{K−1}).
Chạy: python -I m04_viet_nam.py [R_B]"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung2 import *

R_B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
V = vn_data(); G, Wn, n, x, tr, rest = V["G"], V["Wn"], V["n"], V["x"], V["tr"], V["rest"]
W = G.W; dm = lambda v: v - v.mean()
OUT = os.path.join(HERE, "ket_qua", "m04_viet_nam.json")
out = dict(n=n, n_huan_luyen=len(tr), n_con_lai=len(rest), kappa={k: reliab(x, v, rest) for k, v in V["pred"].items()},
           moran_x=float(dm(x) @ (W @ dm(x)) / (dm(x) @ dm(x))))


def Hmat(xh):
    cols = [xh]
    for _ in range(K - 1):
        cols.append(W @ cols[-1])
    return np.column_stack(cols)


def pop_S(xh, ymean, nl):
    """các đại lượng tổng thể cho μ²: Ω_a(b) = N_r²(1−f)/n_L · Σ_N(b) trên các đơn vị ngoài mẫu huấn luyện."""
    H = Hmat(xh); WtH = W.T @ H; e = x - xh
    Nr = len(rest); f = nl / Nr
    u = (e[:, None] * H)[rest]; v = (e[:, None] * WtH)[rest]
    uc = u - u.mean(0); vc = v - v.mean(0); fac = Nr ** 2 * (1 - f) / nl / (Nr - 1)
    return dict(G=np.column_stack([H.T @ (W @ ymean), H.T @ x, H.T @ (W @ x)]), Chh=fac * uc.T @ uc,
                Chw=fac * (uc.T @ vc + vc.T @ uc), Cww=fac * vc.T @ vc, A=np.eye(K)), H


def tsls_hc(v, y):
    H = Hmat(v); Q = np.column_stack([W @ y, v, W @ v]); Ai = np.linalg.inv(H.T @ H); Mi = np.linalg.inv(Q.T @ H @ Ai @ H.T @ Q)
    dd = Mi @ Q.T @ H @ Ai @ H.T @ y; u = y - Q @ dd; Hu = H * u[:, None]; Vv = Mi @ (Q.T @ H @ Ai @ (Hu.T @ Hu) @ Ai @ H.T @ Q) @ Mi
    gtp = np.array([dd[1], dd[0], 1.0]); return dd, np.sqrt(np.diag(Vv)), float(dd[2] + dd[0] * dd[1]), float(np.sqrt(gtp @ Vv @ gtp)), u


def ols_t(X, yv, j):
    b = np.linalg.lstsq(X, yv, rcond=None)[0]; u = yv - X @ b; XtXi = np.linalg.inv(X.T @ X)
    Vv = XtXi @ (X.T * u ** 2) @ X @ XtXi  # HC0; return float(b[j] / np.sqrt(Vv[j, j])), float(b[j])


# ---------------------------------------------------------------- (A) NOx
pt = pd.read_csv(os.path.join(HERE, "..", "data", "simulation_inputs", "phat_thai_2010_2020.csv"))
s = pt[(pt.bien == "nitrogen_oxides") & (pt.nam == 2020) & pt.nganh.isin(["nang_luong", "giao_thong"])]
E = s.groupby("row").t_km2_nam.sum().sort_index().values
Zb = V["d"].log_built_2020.values; lab_all = np.r_[tr, rest]
A1 = {}
for cn, cfac in (("c1", 0.01), ("c10", 0.10)):
    yy = np.log(E + cfac * np.median(E[E > 0]))
    A1[cn] = dict(t_huan_luyen=ols_t(np.column_stack([np.ones(len(tr)), x[tr], yy[tr]]), Zb[tr], 2)[0],
                  t_moi_nhan=ols_t(np.column_stack([np.ones(n), x, yy]), Zb, 2)[0])
out["kiem_dinh_A1"] = A1; out["so_don_vi_phat_thai_0"] = int(np.sum(E == 0))
y = dm(np.log(E + 0.01 * np.median(E[E > 0]))); xh = dm(V["pred"]["GHSL"]); xc = dm(x)
dd, se, tp, setp, u = tsls_hc(xc, y)
out["day_du"] = dict(delta=dd.tolist(), se=se.tolist(), theta_cong_rho_beta=tp, se_tp=setp,
                     ati=float((dd[1] + dd[2]) / (1 - dd[0])) if abs(dd[0]) < 1 else None,
                     moran_phan_du=float(dm(u) @ (W @ dm(u)) / (dm(u) @ dm(u))))
print(json.dumps(out), flush=True)
AG = np.round(np.arange(-10, 10.001, 0.25), 2); RG = np.round(np.arange(-3, 3.001, 0.1), 2)
rng = np.random.default_rng(20261218); A = {}; t0 = time.time()
for nl in (30, 60, 120):
    rec = dict(tid=[], len_rho=[], tr1=[], shape=[], excl0=[], lo=[], hi=[], acc_tr1=[])
    for _ in range(200):
        L = rng.choice(rest, nl, replace=False); S = build_tr(G, y, xh, xc, tr, rest, L); d, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        rec["tid"].append(tid(S, d))
        Tr = np.array([T_rho_h(S, r, d, (sc[1], sc[2]), cb) for r in RG]); rec["len_rho"].append(float((Tr <= C2).sum() * 0.1))
        t1 = T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb); rec["tr1"].append(t1)
        Ta = np.array([T_ati_h(S, a0, d, (sc[0], sc[1]), cb) for a0 in AG]); a = Ta <= C1
        sh = hinh_dang(a); rec["shape"].append(sh); rec["excl0"].append(bool(not a[AG == 0][0]))
        rec["acc_tr1"].append(bool((sh == "chan") == (t1 > C1)))
        rec["lo"].append(float(AG[a].min()) if sh == "chan" else np.nan); rec["hi"].append(float(AG[a].max()) if sh == "chan" else np.nan)
    tids = np.array(rec["tid"]); sh = np.array(rec["shape"])
    A[f"nl{nl}"] = dict(tid_trung_vi=float(np.median(tids)), bi_chan_rho=float(np.mean(tids > C2)),
                        do_dai_rho_trung_vi=float(np.median(rec["len_rho"])),
                        tr1_trung_vi=float(np.median(rec["tr1"])), bac_bo_rho1=float(np.mean(np.array(rec["tr1"]) > C1)),
                        hinh_dang_ati={k: float(np.mean(sh == k)) for k in ("chan", "hai_tia", "mot_tia", "R", "rong")},
                        khop_tr1_va_chan=float(np.mean(rec["acc_tr1"])), ati_loai_0=float(np.mean(rec["excl0"])),
                        ati_can_trung_vi_khi_chan=[float(np.nanmedian(rec["lo"])) if np.any(sh == "chan") else None,
                                                   float(np.nanmedian(rec["hi"])) if np.any(sh == "chan") else None],
                        do_manh_moi_nhan=float(np.median((tids - (K - 2)) / nl)))
    if nl == 30:
        st = np.maximum((tids - (K - 2)) / nl, 1e-9)
        A["mau_thu"] = dict(do_manh_trung_vi=float(np.median(st)), ty_le_tid_duoi_2=float(np.mean(tids <= K - 2)),
                            du_bao_bi_chan={str(m): float(np.median(ncx2.sf(C2, K - 2, st * m))) for m in (60, 120)},
                            nl_can_90_trung_vi=float(np.median(12.65 / st)),
                            nl_can_90_tu_phan_vi=[float(np.percentile(12.65 / st, 25)), float(np.percentile(12.65 / st, 75))])
    print(nl, json.dumps(A[f"nl{nl}"]), round(time.time() - t0), flush=True)
    out["NOx"] = A; json.dump(out, open(OUT, "w"), indent=1, default=float)

# ---------------------------------------------------------------- (B) bán tổng hợp
B = {}; rng = np.random.default_rng(20261219)
designs = [("GHSL", (0.4, 1.0, 0.5), nl) for nl in (30, 60, 120)] + \
          [("GHSL", (0.5, 1.0, -0.5), nl) for nl in (30, 60, 120)] + \
          [("CAMS", (0.4, 1.0, 0.5), nl) for nl in (60, 120, 250)]
for pr, (rho, beta, theta), nl in designs:
    xh = V["pred"][pr]; ati = (beta + theta) / (1 - rho)
    ymean = G.solve(rho, beta * x + theta * (W @ x)); Sp, H = pop_S(xh, ymean, nl); mu2 = tid(Sp, np.zeros(3))
    # Var(H'WS(ρ)ε) = H'WSS'W'H với σ²=1; S'W'H giải từ (I−ρW)' z = W'H
    from scipy.sparse.linalg import spsolve
    At = (sp.identity(n, format="csc") - rho * W).T.tocsc()
    SWH = np.column_stack([spsolve(At, (W.T @ H)[:, k]) for k in range(K)])
    pred_gen, _ = du_bao_tong_quat(Sp, SWH.T @ SWH)
    r = dict(rh=[], at=[], tid=[], tr1=[]); t0 = time.time()
    for _ in range(R_B):
        yy = G.solve(rho, beta * x + theta * (W @ x) + rng.standard_normal(n))
        L = rng.choice(rest, nl, replace=False); S = build_tr(G, yy, xh, x, tr, rest, L); d, _ = estimate(S); cb = cap(S, Wn)
        sc = (max(abs(d[0]), .5), max(abs(d[1]), .5), max(abs(d[2]), .5))
        r["rh"].append(T_rho_h(S, rho, d, (sc[1], sc[2]), cb)); r["at"].append(T_ati_h(S, ati, d, (sc[0], sc[1]), cb))
        r["tid"].append(tid(S, d)); r["tr1"].append(T_rho_h(S, 1.0, d, (sc[1], sc[2]), cb))
    rh, at, ti, t1 = map(np.array, (r["rh"], r["at"], r["tid"], r["tr1"]))
    key = f"{pr}_{rho}_{beta}_{theta}_nl{nl}"
    B[key] = dict(du_bao=pr, rho=rho, beta=beta, theta=theta, nl=nl, R=R_B, mu2=float(mu2),
                  kt_rho=float(np.mean(rh > C2)), kt_ati_K1=float(np.mean(at > C1)), kt_ati_K2=float(np.mean(at > C2)),
                  bi_chan_du_bao=float(ncx2.sf(C2, K - 2, max(mu2, 1e-12))), bi_chan_du_bao_co_soc=pred_gen,
                  bi_chan_quan_sat=float(np.mean(ti > C2)), ati_bi_chan=float(np.mean(t1 > C1)), giay=round(time.time() - t0))
    print(key, json.dumps(B[key]), flush=True)
    out["ban_tong_hop"] = B; json.dump(out, open(OUT, "w"), indent=1, default=float)
print("xong")
