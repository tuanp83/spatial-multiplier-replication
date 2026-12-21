# -*- coding: utf-8 -*-
"""English table bodies of the lattice Monte Carlo in the Supplement, written directly from the simulation results:
bang_kichthuoc (m01), bang_dodai (m02 + m08), bang_thongtin (m03), bang_luc (m13).
Only the lattice designs reported in the Supplement are written; designs on the district map ('vn_*', 'VN_*'),
which the scripts skip unless data/simulation_inputs/W.npz exists, are not part of these tables.
Usage: python -I tao_bang_mo_phong_en.py [results_dir] [output_dir]"""
import json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
KQ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "simulations", "ket_qua")
OUT = sys.argv[2] if len(sys.argv) > 2 else H
FP, RL = "FP", "RL"   # FP: lattice, fixed proportion; RL: lattice, rare labels


def f(v, k=3):
    s = f"{v:.{k}f}"
    return s.replace("-", "$-$") if v < 0 else s


def load(name):
    return json.load(open(os.path.join(KQ, name), encoding="utf-8"))


def write(name, rows):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write("\n".join(rows) + "\n\\bottomrule\n")
    print("ok", name)


def is_map(name):
    return name.lower().startswith("vn")


# ---------------------------------------------------------------- size (m01)
LAB = {"base_fixedpi": "Baseline", "nonid_fixedpi": "On manifold", "beta0_fixedpi": "$\\beta=0$", "smooth_fixedpi": "$\\psi=0.95$",
       "small_k5_fixedpi": "$\\kappa=0.5$", "small_k7n45_fixedpi": "$n_L=45$", "base_audit": "Baseline", "nonid_audit": "On manifold",
       "beta0_audit": "$\\beta=0$", "rhobnd_audit": "$\\rho=0.9$", "rhoneg_audit": "$\\rho=-0.4$", "smooth_audit": "$\\psi=0.95$",
       "smooth_k9_audit": "$\\psi=0.95$, $\\kappa=0.9$, $n_L=200$", "small_k5_audit": "$\\kappa=0.5$, $n_L=60$",
       "hetero_audit": "$t_5$ shocks, SAR(0.5)", "corrnoise_audit": "SAR(0.5) image noise", "nullx_audit": "$\\beta=\\theta=0$"}
GROUP = {"fixedpi": "$30\\times30$ lattice, fixed proportion ($n_L=90$, $\\pi=0.1$)",
         "audit": "$50\\times50$ lattice, rare labels ($n_L=100$, $\\pi=0.04$)"}
L, cur = [], None
for r in load("m01_kich_thuoc.json"):
    if is_map(r["name"]):
        continue
    g = r["name"].split("_")[-1]
    if g != cur:
        L.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{GROUP[g]}}}}}\\\\"); cur = g
    L.append(" & ".join([LAB[r["name"]], f(r["tpb"], 1), f(r["rh_old_K2"]), f(r["rh_new_K2"]), f(r["rh_new_hot"]),
                         f(r["at_new_K1"]), f(r["at_new_K2"]), f(r["th_new_K2"])]) + "\\\\")
write("bang_kichthuoc.tex", L)

# ---------------------------------------------------------------- length and boundedness (m02 + m08)
m2 = {r["name"]: r for r in load("m02_do_dai.json")}
m8 = load("m08_kiem_bo_sung.json")["m02_lap_lai"]
TL = {"base_fixedpi": f"{FP}: baseline", "base_audit": f"{RL}: baseline",
      "smooth_k9_audit": f"{RL}: $\\psi=0.95$, $\\kappa=0.9$", "nonid_audit": f"{RL}: on manifold"}
L = []
for k, lab in TL.items():
    a, b = m2[k], m8[k]
    L.append(" & ".join([lab, f(b["tid_vuot"], 2), f(b["bac_bo_pm3"], 2), f(b["bac_bo_pm30"], 2), f(a["bac_bo_rho1"], 2),
                         f(a["bi_chan_ati_K1"], 2), f(a["bi_chan_ati_K2"], 2), f(a["phu_ati_K1"], 2),
                         f(b["wald_khong_co"], 2), f(b["wald_phu_co_dk"], 2), f(b["wald_rong_trung_vi_huu_han"], 2)]) + "\\\\")
write("bang_dodai.tex", L)

# ---------------------------------------------------------------- information (m03)
L = []
for r in load("m03_thong_tin.json"):
    tag = r["name"].split("_")[0]
    if is_map(tag):
        continue
    geo = {"L50": "$50\\times50$", "L30": "$30\\times30$"}[tag]
    L.append(" & ".join([geo, f(r["psi"], 2), f(r["kappa"], 2), f(r["tpb"], 1), str(r["nl"]), f(r["mu2_trung_vi"], 1),
                         f(r["do_manh_moi_nhan"]), f(r["do_manh_uoc_luong_trung_vi"]), f(r["bi_chan_du_bao"], 2),
                         f(r["bi_chan_du_bao_co_soc"], 2), f(r["bi_chan_quan_sat"], 2)]) + "\\\\")
write("bang_thongtin.tex", L)

# ---------------------------------------------------------------- power, length, QML (m13)
m = load("m13_luc_so_sanh.json")
NH = [("base_fixedpi", f"{FP}: baseline"), ("base_audit", f"{RL}: baseline"), ("near02_audit", f"{RL}: $\\theta+\\rho\\beta=0.2$"),
      ("nonid_audit", f"{RL}: on manifold"), ("smooth_audit", f"{RL}: $\\psi=0.95$")]


def g(v, k=2):
    return "--" if v is None else f"{v:.{k}f}"


L = []
for key, lab in NH:
    o = m[key]
    L.append(" & ".join([lab, g(o["chan_rho_K2"]), g(o["do_dai_rho_K2_khi_chan"], 1), g(o["chan_rho_K"]), g(o["do_dai_rho_K_khi_chan"], 1),
                         g(o["chan_ati_K1"]), g(o["chan_ati_K2"]), g(o["do_dai_ati_K2_khi_chan"], 1), g(o["J_kich_thuoc"], 3),
                         g(o["qn_phu"]), g(o["qn_rong_tv"]), g(o["qn_rho_tv"]), g(o["qi_phu"]), g(o["qi_rong_tv"])]) + r"\\")
write("bang_luc.tex", L)
