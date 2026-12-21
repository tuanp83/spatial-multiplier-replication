# -*- coding: utf-8 -*-
"""main-text simulation (a51), QML/SLX/SDEM (a49),
main table with physical controls (a22, a42, a48), variance sensitivity (a47), why estimators differ (a43, a43b, a48, a50),
chi2_{K-2} sets (supplement). Writes hinh/bang_*12.tex next to this script. Logic unchanged; only labels and number format differ."""
import json, os, sys
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thuat_ngu_en import so, LT001, SEP, EMPTY, ENTIRE, YES, NO, CTRL, MIN_J
UD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "application")
H = os.path.dirname(os.path.abspath(__file__))
J = lambda f: json.load(open(os.path.join(UD, f))) if os.path.exists(os.path.join(UD, f)) else None
ghi = lambda ten, L: open(os.path.join(H, ten), "w").write("\n".join(L) + "\n")
c3 = chi2.ppf(.95, 3)


def pc(v):
    return so(100 * v, 1)


def khoang(v, d=2):
    return EMPTY if v is None else f"[{so(v[0], d)}{SEP}{so(v[1], d)}]"


def tap_ati(v, lo=-10, hi=10):
    if v is None: return EMPTY
    if v[0] <= lo and v[1] >= hi: return ENTIRE
    if v[0] <= lo: return f"($-\\infty${SEP}{so(v[1])}]"
    if v[1] >= hi: return f"[{so(v[0])}{SEP}$+\\infty$)"
    return f"[{so(v[0])}{SEP}{so(v[1])}]"


def tr(v, c):
    t = so(v); return f"\\textbf{{{t}}}" if v > c else t


def pv(p):
    if p < 0.001: return f"\\textbf{{{LT001}}}"
    t = so(p, 3); return f"\\textbf{{{t}}}" if p < .05 else t


# 1. Main-text simulation (a51)
A51 = J("ket_qua_a51.json")
if A51:
    L = []
    for sk, ten in (("doc_lap", "Independent"), ("mu100", "Correlated, range 100 km")):
        first = True
        for rh in (0.4, 0.6, 0.8, 0.9):
            o = A51.get(f"{sk}|{rh}")
            if o is None: continue
            lead = ten if first else ""; first = False
            L.append(f"{lead} & {so(rh, 1)} & {so(o['ati'])} & {pc(o['kt_rho'])} & {pc(o['kt_ati'])} & {pc(o['p_bi_chan'])} & {so(o['rho_qml_tb'])} & {pc(o['phu_qml_rho'])} & {pc(o['phu_qml_ati'])}\\\\")
        L.append("\\addlinespace")
    ghi("bang_mc_chinh12.tex", L[:-1])

# 2. QML, SLX, SDEM (a49)
A49 = J("ket_qua_a49.json")
if A49:
    L = []
    for Y in ("2022", "2024"):
        for md in (False, True):
            o = A49.get(f"{Y}{'_md' if md else ''}")
            if o is None: continue
            s, x, e, r = o["sdm_qml"], o["slx_ols"], o["sdem_qml"], o["slx_vung_hac100"]
            lead = Y if not md else ""
            L.append(f"{lead} & {YES if md else NO} & {so(s['rho'])} {khoang(s['cs_rho_LR'])} & {so(s['ati'])} {khoang(s['cs_ati_LR'])} & "
                     f"{so(x['tong'])} ({so(x['se_conley100'])}) & {so(e['lam'])} & {so(e['tong'])} ({so(e['se'])}) & {tap_ati(r['cs'])}\\\\")
        L.append("\\addlinespace")
    ghi("bang_qml_slx12.tex", L[:-1])

# 3. Main table: HAC 100 km and SCPC side by side; no controls, density, physical
A22 = J("ket_qua_a22.json"); S42 = J("ket_qua_a42_tom_tat.json") or {}; A48 = J("ket_qua_a48.json") or {}; A47 = J("ket_qua_a47_tom_tat.json") or {}
P37 = J("ket_qua_a37.json") or {}
if A22:
    L = []
    for Y in ("2022", "2024"):
        rows = [(CTRL["none"], A22.get(f"{Y}_co_ban")), (CTRL["density"], A22.get(f"{Y}_mat_do")), (CTRL["physical"], A48.get(f"{Y}_vat_ly")),
                (CTRL["physical_density"], A48.get(f"{Y}_vat_ly_md"))]
        first = True
        for ten, o in rows:
            if o is None or "hac100" not in o: continue
            q = o["hac100"]; lead = f"{Y} & {o['n']}" if first else " & "; first = False
            L.append(f"{lead} & {ten} & HAC 100 km & {khoang(q['cs_rho'])} & {tr(q['tr1'], c3)} & {so(c3)} & {so(q['T_inf'], 0)} & {so(q['pJ'])} & {tap_ati(q['cs_ati_m1'])}\\\\")
            if ten == CTRL["none"] and Y in S42:
                t = S42[Y]
                L.append(f" & & & SCPC ($q={t['q']}$) & {khoang(t['cs_rho'])} & {tr(t['tr1'], t['c_ati'])} & {so(t['c_ati'])} & -- & -- & {tap_ati(t['cs_ati'])}\\\\")
        L.append("\\addlinespace")
    ghi("bang_chinh12.tex", L[:-1])
    # supplement: sets with chi2_{K-2}
    L = []
    for Y in ("2022", "2024"):
        for md in (False, True):
            o = A22.get(f"{Y}_{'mat_do' if md else 'co_ban'}")
            if o is None: continue
            q = o["hac100"]
            L.append(f"{Y} & {YES if md else NO} & {tap_ati(q['cs_ati_m1'])} & {tap_ati(q['cs_ati_m2'])}\\\\")
    ghi("bang_chi2K2_si12.tex", L)

# 4. Sensitivity to the variance estimator and the night-light transformation (a47)
if A47 and A22:
    L = []
    for Y in ("2022", "2024"):
        cb = A22[f"{Y}_co_ban"]["hac100"]; sc = S42.get(Y, {})
        hang = [("Baseline ($\\bar C$, $\\hat\\Omega_a$, HAC 100 km)", dict(tr1=cb["tr1"], c=c3, cs_ati=cb["cs_ati_m1"]), dict(tr1=sc.get("tr1"), c=sc.get("c_ati"), cs_ati=sc.get("cs_ati")))]
        for k in (0.5, 2.0, 4.0):
            o = A47.get(f"{Y}_cbar{k}")
            if o: hang.append((f"$\\bar C\\times{so(k, 1) if k < 1 else int(k)}$", o["hac100"], o["scpc"]))
        o = A47.get(f"{Y}_omega0")
        if o: hang.append(("$\\hat\\Omega_a=0$", o["hac100"], o["scpc"]))
        o = A47.get(f"{Y}_bt")
        if o:
            hang.append(("HAC 150 km", o["hac150"], None)); hang.append(("HAC 200 km", o["hac200"], None))
        for c, ten in (("xhat_asinh", "$\\operatorname{asinh}$(radiance)"), ("xhat_c001", "log(radiance + 0.01)"), ("xhat_c1", "log(radiance + 1)")):
            o = A47.get(f"{Y}_{c}")
            if o: hang.append((ten, o["hac100"], None))
        first = True
        for ten, h, s_ in hang:
            lead = Y if first else ""; first = False
            hs = f"{tr(h['tr1'], h['c'])} & {tap_ati(h['cs_ati'])}"
            ss = f"{tr(s_['tr1'], s_['c'])} & {tap_ati(s_['cs_ati'])}" if s_ and s_.get("tr1") is not None else "-- & --"
            L.append(f"{lead} & {ten} & {hs} & {ss}\\\\")
        L.append("\\addlinespace")
    ghi("bang_do_nhay_ps12.tex", L[:-1])

# 5. Why estimators differ: residuals (a48) and the noise field aggregated over pixels (a50)
T48 = J("ket_qua_a48_tom_tat.json")
if T48:
    L = []
    for Y in ("2022", "2024"):
        first = True
        for k, ten in ((f"{Y}_co_so", CTRL["none"]), (f"{Y}_vat_ly", CTRL["physical"])):
            o = T48.get(k)
            if o is None: continue
            for dd, tdd in (("J", MIN_J), ("qml", "QML")):
                if f"mw_{dd}" not in o: continue
                m = o[f"mw_{dd}"]; b = o[f"bien_do_{dd}"]; lead = Y if first else ""; first = False
                rq = ""
                if dd == "J": rq = so(o["hac100"]["rho_J"]) if "hac100" in o else so(A22[f"{Y}_co_ban"]["hac100"]["rho_J"])
                else: rq = so(o["qml"]["rho"]) if o.get("qml") else so(A22[f"{Y}_co_ban"]["qml"]["rho"])
                L.append(f"{lead} & {ten} & {tdd} & {rq} & {pv(m['LFST']['p'])} & {pv(m['LFUR']['p'])} & {so(b['tam_km'], 0)}\\\\")
        L.append("\\addlinespace")
    ghi("bang_phan_du12.tex", L[:-1])
A50 = J("ket_qua_a50.json")
if A50:
    L = []
    for t, ten in ((0, "Independent"), (25, "25 km"), (50, "50 km"), (100, "100 km")):
        o = A50.get(f"tam{t}")
        if o is None: continue
        q = o["rho_qml_q"]
        L.append(f"{ten} & {so(o['moran_tb'])} & {so(o['rho_qml_tb'])} & [{so(q[0])}{SEP}{so(q[2])}] & {pc(o['p_bi_chan'])}\\\\")
    ghi("bang_co_hoc12.tex", L)
print("done tao_bang_jrs12_en")
