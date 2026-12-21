# -*- coding: utf-8 -*-
"""table bodies from ket_qua_a22.json, ket_qua_a25.json
(application/). Writes hinh/bang_*.tex next to this script. Logic unchanged; only labels and number format differ."""
import json, os, sys
from scipy.stats import chi2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thuat_ngu_en import so, LT001, SEP, EMPTY, ENTIRE, TWO_HALF, NONCONVEX, YES, NO, VAR, WIND, AS_LEFT, VARIANT, MIN_J
UD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "application")
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(UD, "ket_qua_a22.json")))

# 21/12: configurations whose set touches the grid edge [-10, 10] although T~rho(1) exceeds the critical value were recomputed on a wide grid (a37)
_p37 = os.path.join(UD, "ket_qua_a37.json")
if os.path.exists(_p37):
    for _k, _v in json.load(open(_p37)).items():
        for _kv in ("hac50", "hac100"):
            if _kv in _v and _k in R: R[_k][_kv] = _v[_kv]


def hinh(q, k="m1"):
    if q is None or q.get("cs_ati_" + k) is None: return "rong"
    lo, hi = q["cs_ati_" + k]
    if not q["cham_bien_" + k]: return "bi_chan"
    if q["ati_ro_" + k]: return "hai_nua" if lo <= -10 and hi >= 10 else "khong_loi"
    if lo <= -10 and hi >= 10: return "toan_truc"
    return "nua_phai" if lo > -10 else "nua_trai"


def cs(q, k="m1", m=None):
    h = hinh(q, k)
    if h == "rong": return EMPTY
    lo, hi = q["cs_ati_" + k]
    if h == "bi_chan": return f"[{so(lo)}{SEP}{so(hi)}]" + ("$^\\ast$" if q.get("ati_ro_" + k) else "")
    if h == "toan_truc": return ENTIRE
    if h == "hai_nua": return TWO_HALF
    if h == "nua_phai": return f"[{so(lo)}{SEP}$+\\infty$)"
    if h == "nua_trai": return f"($-\\infty${SEP}{so(hi)}]"
    return NONCONVEX + "$^\\ddagger$"


def csr(q):
    v = q["cs_rho"]
    if v is None: return EMPTY
    t = f"[{so(v[0])}{SEP}{so(v[1])}]"
    return t + ("$^\\dagger$" if q.get("rho_cham_bien") else "")


def pj(q):
    if q.get("pJ") is None: return "--"
    t = so(q["pJ"]); return f"\\textbf{{{t}}}" if q["pJ"] < .05 else t


def tr1(q, m):
    t = so(q["tr1"], 2); return f"\\textbf{{{t}}}" if q["tr1"] > chi2.ppf(.95, m - 1) else t


TEN = VAR
CB = "hac100"
yn = lambda md: YES if md else NO
# ---- Main table HAC 100 km is the baseline (size kept in a41); SCPC (a42) for the baseline specification;
#      other variance estimators go to supplementary table bang_phuong_sai_si.tex, with actual size from a41.
def tinf_s(q):
    return so(q["T_inf"], 1) if q.get("T_inf") is not None and q["T_inf"] < 1e4 else ("$>10^4$" if q.get("T_inf") is not None else "--")


S42 = json.load(open(os.path.join(UD, "ket_qua_a42_tom_tat.json"))) if os.path.exists(os.path.join(UD, "ket_qua_a42_tom_tat.json")) else {}
L = []
for Y in ("2022", "2024"):
    first = True
    for md in (False, True):
        nm = f"{Y}_{'mat_do' if md else 'co_ban'}"
        if nm not in R: continue
        o = R[nm]; m = o["K"]; q = o[CB]
        lead = f"{Y} & {yn(md)} & {o['n']}" if first else f" & {yn(md)} & {o['n']}"
        L.append(f"{lead} & HAC 100 km & {csr(q)} & {tr1(q, m)} & {so(chi2.ppf(.95, m - 1))} & {tinf_s(q)} & {pj(q)} & {cs(q, 'm1', m)} & {cs(q, 'm2', m)}\\\\"); first = False
        if not md and Y in S42:
            t = S42[Y]; tt = so(t["tr1"]); tt = f"\\textbf{{{tt}}}" if t["bi_chan"] else tt
            r = t["cs_rho"]; rs = EMPTY if r is None else f"[{so(r[0])}{SEP}{so(r[1])}]" + ("$^\\dagger$" if r[0] <= -1 or r[1] >= 1.5 else "")
            a = ENTIRE if t["cs_ati"] is None or (t["cs_ati"][0] <= -10 and t["cs_ati"][1] >= 10) else f"[{so(t['cs_ati'][0])}{SEP}{so(t['cs_ati'][1])}]"
            L.append(f" & & & SCPC ($q={t['q']}$) & {rs} & {tt} & {so(t['c_ati'])} & -- & -- & {a} & --\\\\")
    L.append("\\addlinespace")
open(os.path.join(H, "bang_chinh_jrs.tex"), "w").write("\n".join(L[:-1]) + "\n")
# ---- Supplementary table: other variance estimators, with actual size (a41, dense-information regime, range 60-200 km)
A41 = json.load(open(os.path.join(UD, "ket_qua_a41.json"))) if os.path.exists(os.path.join(UD, "ket_qua_a41.json")) else {}
def kt(kv):
    b = {"hac25": "25", "hac50": "50", "hac100": "100"}.get(kv)
    if b is None or not A41: return "-- & --"
    out = []
    for t in ("rho", "ati"):
        v = [A41[f"{r}km|kich_thuoc"][b][t] for r in (60, 100, 150, 200) if f"{r}km|kich_thuoc" in A41]
        out.append(f"{so(100 * min(v), 1)}--{so(100 * max(v), 1)}")
    return " & ".join(out)
L = []
for Y in ("2022", "2024"):
    for md in (False, True):
        nm = f"{Y}_{'mat_do' if md else 'co_ban'}"
        if nm not in R: continue
        o = R[nm]; m = o["K"]; first = True
        for kv in ("dong", "vung", "hac25", "hac50", "hac100"):
            if kv not in o: continue
            q = o[kv]; lead = f"{Y} & {yn(md)}" if first else " & "
            L.append(f"{lead} & {TEN[kv]} & {kt(kv)} & {csr(q)} & {tr1(q, m)} & {pj(q)} & {cs(q, 'm1', m)} & {cs(q, 'm2', m)}\\\\"); first = False
        L.append("\\addlinespace")
open(os.path.join(H, "bang_phuong_sai_si.tex"), "w").write("\n".join(L[:-1]) + "\n")
# ---- Second-moment and QML table
L = []
for Y in ("2022", "2024"):
    for md in (False, True):
        nm = f"{Y}_{'mat_do' if md else 'co_ban'}"
        if nm not in R or "qml" not in R[nm]: continue
        o = R[nm]; lq = o["LQ_vung"]; qm = o["qml"]; h = o[CB]
        L.append(f"{Y} & {yn(md)} & {csr(h)} & {csr(lq)} & {tr1(lq, lq['m'])} & {pj(lq)} & {so(qm['rho'])} & [{so(qm['cs_rho'][0])}{SEP}{so(qm['cs_rho'][1])}] & {so(qm['ati'])}\\\\")
open(os.path.join(H, "bang_bac_hai_jrs.tex"), "w").write("\n".join(L) + "\n")
# ---- Wind table comparison by J at the same K; HAC 100 km; two time windows (03-06 UTC: a22; 6-12 h: a46)
p46 = os.path.join(UD, "ket_qua_a46.json"); R46 = json.load(open(p46)) if os.path.exists(p46) else {}
def jp(q):
    if q is None: return "--"
    t = f"{so(q['J'])} ({so(q['pJ'])})" if q.get("pJ") is not None else so(q["J"])
    return f"\\textbf{{{t}}}" if q.get("pJ") is not None and q["pJ"] < .05 else t
L = []
for Y in ("2022", "2024"):
    for md in (False, True):
        s_ = "_md" if md else ""; first = True
        for wk in ("co_so", "xuoi", "nguoc", "doi_xung"):
            ten = WIND[wk]
            if wk == "co_so":
                o = R.get(f"{Y}_{'mat_do' if md else 'co_ban'}"); a = b = o
            else:
                a = R.get(f"{Y}_gio_{wk}{s_}"); b = R46.get(f"{Y}_gio612_{wk}{s_}")
            qa = a[CB] if a else None; qb = b[CB] if b else None; m = 4
            lead = f"{Y} & {yn(md)}" if first else " & "; first = False
            ca = f"{jp(qa)} & {tr1(qa, m)} & {cs(qa, 'm1', m)}" if qa else "-- & -- & --"
            cb = (f"\\multicolumn{{3}}{{c}}{{{AS_LEFT}}}" if wk == "co_so" else (f"{jp(qb)} & {tr1(qb, m)} & {cs(qb, 'm1', m)}" if qb else "-- & -- & --"))
            L.append(f"{lead} & {ten} & {ca} & {cb}\\\\")
        L.append("\\addlinespace")
open(os.path.join(H, "bang_gio_jrs.tex"), "w").write("\n".join(L[:-1]) + "\n")
# ---- Robustness (HAC 100) and exclusion tables
VT = [(k, VARIANT[k]) for k in ("knn4", "knn8", "knn10", "ke", "kd50", "K3", "K5", "y_kho", "y_mua", "y_L3", "y_cu",
                                 "ht708", "che", "ngoai", "hai_ho", "gop")]
for Y in ("2022", "2024"):
    L = []
    for k, ten in VT:
        row = [ten]
        for s in ("", "_md"):
            nm = f"{Y}_{k}{s}"
            if nm not in R: row += ["--"] * 4; continue
            o = R[nm]; m = o["K"]; q = o.get(CB)
            if q is None: row += ["--"] * 4; continue
            row += [str(o["n"]), tr1(q, m), pj(q), cs(q, "m1", m)]
        L.append(" & ".join(row) + "\\\\")
    open(os.path.join(H, f"bang_vung_jrs_{Y}.tex"), "w").write("\n".join(L) + "\n")
# ---- breakdown points of the exclusion restriction (a29)
A31 = json.load(open(os.path.join(UD, "ket_qua_a31.json")))
L = []
for Y in ("2022", "2024"):
    for kv in ("hac50", "hac100"):
        d = A31[f"{Y}|{kv}"]
        def o_(gm):
            q = R[f"{Y}_co_ban"][kv] if gm == 0 else (R.get(f"{Y}_dg{gm:+.2f}") or R.get(f"{Y}_chr{gm:+.2f}") or {}).get(kv)
            return cs(q, "m1") if q else "--"
        gd = lambda v: "--" if v is None else so(v)
        L.append(f"{Y} & {TEN[kv]} & {gd(d['gay_am'])} & {gd(d['gay_duong'])} & {o_(-0.05)} & {o_(0.0)} & {o_(0.05)} & {o_(0.1)} & {o_(0.15)}\\\\")
open(os.path.join(H, "bang_diem_gay_jrs.tex"), "w").write("\n".join(L) + "\n")
# ---- first differences
p = os.path.join(UD, "ket_qua_a25.json")
if os.path.exists(p):
    D = json.load(open(p)); L = []
    for zn, ten in (("Z0", "Constant"), ("Z1", "Province fixed effects")):
        if zn not in D: continue
        o = D[zn]
        for kv in ("dong", "vung", "hac50"):
            q = o[kv]; L.append(f"{ten if kv == 'dong' else ''} & {TEN[kv]} & {so(o['T_id'], 1) if kv == 'dong' else ''} & {csr(q)} & {tr1(q, 4)} & {pj(q)} & {cs(q, 'm1')}\\\\")
    open(os.path.join(H, "bang_sai_phan_jrs.tex"), "w").write("\n".join(L) + "\n")
print("done")
# ---- Dense-information simulation table (a41, 21/12): size and power by shock correlation range
if A41:
    L = []
    for r in (60, 100, 150, 200):
        k = A41[f"{r}km|kich_thuoc"]; p = A41[f"{r}km|luc_rho0.6"]
        row = [f"{r} km"] + [f"{so(k[b]['rho'], 3)} & {so(k[b]['ati'], 3)}" for b in ("25", "50", "100", "scpc")]
        row += [so(p[b]["bac_bo_rho1"], 3) for b in ("25", "50", "100", "scpc")]
        L.append(" & ".join(row) + "\\\\")
    open(os.path.join(H, "bang_mc_day.tex"), "w").write("\n".join(L) + "\n")
print("done bang_mc_day")
# ---- MW 2024 table (a43) and subsampling (a26b), 21/12
p43 = os.path.join(UD, "ket_qua_a43.json")
if os.path.exists(p43):
    M = json.load(open(p43)); TB = {"y": "log NO$_2$ ($y$)", "xhat": "log night lights ($\\hat x$)", "x_tilde": "log survey income ($\\tilde x$)",
                                    "phan_du": f"Residual at the {MIN_J}"}
    pv = lambda v: (f"\\textbf{{{so(v, 3)}}}" if v < .05 else so(v, 3)) if v >= 0.001 else LT001
    L = [f"{TB[b]} & " + " & ".join(pv(M[Y][b][t]["p"]) for Y in ("2022", "2024") for t in ("LFUR", "LFST")) + "\\\\" for b in TB]
    p43b = os.path.join(UD, "ket_qua_a43b.json")
    if os.path.exists(p43b):
        M2 = json.load(open(p43b)); L.append("Residual at the QML estimate & " + " & ".join(pv(M2[Y][t]["p"]) for Y in ("2022", "2024") for t in ("LFUR", "LFST")) + "\\\\")
    open(os.path.join(H, "bang_mw.tex"), "w").write("\n".join(L) + "\n")
p26 = os.path.join(UD, "ket_qua_a26b.json")
if os.path.exists(p26):
    B = json.load(open(p26)); L = []
    for k in B:
        b = B[k]; L.append(f"{so(b['f'], 2)} & {b['so_dia_ban_tb']:,.0f} & {b['so_ho_tb']:,.0f} & {so(b['tid_sao_tv'])} & {so(b['tid_sao_vuot'])} & {so(b['tr1_hac100_tv'])} & {so(b['chan_ati_hac100'])}\\\\")
    open(os.path.join(H, "bang_ngansach.tex"), "w").write("\n".join(L) + "\n")
print("done mw ngansach")
