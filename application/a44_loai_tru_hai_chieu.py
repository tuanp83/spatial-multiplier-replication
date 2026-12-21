# -*- coding: utf-8 -*-
"""a44: độ nhạy điều kiện loại trừ hai chiều kiểu Conley–Hansen–Rossi:
y_γ = y − γ x̂ − γ_W W x̂ (W cơ sở trên các huyện có hộ), γ ∈ {−0,10..0,15}, γ_W ∈ {−0,15..0,15}, bước 0,05.
Chỉ tính T̃ρ(1) với HAC 100 km (Mệnh đề 2: tập tác động tổng bị chặn khi và chỉ khi T̃ρ(1) > c_{K−1}). Một tiến trình."""
import os, sys, json, numpy as np
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
A.F = os.path.join(UD, "ket_qua_a44.json"); A.out.clear(); A.cong.clear()
G = (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15); GW = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
doc_goc = A.doc2; HIEN = {}


def doc_moi(Y, tien_to=""):
    dv, hh = doc_goc(Y, tien_to)
    keep = dv.co_nhan.values == 1; sub = dv[keep].reset_index(drop=True); W = A.dung_W(sub, "knn6", Y)
    xh = sub.xhat.values - sub.xhat.mean(); g, gw = HIEN["g"]
    yg = np.full(len(dv), np.nan); yg[keep] = sub.y.values - g * xh - gw * (W @ xh); dv["y_g"] = yg
    return dv, hh


def chi_tr1(self, RG, AG, m=None, tam_bt=(0.5, 0.0)):
    return dict(tr1=float(self.T_rho(1.0, tam_bt)[0]), Tr=[], Ta=[])


A.doc2 = doc_moi; A.AR.duong_cong = chi_tr1
for Y in ("2022", "2024"):
    for g in G:
        for gw in GW:
            HIEN["g"] = (g, gw); nm = f"{Y}_g{g:+.2f}_gw{gw:+.2f}"
            A.chay(nm, Y, ycol="y_g", kieu=("hac100",))
print("xong a44")
