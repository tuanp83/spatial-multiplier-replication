# -*- coding: utf-8 -*-
"""a46: ước lượng với ba ma trận gió 6–12 giờ trước lần bay qua
(a24b, W_gio_612_<năm>.npz), không/có mật độ, HAC 50 và 100 km. So sánh ma trận bằng J = min AR ở cùng số mô-men (K = 4),
không bằng T̃ρ(1). Ra ket_qua_a46.json. Một tiến trình."""
import os, sys, json, numpy as np, scipy.sparse as sp
UD = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, UD)
sys.argv = [sys.argv[0], "khong_nhom"]
import a22_chay_v2 as A
A.F = os.path.join(UD, "ket_qua_a46.json"); A.FN = os.path.join(UD, "ket_qua_a46_duong_cong.npz"); A.out.clear(); A.cong.clear()
V2 = os.path.join(UD, "..", "data", "v2")


def W_gio_612(Y, kieu, gid):
    z = np.load(os.path.join(V2, f"W_gio_612_{Y}.npz"), allow_pickle=True); pos = {k: i for i, k in enumerate(z["GID_2"])}
    idx = np.array([pos[k] for k in gid]); inv = -np.ones(len(z["GID_2"]), int); inv[idx] = np.arange(len(idx))
    I, J, f = inv[z["I"]], inv[z["J"]], z[kieu]; ok = (I >= 0) & (J >= 0); n = len(idx)
    M = sp.csr_matrix((f[ok], (I[ok], J[ok])), shape=(n, n)); rs = np.asarray(M.sum(1)).ravel(); assert (rs > 0).all()
    return sp.diags(1 / rs) @ M


A.W_gio = W_gio_612
for Y in ("2022", "2024"):
    for wk in ("xuoi", "nguoc", "doi_xung"):
        for md in (False, True):
            A.chay(f"{Y}_gio612_{wk}{'_md' if md else ''}", Y, W_spec="gio_" + wk, mat_do=md, luu=True, kieu=("hac50", "hac100"))
print("xong a46")
