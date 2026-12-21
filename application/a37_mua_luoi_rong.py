# a37 (21/12): 2024 NO2 mùa mưa, HAC 100: T̃ρ(1)=7,823 > 7,815 nhưng tập chạm biên lưới [-10;10]; tính lại trên lưới a0 mở rộng tới -200 để có cận dưới. Không đổi cấu hình. Một tiến trình.
import sys, os, json, numpy as np
sys.argv = [sys.argv[0], "khong_nhom"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a22_chay_v2 as A
A.F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ket_qua_a37.json"); A.out.clear()
A.AG = np.round(np.concatenate([np.arange(-200, -10, 0.5), np.arange(-10, 10.0001, 0.05)]), 2)
A.chay("2024_y_mua", "2024", ycol="y_mua", kieu=("hac100",))
q = A.out["2024_y_mua"]["hac100"]; print(json.dumps({k: q[k] for k in ("tr1", "cs_ati_m1", "cham_bien_m1", "pJ")}))
