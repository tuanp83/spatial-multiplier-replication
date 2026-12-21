# -*- coding: utf-8 -*-
"""Ứng dụng, bước 1 (python hệ thống, có h5py): đọc VNP46A4 năm 2022 (AllAngle_Composite_Snow_Free, nW·cm⁻²·sr⁻¹),
ghép ba ô h28v06–v08, cắt khung Việt Nam, lưu du_lieu/viirs2022.npz (rad, lat, lon). Giá trị lấp đầy (65535) → NaN."""
import h5py, glob, numpy as np, os, sys
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
Y = sys.argv[1] if len(sys.argv) > 1 else "2022"
H = os.path.dirname(os.path.abspath(__file__)); P = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/"
R, LA, LO = [], [], None
for f in sorted(glob.glob(os.path.join(RAW, "VNP46A4", "VNP46A4.A") + Y + "001.h28v0[678]*.h5")):
    with h5py.File(f) as h:
        r = h[P + "AllAngle_Composite_Snow_Free"][:].astype(np.float32); la = h[P + "lat"][:]; lo = h[P + "lon"][:]
    r[r >= 6553.5] = np.nan; R.append(r); LA.append(la); LO = lo
rad = np.vstack(R); lat = np.concatenate(LA)
i = (lat >= 8.0) & (lat <= 23.5); j = (LO >= 102.0) & (LO <= 110.0)
np.savez_compressed(os.path.join(H, "..", "data", "viirs" + Y + ".npz"), rad=rad[np.ix_(i, j)], lat=lat[i], lon=LO[j])
print(rad[np.ix_(i, j)].shape, np.nanpercentile(rad[np.ix_(i, j)], [50, 99]))
