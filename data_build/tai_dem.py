# -*- coding: utf-8 -*-
"""Độ cao Copernicus DEM GLO-90 (ESA), đọc từ kho mở AWS (COG), lấy mẫu thưa về lưới 1/120° (~0,9 km) cho
khung 8–24°N, 102–110°E. Ô biển không có tệp thì để trống. Ra: dem_1_120.npz (lat giảm dần, lon tăng dần, z mét)."""
import numpy as np, rasterio, os
from rasterio.enums import Resampling
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dem"); os.makedirs(D, exist_ok=True); os.chdir(D)
N = 120; Z = np.full((16 * N, 8 * N), np.nan, np.float32)
for la in range(8, 24):
    for lo in range(102, 110):
        nm = f"Copernicus_DSM_COG_30_N{la:02d}_00_E{lo:03d}_00_DEM"
        u = f"/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/{nm}/{nm}.tif"
        try:
            with rasterio.open(u) as s: a = s.read(1, out_shape=(N, N), resampling=Resampling.average)
        except Exception as e: continue
        r0 = (23 - la) * N; c0 = (lo - 102) * N; Z[r0:r0 + N, c0:c0 + N] = a; print(nm, flush=True)
lat = 24 - (np.arange(16 * N) + .5) / N; lon = 102 + (np.arange(8 * N) + .5) / N
np.savez_compressed("dem_1_120.npz", z=Z, lat=lat, lon=lon); print("xong", np.isfinite(Z).mean())
