# -*- coding: utf-8 -*-
"""Tải gió ERA5 (reanalysis-era5-single-levels, CDS) u, v ở độ cao 100 m, các giờ 18–23 và 00–02 UTC (gió 6–12 giờ trước lần bay qua; nối với tệp 03–06 UTC thành chuỗi 18–06 UTC;
trước thời điểm bay qua của TROPOMI khoảng 13:30), vùng Việt Nam [24N, 102E, 8N, 110E], 0,25°, năm 2022 và 2024.
Khóa CDS: cấu hình chuẩn của thư viện cdsapi (biến môi trường CDSAPI_URL, CDSAPI_KEY hoặc tệp cấu hình mặc định của cdsapi). Chạy lại được: bỏ qua năm đã có."""
import os, sys, time, cdsapi
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "gio"); os.makedirs(D, exist_ok=True); os.chdir(D)
c = cdsapi.Client(quiet=True, progress=False)   # URL/khóa lấy từ cấu hình chuẩn của cdsapi
for y in sys.argv[1:] or ['2022', '2024']:
    out = f'era5_uv100_dem_{y}.nc'
    if os.path.exists(out): print('da co', out, flush=True); continue
    req = {'product_type': ['reanalysis'], 'variable': ['100m_u_component_of_wind', '100m_v_component_of_wind'],
           'year': [y], 'month': [f'{m:02d}' for m in range(1, 13)], 'day': [f'{d:02d}' for d in range(1, 32)],
           'time': ['00:00', '01:00', '02:00', '18:00', '19:00', '20:00', '21:00', '22:00', '23:00'], 'area': [24, 102, 8, 110],
           'data_format': 'netcdf', 'download_format': 'unarchived'}
    for k in range(3):
        try:
            c.retrieve('reanalysis-era5-single-levels', req, out + '.tmp'); os.replace(out + '.tmp', out)
            print('xong', out, os.path.getsize(out), flush=True); break
        except Exception as e:
            print('loi', out, repr(e)[:400], flush=True); time.sleep(30)
print('HOAN TAT', flush=True)
