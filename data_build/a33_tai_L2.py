# -*- coding: utf-8 -*-
"""a33: tải TROPOMI NO2 cấp 2 (S5P_L2__NO2____HiR v2, GES DISC) cắt theo Việt Nam qua OPeNDAP.
Mỗi quỹ đạo: (1) đọc thưa vĩ/kinh độ (mỗi 10 hàng quét, 5 cột) để tìm các hàng quét giao khung 101,5–110,5°Đ, 7,5–24,5°B;
(2) tải 4 biến trên các hàng đó: cột NO2 đối lưu, qa_value, 4 góc vĩ/kinh độ. Tải tuần tự, tiếp tục được khi chạy lại.
Token Earthdata (bearer token) đọc từ biến môi trường EARTHDATA_TOKEN (không in ra)."""
import os, sys, json, time, urllib.request, urllib.parse
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
import numpy as np, h5py

OUT = os.path.join(RAW, "L2_VN"); COL = "C2089270961-GES_DISC"
TOK = os.environ.get("EARTHDATA_TOKEN", "").strip()
if not TOK: sys.exit("Set the environment variable EARTHDATA_TOKEN to a NASA Earthdata Login bearer token.")
HDR = {"Authorization": "Bearer " + TOK}
LAT, LON = (7.5, 24.5), (101.5, 110.5)


def get(url, auth=True, n=4, timeout=300):
    for k in range(n):
        try:
            rq = urllib.request.Request(url, headers=HDR if auth else {})
            with urllib.request.urlopen(rq, timeout=timeout) as r: return r.read()
        except Exception as e:
            err = e; time.sleep(5 * (k + 1))
    raise err


def danh_sach(Y):
    f = os.path.join(OUT, f"danh_sach_{Y}.json")
    if os.path.exists(f): return json.load(open(f))
    out, hdr_after = [], None
    while True:
        q = urllib.parse.urlencode(dict(collection_concept_id=COL, temporal=f"{Y}-01-01T00:00:00Z,{Y}-12-31T23:59:59Z",
                                        bounding_box="102,8,110,24", page_size=2000, sort_key="start_date"))
        rq = urllib.request.Request("https://cmr.earthdata.nasa.gov/search/granules.json?" + q, headers={"CMR-Search-After": hdr_after} if hdr_after else {})
        with urllib.request.urlopen(rq, timeout=120) as r:
            d = json.load(r)["feed"]["entry"]; hdr_after = r.headers.get("CMR-Search-After")
        out += [e["title"].split(":", 1)[1] for e in d]
        if len(d) < 2000 or not hdr_after: break
    json.dump(out, open(f, "w")); return out


def ce(s): return urllib.parse.quote(s, safe="")


def mot_tep(name, Y):
    dst = os.path.join(OUT, Y, name.replace(".nc", ".nc4")); skip = dst + ".khong_giao"
    if os.path.exists(dst) or os.path.exists(skip): return "da co"
    base = f"https://opendap.earthdata.nasa.gov/collections/{COL}/granules/S5P_L2__NO2____HiR.2%3A{name}"
    import re
    dmr = get(base + ".dmr").decode("utf-8", "ignore"); ns = int(re.search(r'<Dimension name="scanline" size="(\d+)"', dmr).group(1))
    b = get(base + ".dap.nc4?dap4.ce=" + ce(f"/PRODUCT/latitude[0][0:10:{ns - 1}][0:112:449];/PRODUCT/longitude[0][0:10:{ns - 1}][0:112:449]"))
    tmp = dst + ".tmp"; open(tmp, "wb").write(b)
    with h5py.File(tmp, "r") as f: la = f["PRODUCT/latitude"][0]; lo = f["PRODUCT/longitude"][0]
    os.remove(tmp)
    m = (la > LAT[0]) & (la < LAT[1]) & (lo > LON[0]) & (lo < LON[1]); r = np.where(m.any(1))[0]
    if len(r) == 0: open(skip, "w").write("0"); return "khong giao"
    r0 = max(int(r.min()) * 10 - 10, 0); r1 = min(int(r.max()) * 10 + 10, ns - 1)
    R = f"[0][{r0}:{r1}][0:449]"; G = "/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/"
    q = ";".join([f"/PRODUCT/nitrogendioxide_tropospheric_column{R}", f"/PRODUCT/qa_value{R}", f"{G}latitude_bounds{R}[0:3]", f"{G}longitude_bounds{R}[0:3]"])
    b = get(base + ".dap.nc4?dap4.ce=" + ce(q))
    open(tmp, "wb").write(b)
    with h5py.File(tmp, "r") as f: f["PRODUCT/nitrogendioxide_tropospheric_column"].shape
    os.replace(tmp, dst); return f"{r0}-{r1}"


if __name__ == "__main__":
    for Y in sys.argv[1:] or ["2022", "2024"]:
        os.makedirs(os.path.join(OUT, Y), exist_ok=True); L = danh_sach(Y); print(Y, "so quy dao", len(L), flush=True); t0 = time.time()
        for i, nm in enumerate(L):
            try: s = mot_tep(nm, Y)
            except Exception as e: s = "LOI " + repr(e)[:120]
            print(Y, i + 1, len(L), nm[20:35], s, round(time.time() - t0), flush=True)
    print("xong a33")
