# -*- coding: utf-8 -*-
"""Tải từ OpenStreetMap (Overpass API) vị trí nhà máy nhiệt điện (power=plant, plant:source than/khí/dầu) và cảng biển
(landuse=port, industrial=port, harbour=yes) trong Việt Nam. Dùng để che ánh sáng ban đêm của nguồn điểm lớn."""
import json, urllib.request, urllib.parse, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nguon_diem"); os.makedirs(D, exist_ok=True); os.chdir(D)
q = """[out:json][timeout:300];area["ISO3166-1"="VN"][admin_level=2]->.a;
(nwr["power"="plant"]["plant:source"~"coal|gas|oil|diesel"](area.a);
 nwr["landuse"="port"](area.a); nwr["industrial"="port"](area.a); nwr["harbour"="yes"](area.a););out center tags;"""
r = urllib.request.urlopen(urllib.request.Request("https://overpass-api.de/api/interpreter", data=urllib.parse.urlencode({"data": q}).encode(),
                           headers={"User-Agent": "research-script"}), timeout=400).read()
d = json.loads(r); json.dump(d, open("osm_nguon_diem.json", "w")); print(len(d["elements"]))
