"""two-panel map, Level-2 tropospheric NO2 and survey income by district, 2024.
Run: python tables_figures/ve_ban_do_jrs_en.py [application_dir]  (default: ../application)"""
import os, sys
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")  # replication package: raw inputs (see README)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

UD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "application")
GADM = os.path.join(RAW, "gadm41_VNM.gpkg")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_ban_do")

dv = pd.read_csv(os.path.join(UD, "..", "data", "v2", "don_vi_2024.csv"))
g = gpd.read_file(GADM, layer="ADM_ADM_2")[["GID_2", "geometry"]]
g = g.merge(dv, on="GID_2", how="inner")
assert len(g) == 708, len(g)
g = g.to_crs(32648)

MOL = 6.02214076e23 / 1e4 / 1e15          # mol/m^2 -> 10^15 molecules/cm^2
g["no2_hien"] = g["no2"] * MOL
g["thu_nhap"] = np.exp(g["x_tilde"]) / 1000  # million VND/month

XAM = "#d9d9d9"
VIEN = "#ffffff"


def lop(cot, cmap_ten, ax, nhan, so_lop=6, dinh_dang="{:.1f}"):
    v = g[cot].dropna().values
    bien = np.unique(np.quantile(v, np.linspace(0, 1, so_lop + 1)))
    mau = plt.get_cmap(cmap_ten)(np.linspace(0.18, 0.95, len(bien) - 1))
    cmap = ListedColormap(mau)
    norm = BoundaryNorm(bien, cmap.N)
    thieu = g[g[cot].isna()]
    if len(thieu):
        thieu.plot(ax=ax, color=XAM, edgecolor=VIEN, linewidth=0.1, hatch="////", rasterized=True)
    g[g[cot].notna()].plot(ax=ax, column=cot, cmap=cmap, norm=norm,
                           edgecolor=VIEN, linewidth=0.1, rasterized=True)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02,
                      ticks=bien, spacing="uniform")
    cb.ax.set_xticklabels([dinh_dang.format(b) for b in bien], fontsize=6.5)
    cb.set_label(nhan, fontsize=7.5)
    cb.outline.set_linewidth(0.4)
    ax.set_axis_off()
    return len(thieu)


# city position: centroid of the union of the province's districts
def tam(tinh):
    c = g[g.tinh == tinh].geometry.union_all().centroid
    return c.x, c.y

# (label, data key in column g.tinh [Vietnamese, must match the data], offset)
TP = [("Hanoi", "Hà Nội", (-260e3, 40e3)), ("Hai Phong", "Hải Phòng", (150e3, -40e3)),
      ("Da Nang", "Đà Nẵng", (130e3, 30e3)), ("Ho Chi Minh City", "Hồ Chí Minh", (-60e3, -170e3))]

plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, axs = plt.subplots(1, 2, figsize=(6.4, 6.0))
lop("no2_hien", "Oranges", axs[0],
    "Tropospheric NO$_2$ column ($10^{15}$ molecules/cm$^2$)", dinh_dang="{:.1f}")
n_thieu = lop("thu_nhap", "Blues", axs[1],
              "Income (million VND/person/month)", dinh_dang="{:.1f}")
axs[0].set_title("(a) Tropospheric NO$_2$, 2024", fontsize=8.5, loc="left")
axs[1].set_title("(b) Income estimated from VHLSS, 2024", fontsize=8.5, loc="left")
for ax in axs:
    for ten, tinh, (dx, dy) in TP:
        x, y = tam(tinh)
        ax.plot([x], [y], marker="o", ms=2.2, mfc="none", mec="#222222", mew=0.6)
        ax.annotate(ten, (x, y), xytext=(x + dx, y + dy), fontsize=6.5, color="#222222",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555"))
axs[1].legend(handles=[Patch(facecolor=XAM, edgecolor="#999999", hatch="////", lw=0.3,
                             label=f"No surveyed households ({n_thieu} districts)")],
              loc="lower left", fontsize=6.5, frameon=False)
# inset: East Sea with the Hoang Sa and Truong Sa archipelagos (outside the sample, no data)
VN0 = gpd.read_file(GADM, layer="ADM_ADM_0")
NE = gpd.read_file(os.path.join(RAW, "ne_10m_admin_0_countries.geojson"))
TS = NE[NE["NAME"] == "Spratly Is."]
for ax in axs:
    ia = ax.inset_axes([-0.02, 0.27, 0.30, 0.34])
    VN0.plot(ax=ia, color="#bdbdbd", edgecolor="none", rasterized=True)
    TS.plot(ax=ia, color="#636363", edgecolor="#636363", linewidth=0.6)
    ia.plot([111.2, 111.6, 112.0, 112.3, 112.7], [16.5, 16.9, 16.3, 16.0, 16.6], ls="none", marker="s", ms=1.6, color="#636363")
    ia.plot([114.3, 114.9, 115.5], [10.4, 10.9, 9.9], ls="none", marker="s", ms=1.6, color="#636363")
    ia.text(112.0, 17.5, "Hoang Sa Is.", fontsize=5.2, ha="center")
    ia.text(114.6, 11.6, "Truong Sa Is.", fontsize=5.2, ha="center")
    ia.text(111.3, 6.8, "no data", fontsize=4.8, ha="center", style="italic", color="#444444")
    ia.set_xlim(104.5, 118.0); ia.set_ylim(6.0, 23.6); ia.set_aspect("equal")
    ia.set_xticks([]); ia.set_yticks([])
    for sp_ in ia.spines.values(): sp_.set_linewidth(0.4); sp_.set_color("#777777")
    ia.set_facecolor("white")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT + ".pdf", dpi=300)   # polygons rasterized at 300 dpi; text and axes stay vector
fig.savefig(OUT + ".png", dpi=200)
print("done map", n_thieu)
