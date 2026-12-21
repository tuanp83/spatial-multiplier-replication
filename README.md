# Replication code

Code for the paper **"When Do the Data Identify the Spatial Multiplier? Total Impacts in Spatial Durbin Models, with an
Application to Economic Activity and Air Pollution in Vietnam"** and its Supplementary Material.

This package contains code only. It contains no data and no results. Some inputs are restricted or cannot be redistributed
(see *Data sources*). Code comments are partly in Vietnamese. In comments, `du_lieu/` means the folder `data/` of this
package, and `ket_qua_*.json` are result files written next to the script that produces them.

## Layout

```
replication_code/
  run_all.sh            full pipeline, sequential (stages: data | application | simulations | tables | all)
  requirements.txt      Python packages (versions used for the paper)
  data_build/           downloads and construction of the district data set  -> writes data/
  application/          estimation, inference, robustness, application-based Monte Carlo -> application/ket_qua_*.json|npz|npy
  simulations/          lattice (and 659-district) Monte Carlo of the Supplement -> simulations/ket_qua/*.json
  tables_figures/       table bodies bang_*.tex and figures fig_*.pdf/png of the paper and Supplement
  data/                 (not included) put the inputs here, see below
```

## Software

* Python 3.9.6 with the packages in `requirements.txt` (`pip install -r requirements.txt` inside a virtual environment).
  Scripts are run with `python -I` (isolated mode), so packages must be installed in the interpreter's own environment,
  not in the user site directory. `PyMuPDF` is only needed by `data_build/trich_bieu1.py`.
* No R, Stata or Matlab code is needed for the paper's results. The SCPC low-frequency weights of Müller and Watson
  (2022, 2023) are computed by `application/scpc_weights.py` (included).
* zsh (required by the `.sh` scripts).

**Single process.** Every computation was run as one process at a time with one BLAS/OpenMP thread. Do the same:

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

`run_all.sh` sets these variables and runs the steps one after another. Do not start several scripts in parallel:
several scripts rewrite `data/v2/*.csv` in place and several append to the same result files.

## Data sources and access

| Input | Source and access | Expected location |
|---|---|---|
| VHLSS 2022 and 2024 household microdata (income, household size, weights, codes of province/district/commune/enumeration area) | Viet Nam Household Living Standards Survey, General Statistics Office of Vietnam (GSO). **Restricted**: obtained from GSO under a data use agreement; not redistributable. Requests go to GSO. | `data/raw/VHLSS2022/Ho_ThongTinHo.dta`, `weight2022.dta`; `data/raw/VHLSS2024/Ho_ThongTinHo.dta`, `Ho_ThanhVien.dta`, `weight2024_ver2.dta` |
| District boundaries GADM 4.1 (level 2) | gadm.org. Free for academic use; **may not be redistributed**. Download `gadm41_VNM.gpkg` (layer `ADM_ADM_2`) and `gadm41_VNM_2.json`. | `data/raw/gadm41_VNM.gpkg`, `data/raw/gadm41_VNM_2.json` |
| Night-time lights, NASA Black Marble VNP46A4 (annual, collection 2), tiles h28v06, h28v07, h28v08 | NASA LAADS DAAC (free Earthdata Login). Downloaded manually; no download script. | `data/raw/VNP46A4/VNP46A4.A2022001.h28v0[678].*.h5` and `A2024001` |
| TROPOMI S5P level-2 NO2 (`S5P_L2__NO2____HiR`, v2), collection C2089270961-GES_DISC | NASA GES DISC, subset via OPeNDAP by `data_build/a33_tai_L2.py`. Needs a NASA Earthdata Login bearer token in the environment variable `EARTHDATA_TOKEN`. | `data/raw/L2_VN/<year>/` (written by a33) |
| TROPOMI level-3 monthly NO2, 0.1°, QA ≥ 0.75, version 2.4 (NASA HAQAST product `HAQ_TROPOMI_NO2_GLOBAL_QA75_L3_Monthly`) | NASA, free. Downloaded manually (12 monthly files per year; variables `Latitude`, `Longitude`, `Tropospheric_NO2`, `Number_obs`). | `data/raw/HAQ_M_L3/HAQ_TROPOMI_NO2_GLOBAL_QA75_L3_Monthly_MMYYYY_V2.4_*.nc4` |
| Monthly 0.1° NO2 panel used only for the "nearest-cell" assignment series `y_cu` (robustness) | Built from the level-3 monthly files above; arrays `months` (`YYYYDDD`), `lat`, `lon`, `rad` (months × cells). The builder script is not part of this package (see *Known gaps*). | `data/raw/TROPOMI_grid01/panel.npz` |
| ERA5 hourly 100 m wind (u, v), 2022 and 2024 | Copernicus Climate Data Store, `reanalysis-era5-single-levels`; downloaded by `tai_era5_gio.py` and `tai_era5_gio_dem.py`. Credentials come from the standard configuration of the `cdsapi` library (environment variables `CDSAPI_URL` and `CDSAPI_KEY`, or the library's default configuration). | `data/gio/era5_uv100_<year>.nc`, `era5_uv100_dem_<year>.nc` |
| Copernicus DEM GLO-90 | ESA / Copernicus, open data on AWS; read by `tai_dem.py`. | `data/dem/dem_1_120.npz` |
| 2019 Population and Housing Census, complete results, Table 1 (population by district, urban/rural) | GSO publication (PDF). `trich_bieu1.py` extracts the table (pages 10–43). | PDF: `data/raw/census2019_table1.pdf`; output `data/raw/tdt2019_huyen.csv` |
| District code crosswalk, GSO 2018 district list → GADM 4.1 (`tinh`, `huyen`, `ten_tinh_TCTK`, `ten_huyen_TCTK`, `GID_2`, `trong_so`) | Built by the authors from the GSO administrative unit list and GADM 4.1; not in this code-only package (see *Known gaps*). | `data/raw/huyen_TCTK2018_sang_G3.csv` |
| Commune and district lists of 15/10/2017 (codes, `parent_code`) | Open repository `madnh/hanhchinhvn` (GitHub), commit `21d152eb0f`, derived from the GSO administrative unit list; commune file saved as `xa2017.json`, district file as `huyen2017.json`. Used by `a39` to map commune codes to 2017 districts. | `data/raw/dvhc/xa2017.json`, `data/raw/dvhc/huyen2017.json` |
| OpenStreetMap: Vietnam extract (Geofabrik "free" GeoPackage) for industrial zones; Overpass API query for thermal power plants and ports | © OpenStreetMap contributors, **ODbL**. `b5_osm_huyen.py` builds `osm_kcn.gpkg` (first layer `kcn_ten` is used); `tai_osm.py` queries Overpass. Snapshots used for the paper: Geofabrik extract downloaded 13/12/2026; Overpass query run 20/12/2026 (later snapshots differ, so `run_all.sh` skips the download when the file exists). | `data/raw/osm/vietnam-latest-free.gpkg.zip` → `data/raw/osm_kcn.gpkg`; `data/nguon_diem/osm_nguon_diem.json` |
| District population 2019 from citypopulation.de (columns `level`, `code`, `pop2019`) | citypopulation.de; used only as a cross-check of the Census density (`a20`) and in `a21`, but `a20` reads it and stops if it is missing. | `data/raw/dan_so_huyen_2019_citypopulation.csv` |
| Natural Earth 1:10m admin-0 countries | naturalearthdata.com, public domain; background of the map figure. | `data/raw/ne_10m_admin_0_countries.geojson` |
| Inputs of the 659-district Monte Carlo designs (`W.npz`, `don_vi.csv`, `don_vi.gpkg`, `cams_eac4_2020.csv`, `phat_thai_2010_2020.csv`) | District geography with 2019 Census population, GHSL built-up share, CAMS EAC4 reanalysis and CAMS-GLOB-ANT gridded emissions. Built by `data_build/simulation_inputs/s01_districts.py` (Python), `s02_cams.R` and `s03_emissions.R` (R, packages `terra`, `data.table`) from district polygons (`data/raw/districts/districts_geo.pkl`, `adm2.geojson`), the Census 2019 tables, the CAMS EAC4 surface file and the CAMS-GLOB-ANT rasters. Optional for the Supplement: the reported simulations (m01, m02, m03, m08 part A, m13, m21) use lattice designs only, and when `data/simulation_inputs/W.npz` is absent these scripts skip the district-map designs (`vn_*`, `VN_*`) with a message; seeds are tied to the design index, so the lattice results are identical either way. m04, m05, m07, m09–m12, m16–m20 and part B of m08 need these inputs. | `data/simulation_inputs/` |

## Order of execution

`./run_all.sh` (or one stage at a time: `./run_all.sh data`, `application`, `simulations`, `tables`). Logs go to `logs/`.
`./run_all.sh supplement_sims` reruns only the lattice Monte Carlo of the Supplement and rebuilds its four tables and
three figures; it needs no external data.

1. **Data** (`data_build/`, writes `data/`). Downloads: `trich_bieu1.py <census pdf>`, `b5_osm_huyen.py`, `tai_osm.py`, `tai_dem.py`,
   `tai_era5_gio.py`, `tai_era5_gio_dem.py`, `a33_tai_L2.py`. Then, in this order (several steps rewrite `data/v2/*.csv` in place):
   `a01_viirs_doc.py 2022|2024` → `a02_dung_du_lieu.py 2022|2024` → `a20_du_lieu_v2.py` → `a28_don_vi_gop.py` → `a24_W_gio.py` →
   `a24b_W_gio_6_12.py` → `a34_L2_huyen.py` → `a35_doi_co_so_L2.py` (switches the baseline NO2 to level 2; refuses to run twice) →
   `a39_ghep_xa.py sua` (households matched to districts by commune code) → `a40_gop_sau_a39.py` → `a20c_y_cu_708.py`.
2. **Application** (`application/`): `a45` → `a22 chinh` → `a38` → `a22 gio|loai_tru|vung|gop|ht708|diem_gay` → `a31` → `a25` → `a32` →
   `a37` → `a29` → `a26` → `a26b` → `a43` → `a43b` → `a42` → `a41` → `a44` → `a46` → `a49` → `a50 200` → `a51 300` → `a41b 500` → `a48` →
   `a47 cbar omega0 bang_thong bien_doi`. `a21`, `a23` and `a31b` are earlier or diagnostic runs, kept for completeness.
3. **Simulations** (`simulations/`, writes `simulations/ket_qua/`): m01–m22 with the replication counts given in `run_all.sh`.
4. **Tables and figures**: `tables_figures/dung_bang_hinh.sh`.

Shared modules: `application/ud_chung.py`, `ud2.py` (current optimiser), `ud2_v1.py` (first version, used only by `a31b`),
`scpc_weights.py`; `a22_chay_v2.py` is also imported as a module by a31, a37, a42–a50. `simulations/chung2.py`, `g3_v2.py`,
`g3_sigma_h.py`, `g3_design.py`, `thiet_ke_mc.py` (designs); `application/ud_chung.py` imports `simulations/chung2.py`.

## Script → output map

### Paper (main text)

| Output | Produced by | Results used |
|---|---|---|
| Figure `fig_ban_do` (map of NO2 and survey income, 2024) | `tables_figures/ve_ban_do_jrs_en.py` | `data/v2/don_vi_2024.csv`, GADM, Natural Earth |
| Table `bang_mc_chinh12` (Monte Carlo on the real 2024 geometry) | `tao_bang_jrs12_en.py` | `ket_qua_a51.json` (a51) |
| Table `bang_chinh12` (main results with physical controls, HAC 100 km and SCPC) | `tao_bang_jrs12_en.py` | `ket_qua_a22.json` (a22 chinh), `ket_qua_a42_tom_tat.json` (a42), `ket_qua_a48.json` (a48), `ket_qua_a47_tom_tat.json` (a47), `ket_qua_a37.json` (a37) |
| Table `bang_qml_slx12` (QML, SLX, SDEM) | `tao_bang_jrs12_en.py` | `ket_qua_a49.json` (a49) |
| Table `bang_do_nhay_ps12` (variance and light-transformation sensitivity) | `tao_bang_jrs12_en.py` | `ket_qua_a47_tom_tat.json` (a47), `ket_qua_a22.json`, `ket_qua_a42_tom_tat.json` |
| Table `bang_phan_du12` (why estimators differ) | `tao_bang_jrs12_en.py` | `ket_qua_a48_tom_tat.json` (a48; reuses a43), `ket_qua_a22.json` |
| Table `bang_co_hoc12` (mechanical part of ρ) | `tao_bang_jrs12_en.py` | `ket_qua_a50.json` (a50) |
| Figure `fig_duong_cong` (T̃_ρ(ρ0), T̃_ATI(a0) curves), Figure `fig_dac_ta` (specification chart) | `ve_hinh_jrs_en.py` | `ket_qua_a22.json`, `ket_qua_a22_duong_cong.npz` (a22), `ket_qua_a37.json` |
| Figure `fig_luoi_loai_tru` (two-way exclusion sensitivity) | `ve_luoi_loai_tru_en.py` | `ket_qua_a44.json` (a44) |

### Supplementary Material

| Output | Produced by | Results used |
|---|---|---|
| Table `bang_kichthuoc`, Figure `fig_kichthuoc` (size) | `tao_bang_mo_phong_en.py`; `ve_hinh_si_en.py` | `simulations/ket_qua/m01_kich_thuoc.json` (m01) |
| Table `bang_dodai` (length of confidence sets) | `tao_bang_mo_phong_en.py` | `m02_do_dai.json` (m02), `m08_kiem_bo_sung.json` (m08) |
| Table `bang_thongtin`, Figure `fig_thongtin` (predicted vs observed unboundedness) | `tao_bang_mo_phong_en.py`; `ve_hinh_si_en.py` | `m03_thong_tin.json` (m03) |
| Table `bang_luc` (power, length, QML) | `tao_bang_mo_phong_en.py` | `m13_luc_so_sanh.json` (m13) |
| Figure `fig_luc` (power curves) | `ve_luc_en.py` | `m21_luc_1000.json` (m21) |
| Table `bang_mc_day` (dense-information Monte Carlo by shock range) | `tao_bang_jrs_en.py` | `ket_qua_a41.json` (a41) |
| Table `bang_chinh_jrs` (generated but not used in the current manuscript; superseded by `bang_chinh12`), `bang_phuong_sai_si` (other variance estimators, actual size) | `tao_bang_jrs_en.py` | `ket_qua_a22.json`, `ket_qua_a42_tom_tat.json`; `bang_phuong_sai_si` also `ket_qua_a41.json` (actual size) |
| Table `bang_bac_hai_jrs` (second-moment and QML) | `tao_bang_jrs_en.py` | `ket_qua_a22.json` |
| Table `bang_gio_jrs` (wind matrices, two time windows) | `tao_bang_jrs_en.py` | `ket_qua_a22.json` (a22 gio; W from a24), `ket_qua_a46.json` (a46; W from a24b) |
| Tables `bang_vung_jrs_2022`, `bang_vung_jrs_2024` (robustness) | `tao_bang_jrs_en.py` | `ket_qua_a22.json` (a22 vung, loai_tru, gop, ht708) |
| Table `bang_diem_gay_jrs` (breakdown points of the exclusion restriction) | `tao_bang_jrs_en.py` | `ket_qua_a31.json` (a31), `ket_qua_a22.json` (a22 diem_gay, loai_tru) |
| Table `bang_sai_phan_jrs` (first differences 2022–2024) | `tao_bang_jrs_en.py` | `ket_qua_a25.json` (a25) |
| Table `bang_mw` (Müller–Watson LFUR/LFST) | `tao_bang_jrs_en.py` | `ket_qua_a43.json` (a43), `ket_qua_a43b.json` (a43b) |
| Table `bang_ngansach`, Figure `fig_ngansach` (survey budget) | `tao_bang_jrs_en.py`; `ve_hinh_jrs_en.py` | `ket_qua_a26b.json` (a26b) |
| Table `bang_chi2K2_si12` (χ²_{K−2} sets) | `tao_bang_jrs12_en.py` | `ket_qua_a22.json` |
| Figure `fig_phan_du` (residual map, 2022) | `ve_hinh_jrs_en.py` | `ket_qua_a22_duong_cong.npz`, `ket_qua_a22_2022_co_ban_gid.npy` (a22 chinh), `data/v2/don_vi.gpkg` |
| Table `bang_ghep_xa` (household re-assignment by commune code) | static file `tables_figures/bang_ghep_xa.tex`, assembled from `data_build/ket_qua_a39_sua.json` (a39) | — |

Other result files feed the text or later steps: `ket_qua_a38.json` (level-2 scale, used by a41/a41b), `ket_qua_a32.json`
(pooled years), `ket_qua_a29.json` (summary), `ket_qua_a45.json` (10 km mask), `ket_qua_a26.json`, `ket_qua_a41b.json`,
`ket_qua_a28.json`, `ket_qua_a34.json`, `ket_qua_a35.json`, `ket_qua_a39_sua.json`, `ket_qua_a40.json`, `ket_qua_a20c.json`
(data construction checks, in `data_build/`), and `simulations/ket_qua/m05–m07, m09–m12, m14–m20, m22` (Supplement text).

## Known gaps

* `data/raw/TROPOMI_grid01/panel.npz` (monthly 0.1° level-3 NO2 panel) and `data/raw/huyen_TCTK2018_sang_G3.csv` (GSO 2018 →
  GADM district crosswalk) are inputs built outside this package; their builder scripts are not included.
* The Supplement simulation tables and figures (`bang_kichthuoc`, `bang_dodai`, `bang_thongtin`, `bang_luc`, `fig_kichthuoc`,
  `fig_thongtin`, `fig_luc`) are regenerated from this package alone: run m01 2000, m02 200, m03 200, m08, m13 200 and m21,
  then `tao_bang_mo_phong_en.py`, `ve_hinh_si_en.py` and `ve_luc_en.py`. No external data are needed.
* The district-map inputs in `data/simulation_inputs/` are built by the three scripts in `data_build/simulation_inputs/`; the
  district polygon file `districts_geo.pkl` they start from is not included. They are needed only by the simulations on the
  district map listed above, which are not reported in the Supplement tables.
* `bang_ghep_xa` is a static table assembled from `data_build/ket_qua_a39_sua.json` (no generator).
* VNP46A4 and the level-3 NO2 files were downloaded manually; the 2017 administrative lists were taken from the GitHub
  repository named above.
