#!/bin/zsh
# Full pipeline, ONE process at a time (never run steps in parallel), BLAS/OpenMP limited to one thread.
# Usage:  PYTHON=/path/to/python ./run_all.sh [data|application|simulations|tables|supplement_sims|all]   (default: all)
# Inputs must be placed under data/ as described in README.md. Each step stops the pipeline on error.
set -e
cd "$(dirname "$0")"
export LC_ALL=en_US.UTF-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 GDAL_NUM_THREADS=1
PY=${PYTHON:-python3}
STAGE=${1:-all}
run() { local d=$1; shift; echo "== $(date +%H:%M:%S) $d/$*"; ( cd $d && $PY -I "$@" ) > "logs/${d}_${1%.py}${2:+_${2:t}}.log" 2>&1; }
mkdir -p logs simulations/ket_qua

if [[ $STAGE == all || $STAGE == data ]]; then
  # --- downloads (network; credentials from the standard cdsapi configuration and EARTHDATA_TOKEN) ---
  [ -f data/raw/tdt2019_huyen.csv ] || run data_build trich_bieu1.py "$PWD/data/raw/census2019_table1.pdf"
  [ -f data/raw/osm_kcn.gpkg ] || run data_build b5_osm_huyen.py
  [ -f data/nguon_diem/osm_nguon_diem.json ] || run data_build tai_osm.py   # Overpass snapshot used: 20/12/2026
  [ -f data/dem/dem_1_120.npz ] || run data_build tai_dem.py
  run data_build tai_era5_gio.py
  run data_build tai_era5_gio_dem.py
  run data_build a33_tai_L2.py                 # TROPOMI L2 via OPeNDAP (long; resumable)
  # --- district data (order matters: a35, a39, a40 and a20c rewrite data/v2/*.csv in place) ---
  run data_build a01_viirs_doc.py 2022
  run data_build a01_viirs_doc.py 2024
  run data_build a02_dung_du_lieu.py 2022
  run data_build a02_dung_du_lieu.py 2024
  run data_build a20_du_lieu_v2.py
  run data_build a28_don_vi_gop.py
  run data_build a24_W_gio.py
  run data_build a24b_W_gio_6_12.py
  run data_build a34_L2_huyen.py
  run data_build a35_doi_co_so_L2.py
  run data_build a39_ghep_xa.py sua
  run data_build a40_gop_sau_a39.py
  run data_build a20c_y_cu_708.py
fi

if [[ $STAGE == all || $STAGE == application ]]; then
  run application a45_che_10km.py              # adds xhat_che10 to data/v2/don_vi_*.csv, then estimates
  run application a22_chay_v2.py chinh
  run application a38_bien_do_L2.py
  for g in gio loai_tru vung gop ht708 diem_gay; do run application a22_chay_v2.py $g; done
  run application a31_diem_gay.py
  run application a25_sai_phan.py
  run application a32_gop_hai_nam.py
  run application a37_mua_luoi_rong.py
  run application a29_tong_hop.py
  run application a26_ngan_sach_v2.py
  run application a26b_ngan_sach_tidsao.py
  run application a43_mw_lfur_lfst.py
  run application a43b_mw_phan_du_qml.py
  run application a42_scpc.py
  run application a41_mc_tam.py
  run application a44_loai_tru_hai_chieu.py
  run application a46_gio_6_12.py
  run application a49_slx_sdem.py
  run application a50_rho_co_hoc.py 200
  run application a51_mc_chinh_van.py 300
  run application a41b_mc_tam_150_200.py 500
  run application a48_kiem_soat_vat_ly.py
  run application a47_do_nhay_phuong_sai.py cbar omega0 bang_thong bien_doi
  # superseded / diagnostic runs kept for completeness (not needed for the tables and figures):
  # run application a21_thu_hac.py ; run application a23_mc_day.py ; run application a31b_kiem_a23.py
fi

if [[ $STAGE == all || $STAGE == simulations ]]; then
  for s in "m04_viet_nam.py 500" "m05_thiet_ke.py 1000 0.2" "m03_thong_tin.py 200" "m06_soc_tuong_quan.py 1000" \
           "m01_kich_thuoc.py 2000" "m02_do_dai.py 200" "m07_kiem_luoi.py" "m08_kiem_bo_sung.py" "m09_nox_c10.py" \
           "m10_qml_nox.py" "m11_ar_bac_hai_nox.py" "m12_nox_do_nhay.py" "m15_tien_kiem_dinh.py 1000" "m16_hai_giai_doan.py 500" \
           "m17_tid_sao.py 200" "m13_luc_so_sanh.py 200" "m14_kich_thuoc_te_nhat.py 1000" "m18_tinf_nox.py" "m19_tid_sao_vn.py" \
           "m20_tid_sao_nox.py" "m21_luc_1000.py 1000" "m22_tid_sao_nhan.py 300"; do
    run simulations ${=s}
  done
fi

if [[ $STAGE == supplement_sims ]]; then
  # Lattice Monte Carlo of the Supplement only: needs no external data (district-map designs are skipped without
  # data/simulation_inputs/W.npz); then writes bang_kichthuoc, bang_dodai, bang_thongtin, bang_luc, fig_kichthuoc,
  # fig_thongtin and fig_luc into tables_figures/.
  for s in "m01_kich_thuoc.py 2000" "m02_do_dai.py 200" "m03_thong_tin.py 200" "m08_kiem_bo_sung.py" \
           "m13_luc_so_sanh.py 200" "m21_luc_1000.py 1000"; do
    run simulations ${=s}
  done
  ( cd tables_figures && $PY -I tao_bang_mo_phong_en.py && $PY -I ve_hinh_si_en.py && $PY -I ve_luc_en.py )
fi

if [[ $STAGE == all || $STAGE == tables ]]; then
  ./tables_figures/dung_bang_hinh.sh
fi
echo "== $(date +%H:%M:%S) finished stage: $STAGE"
