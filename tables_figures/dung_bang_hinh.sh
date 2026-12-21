#!/bin/zsh
# Regenerate the English tables (bang_*.tex) and figures (fig_*.pdf/png) of the paper and supplement into tables_figures/.
# Single process, sequential, BLAS threads = 1.
# Inputs: ../application/ket_qua_*.json|npz|npy, ../data/, ../simulations/ket_qua/*.json.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=${PYTHON:-python3}
UD=../application
[ -f $UD/ket_qua_a22.json ] || { echo "missing $UD/ket_qua_a22.json"; exit 1; }
# --- application (paper and supplement)
$PY tao_bang_jrs_en.py $UD || exit 1        # tables from ket_qua_a22/a25/a26b/a31/a37/a41/a42/a43/a43b/a46
$PY tao_bang_jrs12_en.py $UD || exit 1      # tables *12 from a22/a37/a42/a47/a48/a49/a50/a51
$PY ve_hinh_jrs_en.py $UD || exit 1         # fig_duong_cong, fig_ngansach, fig_phan_du, fig_dac_ta
$PY ve_ban_do_jrs_en.py $UD || exit 1       # fig_ban_do
$PY ve_luoi_loai_tru_en.py $UD || exit 1    # fig_luoi_loai_tru
# --- lattice simulations (supplement): inputs ../simulations/ket_qua (m01, m02, m03, m08, m13, m21)
$PY ve_luc_en.py || exit 1                  # fig_luc (m21)
$PY ve_hinh_si_en.py || exit 1              # fig_kichthuoc, fig_thongtin (m01, m03)
$PY tao_bang_mo_phong_en.py || exit 1       # bang_kichthuoc (m01), bang_dodai (m02, m08), bang_thongtin (m03), bang_luc (m13)
echo "done"
