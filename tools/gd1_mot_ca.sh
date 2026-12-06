#!/bin/bash
# Chạy trọn một bệnh nhân GD1 tập test cho CSDL của trang:  bash gd1_mot_ca.sh <pid>
# Cần: /home/claude/gd1/{pid}_ct.nii.gz (ghép từ các phần trên Drive), {pid}_lung.nii.gz, {pid}_agree.nii.gz
set -euo pipefail
pid=$1; T=/home/claude/lung-cancer-ai/tools; CK=/mnt/user-data/uploads/mo_hinh/dn_day_du.pt
D=/home/claude/gd1ca/$pid; mkdir -p $D
python3 $T/nii_sang_ca.py /home/claude/gd1 $pid $D
[ -f $D/anh_lv.npy ] || python3 $T/chay_ca.py $D - > $D/tien_xu_ly.log 2>&1
[ -f $D/hai_tang_tho.json ] || python3 $T/chay_hai_tang.py $D $CK > $D/hai_tang.log 2>&1
python3 $T/loc_on_dinh.py $D > $D/loc_on_dinh.log 2>&1
python3 $T/gd1_ket_qua.py $D $pid /home/claude/mau_nhanh_a.parquet $D/ket_qua_web.json
python3 $T/dong_goi_csdl.py $D $D/ket_qua_web.json /home/claude/csdl/$pid/T0 > $D/dong_goi.log
echo "XONG $pid"
