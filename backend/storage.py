"""Lưu trữ ca CT trên đĩa: data/studies/<study_id>/
    dicom/            các file DICOM của đúng series CT đã chọn
    meta.json         thông tin bệnh nhân, hình học, kết quả kiểm tra
    volume.npy        HU int16, thứ tự (k, j, i) — gửi nhị phân cho trình duyệt
    ct.nii.gz, lung.nii.gz, thuy.nii.gz   (sinh khi phân tích, như ô 4)
    ket_qua.json, nhan.npy, anh_lv.npy    (sinh khi phân tích)
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import config
from .dicom_loader import (chon_series, co_loi, doc_series, kiem_tra_header, kiem_tra_sitk, quet_thu_muc,
                           thong_tin_benh_nhan, tom_tat_series)


def ma_ca(series_uid: str) -> str:
    return hashlib.sha1(series_uid.encode()).hexdigest()[:12]


def thu_muc_ca(study_id: str) -> Path:
    if not study_id.isalnum():
        raise ValueError("study_id không hợp lệ")
    return config.THU_MUC_CA / study_id


def doc_meta(study_id: str) -> dict:
    p = thu_muc_ca(study_id) / "meta.json"
    if not p.exists():
        raise FileNotFoundError(f"Không có ca {study_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def doc_ket_qua(study_id: str) -> dict | None:
    p = thu_muc_ca(study_id) / "ket_qua.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def danh_sach() -> list[dict]:
    out = []
    for p in sorted(config.THU_MUC_CA.glob("*/meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        kq = doc_ket_qua(m["study_id"])
        out.append(dict(study_id=m["study_id"], study_uid=m["study_uid"], series_uid=m["series_uid"],
                        benh_nhan=m["benh_nhan"], so_lat=m["so_lat"],
                        da_phan_tich=kq is not None, so_not=None if kq is None else kq["tong_quan"]["tong"]))
    return out


def nhap_thu_muc(nguon: Path, series_goi_y: str | None, kieu_nguon: str, bao) -> dict:
    """Quét thư mục DICOM, chọn series CT, kiểm tra, lưu volume. Trả meta."""
    bao(0.3, "Đọc header DICOM")
    nhom = quet_thu_muc(nguon)
    if not nhom:
        raise ValueError("Không tìm thấy file DICOM hợp lệ.")
    uid, ghi = chon_series(nhom, series_goi_y)
    hs = nhom[uid]
    bao(0.4, f"Kiểm tra {len(hs)} lát của series {uid}")
    kt, hs_sx, hh = kiem_tra_header(hs, uid)
    sid = ma_ca(uid)
    dich = thu_muc_ca(sid)
    if dich.exists():
        shutil.rmtree(dich)                                    # nạp lại ca: xoá kết quả cũ cho nhất quán
    (dich / "dicom").mkdir(parents=True)
    for h in hs_sx:
        q = dich / "dicom" / Path(h["_file"]).name
        if q.exists():
            q = q.with_name(f"{q.stem}_{hashlib.sha1(h['_file'].encode()).hexdigest()[:6]}{q.suffix}")
        shutil.copy2(h["_file"], q)
        h["_file"] = str(q)
    loi = co_loi(kt)
    if loi:
        (dich / "meta.json").write_text(json.dumps(dict(study_id=sid, loi=loi, kiem_tra=kt), ensure_ascii=False))
        raise ValueError("Series không đạt kiểm tra, không đưa vào mô hình: " + " | ".join(loi))

    bao(0.6, "Dựng volume 3D từ toàn bộ lát (SimpleITK + GDCM)")
    img, files = doc_series(dich / "dicom", uid)
    kt = kiem_tra_sitk(kt, img, hh, files, hs_sx)
    loi = co_loi(kt)
    if loi:
        raise ValueError("Volume không khớp header: " + " | ".join(loi))
    import SimpleITK as sitk
    arr = sitk.GetArrayFromImage(img)                         # (k, j, i)
    # Lưu NGUYÊN giá trị HU của DICOM: int16 chỉ khi không mất gì (slope/intercept nguyên),
    # ngược lại giữ float32. Viewer hiển thị đúng các giá trị này, không sinh ảnh mới.
    sai_tron = float(np.abs(arr - np.round(arr)).max())
    nguyen = sai_tron < 1e-3 and arr.min() >= -32768 and arr.max() <= 32767
    np.save(dich / "volume.npy", np.round(arr).astype(np.int16) if nguyen else arr.astype(np.float32))
    kt.append(dict(ma="hu_goc", ten="Volume hiển thị = HU của DICOM gốc (không làm tròn, không sinh ảnh)",
                   ket_qua="dat", chi_tiet=("int16, khớp tuyệt đối" if nguyen else f"float32 (slope không nguyên, phần lẻ tới {sai_tron:.3f} HU)")
                   + f" | {arr.shape[0]} lát gốc × {arr.shape[1]}×{arr.shape[2]} pixel"))
    h0 = hs_sx[0]
    meta = dict(
        study_id=sid, study_uid=h0.get("StudyInstanceUID"), series_uid=uid, nguon=kieu_nguon,
        benh_nhan=thong_tin_benh_nhan(h0),
        kich_thuoc=[int(v) for v in img.GetSize()], spacing=[float(v) for v in img.GetSpacing()],
        origin=[float(v) for v in img.GetOrigin()], direction=[float(v) for v in img.GetDirection()],
        so_lat=hh["so_lat"], do_day_lat=hh["do_day_lat"], khoang_cach_lat=hh["khoang_cach_lat"],
        hu=dict(min=float(arr.min()), max=float(arr.max())),
        kiem_tra=kt, ghi_chu=ghi, cac_series=tom_tat_series(nhom),
        luu_y_hien_thi="volume.npy: int16 little-endian, thứ tự C (k, j, i) — i chạy nhanh nhất",
    )
    (dich / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    bao(0.95, f"Đã dựng volume {meta['kich_thuoc']} từ {meta['so_lat']} lát")
    return meta
