"""Đầu ra cùng định dạng với đầu vào: CT DICOM gốc + DICOM SEG chứa kết quả AI.

- Các file CT trong gói là CHÍNH các file người dùng đưa vào (chép nguyên byte,
  không giải mã, không ghi đè pixel, không vẽ chữ lên ảnh).
- Thông tin AI nằm trong một đối tượng DICOM Segmentation (SEG) riêng, mỗi nốt là
  một segment, tham chiếu SOPInstanceUID của từng lát gốc. Mở bằng OHIF / IDC
  viewer / 3D Slicer sẽ thấy ảnh gốc kèm mặt nạ và nhãn nốt.
- Mặt nạ trong SEG lấy nguyên từ nhan.npy — cùng volume nhãn mà website hiển thị.
"""
from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from pathlib import Path

import numpy as np

from . import config
from .coordinate_transform import lps_sang_chi_so_goc
from .storage import doc_ket_qua, doc_meta, thu_muc_ca

TEN_PL_ASCII = {"ac_tinh": "ac tinh", "lanh_tinh": "lanh tinh", "chua_xac_dinh": "chua xac dinh"}


def chi_so_lat_cua_file(ipp, meta) -> int:
    """ImagePositionPatient của một file → chỉ số lát k trên lưới volume (phải là số nguyên)."""
    ijk = lps_sang_chi_so_goc(meta["origin"], meta["spacing"], meta["direction"], ipp)
    k = int(round(ijk[2]))
    if abs(ijk[2] - k) > 0.01 or abs(ijk[0]) > 0.01 or abs(ijk[1]) > 0.01:
        raise ValueError(f"File có IPP {ipp} không nằm đúng lát của volume (chỉ số {ijk}) — không ghép được.")
    if not 0 <= k < meta["kich_thuoc"][2]:
        raise ValueError(f"Lát {k} ngoài volume")
    return k


def nhan_segment(n: dict) -> str:
    """SegmentLabel (VR LO, ≤ 64 ký tự, ASCII để mọi viewer đọc được)."""
    p = n["p_hieu_chuan"] if n["p_hieu_chuan"] is not None else n["p_tho"]
    s = f"Nodule {n['id']:02d} | {TEN_PL_ASCII[n['phan_loai']]} | p={p:.3f} | {n['thuy'] or '-'} | {n['duong_kinh_mm']:.1f}mm"
    return s[:64]


def tao_seg(study_id: str):
    """Trả (đối tượng highdicom Segmentation, danh sách file CT gốc theo thứ tự frame)."""
    import highdicom as hd
    import pydicom
    from pydicom.sr.codedict import codes

    meta, kq = doc_meta(study_id), doc_ket_qua(study_id)
    if kq is None:
        raise ValueError("Ca chưa được phân tích — không có kết quả để ghi vào DICOM.")
    d = thu_muc_ca(study_id)
    nhan = np.load(d / "nhan.npy")                              # (k, j, i) — cùng lưới với CT
    nots = [n for n in kq["nots"] if n["so_voxel_goc"] > 0]
    if not nots:
        raise ValueError("Không có nốt nào có mặt nạ trên lưới DICOM gốc — không có gì để ghi vào SEG.")

    files = sorted((d / "dicom").iterdir())
    nguon, k_cua = [], []
    for f in files:
        ds = pydicom.dcmread(str(f))
        if ds.SeriesInstanceUID != meta["series_uid"]:
            continue
        k_cua.append(chi_so_lat_cua_file([float(v) for v in ds.ImagePositionPatient], meta))
        nguon.append((f, ds))
    if sorted(k_cua) != list(range(meta["kich_thuoc"][2])):
        raise ValueError("Các file CT không phủ đúng một lần mỗi lát của volume.")

    # Số segment phải liên tục 1..m: đánh lại theo thứ tự ID nốt, giữ ID trong nhãn
    bang = np.zeros(int(nhan.max()) + 1, np.uint16)
    for m, n in enumerate(nots, 1):
        bang[n["id"]] = m
    frame = np.stack([bang[nhan[k]] for k in k_cua])            # frame f ↔ file nguon[f]
    if frame.shape[1:] != (int(nguon[0][1].Rows), int(nguon[0][1].Columns)):
        raise ValueError("Kích thước lát CT và volume nhãn không khớp.")

    sha = kq["mo_hinh"]["checkpoint"]["sha256"]
    thuat_toan = hd.AlgorithmIdentificationSequence(name="MangDaNhiem3D (ut_phoi.py)", version=sha[:16],
                                                    family=codes.cid7162.ArtificialIntelligence)
    mo_ta = [hd.seg.SegmentDescription(
        segment_number=m, segment_label=nhan_segment(n),
        segmented_property_category=codes.SCT.MorphologicallyAbnormalStructure,
        segmented_property_type=codes.SCT.Nodule,
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
        algorithm_identification=thuat_toan,
        tracking_uid=hd.UID(), tracking_id=f"{study_id}-N{n['id']:02d}",
    ) for m, n in enumerate(nots, 1)]
    seg = hd.seg.Segmentation(
        source_images=[ds for _, ds in nguon], pixel_array=frame,
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY, segment_descriptions=mo_ta,
        series_instance_uid=hd.UID(), series_number=990, sop_instance_uid=hd.UID(), instance_number=1,
        manufacturer="LungScan AI (research)", manufacturer_model_name="MangDaNhiem3D",
        software_versions="1.0", device_serial_number=sha[:16],
        content_label="AI_NODULES", content_description="AI lung nodules - research use only",
        series_description="AI nodules (research, not for diagnosis)", omit_empty_frames=True,
    )
    return seg, [f for f, _ in nguon]


def xuat_goi_dicom(study_id: str, kem_ct: bool = True) -> Path:
    """Gói .zip: CT/ (file gốc, nguyên byte) + SEG/ai_nodules.dcm + ket_qua.json."""
    seg, files = tao_seg(study_id)
    tam = config.THU_MUC_TAM / f"xuat_{uuid.uuid4().hex[:8]}"
    tam.mkdir(parents=True)
    p_seg = tam / "ai_nodules_seg.dcm"
    seg.save_as(str(p_seg))
    out = tam / f"lungscan_{study_id}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        if kem_ct:
            for f in files:
                z.write(f, f"CT/{f.name}")                      # chép nguyên file đầu vào
        z.write(p_seg, "SEG/ai_nodules_seg.dcm")
        z.writestr("ket_qua.json", json.dumps(dict(metadata=doc_meta(study_id), ket_qua=doc_ket_qua(study_id)),
                                              ensure_ascii=False, indent=1))
        z.writestr("DOC_TRUOC.txt",
                   "CT/  : cac file DICOM goc nguoi dung dua vao, khong chinh sua.\n"
                   "SEG/ : DICOM Segmentation cua mo hinh AI, moi not la mot segment, tham chieu tung lat CT goc.\n"
                   "Mo ca hai thu muc trong OHIF / 3D Slicer de xem anh goc kem mat na va nhan not.\n"
                   "Cong cu nghien cuu - khong thay the chan doan cua bac si.\n")
    p_seg.unlink()
    return out


def don(p: Path):
    shutil.rmtree(p.parent, ignore_errors=True)
