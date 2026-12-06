"""Một hệ tọa độ thống nhất cho ảnh, mặt nạ, khung bao và tâm nốt.

Hệ quy chiếu chung là TỌA ĐỘ BỆNH NHÂN DICOM (LPS, milimét):
    +x = trái bệnh nhân (L), +y = phía sau (P), +z = phía đầu (S).

Ba lưới voxel cùng tồn tại trong hệ thống:
  1. Lưới GỐC của series DICOM (SimpleITK: origin / spacing / direction, LPS).
     Ảnh CT gửi lên trình duyệt và volume nhãn nốt đều nằm trên lưới này.
  2. Lưới LÀM VIỆC của mô hình: sau Orientationd('RAS') + Spacingd(0.7,0.7,2.0)
     + CropForegroundd + SpatialPadd của TF_SEG_VAL. MONAI giữ ma trận affine
     voxel → thế giới RAS trong MetaTensor.
  3. Khối 64³ đẳng hướng 1 mm quanh mỗi nốt (khoi_1mm) — chỉ để chạy nhánh
     phân loại / tiến triển, không dùng để hiển thị.

Kết quả mô hình (lưới 2) được đưa về lưới 1 bằng affine thật của MONAI, nên
nhãn hiển thị và ảnh CT dùng CÙNG một phép biến đổi. Module này chỉ dùng numpy
để kiểm thử độc lập được.
"""
from __future__ import annotations

import numpy as np

RAS_SANG_LPS = np.diag([-1.0, -1.0, 1.0])


def affine_ras_sang_lps(affine_ras: np.ndarray) -> np.ndarray:
    """Affine voxel → RAS (MONAI/nibabel) thành affine voxel → LPS (DICOM/ITK)."""
    a = np.asarray(affine_ras, float)
    assert a.shape == (4, 4), f"affine phải 4×4, nhận {a.shape}"
    m = np.eye(4)
    m[:3, :3] = RAS_SANG_LPS
    return m @ a


def hinh_hoc_itk_tu_affine(affine_ras: np.ndarray):
    """Affine RAS (chỉ số voxel (i, j, k) → mm) → (origin, spacing, direction) kiểu ITK, LPS.

    direction: ma trận 3×3, CỘT c là hướng của trục chỉ số c. SimpleITK nhận
    direction dạng phẳng theo hàng: D.flatten().
    """
    a = affine_ras_sang_lps(affine_ras)
    m = a[:3, :3]
    sp = np.linalg.norm(m, axis=0)
    if np.any(sp <= 0):
        raise ValueError(f"spacing không hợp lệ từ affine: {sp}")
    d = m / sp
    # Ma trận hướng phải trực chuẩn (affine của Orientation/Spacing/Crop/Pad luôn vậy)
    sai = np.abs(d.T @ d - np.eye(3)).max()
    if sai > 1e-3:
        raise ValueError(f"ma trận hướng không trực chuẩn (sai {sai:.2e}) — affine bị cắt xén?")
    return a[:3, 3].copy(), sp, d


def affine_tu_hinh_hoc_itk(origin, spacing, direction) -> np.ndarray:
    """(origin, spacing, direction 3×3 hoặc 9 phần tử theo hàng) → affine 4×4 chỉ số → LPS."""
    d = np.asarray(direction, float).reshape(3, 3)
    a = np.eye(4)
    a[:3, :3] = d @ np.diag(np.asarray(spacing, float))
    a[:3, 3] = np.asarray(origin, float)
    return a


def ap_dung(affine: np.ndarray, diem) -> np.ndarray:
    """Áp affine 4×4 lên một điểm (3,) hoặc mảng điểm (N, 3)."""
    p = np.asarray(diem, float)
    mot = p.ndim == 1
    p = np.atleast_2d(p)
    out = p @ affine[:3, :3].T + affine[:3, 3]
    return out[0] if mot else out


def nghich(affine: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(affine, float))


def chi_so_lam_viec_sang_lps(affine_ras: np.ndarray, ijk) -> np.ndarray:
    """Chỉ số voxel (thực) trên lưới làm việc → tọa độ bệnh nhân LPS (mm)."""
    return ap_dung(affine_ras_sang_lps(affine_ras), ijk)


def lps_sang_chi_so_goc(origin, spacing, direction, p_lps) -> np.ndarray:
    """Tọa độ LPS → chỉ số voxel liên tục (i, j, k) trên lưới DICOM gốc."""
    return ap_dung(nghich(affine_tu_hinh_hoc_itk(origin, spacing, direction)), p_lps)


def chu_cai_huong(vec) -> str:
    """Hướng chủ đạo của một vector LPS → chữ cái giải phẫu (L/R, P/A, S/I)."""
    v = np.asarray(vec, float)
    k = int(np.argmax(np.abs(v)))
    return [("R", "L"), ("A", "P"), ("I", "S")][k][int(v[k] > 0)]
