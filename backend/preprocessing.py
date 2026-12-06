"""Tiền xử lý — giữ nguyên quy trình của ut_phoi.py.

Chuỗi đầy đủ cho một ca mới (không có nhãn):
  1. DICOM → SimpleITK HU float32 (ô 3, doc_dicom)                        [dicom_loader]
  2. Tách 5 thùy bằng lungmask LTRCLobes, lấp bằng R231 (ô 4)
  3. Ghi ct.nii.gz + lung.nii.gz rồi nạp qua TF_LINH = bản sao TF_SEG_VAL cho
     phép thiếu khoá (ô 14). TF_SEG_VAL lấy NGUYÊN VĂN từ ut_phoi.py (ô 7):
     LoadImaged → EnsureChannelFirstd → Orientationd('RAS') →
     Spacingd(0.7, 0.7, 2.0) → CropForegroundd(nguồn = phổi, lề 8) →
     DeleteItemsd('lung') → SpatialPadd(128,128,64, giá trị -1000 HU) →
     CastToTyped(int16) → CastToTyped(float32) →
     ScaleIntensityRanged(-1000..400 → 0..1, clip) → EnsureTyped
  4. Mặt nạ phổi dùng để lọc ứng viên: DeleteItemsd đã xoá khoá 'lung', nên
     đúng như tai_ct()/quet_ca() ở ô 14, mặt nạ lọc là mat_na_phoi(anh)
     (ngưỡng HU + liên thông), không phải mặt nạ lungmask.
Ma trận affine (voxel làm việc → RAS mm) lấy từ MetaTensor sau bước 3.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config


def tach_thuy(ct_img, force_cpu: bool):
    """Ô 4: LM_THUY = LMInferer(modelname='LTRCLobes', fillmodel='R231'). Trả (z, y, x) nhãn 0..5."""
    from lungmask import LMInferer
    inf = LMInferer(modelname=config.LUNGMASK_MO_HINH, fillmodel=config.LUNGMASK_LAP, force_cpu=force_cpu)
    return np.asarray(inf.apply(ct_img)).astype(np.uint8)


def ghi_nifti(ct_img, thuy_zyx: np.ndarray, thu_muc: Path) -> tuple[Path, Path, Path]:
    """Như sang_khong_gian_lam_viec() ở ô 4: ghi CT và nhãn ra NIfTI cùng hình học."""
    import SimpleITK as sitk
    p_ct, p_phoi, p_thuy = thu_muc / "ct.nii.gz", thu_muc / "lung.nii.gz", thu_muc / "thuy.nii.gz"
    sitk.WriteImage(ct_img, str(p_ct))
    for arr, p in (((thuy_zyx > 0).astype(np.uint8), p_phoi), (thuy_zyx, p_thuy)):
        lab = sitk.GetImageFromArray(arr.astype(np.uint8))
        lab.CopyInformation(ct_img)
        sitk.WriteImage(lab, str(p))
    return p_ct, p_phoi, p_thuy


def sang_khong_gian_lam_viec(mh, p_ct: Path, p_phoi: Path):
    """Ô 14 tai_ct() + giữ lại affine. Trả (anh (X,Y,Z) [0,1], affine RAS 4×4, phoi, nguon_phoi)."""
    o = mh.tf_linh({"image": str(p_ct), "lung": str(p_phoi)})
    t = o["image"]
    affine = getattr(t, "affine", None)
    if affine is None:
        raise RuntimeError("MONAI không trả MetaTensor có affine — không thể ánh xạ kết quả về DICOM.")
    affine = np.asarray(affine.detach().cpu() if hasattr(affine, "detach") else affine, float)
    anh = np.asarray(t[0], np.float32)                        # đúng tai_ct: np.asarray(o['image'][0], float32)
    phoi = (np.asarray(o["lung"][0]) > 0.5) if "lung" in o else None
    nguon = "nhãn có sẵn"
    if phoi is None:                                           # luôn rơi vào nhánh này (DeleteItemsd)
        phoi, nguon = mh.ns["mat_na_phoi"](anh), "ngưỡng HU (mat_na_phoi, như ô 14)"
    return anh, affine, phoi, nguon
