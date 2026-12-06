"""Kiểm thử chạy được không cần GPU / PyTorch / MONAI:  python -m pytest backend/tests -q
(hoặc python -m backend.tests.test_khong_can_gpu)."""
import random

import numpy as np

from backend import config
from backend.coordinate_transform import (affine_ras_sang_lps, affine_tu_hinh_hoc_itk, ap_dung,
                                          chi_so_lam_viec_sang_lps, chu_cai_huong, hinh_hoc_itk_tu_affine,
                                          lps_sang_chi_so_goc, nghich)
from backend.dicom_loader import kiem_tra_header
from backend.model_loader import DINH_NGHIA_CAN, GAN_CAN, trich_xuat


def _mo_phong_monai(A_lps, dims, sp_moi, cat_tu, dem):
    """Mô phỏng chuỗi affine của LoadImage(NIfTI) → Orientation RAS → Spacing → Crop → Pad."""
    a = np.diag([-1., -1., 1., 1.]) @ A_lps                 # NIfTI lưu RAS
    # Orientation('RAS'): lật trục chỉ số nào đang chỉ ngược hướng RAS
    for ax in range(3):
        col = a[:3, ax]
        k = int(np.argmax(np.abs(col)))
        if col[k] < 0:
            f = np.eye(4); f[ax, ax] = -1; f[ax, 3] = dims[ax] - 1
            a = a @ f
    # Spacing: đổi cỡ bước, giữ tâm voxel gốc
    sp = np.linalg.norm(a[:3, :3], axis=0)
    a[:3, :3] = a[:3, :3] / sp * np.array(sp_moi)
    # Crop (dịch gốc tới cat_tu) rồi Pad (dịch lùi dem voxel)
    t = np.eye(4); t[:3, 3] = np.array(cat_tu) - np.array(dem)
    return a @ t


def test_toa_do_khu_hoi():
    rng = np.random.default_rng(0)
    for D in (np.eye(3), np.diag([1., 1., -1.]), np.diag([-1., 1., 1.])):
        A = affine_tu_hinh_hoc_itk([-180.5, -170.2, -320.0], [0.68, 0.68, 1.25], D)
        aw = _mo_phong_monai(A, (512, 512, 280), (0.7, 0.7, 2.0), (40, 60, 10), (0, 0, 3))
        o, sp, d = hinh_hoc_itk_tu_affine(aw)
        assert np.allclose(sp, [0.7, 0.7, 2.0])
        assert np.allclose(affine_tu_hinh_hoc_itk(o, sp, d), affine_ras_sang_lps(aw))
        for _ in range(50):
            ijk_w = rng.uniform(0, 200, 3)
            p = chi_so_lam_viec_sang_lps(aw, ijk_w)
            # cùng điểm, đi đường khác: LPS → chỉ số gốc → LPS
            ijk_g = lps_sang_chi_so_goc([-180.5, -170.2, -320.0], [0.68, 0.68, 1.25], D.flatten(), p)
            assert np.allclose(ap_dung(A, ijk_g), p, atol=1e-6)
            # và quay về lưới làm việc
            assert np.allclose(ap_dung(nghich(affine_ras_sang_lps(aw)), p), ijk_w, atol=1e-6)


def test_huong_lam_viec_la_ras():
    """Sau Orientation('RAS'), trục i phải chỉ sang phải bệnh nhân (−x trong LPS)."""
    A = affine_tu_hinh_hoc_itk([0, 0, 0], [0.7, 0.7, 1.0], np.eye(3))
    aw = _mo_phong_monai(A, (100, 100, 50), (0.7, 0.7, 2.0), (0, 0, 0), (0, 0, 0))
    _, _, d = hinh_hoc_itk_tu_affine(aw)
    assert chu_cai_huong(d[:, 0]) == "R" and chu_cai_huong(d[:, 1]) == "A" and chu_cai_huong(d[:, 2]) == "S"


def _header(n=12, buoc=1.25, iop=(1, 0, 0, 0, 1, 0)):
    hs = [dict(SeriesInstanceUID="1.2.3", Modality="CT", ImagePositionPatient=[-100.0, -120.0, -50.0 + k * buoc],
               ImageOrientationPatient=list(iop), PixelSpacing=[0.7, 0.7], Rows=512, Columns=512,
               RescaleSlope=1.0, RescaleIntercept=-1024.0, InstanceNumber=n - k, SliceThickness=1.25,
               _file=f"/x/{k:03d}.dcm") for k in range(n)]
    random.Random(1).shuffle(hs)
    return hs


def test_kiem_tra_dicom_dat():
    kt, hs, hh = kiem_tra_header(_header(), "1.2.3")
    assert all(k["ket_qua"] != "loi" for k in kt), kt
    z = [h["ImagePositionPatient"][2] for h in hs]
    assert z == sorted(z) and hh["so_lat"] == 12 and abs(hh["khoang_cach_lat"] - 1.25) < 1e-9


def test_kiem_tra_dicom_thieu_lat_trung_lat_lech_huong():
    hs = _header(); hs = [h for h in hs if h["_file"] != "/x/005.dcm"]
    kt, _, _ = kiem_tra_header(hs, "1.2.3")
    assert next(k for k in kt if k["ma"] == "khoang_cach")["ket_qua"] == "loi"
    hs = _header(); hs.append(dict(hs[0], _file="/x/dup.dcm"))
    kt, _, _ = kiem_tra_header(hs, "1.2.3")
    assert next(k for k in kt if k["ma"] == "so_lat")["ket_qua"] == "loi"
    hs = _header(); hs[3] = dict(hs[3], ImageOrientationPatient=[1, 0, 0, 0, 0.99, 0.14])
    kt, _, _ = kiem_tra_header(hs, "1.2.3")
    assert next(k for k in kt if k["ma"] == "huong")["ket_qua"] == "loi"
    kt, _, _ = kiem_tra_header(_header(), "9.9.9")
    assert next(k for k in kt if k["ma"] == "series_uid")["ket_qua"] == "loi"


def test_trich_xuat_ut_phoi():
    tim = trich_xuat(config.UT_PHOI_PY)
    for t in DINH_NGHIA_CAN + GAN_CAN:
        assert t in tim
    assert tim["MangDaNhiem3D"][0] == 1048 and tim["CFG"][0] == 109      # không lấy CFG['CLS_VONG'] = 40
    assert tim["khoi_1mm"][0] == 2485 and tim["TF_SEG_VAL"][0] == 856


def test_ghep_file_dicom_voi_lat_volume():
    """Mỗi file CT gốc phải ánh xạ về đúng một lát của volume nhãn, kể cả khi trục z ngược."""
    from backend.dicom_export import chi_so_lat_cua_file, nhan_segment
    for dz in (1.0, -1.0):
        meta = dict(origin=[-150.0, -170.0, 20.0], spacing=[0.68, 0.68, 1.25], direction=[1, 0, 0, 0, 1, 0, 0, 0, dz],
                    kich_thuoc=[512, 512, 40])
        ks = [chi_so_lat_cua_file([-150.0, -170.0, 20.0 + dz * 1.25 * k], meta) for k in range(40)]
        assert ks == list(range(40))
    try:
        chi_so_lat_cua_file([-150.0, -170.0, 20.6], meta); assert False, "lát lệch nửa voxel phải bị từ chối"
    except ValueError:
        pass
    n = dict(id=3, p_hieu_chuan=None, p_tho=0.4567, phan_loai="ac_tinh", thuy="RLL", duong_kinh_mm=6.31)
    assert nhan_segment(n) == "Nodule 03 | ac tinh | p=0.457 | RLL | 6.3mm" and len(nhan_segment(n)) <= 64


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("✓", k)
