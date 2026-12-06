"""Phân tích một ca: quét toàn bộ volume CT bằng mạng đa nhiệm trong ut_phoi.py.

Bám sát quet_ca() ở ô 14 — từng bước có ghi chú dòng tương ứng — và thêm phần
mà ô 14 chưa có: giữ bản đồ thành phần liên thông + affine để đưa mặt nạ, tâm,
khung bao về lưới DICOM gốc, rồi đo các chỉ số trên lưới đó.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import config
from .coordinate_transform import (affine_tu_hinh_hoc_itk, chi_so_lam_viec_sang_lps,
                                   hinh_hoc_itk_tu_affine, lps_sang_chi_so_goc)
from .model_loader import nap_mo_hinh
from .preprocessing import ghi_nifti, sang_khong_gian_lam_viec, tach_thuy


def _anh_sitk_tu_lam_viec(arr_xyz: np.ndarray, affine_ras: np.ndarray):
    """Mảng (X, Y, Z) trên lưới làm việc → ảnh SimpleITK đặt đúng vị trí LPS."""
    import SimpleITK as sitk
    o, sp, d = hinh_hoc_itk_tu_affine(affine_ras)
    im = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(arr_xyz, (2, 1, 0))))
    im.SetOrigin(tuple(map(float, o)))
    im.SetSpacing(tuple(map(float, sp)))
    im.SetDirection(tuple(map(float, d.flatten())))
    return im


def ve_luoi_goc(arr_xyz, affine_ras, tham_chieu, noi_suy: str, mac_dinh=0.0, kieu=None):
    import SimpleITK as sitk
    im = _anh_sitk_tu_lam_viec(arr_xyz, affine_ras)
    ip = sitk.sitkNearestNeighbor if noi_suy == "nearest" else sitk.sitkLinear
    out = sitk.Resample(im, tham_chieu, sitk.Transform(), ip, float(mac_dinh),
                        kieu if kieu is not None else im.GetPixelID())
    return sitk.GetArrayFromImage(out)                         # (k, j, i)


def _so_cua_so(hinh, khoi, overlap=0.25):
    """Số cửa sổ sliding_window_inference sẽ chạy (để báo tiến độ)."""
    n = 1
    for s, w in zip(hinh, khoi):
        buoc = max(int(w * (1 - overlap)), 1)
        n *= 1 if s <= w else math.ceil((s - w) / buoc) + 1
    return n


def _mode(a: np.ndarray) -> int:
    a = a[a > 0]
    return int(np.bincount(a).argmax()) if a.size else 0


def _do_hai_tang(anh, phoi, mh, ns, model, DEV, ghi, bao):
    """Dò nốt hai tầng: ung_vien.de_xuat() (Hessian, cổ điển) đề xuất điểm → MỖI điểm cắt khối 64³ ở 1 mm
    (khoi_1mm, như ô 16) → MangDaNhiem3D phân đoạn + phân loại. Giữ điểm khi nhánh phân đoạn khoanh được
    thành phần chạm lõi ±3 mm quanh tâm và ≥ VOXEL_TOI_THIEU voxel. Dùng vì quét toàn khối kiểu ô 14 cho
    xác suất phân đoạn ~0,02 trên ca thật (xem README)."""
    import torch
    from scipy import ndimage
    from .ung_vien import de_xuat
    SP, SPN = np.array(ns["SP_GD1"], float), tuple(ns["SP_NOT"])
    HU0, HU1 = ns["CFG"]["HU"]
    w = torch.from_numpy(ns["CAU_GOP"])[None, None].to(DEV)
    ghi(0.40, "Tầng 1: đề xuất điểm nghi nốt trong phổi (bộ lọc Hessian)")
    uv = de_xuat(anh * (HU1 - HU0) + HU0, phoi, tuple(SP))
    ghi(0.45, f"Tầng 2: mô hình phân đoạn + phân loại {len(uv)} khối 64³ (1 mm)")
    nhan = []
    for i, (c, diem, _sig) in enumerate(uv):
        bao(0.45 + 0.40 * (i + 1) / max(len(uv), 1), f"Mô hình xét điểm {i + 1}/{len(uv)}")
        blok = ns["khoi_1mm"](anh, c)
        if config.THU_TU_TRUC_KHOI == "zyx":
            blok = np.ascontiguousarray(np.transpose(blok, (2, 1, 0)))
        with torch.no_grad():
            xb = torch.as_tensor(blok)[None, None].to(DEV)
            with torch.autocast(**mh.amp):
                o = model(xb, SPN, w, can_mask=True)
            lg = o[0].float()[0, 0].cpu().numpy(); p_tho = float(torch.sigmoid(o[1].float()).cpu())
        if config.THU_TU_TRUC_KHOI == "zyx":
            lg = np.ascontiguousarray(np.transpose(lg, (2, 1, 0)))
        lb, _ = ndimage.label(lg > 0)
        ids = [j for j in np.unique(lb[29:35, 29:35, 29:35]) if j]
        if not ids:
            continue
        j = max(ids, key=lambda q: (lb == q).sum()); m = lb == j; v = int(m.sum())
        if v < ns["VOXEL_TOI_THIEU"]:
            continue
        nhan.append(dict(c=np.asarray(c), m1=m, v=v, p_tho=p_tho, khoi=blok,
                         tam=np.asarray(c) + (np.array(ndimage.center_of_mass(m)) - 31.5) / SP,
                         diem_pd=float((1 / (1 + np.exp(-lg[m]))).mean())))
    nhan.sort(key=lambda x: -x["v"]); giu = []
    for x in nhan:                                              # gộp hai điểm đề xuất trên cùng một nốt
        r = (3 * x["v"] / (4 * np.pi)) ** (1 / 3)
        if all(np.linalg.norm((x["tam"] - y["tam"]) * SP) > max(r, 4.0) for y in giu):
            giu.append(x)
    ung = []
    for x in giu:                                               # mặt nạ 1 mm → lưới làm việc (lân cận gần nhất)
        ci = x["c"].astype(int); r = np.ceil(33 / SP).astype(int)
        lo = np.maximum(ci - r, 0); hi = np.minimum(ci + r + 1, anh.shape)
        I, J, K = np.meshgrid(*[np.arange(lo[a], hi[a]) for a in range(3)], indexing="ij")
        bi = np.round(np.stack([(I - ci[0]) * SP[0], (J - ci[1]) * SP[1], (K - ci[2]) * SP[2]], -1) + 31.5).astype(int)
        ok = (bi >= 0).all(-1) & (bi < 64).all(-1); mlv = np.zeros(I.shape, bool); bb = bi[ok]
        mlv[ok] = x["m1"][bb[:, 0], bb[:, 1], bb[:, 2]]
        sl = tuple(slice(lo[a], hi[a]) for a in range(3))
        hu = x["khoi"][x["m1"]] * (HU1 - HU0) + HU0
        ung.append(dict(sl=sl, m=mlv, tam=x["tam"], so_voxel=int(mlv.sum()), the_tich_mm3=float(x["v"]),
                        duong_kinh_mm=2 * (3 * x["v"] / (4 * np.pi)) ** (1 / 3),
                        hu_tb=float(hu.mean()), hu_min=float(hu.min()), hu_max=float(hu.max()),
                        p_tho=x["p_tho"], p_hieu_chuan=mh.hieu_chuan(x["p_tho"]), diem_pd=x["diem_pd"]))
    # Bước 3 — loại mạch máu / phế quản / rốn phổi (backend/on_dinh.py):
    #   (a) vùng phải nằm ≥ 80% trong nhu mô phổi (mặt nạ phổi đóng 10 mm trên từng lát trục — xem on_dinh.phoi_dong);
    #   (b) vùng phải ỔN ĐỊNH: dịch tâm khối ±5 mm theo từng trục, mô hình vẫn khoanh lại đúng vùng đó.
    from .on_dinh import do_on_dinh, quyet_dinh, phoi_dong
    from .ung_vien import nhanh_toa_ra

    def _cat(c):
        b = ns["khoi_1mm"](anh, np.asarray(c))
        return np.ascontiguousarray(np.transpose(b, (2, 1, 0))) if config.THU_TU_TRUC_KHOI == "zyx" else b

    @torch.no_grad()
    def _khoanh(b):
        with torch.autocast(**mh.amp):
            lg = model(torch.as_tensor(b)[None, None].to(DEV), SPN, None, can_mask=True)[0]
        lg = lg.float()[0, 0].cpu().numpy()
        return np.ascontiguousarray(np.transpose(lg, (2, 1, 0))) if config.THU_TU_TRUC_KHOI == "zyx" else lg

    hu_lv, giu_lai = anh * (HU1 - HU0) + HU0, []
    # lưới làm việc (x, y, z) → đóng trên từng lát trục (z)
    phoi_d = np.transpose(phoi_dong(np.transpose(phoi, (2, 1, 0)), float(SP[0])), (2, 1, 0))
    for i, d in enumerate(ung):
        bao(0.85 + 0.05 * (i + 1) / max(len(ung), 1), f"Kiểm tra vùng {i + 1}/{len(ung)}: ổn định + nhánh tỏa ra")
        mm = np.zeros(anh.shape, bool); mm[d["sl"]] = d["m"]
        trong = float((d["m"] & phoi_d[d["sl"]]).sum() / max(d["m"].sum(), 1))
        od = do_on_dinh(_cat, _khoanh, d["tam"], SP)
        vo = nhanh_toa_ra(hu_lv, phoi, mm, SP)
        ly = quyet_dinh(od, trong, vo)
        d["loc_mach"] = dict(trong_phoi=round(trong, 3), on_dinh=None if od is None else [round(od[0], 3), round(od[1], 3)], vo=vo, ly_do_loai=ly)
        if not ly:
            giu_lai.append(d)
    ghi(0.90, f"Loại mạch máu/phế quản/rốn phổi: giữ {len(giu_lai)}/{len(ung)} vùng")
    ung = giu_lai
    ung.sort(key=lambda d: -(d["p_hieu_chuan"] if d["p_hieu_chuan"] is not None else d["p_tho"]))
    return ung, len(uv), len(uv), len(nhan)


def phan_tich_ca(thu_muc: Path, meta: dict, bao) -> dict:
    import SimpleITK as sitk
    import torch
    from monai.inferers import sliding_window_inference
    from scipy import ndimage

    from .dicom_loader import doc_series

    t0 = time.time()
    bao(0.02, "Nạp mô hình từ ut_phoi.py + dn_day_du.pt")
    mh = nap_mo_hinh()
    ns, model, DEV = mh.ns, mh.model, mh.dev
    SP_GD1, KHOI = tuple(ns["SP_GD1"]), tuple(ns["KHOI"])
    HU0, HU1 = ns["CFG"]["HU"]
    VOXEL_MM3 = ns["VOXEL_MM3"]
    nhat_ky = []

    def ghi(p, s):
        nhat_ky.append(dict(t=round(time.time() - t0, 1), buoc=s))
        bao(p, s)

    # 1. DICOM → HU (ô 3)
    ghi(0.04, "Đọc lại series DICOM (SimpleITK + GDCM, áp Rescale → HU)")
    ct_img, _ = doc_series(thu_muc / "dicom", meta["series_uid"])
    ct_goc = sitk.GetArrayFromImage(ct_img)                    # (k, j, i) HU float32
    if list(ct_img.GetSize()) != meta["kich_thuoc"]:
        raise RuntimeError("Volume đọc lại khác kích thước lúc tải — dữ liệu thay đổi giữa chừng.")

    # 2. Tách thùy (ô 4)
    ghi(0.08, "Tách phổi và 5 thùy (lungmask LTRCLobes + R231, như ô 4)")
    thuy = tach_thuy(ct_img, force_cpu=DEV.type != "cuda")
    if not (thuy > 0).any():
        raise RuntimeError("lungmask không tìm thấy phổi trong ảnh — không chạy tiếp để tránh kết quả sai.")
    the_tich_thuy = {ns["TEN_THUY"][k]: float((thuy == k).sum() * np.prod(ct_img.GetSpacing()) / 1000)
                     for k in ns["TEN_THUY"]}

    # 3. Không gian làm việc (TF_SEG_VAL nguyên văn qua TF_LINH, ô 7 + ô 14)
    ghi(0.30, "Chuẩn hóa RAS, lấy mẫu 0.7×0.7×2.0 mm, cắt quanh phổi, chuẩn hóa HU (TF_SEG_VAL)")
    p_ct, p_phoi, _ = ghi_nifti(ct_img, thuy, thu_muc)
    anh, affine, phoi, nguon_phoi = sang_khong_gian_lam_viec(mh, p_ct, p_phoi)
    o_lv, sp_lv, d_lv = hinh_hoc_itk_tu_affine(affine)
    if not np.allclose(sp_lv, SP_GD1, atol=1e-3):
        raise RuntimeError(f"Bước lưới làm việc {sp_lv} khác SP_GD1 {SP_GD1}")

    # 4. Kiểm tra đồng bộ: đưa CHÍNH ảnh làm việc về lưới gốc và so với CT gốc.
    #    Lệch trục/lật/dịch sẽ làm tương quan sụp — khi đó dừng, không hiển thị nhãn.
    ghi(0.36, "Kiểm tra ánh xạ lưới làm việc ↔ lưới DICOM gốc")
    hu_lv = anh * (HU1 - HU0) + HU0
    ve = ve_luoi_goc(hu_lv.astype(np.float32), affine, ct_img, "linear", -5000.0)
    hop = ve > -4000
    a, b = ve[hop][::7], np.clip(ct_goc[hop][::7], HU0, HU1)
    r_dong_bo = float(np.corrcoef(a, b)[0, 1]) if a.size > 100 else float("nan")
    mad = float(np.abs(a - b).mean()) if a.size else float("nan")
    kt = [dict(ma="dong_bo_luoi", ten="Ảnh lưới làm việc trùng ảnh DICOM gốc sau ánh xạ ngược",
               ket_qua="dat" if r_dong_bo > 0.9 else "loi",
               chi_tiet=f"tương quan {r_dong_bo:.4f} | sai lệch tuyệt đối TB {mad:.1f} HU | {a.size:,} điểm")]
    if not r_dong_bo > 0.9:
        raise RuntimeError(f"Ánh xạ tọa độ không khớp (tương quan {r_dong_bo:.3f}) — dừng để không đặt nhãn sai chỗ.")

    # 4b. Mặt nạ lọc ứng viên. Ô 14 dùng mat_na_phoi() vì DeleteItemsd đã xoá khoá 'lung'; hàm đó loại
    #     mọi vùng khí chạm mép khối, mà hai phổi nối với khí quản đi ra mép trên vùng cắt → mặt nạ RỖNG
    #     và mọi ứng viên bị loại (đã gặp trên ca NLST 100002). Dùng mặt nạ lungmask thật, đưa về lưới làm việc.
    import SimpleITK as _s
    tham_chieu_lv = _anh_sitk_tu_lam_viec(anh.astype(np.float32), affine)
    phoi_goc = sitk.GetImageFromArray((thuy > 0).astype(np.uint8)); phoi_goc.CopyInformation(ct_img)
    phoi_lv = sitk.GetArrayFromImage(_s.Resample(phoi_goc, tham_chieu_lv, _s.Transform(), _s.sitkNearestNeighbor, 0)).transpose(2, 1, 0) > 0
    kt.append(dict(ma="mat_na_loc", ten="Mặt nạ phổi dùng để lọc ứng viên", ket_qua="dat" if phoi_lv.any() else "loi",
                   chi_tiet=f"lungmask trên lưới làm việc {phoi_lv.sum() * VOXEL_MM3 / 1000:.0f} mL | mat_na_phoi() của ô 14 "
                            f"cho {phoi.sum() * VOXEL_MM3 / 1000:.0f} mL (rỗng khi phổi nối khí quản chạm mép)"))
    phoi = phoi_lv

    if config.CHE_DO_DO == "hai_tang":
        ung, tong_cs, n_tho, n = _do_hai_tang(anh, phoi, mh, ns, model, DEV, ghi, bao)
        lbw = np.zeros(anh.shape, np.uint16)
        for k, d in enumerate(ung, 1):
            d["id"] = k
            lbw[d["sl"]][d["m"] & (lbw[d["sl"]] == 0)] = k
    else:
        # 5. Quét toàn khối (ô 14: sliding_window_inference, KHOI, sw_batch 4, overlap 0.25, constant)
        tong_cs = _so_cua_so(anh.shape, KHOI)
        dem = [0]

        def du_doan(t_):
            dem[0] += t_.shape[0]
            bao(0.40 + 0.40 * min(dem[0] / tong_cs, 1.0), f"Quét phân đoạn: cửa sổ {dem[0]}/{tong_cs}")
            return model(t_, SP_GD1, None, can_mask=True)[0]

        ghi(0.40, f"Quét toàn bộ volume {anh.shape} bằng nhánh phân đoạn ({tong_cs} cửa sổ 128×128×64)")
        with torch.no_grad():
            x = torch.as_tensor(anh)[None, None].to(DEV)
            with torch.autocast(**mh.amp):
                lg = sliding_window_inference(x, KHOI, 4, du_doan, overlap=0.25, mode="constant",
                                              sw_device=DEV, device=DEV)
            pm = torch.sigmoid(lg.float())[0, 0].cpu().numpy()
            del x, lg

        # 6. Ứng viên (ô 14): nới phổi 6 mm, ngưỡng 0.5, liên thông, bỏ < 20 voxel
        ghi(0.82, "Tách ứng viên và chạy nhánh phân loại trên khối 64³ (1 mm)")
        thong = ndimage.binary_dilation(phoi, ndimage.generate_binary_structure(3, 1),
                                        iterations=max(1, int(round(ns["NOI_PHOI_MM"] / min(SP_GD1)))))
        nhi = pm > ns["NGUONG_QUET"]
        n_tho = int(ndimage.label(nhi)[1])
        lb, n = ndimage.label(nhi & thong)
        w = torch.from_numpy(ns["CAU_GOP"])[None, None].to(DEV)
        khung = ndimage.find_objects(lb)

        ung = []
        for i in range(1, n + 1):
            sl = khung[i - 1]
            m_cuc = lb[sl] == i                                     # = (lb == i) giới hạn trong khung bao
            v = int(m_cuc.sum())
            if v < ns["VOXEL_TOI_THIEU"]:
                continue
            tam = np.array(ndimage.center_of_mass(m_cuc)) + np.array([s.start for s in sl])
            hu = anh[sl][m_cuc] * (HU1 - HU0) + HU0
            blok = ns["khoi_1mm"](anh, tam)
            if config.THU_TU_TRUC_KHOI == "zyx":
                blok = np.ascontiguousarray(np.transpose(blok, (2, 1, 0)))
            with torch.no_grad():
                xb = torch.as_tensor(blok)[None, None].to(DEV)
                with torch.autocast(**mh.amp):
                    o = model(xb, ns["SP_NOT"], w)[1]
                p_tho = float(torch.sigmoid(o.float()).cpu())
            ung.append(dict(nhan_lb=i, sl=sl, tam=tam, so_voxel=v,
                            the_tich_mm3=v * VOXEL_MM3,
                            duong_kinh_mm=2 * (3 * v * VOXEL_MM3 / (4 * np.pi)) ** (1 / 3),
                            hu_tb=float(hu.mean()), hu_min=float(hu.min()), hu_max=float(hu.max()),
                            p_tho=p_tho, p_hieu_chuan=mh.hieu_chuan(p_tho),
                            diem_pd=float(pm[sl][m_cuc].mean())))
        # Ô 14 sắp theo p_hieu_chuan giảm dần (Platt đơn điệu nên trùng thứ tự p_tho)
        ung.sort(key=lambda d: -(d["p_hieu_chuan"] if d["p_hieu_chuan"] is not None else d["p_tho"]))

        # 7. Volume nhãn trên lưới làm việc, mỗi nốt một ID
        lbw = np.zeros(anh.shape, np.uint16)
        for k, d in enumerate(ung, 1):
            d["id"] = k
            lbw[d["sl"]][lb[d["sl"]] == d["nhan_lb"]] = k

    # 8. Về lưới DICOM gốc (lân cận gần nhất, cùng affine với ảnh)
    ghi(0.90, "Đưa mặt nạ, tâm và khung bao về lưới DICOM gốc")
    nhan_goc = ve_luoi_goc(lbw, affine, ct_img, "nearest", 0, sitk.sitkUInt16).astype(np.uint16)
    assert nhan_goc.shape == ct_goc.shape, "volume nhãn và CT lệch kích thước"
    kt.append(dict(ma="nhan_cung_luoi", ten="Volume nhãn cùng lưới với CT hiển thị", ket_qua="dat",
                   chi_tiet=f"{nhan_goc.shape[::-1]} (x, y, z)"))

    origin, spacing, direction = meta["origin"], meta["spacing"], meta["direction"]
    vox_goc = float(np.prod(spacing))
    khung_goc = ndimage.find_objects(nhan_goc)
    ng = mh.nguong()
    nots = []
    for d in ung:
        k = d["id"]
        tam_lps = chi_so_lam_viec_sang_lps(affine, d["tam"])
        tam_ijk = lps_sang_chi_so_goc(origin, spacing, direction, tam_lps)
        sl = khung_goc[k - 1] if k - 1 < len(khung_goc) else None
        if sl is not None:
            m = nhan_goc[sl] == k
            n_goc = int(m.sum())
            hu_g = ct_goc[sl][m]
            thuy_m = thuy[sl][m]
            kmin, kmax = sl[0].start, sl[0].stop - 1
            bb_min = [sl[2].start, sl[1].start, sl[0].start]
            bb_max = [sl[2].stop - 1, sl[1].stop - 1, sl[0].stop - 1]
            lat_co = sorted(set(int(z) for z in np.nonzero(m.any(axis=(1, 2)))[0] + kmin))
        else:
            n_goc, hu_g, thuy_m, lat_co, bb_min, bb_max = 0, np.array([]), np.array([], np.uint8), [], None, None
        ma_thuy = _mode(thuy_m)
        if ma_thuy == 0:                                        # nốt sát màng phổi: xét lân cận 3 voxel
            c = np.round(tam_ijk[::-1]).astype(int)
            lo = np.maximum(c - [2, 6, 6], 0)
            hi = np.minimum(c + [3, 7, 7], thuy.shape)
            ma_thuy = _mode(thuy[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        ten_thuy = ns["TEN_THUY"].get(ma_thuy)
        p = d["p_tho"]
        if ng is None:
            pl, ly_do = "chua_xac_dinh", "chưa thiết lập ngưỡng phân loại"
        elif not np.isfinite(p):
            pl, ly_do = "chua_xac_dinh", "xác suất không hợp lệ"
        else:
            pl, ly_do = ("ac_tinh" if p >= ng["gia_tri_tho"] else "lanh_tinh"), None
        nots.append(dict(
            id=k, ma=f"Nodule {k:02d}", khoa=f"{meta['study_id']}-N{k:02d}",
            tam_lps=[round(float(x), 3) for x in tam_lps],
            tam_chi_so_goc=[round(float(x), 3) for x in tam_ijk],
            lat_tam=int(round(tam_ijk[2])), cac_lat=lat_co, so_lat=len(lat_co),
            bbox_chi_so=None if bb_min is None else dict(min=bb_min, max=bb_max),
            bbox_mm=None if bb_min is None else [round((bb_max[a] - bb_min[a] + 1) * spacing[a], 2) for a in range(3)],
            thuy=ten_thuy, phoi=None if not ten_thuy else ("Phải" if ten_thuy.startswith("R") else "Trái"),
            so_voxel_lv=d["so_voxel"], the_tich_mm3=round(d["the_tich_mm3"], 2),
            duong_kinh_mm=round(d["duong_kinh_mm"], 2),
            so_voxel_goc=n_goc, the_tich_goc_mm3=round(n_goc * vox_goc, 2),
            hu_mo_hinh=dict(tb=d["hu_tb"], min=d["hu_min"], max=d["hu_max"]),
            hu_goc=None if not hu_g.size else dict(tb=float(hu_g.mean()), min=float(hu_g.min()), max=float(hu_g.max())),
            p_tho=p, p_hieu_chuan=d["p_hieu_chuan"], nguong=ng, phan_loai=pl, ly_do_chua_xac_dinh=ly_do,
            diem_pd=d["diem_pd"],
            trang_thai_phan_doan="thanh_cong" if n_goc > 0 else "khong_hien_tren_luoi_goc",
            tam_lv=[float(x) for x in d["tam"]],
        ))

    tong = dict(tong=len(nots),
                lanh=sum(n["phan_loai"] == "lanh_tinh" for n in nots),
                ac=sum(n["phan_loai"] == "ac_tinh" for n in nots),
                chua_xac_dinh=sum(n["phan_loai"] == "chua_xac_dinh" for n in nots),
                phan_doan_thanh_cong=sum(n["trang_thai_phan_doan"] == "thanh_cong" for n in nots))

    # 9. Lưu
    np.save(thu_muc / "nhan.npy", nhan_goc)
    np.save(thu_muc / "anh_lv.npy", anh)                        # cho nhánh tiến triển
    ket_qua = dict(
        study_id=meta["study_id"], trang_thai="da_phan_tich",
        thoi_diem=time.strftime("%Y-%m-%d %H:%M:%S"), thoi_gian_s=round(time.time() - t0, 1),
        mo_hinh=dict(checkpoint=mh.checkpoint, nguong=ng, hieu_chuan=bool(mh.cau_hinh),
                     thu_tu_truc_khoi=config.THU_TU_TRUC_KHOI, canh_bao=mh.canh_bao),
        tien_xu_ly=dict(luoi_lam_viec=list(anh.shape), affine_ras=affine.tolist(),
                        buoc_luoi_mm=[float(s) for s in sp_lv], nguon_mat_na_phoi="lungmask (LTRCLobes) đưa về lưới làm việc — thay mat_na_phoi() của ô 14",
                        che_do_do=config.CHE_DO_DO,
                        the_tich_thuy_ml=the_tich_thuy, so_cua_so=tong_cs,
                        ung_vien_tho=n_tho, ung_vien_trong_phoi=int(n),
                        ung_vien_sau_loc_kich_thuoc=len(nots)),
        kiem_tra=kt, tong_quan=tong, nots=nots, nhat_ky=nhat_ky,
    )
    (thu_muc / "ket_qua.json").write_text(json.dumps(ket_qua, ensure_ascii=False, indent=1), encoding="utf-8")
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    ghi(1.0, f"Xong: {len(nots)} nốt sau lọc")
    return ket_qua
