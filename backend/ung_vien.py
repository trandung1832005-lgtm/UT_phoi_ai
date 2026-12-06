"""Tầng 1 (KHÔNG phải mô hình học sâu): đề xuất các điểm nghi là nốt trong phổi.

Lý do có tầng này: nhánh quét toàn khối của MangDaNhiem3D (ô 14) gần như không phát hiện được nốt
(CPM test 0,071; thử nốt nhân tạo Ø12 mm chỉ cho p = 0,055), trong khi ở chế độ khối 64³ 1 mm
quanh một vị trí (ô 16) mô hình khoanh nốt tốt (Dice ~0,6–0,7). Tầng này cung cấp vị trí; tầng 2 —
chính mô hình — quyết định có nốt hay không, khoanh mặt nạ, phân loại ác/lành, ước tính tiến triển.

Bộ lọc: "dot enhancement" theo trị riêng Hessian (Li, Sone, Doi 2003), đa thang, chuẩn hoá theo
thang (σ²): vùng sáng dạng cầu có cả ba trị riêng âm; mạch máu (dạng ống) có một trị riêng ≈ 0.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _hessian_trieng(v: np.ndarray, sigma_mm: float, sp, chon: np.ndarray):
    """Trị riêng Hessian (đã chuẩn hoá σ²) tại các voxel `chon`, sắp tăng dần."""
    s = [sigma_mm / p for p in sp]
    H = np.empty((chon.sum(), 3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            o = [0, 0, 0]; o[a] += 1; o[b] += 1
            d = ndimage.gaussian_filter(v, s, order=o).astype(np.float32)[chon] / (sp[a] * sp[b])
            H[:, a, b] = H[:, b, a] = d * sigma_mm ** 2
    return np.linalg.eigvalsh(H)


def de_xuat(hu: np.ndarray, phoi: np.ndarray, sp, so_toi_da=80, sigmas=(1.5, 2.5, 3.5, 5.0),
            nguong_hu=-650.0, khoang_cach_mm=6.0):
    """Trả danh sách (tâm voxel, điểm đốm, σ tốt nhất) trên lưới của `hu`, sắp giảm theo điểm."""
    vung = ndimage.binary_dilation(phoi, iterations=2) & (hu > nguong_hu)      # mô đặc trong phổi (kể cả sát màng)
    vung &= ndimage.binary_erosion(np.ones_like(phoi), iterations=3)
    if not vung.any():
        return []
    v = np.clip(hu, -1000, 400).astype(np.float32)
    diem = np.zeros(hu.shape, np.float32)
    thang = np.zeros(hu.shape, np.float32)
    for s in sigmas:
        l = _hessian_trieng(v, s, sp, vung)                     # l[:,0] ≤ l[:,1] ≤ l[:,2]
        lon, nho = np.abs(l[:, 0]), np.abs(l[:, 2])
        z = np.where((l[:, 2] < 0), nho ** 2 / np.maximum(lon, 1e-6), 0.0).astype(np.float32)
        d = np.zeros(hu.shape, np.float32); d[vung] = z
        tot = d > diem
        diem[tot] = d[tot]; thang[tot] = s
    kich = [max(int(round(khoang_cach_mm / p)), 1) * 2 + 1 for p in sp]
    dinh = (diem == ndimage.maximum_filter(diem, size=kich)) & (diem > 0)
    toa = np.argwhere(dinh)
    gt = diem[dinh]
    thu_tu = np.argsort(-gt)[:so_toi_da]
    return [(toa[i].astype(float), float(gt[i]), float(thang[tuple(toa[i])])) for i in thu_tu]


def dac_trung_hinh_dang(hu, phoi, mask, sp, ban_kinh_mm=20.0):
    """Đặc trưng hình dạng của vùng mô hình khoanh (dùng để tách nốt khỏi mạch máu/phế quản).
    - do_day: độ dày cục bộ lớn nhất của mô trong vùng (mm) = 2 × khoảng cách xa nhất từ một voxel mô tới không khí.
      Mạch máu mảnh (Ø 2–6 mm) dù đoạn bị khoanh dài; nốt dày xấp xỉ đường kính của nó.
    - ty_le_day = do_day / đường kính tương đương của vùng.
    - keo_dai = căn(trị riêng lớn nhất / nhỏ nhất) của tọa độ vùng (mm).
    Ngưỡng mô tự thích nghi theo HU trung vị của vùng để nốt kính mờ (~−600 HU) vẫn có "mô"."""
    import numpy as np
    from scipy import ndimage
    sp = np.asarray(sp, float); idx = np.argwhere(mask)
    if len(idx) < 4:
        return None
    c = np.round(idx.mean(0)).astype(int); r = np.ceil(ban_kinh_mm / sp).astype(int)
    lo = np.maximum(c - r, 0); hi = np.minimum(c + r + 1, mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    m, h = mask[sl], hu[sl]
    v_mm3 = m.sum() * sp.prod(); d_tt = 2 * (3 * v_mm3 / (4 * np.pi)) ** (1 / 3)
    med = float(np.median(h[m])); nguong = float(np.clip((med - 850.0) / 2, -720.0, -400.0))
    mo = h > nguong
    day = 2 * float(ndimage.distance_transform_edt(mo, sampling=sp)[m & mo].max()) if (m & mo).any() else 0.0
    q = (idx - idx.mean(0)) * sp; ev = np.clip(np.linalg.eigvalsh(np.cov(q.T)), 1e-6, None)
    trong = float((m & (phoi[sl] > 0)).sum() / m.sum())
    return dict(d_tuong_duong=round(d_tt, 2), do_day=round(day, 2), ty_le_day=round(day / d_tt, 3),
                keo_dai=round(float(np.sqrt(ev[-1] / ev[0])), 2), hu_trung_vi=round(med), trong_phoi=round(trong, 3))


def nhanh_toa_ra(hu, phoi, mask, sp, trong_mm=3.0, ngoai_mm=7.0, hu_dac=-500.0, the_tich_min_mm3=3.0):
    """Đếm các nhánh mô đặc tỏa ra từ vùng khoanh: trong lớp vỏ cách vùng trong_mm–ngoai_mm (trong phổi),
    mỗi thành phần liên thông của mô đặc (HU > hu_dac) là một nhánh.
    - so_nhanh: số nhánh; ty_le_vo: tỷ lệ thể tích lớp vỏ là mô đặc.
    Chỗ mạch máu chia nhánh: nhiều nhánh to so với chính vùng → ty_le_vo cao. Nốt thật: xung quanh là nhu mô khí,
    chỉ vài mạch mảnh chạm vào → ty_le_vo thấp."""
    import numpy as np
    from scipy import ndimage
    sp = np.asarray(sp, float); idx = np.argwhere(mask)
    if len(idx) < 4:
        return None
    pad = np.ceil((ngoai_mm + 2) / sp).astype(int)
    lo = np.maximum(idx.min(0) - pad, 0); hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    m, h, p = mask[sl], hu[sl], ndimage.binary_dilation(phoi[sl] > 0, iterations=2)
    d = ndimage.distance_transform_edt(~m, sampling=sp)
    vo = (d > trong_mm) & (d <= ngoai_mm) & p
    dac = (h > hu_dac) & vo
    lb, n = ndimage.label(dac, structure=np.ones((3, 3, 3)))
    if n:
        tt = ndimage.sum(np.ones_like(lb), lb, index=np.arange(1, n + 1)) * sp.prod()
        n = int((tt >= the_tich_min_mm3).sum())
    return dict(so_nhanh=n, ty_le_vo=round(float(dac.sum() / max(vo.sum(), 1)), 3))
