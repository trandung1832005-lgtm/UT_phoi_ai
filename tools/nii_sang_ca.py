"""Chuyển một ca GD1 (NIfTI: {pid}_ct, {pid}_lung, {pid}_agree) sang thư mục ca dùng cho chay_ca.py / chay_hai_tang.py.
python nii_sang_ca.py <thu_muc_nii> <pid> <thu_muc_ra>
Ghi: ct_hu_i16.raw (z,y,x; HU nguyên giá trị file), thuy_u8.raw (1 = phổi — GD1 không chia thùy),
     agree_u8.raw (số bác sĩ đồng thuận, 0 = không có nốt), hinh_hoc.json (LPS, hướng đơn vị).
Ảnh KHÔNG nội suy: nếu affine có trục ngược hướng LPS thì chỉ LẬT mảng theo trục đó."""
import gzip, json, struct, sys
from pathlib import Path
import numpy as np


def doc_nii(p):
    b = gzip.open(p).read()
    d = struct.unpack('<8h', b[40:56]); nd = d[0]; dims = d[1:nd + 1]
    dt = struct.unpack('<h', b[70:72])[0]; off = int(struct.unpack('<f', b[108:112])[0])
    slope, inter = struct.unpack('<2f', b[112:120])
    sform = struct.unpack('<h', b[254:256])[0]
    srow = np.array(struct.unpack('<12f', b[280:328]), float).reshape(3, 4)
    assert sform > 0, 'cần sform'
    ty = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16}[dt]
    a = np.frombuffer(b[off:], ty, int(np.prod(dims))).reshape(dims[::-1])        # (z, y, x)
    if slope not in (0.0, 1.0) or inter != 0.0:
        a = a * slope + inter
    return a, srow


def mat_na_phoi_hu(ct_zyx):
    """Phổi theo HU (khi không có mặt nạ): khí < −320 HU, bỏ khí ngoài cơ thể (chạm mép ảnh trên từng lát), giữ 2 khối lớn nhất."""
    from scipy import ndimage
    khi = ct_zyx < -320
    trong = np.zeros_like(khi)
    for k, s in enumerate(khi):
        lb, n = ndimage.label(s)
        if n:
            mep = set(np.unique(np.concatenate([lb[0], lb[-1], lb[:, 0], lb[:, -1]]))) - {0}
            trong[k] = s & ~np.isin(lb, list(mep))
    lb, n = ndimage.label(trong)
    if not n: return trong
    c = np.bincount(lb.ravel()); c[0] = 0
    giu = [i for i in np.argsort(c)[::-1][:2] if c[i] > 0.1 * c.max()]
    return np.isin(lb, giu)


if __name__ == '__main__':
    goc, pid, ra = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); ra.mkdir(parents=True, exist_ok=True)
    ct, A = doc_nii(goc / f'{pid}_ct.nii.gz')
    if (goc / f'{pid}_lung.nii.gz').exists():
        lung, A2 = doc_nii(goc / f'{pid}_lung.nii.gz'); agr, A3 = doc_nii(goc / f'{pid}_agree.nii.gz')
        assert ct.shape == lung.shape == agr.shape and np.allclose(A, A2) and np.allclose(A, A3), 'ba file không cùng lưới'
    else:                                                                              # GD2: không có mặt nạ đi kèm → phổi theo HU
        lung = mat_na_phoi_hu(ct); agr = np.zeros(ct.shape, np.uint8); A2 = A
        print(f'không có mặt nạ phổi đi kèm — tách phổi theo HU: {int(lung.sum())} voxel')
    M = A[:, :3].copy(); o = A[:, 3].copy()
    assert np.allclose(M, np.diag(np.diag(M)), atol=1e-6), 'affine có xoay — chưa hỗ trợ'
    M = np.diag([-1.0, -1.0, 1.0]) @ M; o = np.diag([-1.0, -1.0, 1.0]) @ o          # RAS → LPS
    sp = np.abs(np.diag(M)); n = ct.shape[::-1]                                       # (nx, ny, nz)
    lat = []
    for ax in range(3):                                                               # lật trục âm → hướng đơn vị
        if M[ax, ax] < 0:
            o[ax] = o[ax] + M[ax, ax] * (n[ax] - 1); lat.append(2 - ax)
    if lat:
        ct, lung, agr = (np.flip(v, axis=tuple(lat)) for v in (ct, lung, agr))
    hu = np.ascontiguousarray(ct).astype(np.int16)
    assert np.array_equal(hu.astype(np.float64), np.ascontiguousarray(ct).astype(np.float64)), 'HU không nguyên — không lưu int16 được'
    hu.tofile(ra / 'ct_hu_i16.raw')
    # Mặt nạ phổi GD1 KHÔNG chứa voxel của nốt (nốt là "lỗ" trong mặt nạ, ~50% thể tích nốt nằm ngoài) — lấp lỗ trên từng lát
    # trục để nốt nằm trong phổi như ở các ca DICOM (mặt nạ thùy TotalSegmentator chứa nốt). Không đổi ảnh CT.
    from scipy import ndimage
    phoi = np.stack([ndimage.binary_fill_holes(s) for s in (np.ascontiguousarray(lung) > 0)])
    print(f'lấp lỗ mặt nạ phổi: +{int(phoi.sum() - (lung > 0).sum())} voxel')
    phoi.astype(np.uint8).tofile(ra / 'thuy_u8.raw')
    np.ascontiguousarray(agr).astype(np.uint8).tofile(ra / 'agree_u8.raw')
    json.dump(dict(dims=[int(v) for v in n], spacing=[float(v) for v in sp], origin=[float(v) for v in o],
                   direction=[1, 0, 0, 0, 1, 0, 0, 0, 1], series=f'gd1-{pid}', study=f'gd1-{pid}', ngay='', patient=pid,
                   nguon='GD1 (NIfTI đã xử lý, tập TEST)', lat_truc=lat),
              open(ra / 'hinh_hoc.json', 'w'))
    print(pid, 'dims', n, 'spacing', np.round(sp, 3), 'lật trục (z,y,x)', lat, 'HU', int(hu.min()), int(hu.max()))
