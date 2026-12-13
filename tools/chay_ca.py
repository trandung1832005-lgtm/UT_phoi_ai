"""Chạy quet_ca() của ô 14 trên một ca DICOM bằng numpy (không có PyTorch/MONAI).

Đầu vào (xuất từ bộ đọc DICOM trong trình duyệt):  ct_hu_i16.raw (k,j,i), thuy_u8.raw (k,j,i), hinh_hoc.json
Đầu ra: ket_qua.json (danh sách nốt) + mặt nạ từng nốt trên lưới DICOM gốc.
Cách dùng: python chay_ca.py <thu_muc> <dn_day_du.pt> [--thu]  (--thu = trọng số ngẫu nhiên, chỉ để thử luồng)
"""
import json, math, sys, time, types
from pathlib import Path
import numpy as np
from scipy import ndimage

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi

thu_muc, ck = Path(sys.argv[1]), sys.argv[2]
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)

# ---- Định nghĩa lấy NGUYÊN VĂN từ ut_phoi.py (hằng số, mat_na_phoi, cau_giua/CAU_GOP) ----
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math,
          ndimage=ndimage, R='', W='', **{t: stub for t in ['Compose', 'LoadImaged', 'EnsureChannelFirstd', 'Orientationd',
          'Spacingd', 'ScaleIntensityRanged', 'CropForegroundd', 'SpatialPadd', 'Lambdad', 'DeleteItemsd', 'CastToTyped', 'EnsureTyped']})
thuc_thi(GOC / 'models/ut_phoi.py', ns)
SP, KHOI, (HU0, HU1) = tuple(ns['SP_GD1']), tuple(ns['KHOI']), ns['CFG']['HU']
log(f"ut_phoi.py: SP {SP} KHOI {KHOI} HU {HU0}..{HU1} ngưỡng {ns['NGUONG_QUET']} ≥{ns['VOXEL_TOI_THIEU']} voxel nới {ns['NOI_PHOI_MM']} mm")

# ---- Trọng số ----
CHI_TIEN_XU_LY = ck == '-'
P = {} if CHI_TIEN_XU_LY else cn.doc_checkpoint(ck)
so_ts = sum(v.size for v in P.values())
log(f"checkpoint {Path(ck).name}: {len(P)} tensor, {so_ts / 1e6:.2f} triệu tham số")
mang = None if CHI_TIEN_XU_LY else cn.MangNumpy(P)

# ---- Dữ liệu (lưới DICOM gốc, LPS) ----
hh = json.load(open(thu_muc / 'hinh_hoc.json'))
nx, ny, nz = hh['dims']; sx, sy, sz = hh['spacing']; ox, oy, oz = hh['origin']
assert hh['direction'] == [1, 0, 0, 0, 1, 0, 0, 0, 1], 'bản này chỉ hỗ trợ direction đơn vị (đúng với ca này)'
ct = np.fromfile(thu_muc / 'ct_hu_i16.raw', '<i2').reshape(nz, ny, nx).astype(np.float32)
thuy = np.fromfile(thu_muc / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx)

# ---- Orientationd('RAS'): (k,j,i) LPS → (X,Y,Z) RAS = lật trục i và j ----
v = ct.transpose(2, 1, 0)[::-1, ::-1, :]
lu = (thuy > 0).transpose(2, 1, 0)[::-1, ::-1, :]
goc_ras = np.array([-(ox + (nx - 1) * sx), -(oy + (ny - 1) * sy), oz])     # tâm voxel (0,0,0) sau khi lật
sp0 = np.array([sx, sy, sz])

# ---- Spacingd(0.7, 0.7, 2.0): lưới mới bắt đầu tại tâm voxel đầu, cùng hướng ----
moi = [int(round((n - 1) * s / p + 1)) for n, s, p in zip(v.shape, sp0, SP)]
def ly_truc(n_cu, s, p, m):
    src = np.arange(m) * p / s
    i0 = np.clip(np.floor(src).astype(int), 0, n_cu - 1); i1 = np.clip(i0 + 1, 0, n_cu - 1)
    return i0, i1, (np.clip(src, 0, n_cu - 1) - i0).astype(np.float32), np.clip(np.round(src).astype(int), 0, n_cu - 1)
hu = v
for ax in range(3):                                     # tam tuyến tách trục = trilinear, biên kẹp
    i0, i1, w, _ = ly_truc(v.shape[ax], sp0[ax], SP[ax], moi[ax])
    sh = [1, 1, 1]; sh[ax] = -1
    hu = np.take(hu, i0, ax) * (1 - w.reshape(sh)) + np.take(hu, i1, ax) * w.reshape(sh)
idx = [ly_truc(v.shape[a], sp0[a], SP[a], moi[a])[3] for a in range(3)]
phoi_lv = lu[np.ix_(*idx)]                              # nearest cho mặt nạ
log(f"RAS + lấy mẫu lại {v.shape} → {hu.shape} ({SP} mm)")

# ---- CropForegroundd(nguồn = phổi, lề 8) → SpatialPadd(KHOI, -1000) ----
nzr = np.argwhere(phoi_lv)
lo = np.maximum(nzr.min(0) - 8, 0); hi = np.minimum(nzr.max(0) + 1 + 8, hu.shape)
hu = hu[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
pad = [((max(k - s, 0)) // 2, max(k - s, 0) - (max(k - s, 0)) // 2) for s, k in zip(hu.shape, KHOI)]
hu = np.pad(hu, pad, constant_values=HU0)
goc_lv = goc_ras + (lo - np.array([p[0] for p in pad])) * np.array(SP)        # tâm voxel (0,0,0) lưới làm việc, RAS
# ---- CastToTyped(int16) → float32 → ScaleIntensityRanged(-1000..400 → 0..1, clip) ----
anh = np.clip((np.trunc(hu).astype(np.int16).astype(np.float32) - HU0) / (HU1 - HU0), 0, 1).astype(np.float32)
del hu, v
log(f"lưới làm việc {anh.shape}, gốc RAS {np.round(goc_lv, 2)}")

phoi_hu = ns['mat_na_phoi'](anh)                         # nhánh dự phòng của ô 14 (lung bị DeleteItemsd xoá)
log(f"mat_na_phoi (ô 14, nguyên văn): {phoi_hu.sum() * ns['VOXEL_MM3'] / 1000:.0f} mL — phổi nối khí quản chạm mép trên nên bị loại")
# SỬA: dùng mặt nạ phổi thật, cắt + đệm giống hệt ảnh (đúng ý 'nhãn có sẵn' của tai_ct)
phoi = np.pad(phoi_lv[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], pad, constant_values=False)
assert phoi.shape == anh.shape
log(f"mặt nạ phổi dùng để lọc: {phoi.sum() * ns['VOXEL_MM3'] / 1000:.0f} mL (5 thùy, cùng lưới làm việc)")

# ---- sliding_window_inference trên toàn khối ----
vt = cn.vi_tri_cua_so(anh.shape, KHOI)
log(f"quét {len(vt[0]) * len(vt[1]) * len(vt[2])} cửa sổ {KHOI}: vị trí {vt}")
if CHI_TIEN_XU_LY:
    np.save(thu_muc / 'anh_lv.npy', anh); np.save(thu_muc / 'phoi_lv.npy', phoi); json.dump(dict(goc_lv=goc_lv.tolist(), shape=list(anh.shape)), open(thu_muc / 'luoi.json', 'w')); raise SystemExit(0)
lg = cn.truot(mang, anh, KHOI, SP, bao=lambda d, n: log(f"  cửa sổ {d}/{n}"))
pm = 1 / (1 + np.exp(-lg))
np.save(thu_muc / 'pm.npy', pm.astype(np.float16))

# ---- Ứng viên như quet_ca() ----
thong = ndimage.binary_dilation(phoi, ndimage.generate_binary_structure(3, 1),
                                iterations=max(1, int(round(ns['NOI_PHOI_MM'] / min(SP)))))
nhi = pm > ns['NGUONG_QUET']
n_tho = ndimage.label(nhi)[1]
lb, n = ndimage.label(nhi & thong)
log(f"ứng viên thô {n_tho} → trong phổi {n}")
khung = ndimage.find_objects(lb)
VOX = ns['VOXEL_MM3']; CAU = ns['CAU_GOP']
ung = []
for i in range(1, n + 1):
    sl = khung[i - 1]; m = lb[sl] == i; so = int(m.sum())
    if so < ns['VOXEL_TOI_THIEU']:
        continue
    tam = np.array(ndimage.center_of_mass(m)) + np.array([s.start for s in sl])
    huv = anh[sl][m] * (HU1 - HU0) + HU0
    blok = cn.khoi_1mm(anh, tam, ns['N_CLS'], SP)
    p_tho = 1 / (1 + math.exp(-mang.logit_ac(blok, ns['SP_NOT'], CAU)))
    ung.append(dict(lb=i, tam=tam, so_voxel=so, the_tich_mm3=so * VOX, duong_kinh_mm=2 * (3 * so * VOX / (4 * np.pi)) ** (1 / 3),
                    hu_tb=float(huv.mean()), hu_min=float(huv.min()), hu_max=float(huv.max()), p_tho=p_tho, diem_pd=float(pm[sl][m].mean())))
ung.sort(key=lambda d: -d['p_tho'])
log(f"{len(ung)} nốt sau lọc ≥ {ns['VOXEL_TOI_THIEU']} voxel")

# ---- Về lưới DICOM gốc: voxel gốc (i,j,k) LPS → RAS → chỉ số lưới làm việc (lân cận gần nhất) ----
lbw = np.zeros(anh.shape, np.uint16)
for k, d in enumerate(ung, 1):
    d['id'] = k; lbw[lb == d['lb']] = k
xs_ras = -(ox + np.arange(nx) * sx); ys_ras = -(oy + np.arange(ny) * sy); zs = oz + np.arange(nz) * sz
wi = np.round((xs_ras - goc_lv[0]) / SP[0]).astype(int); wj = np.round((ys_ras - goc_lv[1]) / SP[1]).astype(int)
wk = np.round((zs - goc_lv[2]) / SP[2]).astype(int)
hop = lambda w, n: (w >= 0) & (w < n)
nhan = np.zeros((nz, ny, nx), np.uint16)
ok_i, ok_j, ok_k = hop(wi, anh.shape[0]), hop(wj, anh.shape[1]), hop(wk, anh.shape[2])
sub = lbw[np.ix_(np.clip(wi, 0, anh.shape[0] - 1), np.clip(wj, 0, anh.shape[1] - 1), np.clip(wk, 0, anh.shape[2] - 1))]
sub = sub * ok_i[:, None, None] * ok_j[None, :, None] * ok_k[None, None, :]
nhan[:] = sub.transpose(2, 1, 0)

TEN = ns['TEN_THUY']; ng = dict(ten='do_nhay_90', mo_ta='độ nhạy 90% trên val — ô 10 (ket_qua_test.json)', gia_tri_tho=0.09334687888622284)
nots = []
for d in ung:
    k = d['id']
    ras = goc_lv + d['tam'] * np.array(SP); lps = np.array([-ras[0], -ras[1], ras[2]])
    ijk = (lps - np.array([ox, oy, oz])) / sp0
    m = nhan == k; vox = np.argwhere(m)                  # (k,j,i)
    t = thuy[m]; t = t[t > 0]
    mt = int(np.bincount(t).argmax()) if t.size else 0
    if mt == 0:
        c = np.round(ijk[::-1]).astype(int); a = np.maximum(c - [2, 6, 6], 0); b = np.minimum(c + [3, 7, 7], thuy.shape)
        w = thuy[a[0]:b[0], a[1]:b[1], a[2]:b[2]]; w = w[w > 0]; mt = int(np.bincount(w).argmax()) if w.size else 0
    hug = ct[m]
    nots.append(dict(
        id=k, ma=f"Nodule {k:02d}", tam_lps=[round(float(x), 2) for x in lps], tam_chi_so_goc=[round(float(x), 2) for x in ijk],
        lat_tam=int(round(ijk[2])), cac_lat=sorted(set(int(z) for z in vox[:, 0])) if len(vox) else [], so_lat=len(set(vox[:, 0])) if len(vox) else 0,
        bbox_mm=[round(float((vox[:, a].max() - vox[:, a].min() + 1) * s), 1) for a, s in ((2, sx), (1, sy), (0, sz))] if len(vox) else None,
        thuy=TEN.get(mt), phoi=None if not mt else ('Phải' if TEN[mt].startswith('R') else 'Trái'),
        so_voxel_lv=d['so_voxel'], the_tich_mm3=round(d['the_tich_mm3'], 1), duong_kinh_mm=round(d['duong_kinh_mm'], 2),
        so_voxel_goc=int(len(vox)), the_tich_goc_mm3=round(len(vox) * sx * sy * sz, 1),
        hu_mo_hinh=dict(tb=d['hu_tb'], min=d['hu_min'], max=d['hu_max']),
        hu_goc=None if not hug.size else dict(tb=float(hug.mean()), min=float(hug.min()), max=float(hug.max())),
        p_tho=d['p_tho'], p_hieu_chuan=None, nguong=ng, phan_loai='ac_tinh' if d['p_tho'] >= ng['gia_tri_tho'] else 'lanh_tinh',
        ly_do_chua_xac_dinh=None, diem_pd=d['diem_pd'],
        trang_thai_phan_doan='thanh_cong' if len(vox) else 'khong_hien_tren_luoi_goc',
        voxel_goc=[int(x) for x in (vox[:, 0] * ny * nx + vox[:, 1] * nx + vox[:, 2])]))
kq = dict(series=hh['series'], study=hh['study'], ngay=hh['ngay'], patient=hh['patient'],
          checkpoint=Path(ck).name, so_tham_so=int(so_ts), cach_chay='numpy float32 (CPU), tái hiện MangDaNhiem3D theo ut_phoi.py',
          luoi_lam_viec=list(anh.shape), so_cua_so=len(vt[0]) * len(vt[1]) * len(vt[2]),
          ung_vien_tho=int(n_tho), ung_vien_trong_phoi=int(n), nots=nots, thoi_gian_s=round(time.time() - t0, 1),
          tong_quan=dict(tong=len(nots), ac=sum(x['phan_loai'] == 'ac_tinh' for x in nots), lanh=sum(x['phan_loai'] == 'lanh_tinh' for x in nots),
                         chua_xac_dinh=0, phan_doan_thanh_cong=sum(x['so_voxel_goc'] > 0 for x in nots)))
json.dump(kq, open(thu_muc / 'ket_qua.json', 'w'), ensure_ascii=False)
log(f"XONG: {len(nots)} nốt · {kq['tong_quan']}")
for x in nots:
    print(f"  {x['ma']} {x['thuy'] or '—':4s} ĐK {x['duong_kinh_mm']:5.1f} mm  TT {x['the_tich_mm3']:7.0f} mm³  HU {x['hu_goc']['tb'] if x['hu_goc'] else float('nan'):6.0f}  p {x['p_tho']:.4f}  {x['phan_loai']}")
