"""Hai tầng trên một lần chụp: ung_vien.de_xuat() → MangDaNhiem3D ở chế độ khối 64³ 1 mm (như ô 16).
python chay_hai_tang.py <thu_muc_ca> <dn_day_du.pt>
Thư mục ca cần: anh_lv.npy, phoi_lv.npy, ct_hu_i16.raw, thuy_u8.raw, hinh_hoc.json, luoi.json (gốc lưới làm việc).
Ghi: hai_tang_tho.json (chạy tiếp tools/loc_on_dinh.py để loại mạch máu → hai_tang.json) (nốt + mặt nạ trên lưới DICOM gốc + khối 64³ để chạy nhánh tiến triển).
"""
import json, math, sys, time, types
from pathlib import Path
import numpy as np
from scipy import ndimage
GOC = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(GOC))
from backend import chay_numpy as cn
from backend.ung_vien import de_xuat
from backend.model_loader import thuc_thi

td, ck = Path(sys.argv[1]), sys.argv[2]
t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose', 'LoadImaged', 'EnsureChannelFirstd', 'Orientationd', 'Spacingd', 'ScaleIntensityRanged',
                               'CropForegroundd', 'SpatialPadd', 'Lambdad', 'DeleteItemsd', 'CastToTyped', 'EnsureTyped']})
thuc_thi(GOC / 'models/ut_phoi.py', ns)
SP, SPN, CAU, VMIN = tuple(ns['SP_GD1']), tuple(ns['SP_NOT']), ns['CAU_GOP'], ns['VOXEL_TOI_THIEU']
mang = cn.MangNumpy(cn.doc_checkpoint(ck))
anh = np.load(td / 'anh_lv.npy'); phoi = np.load(td / 'phoi_lv.npy'); hu_lv = anh * 1400 - 1000
hh = json.load(open(td / 'hinh_hoc.json')); goc_lv = np.array(json.load(open(td / 'luoi.json'))['goc_lv'])
nx, ny, nz = hh['dims']; sx, sy, sz = hh['spacing']; ox, oy, oz = hh['origin']
ct = np.fromfile(td / 'ct_hu_i16.raw', '<i2').reshape(nz, ny, nx); thuy = np.fromfile(td / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx)

uv = de_xuat(hu_lv, phoi, SP)
log(f"tầng 1: {len(uv)} điểm đề xuất")
gg = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing='ij'), -1).astype(np.float32)
nhan = []
for n_, (c, diem, sig) in enumerate(uv):
    print(f'TIEN_DO {n_}/{len(uv)}', flush=True)
    b = cn.khoi_1mm(anh, c, 64, SP)
    d, bo = mang.ma_hoa(b[None], SPN)
    lg = mang.phan_doan(d, bo); p_ac = 1 / (1 + math.exp(-mang.phan_loai(d, CAU)))
    lb, k = ndimage.label(lg > 0)
    gan = lb[29:35, 29:35, 29:35]; ids = [i for i in np.unique(gan) if i]          # thành phần chạm lõi ±3 mm quanh tâm
    if not ids:
        continue
    i = max(ids, key=lambda j: (lb == j).sum()); m = lb == i; v = int(m.sum())
    if v < VMIN:
        continue
    tb = np.array(ndimage.center_of_mass(m)) - 31.5                 # lệch tâm (mm) trong khối 1 mm
    tam_lv = c + tb / np.array(SP)
    nhan.append(dict(c=c, tam_lv=tam_lv, khoi=b, mask=m, v=v, p_ac=p_ac, diem_pd=float(1 / (1 + np.exp(-lg[m])).mean()), diem_dot=diem))
    log(f"  điểm {n_ + 1}/{len(uv)}: NỐT {v} mm³ p_ác {p_ac:.3f}")
log(f"tầng 2: {len(nhan)}/{len(uv)} điểm mô hình khoanh được nốt")
# gộp trùng (hai điểm đề xuất trên cùng một nốt)
nhan.sort(key=lambda x: -x['v']); giu = []
for x in nhan:
    r = (3 * x['v'] / (4 * np.pi)) ** (1 / 3)
    if all(np.linalg.norm((x['tam_lv'] - y['tam_lv']) * np.array(SP)) > max(r, 4.0) for y in giu):
        giu.append(x)
giu.sort(key=lambda x: -x['p_ac'])
log(f"sau gộp trùng: {len(giu)} nốt")

# mặt nạ 1 mm → lưới DICOM gốc (lân cận gần nhất), tọa độ qua RAS
nots = []
for k, x in enumerate(giu, 1):
    ras = goc_lv + x['tam_lv'] * np.array(SP); lps = np.array([-ras[0], -ras[1], ras[2]])
    ijk = (lps - np.array([ox, oy, oz])) / np.array([sx, sy, sz])
    ras_khoi = goc_lv + x['c'].astype(int) * np.array(SP)           # khoi_1mm cắt quanh int(tâm) — gốc khối ≈ tâm − 31.5 mm
    lo = np.maximum(np.floor(ijk - 36 / np.array([sx, sy, sz])).astype(int), 0)
    hi = np.minimum(np.ceil(ijk + 36 / np.array([sx, sy, sz])).astype(int), [nx, ny, nz])
    I, J, K = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), np.arange(lo[2], hi[2]), indexing='ij')
    xr, yr, zr = -(ox + I * sx), -(oy + J * sy), oz + K * sz
    bi = np.round(np.stack([xr, yr, zr], -1) - ras_khoi + 31.5).astype(int)
    ok = (bi >= 0).all(-1) & (bi < 64).all(-1)
    trong = np.zeros(I.shape, bool); bb = bi[ok]; trong[ok] = x['mask'][bb[:, 0], bb[:, 1], bb[:, 2]]
    vox = np.stack([K[trong], J[trong], I[trong]], 1)
    flat = vox[:, 0] * ny * nx + vox[:, 1] * nx + vox[:, 2]
    t = thuy.reshape(-1)[flat]; t = t[t > 0]; mt = int(np.bincount(t).argmax()) if t.size else 0
    hug = ct.reshape(-1)[flat].astype(float)
    TEN = ns['TEN_THUY']
    nots.append(dict(id=k, ma=f"Nodule {k:02d}", tam_lps=[round(float(v), 2) for v in lps], tam_chi_so_goc=[round(float(v), 2) for v in ijk],
        lat_tam=int(round(ijk[2])), cac_lat=sorted(set(int(z) for z in vox[:, 0])), so_lat=len(set(vox[:, 0].tolist())),
        bbox_mm=[round(float(np.ptp(vox[:, a]) + 1) * s, 1) for a, s in ((2, sx), (1, sy), (0, sz))] if len(vox) else None,
        thuy=TEN.get(mt), phoi=None if not mt else ('Phải' if TEN[mt].startswith('R') else 'Trái'),
        so_voxel_lv=x['v'], the_tich_mm3=float(x['v']), duong_kinh_mm=round(2 * (3 * x['v'] / (4 * np.pi)) ** (1 / 3), 2),
        so_voxel_goc=int(len(vox)), the_tich_goc_mm3=round(len(vox) * sx * sy * sz, 1),
        hu_mo_hinh=dict(tb=float((x['khoi'][x['mask']] * 1400 - 1000).mean()), min=float((x['khoi'][x['mask']] * 1400 - 1000).min()),
                        max=float((x['khoi'][x['mask']] * 1400 - 1000).max())),
        hu_goc=None if not len(hug) else dict(tb=float(hug.mean()), min=float(hug.min()), max=float(hug.max())),
        p_tho=x['p_ac'], p_hieu_chuan=None, diem_pd=x['diem_pd'], trang_thai_phan_doan='thanh_cong' if len(vox) else 'khong_hien_tren_luoi_goc',
        voxel_goc=[int(f) for f in flat], tam_lv=[float(v) for v in x['tam_lv']]))
    np.save(td / f'khoi_{k:02d}.npy', x['khoi'])
json.dump(dict(series=hh['series'], study=hh['study'], ngay=hh['ngay'], patient=hh['patient'], so_de_xuat=len(uv),
               so_mo_hinh_khoanh=len(nhan), nots=nots, thoi_gian_s=round(time.time() - t0)),
          open(td / 'hai_tang_tho.json', 'w'), ensure_ascii=False)
log("XONG")
for x in nots:
    print(f"  {x['ma']} {x['thuy'] or '—':4s} ĐK {x['duong_kinh_mm']:5.1f} mm TT {x['the_tich_mm3']:6.0f} mm³ HU {x['hu_goc']['tb'] if x['hu_goc'] else 0:6.0f} p_ác {x['p_tho']:.3f}")
