"""KIỂM ĐỊNH toàn chuỗi dò (đề xuất Hessian → MangDaNhiem3D → hậu lọc mạch máu) bằng nốt NHÂN TẠO
chèn vào BẢN SAO ảnh CT thật. Không phải kết quả bệnh nhân.
python kiem_dinh_loc.py <thu_muc_ca(anh_lv.npy, phoi_lv.npy)> <hat> [so_not]
Loại nốt: đặc 6/8/12 mm · kính mờ 12 mm · bán đặc 14 mm · dính mạch máu 6/10 mm · sát màng phổi 8 mm.
In: nốt có được đề xuất không, mô hình có khoanh không, bộ lọc có giữ không, p ác."""
import json, math, sys, types
from pathlib import Path
import numpy as np
from scipy import ndimage
GOC = Path('/home/claude/lung-cancer-ai'); sys.path.insert(0, str(GOC))
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi
from backend.ung_vien import de_xuat, nhanh_toa_ra
from backend.on_dinh import do_on_dinh, la_vung_on_dinh

td, hat = Path(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(hat)
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose', 'LoadImaged', 'EnsureChannelFirstd', 'Orientationd', 'Spacingd', 'ScaleIntensityRanged',
                               'CropForegroundd', 'SpatialPadd', 'Lambdad', 'DeleteItemsd', 'CastToTyped', 'EnsureTyped']})
thuc_thi(GOC / 'models/ut_phoi.py', ns)
SP, SPN, CAU, VMIN = np.array(ns['SP_GD1'], float), tuple(ns['SP_NOT']), ns['CAU_GOP'], ns['VOXEL_TOI_THIEU']
mang = cn.MangNumpy(cn.doc_checkpoint('/mnt/user-data/uploads/mo_hinh/dn_day_du.pt'))
anh = np.load(td / 'anh_lv.npy'); phoi = np.load(td / 'phoi_lv.npy')
hu = (anh * 1400 - 1000).astype(np.float32)
sau = ndimage.distance_transform_edt(phoi, sampling=SP)                        # mm tới mép phổi
mach = phoi & (hu > -300) & (sau > 12)                                         # mạch máu trong nhu mô
LOAI = [('đặc', 3.0, 'dac'), ('đặc', 4.0, 'dac'), ('đặc', 6.0, 'dac'), ('kính mờ', 6.0, 'kinh_mo'), ('bán đặc', 7.0, 'ban_dac'),
        ('dính mạch', 3.0, 'dinh_mach'), ('dính mạch', 5.0, 'dinh_mach'), ('sát màng phổi', 4.0, 'sat_mang')]


def chon_tam(kieu, r, da_co):
    for _ in range(4000):
        if kieu == 'dinh_mach':
            v = np.argwhere(mach)[rng.integers(mach.sum())]
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            c = v + u * (r * 0.9) / SP
        elif kieu == 'sat_mang':
            vv = np.argwhere(phoi & (np.abs(sau - r * 0.9) < 0.5)); c = vv[rng.integers(len(vv))].astype(float)
        else:
            vv = np.argwhere(phoi & (sau > r + 8)); c = vv[rng.integers(len(vv))].astype(float)
        ci = np.round(c).astype(int)
        if not ((ci >= 40).all() and (ci < np.array(anh.shape) - 40).all() and phoi[tuple(ci)]):
            continue
        if all(np.linalg.norm((c - d) * SP) > 45 for d in da_co):
            return c
    raise RuntimeError('không tìm được chỗ đặt nốt')


hu2, nots = hu.copy(), []
g = np.stack(np.meshgrid(*[np.arange(n, dtype=np.int16) for n in anh.shape], indexing="ij"), -1)
for ten, r, kieu in LOAI[: int(sys.argv[3]) if len(sys.argv) > 3 else None]:
    c = chon_tam(kieu, r, [n['c'] for n in nots])
    lo = np.maximum(np.floor(c - (r + 6) / SP).astype(int), 0); hi = np.minimum(np.ceil(c + (r + 6) / SP).astype(int) + 1, anh.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    hd = rng.uniform(0.85, 1.15, 3); d = np.sqrt((((g[sl] - c) * SP / hd) ** 2).sum(-1))   # hơi dẹt, không cầu hoàn hảo
    w = 1 / (1 + np.exp((d - r) / 0.6))
    if kieu == 'kinh_mo':
        muc = -600.0
    elif kieu == 'ban_dac':
        muc = np.where(d < r * 0.45, 20.0, -560.0)
    else:
        muc = 25.0
    nen = hu2[sl]
    hu2[sl] = np.maximum(nen, nen * (1 - w) + (muc + rng.normal(0, 25, nen.shape)) * w)   # giữ mạch/thành sáng hơn đè lên
    nots.append(dict(ten=f"{ten} Ø{2 * r:.0f} mm", kieu=kieu, r=r, c=c))
anh2 = np.clip((np.trunc(hu2) + 1000) / 1400, 0, 1).astype(np.float32)

uv = de_xuat(np.clip(hu2, -1000, 400), phoi, tuple(SP))
print(f"[{td.name} hạt {hat}] {len(uv)} điểm đề xuất", flush=True)
kq = []
for n in nots:
    gan = [(c, s) for c, s, _ in uv if np.linalg.norm((c - n['c']) * SP) <= n['r'] + 4]
    hang = next((i for i, (c, s, _) in enumerate(uv) if np.linalg.norm((c - n['c']) * SP) <= n['r'] + 4), None)
    dong = dict(ten=n['ten'], de_xuat=bool(gan), hang=hang, khoanh=False, giu=False, p=None, ly_do='')
    for c, _ in gan[:2]:
        b = cn.khoi_1mm(anh2, c, 64, tuple(SP)); dd, bo = mang.ma_hoa(b[None], SPN)
        lg = mang.phan_doan(dd, bo); lb, _ = ndimage.label(lg > 0)
        ids = [i for i in np.unique(lb[29:35, 29:35, 29:35]) if i]
        if not ids:
            continue
        j = max(ids, key=lambda q: (lb == q).sum()); m1 = lb == j
        if m1.sum() < VMIN:
            continue
        p = 1 / (1 + math.exp(-mang.phan_loai(dd, CAU)))
        ci = c.astype(int); rr = np.ceil(33 / SP).astype(int)
        lo = np.maximum(ci - rr, 0); hi = np.minimum(ci + rr + 1, anh.shape)
        I, J, K = np.meshgrid(*[np.arange(lo[a], hi[a]) for a in range(3)], indexing='ij')
        bi = np.round(np.stack([(I - ci[0]) * SP[0], (J - ci[1]) * SP[1], (K - ci[2]) * SP[2]], -1) + 31.5).astype(int)
        ok = (bi >= 0).all(-1) & (bi < 64).all(-1); mlv = np.zeros(anh.shape, bool); bb = bi[ok]
        sub = np.zeros(I.shape, bool); sub[ok] = m1[bb[:, 0], bb[:, 1], bb[:, 2]]; mlv[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
        od = do_on_dinh(lambda q: cn.khoi_1mm(anh2, q, 64, tuple(SP)), lambda q: mang.logit_mat_na(q, SPN), np.argwhere(mlv).mean(0), SP)
        trong = float((mlv & phoi).sum() / mlv.sum())
        cs = dict(iou_tb=round(od[0], 2), iou_min=round(od[1], 2)) if od else dict(iou_tb=None, iou_min=None); cs['trong_phoi'] = round(trong, 3)
        cs.update(nhanh_toa_ra(np.clip(hu2, -1000, 400), phoi, mlv, SP) or {})
        lm = not (trong >= 0.8 and la_vung_on_dinh(od)); ly = 'loại' if lm else 'giữ'
        dong.update(khoanh=True, giu=not lm, p=round(p, 3), ly_do=ly or 'giữ', **cs)
        if not lm:
            break
    kq.append(dong)
    print(f"  {dong['ten']:22s} đề xuất {'✓ hạng ' + str(dong['hang'] + 1) if dong['de_xuat'] else '✗':12s} | mô hình khoanh {'✓' if dong['khoanh'] else '✗'} "
          f"| KẾT QUẢ {'GIỮ' if dong['giu'] else 'LOẠI'} | IoU dịch TB {dong.get('iou_tb')} | vỏ đặc {dong.get('ty_le_vo')} nhánh {dong.get('so_nhanh')} | p {dong['p']}", flush=True)
json.dump(kq, open(f'/home/claude/kiem/kiem_dinh_{td.name}_{hat}.json', 'w'), ensure_ascii=False, indent=1)
