"""Áp bước ổn định (backend/on_dinh.py) + điều kiện nằm trong nhu mô phổi cho các vùng mô hình đã khoanh.
python loc_on_dinh.py <thu_muc_ca> — đọc hai_tang_tho.json (hoặc hai_tang.json nếu chưa có bản thô), ghi hai_tang.json."""
import json, math, sys, types
from pathlib import Path
import numpy as np
from scipy import ndimage
import os
_GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _GOC)
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi
from backend.on_dinh import do_on_dinh, quyet_dinh, phoi_dong
from backend.ung_vien import dac_trung_hinh_dang, nhanh_toa_ra
d = Path(sys.argv[1]); tho = d / 'hai_tang_tho.json'
if not tho.exists():
    tho.write_text((d / 'hai_tang.json').read_text())
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose','LoadImaged','EnsureChannelFirstd','Orientationd','Spacingd','ScaleIntensityRanged','CropForegroundd','SpatialPadd','Lambdad','DeleteItemsd','CastToTyped','EnsureTyped']})
thuc_thi(os.path.join(_GOC, 'models', 'ut_phoi.py'), ns)
mang = cn.MangNumpy(cn.doc_checkpoint(os.environ.get('CHECKPOINT', '/mnt/user-data/uploads/mo_hinh/dn_day_du.pt')))
SP = np.array(ns['SP_GD1']); SPN = tuple(ns['SP_NOT'])
anh = np.load(d / 'anh_lv.npy')
k = json.load(open(tho)); hh = json.load(open(d / 'hinh_hoc.json'))
nx, ny, nz = hh['dims']; spg = hh['spacing'][::-1]
ct = np.fromfile(d / 'ct_hu_i16.raw', '<i2').reshape(nz, ny, nx).astype(np.float32); th = np.fromfile(d / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx)
th_dong = phoi_dong(th > 0, hh['spacing'][0])
cat = lambda c: cn.khoi_1mm(anh, c, 64, tuple(SP))
kh = lambda b: mang.logit_mat_na(b, SPN)
f_dem = d / 'on_dinh_cache.json'
dem = json.load(open(f_dem)) if f_dem.exists() else {}
giu, loai = [], []
for i_, n in enumerate(k['nots']):
    print(f'TIEN_DO {i_}/{len(k["nots"])}', flush=True)
    key = f"{n['tam_lv'][0]:.2f},{n['tam_lv'][1]:.2f},{n['tam_lv'][2]:.2f}"
    if key not in dem:
        od = do_on_dinh(cat, kh, n['tam_lv'], SP); dem[key] = None if od is None else list(od)
        json.dump(dem, open(f_dem, 'w'))
    od = dem[key]
    m = np.zeros(nx * ny * nz, bool); m[n['voxel_goc']] = True; m = m.reshape(nz, ny, nx)
    f = dac_trung_hinh_dang(np.clip(ct, -1000, 400), th, m, spg) or {}
    vo = nhanh_toa_ra(ct, th, m, spg)
    trong = round(float(th_dong[m].mean()), 3) if m.any() else 0.0
    n['on_dinh'] = None if od is None else dict(iou_tb=round(od[0], 3), iou_min=round(od[1], 3)); n['trong_phoi'] = trong; n['vo'] = vo
    ly = quyet_dinh(od, trong, vo)
    (loai if ly else giu).append(dict(n, ly_do_loai=ly))
    print(f"  #{n['id']:02d} {n['thuy']} Ø{n['duong_kinh_mm']:.1f} p{n['p_tho']:.2f} on_dinh={n['on_dinh']} trong_phoi={trong} vo={vo} → {'LOẠI: ' + ly if ly else 'GIỮ'}", flush=True)
for i, n in enumerate(giu, 1):
    n['id_goc'] = n.get('id_goc', n['id']); n['id'] = i; n['ma'] = f"Nodule {i:02d}"
k['nots'] = giu
k['da_loai'] = [dict(id_goc=n['id'], thuy=n['thuy'], duong_kinh_mm=n['duong_kinh_mm'], p_tho=n['p_tho'], ly_do=n['ly_do_loai'],
                     tam_lps=n['tam_lps'], on_dinh=n['on_dinh'], vo=n['vo']) for n in loai]
json.dump(k, open(d / 'hai_tang.json', 'w'), ensure_ascii=False)
print(f"{d.name}: giữ {len(giu)}, loại {len(loai)}")
