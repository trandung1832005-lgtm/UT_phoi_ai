"""Dự đoán thể tích ↔ thực tế cho đúng NỐT CỦA TẬP TEST (bệnh nhân có 3 lần chụp T0, T1, T2):
  python so_sanh_the_tich_test.py <T0> <T1> <T2> <test_15.json> <dn_day_du.pt>
Vị trí nốt ở từng lần chụp lấy từ tập test (toạ độ bác sĩ đánh dấu). Ở mỗi lần chụp, lấy vùng MÔ HÌNH khoanh (hai_tang_tho.json,
trước bộ lọc mạch máu của trang) có tâm cách vị trí đó ≤ max(8 mm, bán kính vùng).
Mô hình chỉ dùng T0 và T1: r̂ = tien_trien(khối T0, khối T1, Δt01) → V̂2 = V1 · exp(r̂ · Δt12 / Δt01).
"Thực tế" = thể tích vùng mô hình khoanh trên ảnh T2 (dữ liệu không có nhãn thể tích của bác sĩ).
Ghi <T2>/so_sanh_the_tich.json."""
import json, math, sys, types
from datetime import date
from pathlib import Path
import numpy as np
from scipy import ndimage
GOC = Path('/home/claude/lung-cancer-ai'); sys.path.insert(0, str(GOC))
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi

ds = [Path(a) for a in sys.argv[1:4]]; T = json.load(open(sys.argv[4])); ck = sys.argv[5]
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose', 'LoadImaged', 'EnsureChannelFirstd', 'Orientationd', 'Spacingd', 'ScaleIntensityRanged',
                               'CropForegroundd', 'SpatialPadd', 'Lambdad', 'DeleteItemsd', 'CastToTyped', 'EnsureTyped']})
thuc_thi(GOC / 'models/ut_phoi.py', ns)
SPN = tuple(ns['SP_NOT'])
mang = cn.MangNumpy(cn.doc_checkpoint(ck))

hh = [json.load(open(d / 'hinh_hoc.json')) for d in ds]
tho = [json.load(open(d / 'hai_tang_tho.json'))['nots'] for d in ds]
giu = [{n.get('id_goc', n['id']): n['id'] for n in json.load(open(d / 'hai_tang.json'))['nots']} for d in ds]
pid = hh[0]['patient']
ngay = lambda s: date(int(s[:4]), int(s[4:6]), int(s[6:8]))
dt01 = (ngay(hh[1]['ngay']) - ngay(hh[0]['ngay'])).days; dt12 = (ngay(hh[2]['ngay']) - ngay(hh[1]['ngay'])).days


def tim(k, lps):
    """vùng mô hình khoanh gần vị trí test nhất ở lần chụp k (hoặc None)"""
    best = None
    for n in tho[k]:
        d = float(np.linalg.norm(np.array(n['tam_lps']) - np.array(lps)))
        if d <= max(8.0, n['duong_kinh_mm'] / 2) and (best is None or d < best[0]): best = (d, n)
    return best[1] if best else None


id_web = lambda k, n: None if n is None else (giu[k][n['id']] if n['id'] in giu[k] else 100 + n['id'])   # 100+ = vùng bị bộ lọc loại
nam = [h['ngay'][:4] for h in hh]
kq = []
for nod in sorted({e['nodule'] for e in T[pid]}):
    e = {x['ngay']: x for x in T[pid] if x['nodule'] == nod}
    if not all(h['ngay'] in e for h in hh): continue
    n = [tim(k, e[hh[k]['ngay']]['lps']) for k in range(3)]
    muc = dict(nodule=nod, nhan=e[hh[0]['ngay']]['nhan'], id_T0=id_web(0, n[0]), id_T1=id_web(1, n[1]), id_T2=id_web(2, n[2]),
               dt01_ngay=dt01, dt12_ngay=dt12, V0_mm3=n[0] and n[0]['the_tich_mm3'], V1_mm3=n[1] and n[1]['the_tich_mm3'],
               V2_thuc_te_mm3=n[2] and n[2]['the_tich_mm3'], D2_thuc_te_mm=n[2] and n[2]['duong_kinh_mm'],
               V2_du_doan_mm3=None, D2_du_doan_mm=None, ty_le_mo_hinh_nam=None, ly_do=None)
    thieu = [nam[k] for k in range(2) if n[k] is None]
    if thieu:
        muc['ly_do'] = f"mô hình không khoanh được nốt trên ảnh {', '.join(thieu)}"
    else:
        b0 = np.load(ds[0] / f"khoi_{n[0]['id']:02d}.npy"); b1 = np.load(ds[1] / f"khoi_{n[1]['id']:02d}.npy")
        r = float(mang.tien_trien(b0, b1, float(dt01), SPN))
        v = n[1]['the_tich_mm3'] * math.exp(r * dt12 / dt01)
        muc.update(log_ty_le_mo_hinh=r, ty_le_mo_hinh_nam=math.exp(r * 365 / dt01), V2_du_doan_mm3=v, D2_du_doan_mm=2 * (3 * v / (4 * math.pi)) ** (1 / 3))
        if n[2] is not None:
            muc['sai_so_pct'] = 100 * (v - n[2]['the_tich_mm3']) / n[2]['the_tich_mm3']
            muc['sai_so_giu_nguyen_pct'] = 100 * (n[1]['the_tich_mm3'] - n[2]['the_tich_mm3']) / n[2]['the_tich_mm3']
        else:
            muc['ly_do'] = f'mô hình không khoanh được nốt trên ảnh {nam[2]} để đo thực tế'
    kq.append(muc)
    print(pid, nod, muc['nhan'], 'V', muc['V0_mm3'], muc['V1_mm3'], '→ dự đoán', muc['V2_du_doan_mm3'] and round(muc['V2_du_doan_mm3']),
          '· thực tế', muc['V2_thuc_te_mm3'], '· sai số', muc.get('sai_so_pct') and round(muc['sai_so_pct']), '· giữ nguyên', muc.get('sai_so_giu_nguyen_pct') and round(muc['sai_so_giu_nguyen_pct']), muc['ly_do'] or '')
json.dump(dict(ngay=[h['ngay'] for h in hh], dt01_ngay=dt01, dt12_ngay=dt12, theo='tap_test', cap=kq),
          open(ds[2] / 'so_sanh_the_tich.json', 'w'), ensure_ascii=False, indent=1)
