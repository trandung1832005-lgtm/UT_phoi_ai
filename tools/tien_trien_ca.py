"""Ghép nốt giữa hai lần chụp và chạy nhánh tien_trien() của MangDaNhiem3D (numpy).
python tien_trien_ca.py <thu_muc_T0> <thu_muc_T1> <dn_day_du.pt>
Cần trong mỗi thư mục: hai_tang.json, khoi_XX.npy (từ chay_hai_tang.py), thuy_u8.raw, hinh_hoc.json.
Ghi: <thu_muc_T1>/tien_trien.json

Cách làm:
  1. Căn hai lần chụp bằng phép tịnh tiến đưa trọng tâm phổi (5 thùy) về trùng nhau.
  2. Ghép nốt T0↔T1 bằng thuật toán Hungary trên khoảng cách tâm sau căn, chỉ nhận cặp ≤ 15 mm.
  3. Mỗi cặp: model.tien_trien(khối T0, khối T1, Δt ngày) → r̂ = log(V1/V0) do mô hình ước.
  4. Thể tích dự đoán 1 năm sau lần chụp cuối = V1 · exp(r̂ · 365/Δt)
     (giả định tốc độ tăng theo hàm mũ không đổi — cùng giả định với thời gian nhân đôi VDT).
"""
import json, math, sys, types
from datetime import date
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
GOC = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(GOC))
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi

d0, d1, ck = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
GHEP_MM, TUONG_LAI_NGAY = 15.0, 365
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose', 'LoadImaged', 'EnsureChannelFirstd', 'Orientationd', 'Spacingd', 'ScaleIntensityRanged',
                               'CropForegroundd', 'SpatialPadd', 'Lambdad', 'DeleteItemsd', 'CastToTyped', 'EnsureTyped']})
thuc_thi(GOC / 'models/ut_phoi.py', ns)
SPN, NGUONG_TANG = tuple(ns['SP_NOT']), ns['NGUONG_TANG']
mang = cn.MangNumpy(cn.doc_checkpoint(ck))


def trong_tam_phoi(d):
    hh = json.load(open(d / 'hinh_hoc.json')); nx, ny, nz = hh['dims']
    t = np.fromfile(d / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx)
    k, j, i = [a.mean() for a in np.nonzero(t[:, ::2, ::2])]
    sx, sy, sz = hh['spacing']; ox, oy, oz = hh['origin']
    return np.array([ox + 2 * i * sx, oy + 2 * j * sy, oz + k * sz]), hh


c0, hh0 = trong_tam_phoi(d0); c1, hh1 = trong_tam_phoi(d1)
dich = c1 - c0
ngay = lambda s: date(int(s[:4]), int(s[4:6]), int(s[6:8]))
dt = (ngay(hh1['ngay']) - ngay(hh0['ngay'])).days
k0, k1 = json.load(open(d0 / 'hai_tang.json')), json.load(open(d1 / 'hai_tang.json'))
n0, n1 = k0['nots'], k1['nots']
print(f"Δt = {dt} ngày · dịch trọng tâm phổi T0→T1 (LPS mm) = {np.round(dich, 1)} · {len(n0)} nốt T0, {len(n1)} nốt T1")

C = np.full((len(n0), len(n1)), 1e6)
for a, x in enumerate(n0):
    for b, y in enumerate(n1):
        C[a, b] = np.linalg.norm(np.array(x['tam_lps']) + dich - np.array(y['tam_lps']))
cap = [(a, b) for a, b in zip(*linear_sum_assignment(C)) if C[a, b] <= GHEP_MM] if len(n0) and len(n1) else []

kq = []
for a, b in cap:
    x, y = n0[a], n1[b]
    b0 = np.load(d0 / f"khoi_{x.get('id_goc', x['id']):02d}.npy"); b1 = np.load(d1 / f"khoi_{y.get('id_goc', y['id']):02d}.npy")
    r_hat = mang.tien_trien(b0, b1, float(dt), SPN)
    r_do = math.log(y['the_tich_mm3'] / x['the_tich_mm3'])
    v_tl = y['the_tich_mm3'] * math.exp(r_hat * TUONG_LAI_NGAY / dt)
    kq.append(dict(id_T0=x['id'], id_T1=y['id'], khoang_cach_mm=round(float(C[a, b]), 1), dt_ngay=dt,
                   V0_mm3=x['the_tich_mm3'], V1_mm3=y['the_tich_mm3'],
                   log_ty_le_mo_hinh=r_hat, ty_le_mo_hinh=math.exp(r_hat), log_ty_le_do=r_do, ty_le_do=math.exp(r_do),
                   tang_ro_mo_hinh=bool(r_hat >= NGUONG_TANG),
                   vdt_ngay_mo_hinh=None if abs(r_hat) < 1e-6 else dt * math.log(2) / r_hat,
                   vdt_ngay_do=None if abs(r_do) < 1e-6 else dt * math.log(2) / r_do,
                   V_du_doan_1nam_mm3=v_tl, D_du_doan_1nam_mm=2 * (3 * v_tl / (4 * math.pi)) ** (1 / 3)))
    print(f"  T0 #{x['id']:02d} ↔ T1 #{y['id']:02d} ({C[a, b]:.1f} mm): V {x['the_tich_mm3']:.0f}→{y['the_tich_mm3']:.0f} mm³ "
          f"(đo ×{math.exp(r_do):.2f}) · mô hình ×{math.exp(r_hat):.2f} · 1 năm nữa ≈ {v_tl:.0f} mm³")
json.dump(dict(dt_ngay=dt, ngay_T0=hh0['ngay'], ngay_T1=hh1['ngay'], dich_lps_mm=[round(float(v), 2) for v in dich],
               nguong_ghep_mm=GHEP_MM, tuong_lai_ngay=TUONG_LAI_NGAY, nguong_tang_log=NGUONG_TANG, cap=kq,
               chi_T0=[x['id'] for i, x in enumerate(n0) if i not in [a for a, _ in cap]],
               chi_T1=[y['id'] for j, y in enumerate(n1) if j not in [b for _, b in cap]]),
          open(d1 / 'tien_trien.json', 'w'), ensure_ascii=False, indent=1)
print('ghi', d1 / 'tien_trien.json')
