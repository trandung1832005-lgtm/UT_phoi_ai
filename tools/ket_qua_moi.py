"""Kết quả cho trang của MỘT lần chụp bệnh nhân mới (đã chạy chay_hai_tang.py + loc_on_dinh.py):
  python ket_qua_moi.py <thu_muc_ca> <ra.json>
Biến môi trường: MOC (T0|T1, mốc của ca trong cặp tiến triển), TT (đường dẫn tien_trien.json của cặp), MOC_HIEN (tên mốc hiển thị).
Mặt nạ phổi tách theo HU (không chia thùy) nên vị trí ghi theo phổi phải/trái + vùng trên/giữa/dưới."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import nhung_ca

d, ra = Path(sys.argv[1]), sys.argv[2]
hh = json.load(open(d / 'hinh_hoc.json')); nx, ny, nz = hh['dims']; sp = np.array(hh['spacing'], float); o = np.array(hh['origin'], float)
phoi = np.fromfile(d / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx) > 0
zz, yy, xx = np.nonzero(phoi)
x_giua = o[0] + sp[0] * 0.5 * (np.percentile(xx, 1) + np.percentile(xx, 99)) if xx.size else o[0] + sp[0] * nx / 2


def vi_tri(p):
    trai = p[0] > x_giua                                                   # LPS: x tăng về bên TRÁI bệnh nhân
    ben = 'Phổi trái' if trai else 'Phổi phải'
    if not xx.size: return ben, ben
    m = (o[0] + xx * sp[0] > x_giua) if trai else (o[0] + xx * sp[0] <= x_giua)
    z = o[2] + zz[m] * sp[2]; lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    f = (p[2] - lo) / max(hi - lo, 1e-6)
    return ben, f"{ben} · {'vùng trên' if f > 2 / 3 else 'vùng giữa' if f > 1 / 3 else 'vùng dưới'}"


MOC = os.environ.get('MOC', 'T0'); TTJ = os.environ.get('TT')
kq = nhung_ca.muc(d, MOC, json.load(open(TTJ)) if TTJ else None)
if os.environ.get('MOC_HIEN'): kq['moc'] = os.environ['MOC_HIEN']
kq['ghi_chu'] = [g.replace('Mặt nạ phổi/thùy lấy từ SEG TotalSegmentator có sẵn trong IDC (không có lungmask vì máy chạy không có mạng).',
                           'Mặt nạ phổi tách theo HU (không chia thùy) nên vị trí ghi theo phổi phải/trái và vùng trên/giữa/dưới.')
                 for g in kq['ghi_chu']]
for n in kq['nots']:
    ben, n['thuy'] = vi_tri(np.array(n['tam_lps'])); n['phoi'] = ben.split()[-1].capitalize()
    n['doi_chieu'] = None
for x in kq['da_loai']:
    x['thuy'] = None
tho = json.load(open(d / 'hai_tang_tho.json'))['nots']
loai_ = {x['id_goc']: x['ly_do'] for x in kq['da_loai']}
kq['vung_loai'] = [dict(id=100 + n['id'], id_goc=n['id'], tam_lps=n['tam_lps'], duong_kinh_mm=n['duong_kinh_mm'], p_tho=n['p_tho'],
                        ly_do=loai_[n['id']], vi_tri=vi_tri(np.array(n['tam_lps']))[1], voxel_goc=n['voxel_goc'])
                   for n in tho if n['id'] in loai_]
json.dump(kq, open(ra, 'w'), ensure_ascii=False, separators=(',', ':'))
