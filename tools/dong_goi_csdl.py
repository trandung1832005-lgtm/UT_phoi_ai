"""Đóng gói MỘT lần chụp đã chạy mô hình để đưa vào CSDL của trang:
  python dong_goi_csdl.py <thu_muc_ca> <ket_qua.json | ket_qua_nhung.json> <thu_muc_ra>
- ảnh: ct_hu_i16.raw (HU gốc, thứ tự z,y,x đúng như khi đọc DICOM/NIfTI) → các PNG 16-bit không mất dữ liệu ≤ 30 MiB
- kết quả: bản ghi KQN của series (lấy từ ket_qua_nhung.json theo series trong hinh_hoc.json, hoặc tệp một bản ghi)
Ghi <thu_muc_ra>/anh_XX.png, ket_qua.json, muc_luc.json (hình học + danh sách ảnh + sha256)."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from png16 import chia_khoi, giai_ma

ca, kq_path, ra = sys.argv[1:4]
os.makedirs(ra, exist_ok=True)
hh = json.load(open(os.path.join(ca, 'hinh_hoc.json')))
nx, ny, nz = hh['dims']
ct = np.fromfile(os.path.join(ca, 'ct_hu_i16.raw'), np.int16)
assert ct.size == nx * ny * nz, (ct.size, hh['dims'])
ct = ct.reshape(nz, ny, nx)

kq = json.load(open(kq_path))
if isinstance(kq, list):
    kq = next(k for k in kq if k['series'] == hh['series'])
assert kq['series'] == hh['series'], 'kết quả không thuộc series này'
json.dump(kq, open(os.path.join(ra, 'ket_qua.json'), 'w'), ensure_ascii=False, separators=(',', ':'))

anh = []
for i, (dau, so, png) in enumerate(chia_khoi(ct)):
    ten = f'anh_{i:02d}.png'
    open(os.path.join(ra, ten), 'wb').write(png)
    lai = giai_ma(png, nx).reshape(so, ny, nx)                     # kiểm tra không mất dữ liệu
    assert np.array_equal(lai, ct[dau:dau + so]), ten
    anh.append({'ten': ten, 'lat_dau': dau, 'so_lat': so, 'bytes': len(png), 'sha256': hashlib.sha256(png).hexdigest()})
    print(ten, dau, so, f'{len(png) / 2**20:.1f} MiB', flush=True)
json.dump({'hinh_hoc': hh, 'anh': anh}, open(os.path.join(ra, 'muc_luc.json'), 'w'), ensure_ascii=False, indent=1)
print('xong', ra)
