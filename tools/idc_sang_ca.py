"""Ghép các phần <ten>.raw.gz.partNN (từ colab/lay_idc_4_bn.py) → thư mục ca: ct_hu_i16.raw, thuy_u8.raw (phổi theo HU), agree_u8.raw (rỗng),
hinh_hoc.json. Kiểm sha256. HU giữ nguyên như DICOM (không nội suy).
  python idc_sang_ca.py <thu_muc_phan> <muc_luc_idc.json> <ten> <thu_muc_ca>"""
import gzip, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from nii_sang_ca import mat_na_phoi_hu

goc, ml, ten, ra = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3], Path(sys.argv[4])
m = ml[ten]; b = b''.join(open(goc / p, 'rb').read() for p in m['phan'])
assert len(b) == m['bytes'] and hashlib.sha256(b).hexdigest() == m['sha256'], 'sai sha256'
hh = m['hinh_hoc']; nx, ny, nz = hh['dims']
ct = np.frombuffer(gzip.decompress(b), np.int16).reshape(nz, ny, nx)
d = np.array(hh['direction']).reshape(3, 3)
assert np.allclose(d, np.eye(3), atol=1e-3), f'hướng ảnh không phải đơn vị: {hh["direction"]}'
hh['direction'] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
ra.mkdir(parents=True, exist_ok=True)
ct.tofile(ra / 'ct_hu_i16.raw')
phoi = mat_na_phoi_hu(ct)
from scipy import ndimage
phoi = np.stack([ndimage.binary_fill_holes(s) for s in phoi])
phoi.astype(np.uint8).tofile(ra / 'thuy_u8.raw')
np.zeros(ct.shape, np.uint8).tofile(ra / 'agree_u8.raw')
hh.update(nguon='NLST · IDC (DICOM gốc, tập TEST)', series_uid=hh['series'])
json.dump(hh, open(ra / 'hinh_hoc.json', 'w'), ensure_ascii=False)
print(ten, ct.shape, hh['spacing'], hh['ngay'], f'phổi {int(phoi.sum())} voxel')
