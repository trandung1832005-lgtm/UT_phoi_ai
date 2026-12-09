"""Thư mục DICOM của MỘT series CT → thư mục ca: ct_hu_i16.raw (k,j,i), thuy_u8.raw (phổi theo HU, lấp lỗ từng lát),
agree_u8.raw (rỗng — IDC không có khoanh của bác sĩ), hinh_hoc.json (lưới DICOM gốc, LPS, ngày chụp thật).
HU = giá trị điểm ảnh × RescaleSlope + RescaleIntercept, giữ nguyên lưới (không nội suy).
  python dicom_sang_ca.py <thu_muc_dicom> <pid> <thu_muc_ca>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, '/home/claude/tools')
from dcm_mini import doc
from nii_sang_ca import mat_na_phoi_hu

src, pid, ra = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
TS_OK = {'1.2.840.10008.1.2', '1.2.840.10008.1.2.1'}
hs = []
for p in sorted(src.rglob('*.dcm')):
    h = doc(p, pixels=True)
    if h.get('Modality') != 'CT' or 'PixelData' not in h: continue
    assert h.get('TransferSyntaxUID', '1.2.840.10008.1.2') in TS_OK, f'{p.name}: ảnh nén {h.get("TransferSyntaxUID")}'
    hs.append(h)
assert len({h['SeriesInstanceUID'] for h in hs}) == 1, 'thư mục có nhiều series'
io = np.array(hs[0]['ImageOrientationPatient'])
assert np.allclose(io, [1, 0, 0, 0, 1, 0], atol=1e-3), f'hướng ảnh không phải đơn vị: {io}'
hs.sort(key=lambda h: h['ImagePositionPatient'][2])
z = np.array([h['ImagePositionPatient'][2] for h in hs])
dz = np.diff(z)
assert len(dz) and dz.min() > 0 and np.allclose(dz, dz.mean(), atol=0.02), f'khoảng lát không đều: {np.unique(dz.round(3))}'
xy = np.array([h['ImagePositionPatient'][:2] for h in hs])
assert np.allclose(xy, xy[0], atol=1e-3), 'các lát lệch nhau theo x/y'
ny, nx = hs[0]['Rows'], hs[0]['Columns']
ps = hs[0]['PixelSpacing']                        # [hàng (y), cột (x)]
ct = np.empty((len(hs), ny, nx), np.int16)
for k, h in enumerate(hs):
    assert h['BitsAllocated'] == 16 and (h['Rows'], h['Columns']) == (ny, nx)
    a = np.frombuffer(h['PixelData'], '<i2' if h['PixelRepresentation'] else '<u2').reshape(ny, nx).astype(np.float32)
    v = a * float(h.get('RescaleSlope', 1)) + float(h.get('RescaleIntercept', 0))
    ct[k] = np.clip(np.round(v), -1024, 32767).astype(np.int16)    # vùng ngoài trường nhìn (−2000/−3024) → không khí
hh = dict(dims=[nx, ny, len(hs)], spacing=[float(ps[1]), float(ps[0]), float(round(dz.mean(), 4))],
          origin=[float(xy[0][0]), float(xy[0][1]), float(z[0])], direction=[1, 0, 0, 0, 1, 0, 0, 0, 1],
          series=hs[0]['SeriesInstanceUID'], study=hs[0].get('StudyInstanceUID'), ngay=hs[0].get('StudyDate'),
          patient=pid, nguon='NLST · IDC (DICOM gốc, tập TEST)', series_uid=hs[0]['SeriesInstanceUID'],
          kernel=hs[0].get('ConvolutionKernel'), hang_may=hs[0].get('Manufacturer'),
          gioi=hs[0].get('PatientSex'), tuoi=hs[0].get('PatientAge'))
ra.mkdir(parents=True, exist_ok=True)
ct.tofile(ra / 'ct_hu_i16.raw')
phoi = mat_na_phoi_hu(ct)
phoi = np.stack([ndimage.binary_fill_holes(s) for s in phoi])
phoi.astype(np.uint8).tofile(ra / 'thuy_u8.raw')
np.zeros(ct.shape, np.uint8).tofile(ra / 'agree_u8.raw')
json.dump(hh, open(ra / 'hinh_hoc.json', 'w'), ensure_ascii=False)
print(pid, ct.shape, hh['spacing'], hh['ngay'], hh['kernel'], f'phổi {int(phoi.sum())} voxel')
