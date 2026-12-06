"""Gói các khối 64³ của BN 100012 (T1) + đầu ra bản numpy → colab/doi_chieu_numpy.npz cho ô 21."""
import json, math, sys, types, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/claude/lung-cancer-ai')
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose','LoadImaged','EnsureChannelFirstd','Orientationd','Spacingd','ScaleIntensityRanged','CropForegroundd','SpatialPadd','Lambdad','DeleteItemsd','CastToTyped','EnsureTyped']})
thuc_thi('/home/claude/lung-cancer-ai/models/ut_phoi.py', ns)
mang = cn.MangNumpy(cn.doc_checkpoint('/mnt/user-data/uploads/mo_hinh/dn_day_du.pt'))
SPN, CAU = tuple(ns['SP_NOT']), ns['CAU_GOP']
d1 = '/home/claude/ca100012/T1'; d0 = '/home/claude/ca100012/T0'
ids = [n['id'] for n in json.load(open(f'{d1}/hai_tang_tho.json'))['nots']]
K, logit, seg = [], [], []
for i in ids:
    b = np.load(f'{d1}/khoi_{i:02d}.npy').astype(np.float32); K.append(b.astype(np.float16))
    b = K[-1].astype(np.float32)                         # dùng đúng bản float16 đã lưu để hai bên cùng đầu vào
    dd, bo = mang.ma_hoa(b[None], SPN)
    logit.append(mang.phan_loai(dd, CAU)); seg.append(int((mang.phan_doan(dd, bo) > 0).sum()))
    print(i, f"logit {logit[-1]:.4f} seg {seg[-1]}", flush=True)
b0 = np.load(f'{d0}/khoi_02.npy').astype(np.float16); b1 = K[ids.index(3)]
r = mang.tien_trien(b0.astype(np.float32), b1.astype(np.float32), 365.0, SPN)
np.savez_compressed('/home/claude/lung-cancer-ai/colab/doi_chieu_numpy.npz', khoi=np.stack(K), id=np.array(ids),
                    logit_ac=np.array(logit, np.float32), so_voxel_pd=np.array(seg), khoi_T0_u=b0, log_ty_le_u=np.float32(r))
print('r', r)
