# KIỂM THỬ bản numpy bằng nốt NHÂN TẠO chèn vào BẢN SAO ảnh — không phải kết quả bệnh nhân.
import math, sys, types, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/claude/lung-cancer-ai')
from backend import chay_numpy as cn
from backend.model_loader import thuc_thi
from pathlib import Path
stub = lambda *a, **k: None
ns = dict(np=np, torch=types.SimpleNamespace(), nn=types.SimpleNamespace(Module=object), F=None, math=math, ndimage=ndimage, R='', W='',
          **{t: stub for t in ['Compose','LoadImaged','EnsureChannelFirstd','Orientationd','Spacingd','ScaleIntensityRanged','CropForegroundd','SpatialPadd','Lambdad','DeleteItemsd','CastToTyped','EnsureTyped']})
thuc_thi(Path('/home/claude/lung-cancer-ai/models/ut_phoi.py'), ns)
SP = (0.7, 0.7, 2.0)
a = np.load('anh_lv.npy').copy(); phoi = np.load('phoi_lv.npy'); hu = a * 1400 - 1000
m = cn.MangNumpy(cn.doc_checkpoint('/mnt/user-data/uploads/mo_hinh/dn_day_du.pt'))
# chỗ nhu mô "sạch": trong phổi, cách thành ≥ 15 mm, HU trung bình vùng 15 mm thấp nhất
xa = ndimage.distance_transform_edt(phoi, sampling=SP) > 15
tb = ndimage.uniform_filter(hu, size=(21, 21, 8))
tb[~xa] = 1e9
c = np.array(np.unravel_index(np.argmin(tb[::2, ::2, ::2]), tb[::2, ::2, ::2].shape)) * 2
g = np.meshgrid(*[np.arange(n) for n in a.shape], indexing='ij')
for R_mm in (4.0, 6.0):
    d = np.sqrt(sum(((g[k] - c[k]) * SP[k]) ** 2 for k in range(3)))
    nhan_that = d <= R_mm
    b2 = hu.copy(); w = 1 / (1 + np.exp((d - R_mm) / 0.5)); b2 = b2 * (1 - w) + 30 * w         # nốt đặc ~30 HU, viền mềm
    a2 = np.clip((np.trunc(b2).astype(np.int16).astype(np.float32) + 1000) / 1400, 0, 1)
    blok = cn.khoi_1mm(a2, c, 64, SP)
    lg = m.logit_mat_na(blok, (1.0, 1.0, 1.0)); q = lg > 0
    gg = np.meshgrid(*[np.arange(64)] * 3, indexing='ij'); t = np.sqrt(sum((gg[k] - 31.5) ** 2 for k in range(3))) <= R_mm
    pac = 1 / (1 + math.exp(-m.logit_ac(blok, (1.0, 1.0, 1.0), ns['CAU_GOP'])))
    print(f"[khối 64³ 1 mm] nốt Ø{2*R_mm:.0f} mm: mặt nạ {int(q.sum())} vx (thật {int(t.sum())}), Dice {2*(q&t).sum()/(q.sum()+t.sum()):.3f}, p ác {pac:.4f}", flush=True)
    # một cửa sổ trượt 128×128×64 trên lưới 0,7×0,7×2,0 chứa nốt
    s0 = [int(np.clip(c[k] - KH // 2, 0, a2.shape[k] - KH)) for k, KH in enumerate((128, 128, 64))]
    sl = tuple(slice(s, s + KH) for s, KH in zip(s0, (128, 128, 64)))
    pw = 1 / (1 + np.exp(-m.logit_mat_na(a2[sl], SP))); tw = nhan_that[sl]; qw = pw > 0.5
    print(f"[cửa sổ 128×128×64] nốt Ø{2*R_mm:.0f} mm: max p trong nốt {pw[tw].max():.3f}, ngoài nốt {pw[~tw].max():.3f}, Dice {2*(qw&tw).sum()/max(qw.sum()+tw.sum(),1):.3f}", flush=True)
