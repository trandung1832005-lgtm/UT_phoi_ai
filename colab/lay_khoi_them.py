# ===== Lấy thêm khối 64³ cho 10 nốt tập test KHÔNG nằm trên ảnh CT gd1 (chụp ở lần khác) — dán vào ô Colab mới, ~1 phút =====
# Chỉ chép nguyên khối HU mà ô 10 đã chấm (cache luna25_iso64.npy), không đổi giá trị nào.
import os, numpy as np, pandas as pd
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
GOC = '/content/drive/MyDrive/tinh_chinh_da_2'
X = np.load(f'{GOC}/cache/luna25_iso64.npy', mmap_mode='r')
dd = pd.read_csv(f'{GOC}/ket_qua/du_doan_test_hieu_chuan.csv')
CAN = {217482: [1231], 213972: [2470, 2471], 209116: [2459], 209140: [3748], 207584: [4982],
       122255: [5428], 131260: [6099, 6100], 130695: [6097]}          # chỉ số dòng trong luna25_iso64 (= idx trong csv − 1229)
for pid, ds in CAN.items():
    hang = dd[(dd.pid == pid) & (dd.nguon == 'luna25') & (dd.idx - 1229).isin(ds)].sort_values('idx')
    idx = [int(i) - 1229 for i in hang.idx]
    assert sorted(idx) == sorted(ds), (pid, idx, ds)
    a = np.stack([np.asarray(X[i]) for i in idx])
    np.savez_compressed(f'{GOC}/web_bn/khoi_them_{pid}.npz', anh=a, mat_na=np.zeros(0), idx=np.array(idx), p=hang.p.values, y=hang.y.values)
    print(f'✓ {pid}: {len(idx)} khối, {a.dtype}, p = {np.round(hang.p.values, 3)}')
print('\n✅ Xong → web_bn/khoi_them_*.npz. Báo lại cho Claude.')
