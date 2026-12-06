# ===== Lấy BỆNH NHÂN TẬP TEST cho website (dán vào MỘT ô Colab mới, chạy; không cần GPU, ~2–4 phút) =====
# Tập test = đúng các nốt trong ket_qua/du_doan_test_hieu_chuan.csv (ô 10, AUC 0,912, 353 bệnh nhân).
#  (1) 15 bệnh nhân tập test CÓ ảnh CT đầy đủ trên Drive (processed/gd1): cắt file .nii.gz thành phần ≤ 9 MB
#      (chỉ cắt byte, không giải nén, không đổi voxel nào; có sha256 để kiểm khi ghép lại).
#  (2) 5 bệnh nhân tập test chỉ có nốt LÀNH, không có CT đầy đủ trên Drive: chép nguyên khối 64³ quanh nốt từ cache
#      luna25_iso64.npy (đúng khối mô hình đã chấm điểm ở ô 10) + mặt nạ nếu có.
import glob, hashlib, json, os
import numpy as np
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
MD = '/content/drive/MyDrive'

def tim(ten, goi_y):
    for g in goi_y:
        if os.path.exists(f'{MD}/{g}'): return f'{MD}/{g}'
    kq = glob.glob(f'{MD}/*/{ten}') + glob.glob(f'{MD}/*/*/{ten}')
    if not kq: raise FileNotFoundError(ten)
    return kq[0]

GD1 = os.path.dirname(tim('gd1/213972_ct.nii.gz', ['Tinh_chinh_DA/processed/gd1/213972_ct.nii.gz']))
CACHE = os.path.dirname(tim('cache/luna25_iso64.npy', ['tinh_chinh_da_2/cache/luna25_iso64.npy']))
RA = f'{os.path.dirname(CACHE)}/web_bn'
os.makedirs(RA, exist_ok=True)
print('gd1  :', GD1); print('cache:', CACHE); print('ra   :', RA)

# ---- (1) CT đầy đủ ----
PHAN = 9 * 1024 * 1024
CT_DAY_DU = [217482, 213972, 209116, 124533, 123066, 100703, 209140, 207584, 133811, 106926,   # có nốt ác (tập test)
             122255, 126921, 106190, 131260, 130695]                                           # chỉ nốt lành (tập test)
muc_luc = {}
for pid in CT_DAY_DU:
    f = f'{GD1}/{pid}_ct.nii.gz'
    if not os.path.exists(f):
        print(f'✗ thiếu {f}'); continue
    b = open(f, 'rb').read(); ten = []
    for i in range(0, len(b), PHAN):
        p = f'{RA}/{pid}_ct.part{i // PHAN:02d}'
        if not (os.path.exists(p) and os.path.getsize(p) == len(b[i:i + PHAN])):
            open(p, 'wb').write(b[i:i + PHAN])
        ten.append(os.path.basename(p))
    muc_luc[str(pid)] = dict(phan=ten, bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    print(f'✓ CT {pid}: {len(b) / 1e6:.1f} MB → {len(ten)} phần')

# ---- (2) khối 64³ của 5 bệnh nhân chỉ có nốt lành (idx trong luna25_iso64 = idx trong du_doan_test − 1229) ----
KHOI = {202274: [], 127546: [], 216515: [], 120919: [], 208393: []}
import pandas as pd
dd = pd.read_csv(tim('ket_qua/du_doan_test_hieu_chuan.csv', ['tinh_chinh_da_2/ket_qua/du_doan_test_hieu_chuan.csv']))
X = np.load(f'{CACHE}/luna25_iso64.npy', mmap_mode='r')
M = np.load(f'{CACHE}/luna25_mask64.npy', mmap_mode='r') if os.path.exists(f'{CACHE}/luna25_mask64.npy') else None
print('luna25_iso64', X.shape, X.dtype, '| mask', None if M is None else (M.shape, M.dtype))
for pid in KHOI:
    hang = dd[(dd.pid == pid) & (dd.nguon == 'luna25')]
    idx = [int(i) - 1229 for i in hang.idx]
    a = np.stack([np.asarray(X[i]) for i in idx])
    m = np.stack([np.asarray(M[i]) for i in idx]) if M is not None and len(M) == len(X) else np.zeros(0)
    np.savez_compressed(f'{RA}/khoi_{pid}.npz', anh=a, mat_na=m, idx=np.array(idx), p=hang.p.values, y=hang.y.values)
    print(f'✓ khối {pid}: {len(idx)} nốt, {a.dtype} {a.shape}, giá trị {float(a.min()):.3f}..{float(a.max()):.3f}, '
          f'{os.path.getsize(f"{RA}/khoi_{pid}.npz") / 1e6:.1f} MB')
muc_luc['khoi'] = {str(k): f'khoi_{k}.npz' for k in KHOI}
muc_luc['luna25_iso64'] = dict(shape=list(X.shape), dtype=str(X.dtype))
json.dump(muc_luc, open(f'{RA}/muc_luc.json', 'w'), indent=1)
print(f'\n✅ Xong → {RA}. Báo lại cho Claude là đã chạy xong.')
