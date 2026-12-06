# ===== 2 bệnh nhân tập test có HAI lần chụp (để thử đủ 3 nhiệm vụ: phát hiện, ác/lành, dự đoán thể tích) — dán vào ô Colab mới =====
# 116289: T0 1999 + T1 2000;  117612: T1 2000 + T2 2001 — đúng series mà LUNA25 khoanh nốt (đuôi SeriesInstanceUID trùng tên file).
# Chỉ CẮT BYTE file .nii.gz gốc thành phần ≤ 9 MB (có sha256), không đổi voxel nào. ~2 phút.
import glob, hashlib, json, os
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
GD2 = '/content/drive/MyDrive/Tinh_chinh_DA/processed/gd2'
RA = '/content/drive/MyDrive/tinh_chinh_da_2/web_bn'
os.makedirs(RA, exist_ok=True)
TEP = ['116289_T0_06741444', '116289_T1_08951670', '117612_T1_62926935', '117612_T2_57001028']
PHAN = 9 * 1024 * 1024
muc = {}
for t in TEP:
    f = f'{GD2}/{t}_ct.nii.gz'
    if not os.path.exists(f):
        print('✗ thiếu', f); continue
    b = open(f, 'rb').read(); ten = []
    for i in range(0, len(b), PHAN):
        p = f'{RA}/{t}.part{i // PHAN:02d}'
        open(p, 'wb').write(b[i:i + PHAN]); ten.append(os.path.basename(p))
    muc[t] = dict(phan=ten, bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    print(f'✓ {t}: {len(b) / 1e6:.1f} MB → {len(ten)} phần')
    for k in glob.glob(f'{GD2}/{t}_*'):                       # mặt nạ đi kèm nếu có (phổi/nốt)
        if not k.endswith('_ct.nii.gz') and os.path.getsize(k) < 9 * 1024 * 1024:
            open(f'{RA}/{os.path.basename(k)}', 'wb').write(open(k, 'rb').read()); print('   + chép', os.path.basename(k))
json.dump(muc, open(f'{RA}/muc_luc_gd2.json', 'w'), indent=1)
print('\n✅ Xong. Báo lại cho Claude.')
