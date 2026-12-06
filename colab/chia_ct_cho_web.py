# ===== Chia ảnh CT của 20 bệnh nhân tập TEST thành các phần < 10 MB (để website lấy về qua Google Drive) =====
# Dán vào MỘT ô Colab mới bất kỳ và chạy (không cần GPU, không cần chạy các ô khác). Khoảng 1–2 phút.
# Chỉ CẮT BYTE của file .nii.gz gốc — không giải nén, không đổi một voxel nào. Ghép lại là ra đúng file gốc (có kiểm sha256).
import hashlib, json, os
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')

GD1 = '/content/drive/MyDrive/Tinh_chinh_DA/processed/gd1'
RA = '/content/drive/MyDrive/tinh_chinh_da_2/web_bn'          # thư mục mới, chỉ chứa các phần cắt
PHAN = 9 * 1024 * 1024
# 10 bệnh nhân có nốt ÁC TÍNH + 10 bệnh nhân chỉ có nốt LÀNH TÍNH — đều thuộc tập TEST (mau_nhanh_a.parquet)
BN = [213972, 209116, 106926, 100703, 128377, 207584, 217482, 131611, 214640, 115345,
      120378, 122255, 100604, 114133, 131857, 217446, 126871, 132211, 126252, 101905]

os.makedirs(RA, exist_ok=True)
muc_luc = {}
for pid in BN:
    f = f'{GD1}/{pid}_ct.nii.gz'
    if not os.path.exists(f):
        print(f'✗ thiếu {f}'); continue
    b = open(f, 'rb').read()
    ten = []
    for i in range(0, len(b), PHAN):
        p = f'{RA}/{pid}_ct.part{i // PHAN:02d}'
        open(p, 'wb').write(b[i:i + PHAN]); ten.append(os.path.basename(p))
    muc_luc[pid] = dict(phan=ten, bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    print(f'✓ {pid}: {len(b) / 1e6:.1f} MB → {len(ten)} phần')
json.dump(muc_luc, open(f'{RA}/muc_luc.json', 'w'), indent=1)
print(f'\n✅ Xong {len(muc_luc)}/{len(BN)} bệnh nhân → {RA}. Báo lại cho Claude là đã chạy xong.')
