import json, hashlib, sys
kq = json.load(open('/home/claude/chay/ket_qua.json'))
sha = hashlib.sha256(open('/mnt/user-data/uploads/mo_hinh/dn_day_du.pt', 'rb').read()).hexdigest()
kq['sha256'] = sha
kq['ghi_chu'] = [
    'Chạy bằng numpy float32 trên CPU, tái hiện forward MangDaNhiem3D của ut_phoi.py với đúng 105 tensor của dn_day_du.pt (máy chạy không có PyTorch). '
    'Bản GPU dùng float16 nên số có thể lệch nhẹ; đối chiếu bằng colab/doi_chieu_voi_o14.py.',
    'Không có lungmask (cần mạng để tải trọng số): mặt nạ phổi lấy từ 5 thùy TotalSegmentator trong SEG của IDC, dùng để cắt vùng, lọc ứng viên và gọi tên thùy.',
    'mat_na_phoi() của ô 14 trả về mặt nạ RỖNG trên ca này (phổi nối khí quản chạm mép trên) — chạy nguyên văn sẽ ra 0 nốt; đã lọc bằng mặt nạ phổi thật.',
    'Xác suất là xác suất THÔ (chưa hiệu chuẩn Platt). Ngưỡng 0,0933 = độ nhạy 90% trên val ở ô 10, chọn cho checkpoint trước khi dn_day_du.pt bị ghi đè (ô 18).',
    'KẾT QUẢ: quét 45 cửa sổ, xác suất phân đoạn cao nhất toàn volume chỉ 0,020 (ngưỡng 0,5) → 0 ứng viên, 0 nốt. Chạy nguyên văn ô 14 cũng ra 0 nốt.',
    'Kiểm chứng bằng nốt NHÂN TẠO chèn vào bản sao ảnh: ở chế độ khối 64³ 1 mm (cách ô 16 làm) mô hình khoanh đúng nốt Ø8 mm (Dice 0,60) và Ø12 mm (Dice 0,71) — forward pass hoạt động đúng; '
    'nhưng ở chế độ quét toàn khối 0,7×0,7×2 mm (ô 14) xác suất trong nốt chỉ 0,012 và 0,055 → không phát hiện. Khớp số của notebook: Dice GD1 trung vị 0,0; CPM 0,071; trần độ nhạy 15–24%.',
    'Vì vậy 0 nốt ở đây là giới hạn của nhánh dò tự động, KHÔNG có nghĩa là bệnh nhân không có nốt.',
]
json.dump([kq], open('/home/claude/lung-cancer-ai/frontend/src/ket_qua_nhung.json', 'w'), ensure_ascii=False)
print('nhúng', len(kq['nots']), 'nốt,', sum(len(n['voxel_goc']) for n in kq['nots']), 'voxel')
