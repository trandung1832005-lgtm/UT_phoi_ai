# ===== Ô 22: Đối chiếu kết quả website với quet_ca() gốc của ô 14 =====
# Chạy trong Colab sau ô 0 và ô 14. Chép từ máy chủ website ba file của MỘT ca:
#   data/studies/<study_id>/ct.nii.gz, lung.nii.gz, ket_qua.json
# lên Drive, sửa THU_MUC bên dưới rồi chạy. Hai bên phải cho CÙNG số nốt, cùng
# tâm (lưới làm việc), cùng số voxel và cùng xác suất thô (sai khác chỉ do
# float16/autocast, cỡ 1e-3).
import json, numpy as np

THU_MUC = '/content/drive/MyDrive/tinh_chinh_da_2/doi_chieu/<study_id>'   # ← sửa
web = json.load(open(f'{THU_MUC}/ket_qua.json'))
assert web['mo_hinh']['thu_tu_truc_khoi'] == 'o14', "Website chạy THU_TU_TRUC_KHOI=zyx — quet_ca() gốc dùng thứ tự ô 14"

KQ_PY = quet_ca({'image': f'{THU_MUC}/ct.nii.gz', 'lung': f'{THU_MUC}/lung.nii.gz'})
py = KQ_PY['nots']
print(f"Số nốt — Python (ô 14): {len(py)} | website: {len(web['nots'])}")
for a, b in zip(py, web['nots']):
    lech_tam = float(np.linalg.norm(np.array(a['tam_vox']) - np.array(b['tam_lv'])))
    print(f"  {b['ma']}: lệch tâm {lech_tam:.3f} voxel | voxel {a['so_voxel']} vs {b['so_voxel_lv']} | "
          f"p thô {a['p_tho']:.4f} vs {b['p_tho']:.4f} | ĐK {a['duong_kinh_mm']:.2f} vs {b['duong_kinh_mm']:.2f} mm")
ok = len(py) == len(web['nots']) and all(
    np.allclose(a['tam_vox'], b['tam_lv'], atol=1e-3) and a['so_voxel'] == b['so_voxel_lv'] and abs(a['p_tho'] - b['p_tho']) < 5e-3
    for a, b in zip(py, web['nots']))
print("✅ KHỚP" if ok else "✗ LỆCH — xem từng dòng ở trên")
