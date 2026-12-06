"""Cấu hình chung của backend.

Mọi hằng số của MÔ HÌNH (bước lưới 0.7×0.7×2.0 mm, cửa sổ HU, khối 128×128×64,
ngưỡng 0.5, 20 voxel, nới phổi 6 mm...) KHÔNG khai báo ở đây: chúng được đọc
thẳng từ ut_phoi.py (xem model_loader.py) để không thể lệch với mã huấn luyện.
File này chỉ chứa đường dẫn và các lựa chọn vận hành của website.
"""
from __future__ import annotations

import os
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent

# ---- Mô hình -------------------------------------------------------------
UT_PHOI_PY = Path(os.getenv("UT_PHOI_PY", GOC / "models" / "ut_phoi.py"))
CHECKPOINT = Path(os.getenv("CHECKPOINT", GOC / "models" / "dn_day_du.pt"))
# Sinh bằng colab/xuat_cau_hinh_danh_gia.py: hệ số Platt + ngưỡng chọn trên VAL
CAU_HINH_DANH_GIA = Path(os.getenv("CAU_HINH_DANH_GIA", GOC / "models" / "cau_hinh_danh_gia.json"))

# Thứ tự trục của khối 64³ đưa vào nhánh phân loại / tiến triển.
#   'o14' : đúng như ô 14 (khoi_1mm cắt từ ảnh (X, Y, Z) RAS, không hoán vị)
#   'zyx' : hoán vị về (Z, Y, X) — cùng thứ tự với khối GD2/LUNA25 lúc huấn luyện
# Mặc định giữ đúng ô 14. Xem README mục "Điểm lệch thứ tự trục" và chạy
# colab/xuat_cau_hinh_danh_gia.py để có số liệu chọn.
THU_TU_TRUC_KHOI = os.getenv("THU_TU_TRUC_KHOI", "o14")
assert THU_TU_TRUC_KHOI in ("o14", "zyx"), "THU_TU_TRUC_KHOI phải là 'o14' hoặc 'zyx'"

# Ngưỡng phân loại dùng để gắn nhãn. Cả hai đều chọn trên VAL ở ô 10 (nguong_tu_val);
# ô 13 báo cáo điểm hoạt động 'độ nhạy 90% (val)' là chính.
# Cách dò nốt. 'hai_tang' (mặc định): đề xuất Hessian → mô hình phân đoạn/phân loại từng khối 64³ 1 mm.
# 'o14': quét toàn khối đúng ô 14 (trên ca NLST thật cho 0 nốt — xem README).
CHE_DO_DO = os.getenv("CHE_DO_DO", "hai_tang")
assert CHE_DO_DO in ("hai_tang", "o14")

NGUONG_CHINH = os.getenv("NGUONG_CHINH", "do_nhay_90")
assert NGUONG_CHINH in ("do_nhay_90", "youden")

# Tách thùy phổi: đúng tham số ô 4 (LTRCLobes, lấp lỗ bằng R231)
LUNGMASK_MO_HINH = "LTRCLobes"
LUNGMASK_LAP = "R231"

# ---- Tiến triển ------------------------------------------------------------
# Khoảng cách tối đa (mm) sau đăng ký để coi hai nốt ở hai lần chụp là một.
# Đây là quy ước của website (ut_phoi.py không có bước ghép nốt), ghi rõ trên giao diện.
NGUONG_GHEP_NOT_MM = float(os.getenv("NGUONG_GHEP_NOT_MM", "10"))

# ---- Dữ liệu ----------------------------------------------------------------
DU_LIEU = Path(os.getenv("DU_LIEU", GOC / "data"))
THU_MUC_CA = DU_LIEU / "studies"
THU_MUC_TAM = DU_LIEU / "tam"
THU_MUC_IDC = DU_LIEU / "idc"
for _p in (THU_MUC_CA, THU_MUC_TAM, THU_MUC_IDC):
    _p.mkdir(parents=True, exist_ok=True)

# Ca IDC tham khảo (trùng CFG['STUDY_UID'] / CFG['SERIES_UID_PHAI_SINH'] trong ut_phoi.py)
IDC_STUDY_MAC_DINH = "1.2.840.113654.2.55.187766322555605983451267194286230980878"
IDC_SERIES_MAC_DINH = "1.2.276.0.7230010.3.1.3.313263360.40027.1706310312.485948"

# Thiếu lát: khoảng cách giữa hai lát liên tiếp lớn hơn hệ số này × trung vị
HE_SO_THIEU_LAT = 1.5

CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
