"""Kiểm tra ĐỘ ỔN ĐỊNH của vùng mà MangDaNhiem3D khoanh — dùng chính mô hình để loại mạch máu/phế quản.

Cách làm: cắt lại khối 64³ (1 mm) quanh tâm vùng, rồi dịch tâm ±DICH_MM theo từng trục (6 khối), cho mô hình
khoanh lại và đo IoU (trên lưới 1 mm, toạ độ lưới làm việc) giữa mặt nạ gốc và thành phần trùng nhiều nhất
của mỗi khối dịch.
  - Nốt thật là một vật thể riêng: mô hình khoanh lại đúng nó dù tâm khối lệch → IoU cao.
  - Đoạn mạch máu: mô hình khoanh "thứ ở giữa khối", vùng khoanh trôi theo khối → IoU thấp.
Ngưỡng (độ trùng TB ≥ 0,48) đặt giữa giá trị cao nhất của 32 vùng mạch máu thật (0,45) và khối u thật ở hai lần
chụp (0,53–0,55) của BN NLST 100012. Trên 25 nốt nhân tạo mà mô hình khoanh được (đặc, kính mờ, bán đặc, dính mạch,
sát màng phổi; 4 lượt đặt nốt trên 2 bệnh nhân), 23 nốt đạt ngưỡng (README). Không dùng độ trùng nhỏ nhất: với nốt
6–8 mm, dịch 5 mm gần bằng bán kính nốt nên giá trị này dao động mạnh.
"""
import numpy as np
from scipy import ndimage

DICH_MM = 5.0
IOU_TB_TOI_THIEU = 0.48
TRONG_PHOI_TOI_THIEU = 0.8
TY_LE_VO_TOI_DA = 0.10      # xem ung_vien.nhanh_toa_ra — đặt sau khi kiểm định (README)
# Sửa 12/2026 (khối u ác tập test bị loại nhầm):
#  - Lớp vỏ nhiều mô đặc cũng là đặc điểm của khối u có TUA GAI. Chỉ dùng tiêu chí vỏ khi mô hình KHÔNG khoanh lại chắc vùng
#    đó ở mọi lần dịch khối (độ trùng NHỎ NHẤT < 0,5 = có ít nhất một lần dịch mô hình khoanh lệch quá nửa). Chỗ mạch máu chia
#    nhánh của BN 100002 có độ trùng nhỏ nhất 0,32–0,41 nên vẫn bị loại.
#  - "Trong nhu mô" đo trên mặt nạ phổi đã ĐÓNG 10 mm trên từng lát trục (phoi_dong): mặt nạ phổi không chứa khối u sát màng
#    phổi/rốn phổi (khối u tạo chỗ lõm), đóng 10 mm lấp lại chỗ lõm đó mà vẫn để ngoài trung thất.
IOU_MIN_VAT_THE_RIENG = 0.5
DONG_PHOI_MM = 10.0


def phoi_dong(phoi_zyx, sp_xy_mm, r_mm=DONG_PHOI_MM):
    """Mặt nạ phổi (z, y, x) đóng hình thái 2D bán kính r_mm trên từng lát trục rồi lấp lỗ."""
    r = max(1, int(round(r_mm / sp_xy_mm)))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]; dia = (yy ** 2 + xx ** 2) <= r * r
    out = np.zeros(phoi_zyx.shape, bool)
    for k, s in enumerate(phoi_zyx):
        if s.any():
            p = np.pad(s.astype(bool), r + 1)
            out[k] = ndimage.binary_fill_holes(ndimage.binary_closing(p, dia))[r + 1:-r - 1, r + 1:-r - 1]
    return out


def _mat_na(cat_khoi, khoanh, c, sp):
    lb, _ = ndimage.label(khoanh(cat_khoi(c)) > 0)
    return lb, np.floor(c).astype(int) * sp


def do_on_dinh(cat_khoi, khoanh, tam, sp, dich_mm=DICH_MM):
    """cat_khoi(c) → khối 64³ 1 mm quanh c (chỉ số lưới làm việc); khoanh(khối) → logit mặt nạ 64³.
    Trả (iou_tb, iou_min) hoặc None nếu đặt lại tâm thì mô hình không còn khoanh vùng chạm lõi."""
    sp = np.asarray(sp, float); tam = np.asarray(tam, float)
    lb0, g0 = _mat_na(cat_khoi, khoanh, tam, sp)
    ids = [i for i in np.unique(lb0[29:35, 29:35, 29:35]) if i]
    if not ids:
        return None
    m0 = lb0 == max(ids, key=lambda q: (lb0 == q).sum())
    P0 = set(map(tuple, np.round(np.argwhere(m0) + g0).astype(int)))
    ious = []
    for ax in range(3):
        for s in (-1, 1):
            dc = np.zeros(3); dc[ax] = s * dich_mm / sp[ax]
            lb, g = _mat_na(cat_khoi, khoanh, tam + dc, sp)
            P = np.round(np.argwhere(lb > 0) + g).astype(int); nhan = lb[lb > 0]; tot = 0.0
            for i in np.unique(nhan):
                Pi = set(map(tuple, P[nhan == i])); giao = len(Pi & P0)
                if giao:
                    tot = max(tot, giao / len(Pi | P0))
            ious.append(tot)
    return float(np.mean(ious)), float(np.min(ious))


def la_vung_on_dinh(kq):
    return kq is not None and kq[0] >= IOU_TB_TOI_THIEU


def quyet_dinh(od, trong_phoi, vo):
    """Trả '' nếu giữ, hoặc lý do loại. od = (iou_tb, iou_min) | None; vo = kết quả ung_vien.nhanh_toa_ra()."""
    if trong_phoi < TRONG_PHOI_TOI_THIEU:
        return f"chỉ {trong_phoi:.0%} nằm trong nhu mô phổi (rốn phổi/trung thất)"
    if od is None:
        return "dịch tâm khối thì mô hình không khoanh lại được — không phải vật thể riêng"
    if od[0] < IOU_TB_TOI_THIEU:
        return f"vùng khoanh trôi theo khối khi dịch 5 mm (độ trùng TB {od[0]:.2f} < {IOU_TB_TOI_THIEU}) — đặc điểm của mạch máu/phế quản"
    if vo is not None and vo["ty_le_vo"] > TY_LE_VO_TOI_DA and od[1] < IOU_MIN_VAT_THE_RIENG:
        return (f"có {vo['so_nhanh']} nhánh mô đặc to tỏa ra (mô đặc chiếm {vo['ty_le_vo']:.0%} lớp vỏ 3–7 mm quanh vùng, > {TY_LE_VO_TOI_DA:.0%})"
                " — đặc điểm của chỗ mạch máu chia nhánh")
    return ""
