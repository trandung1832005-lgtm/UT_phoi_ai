# ===== Ô 21: Xuất cấu hình đánh giá cho website =====
# Chạy trong Colab NGAY SAU ô 0 (KHOI_DONG_UT_PHOI) — cần MO_HINH, p_va, y_va,
# bo_nap_not, bo_nap_cap, nguong_tu_val... mà ô 0 đã dựng. Không huấn luyện,
# không chạm tập test.
#
# Ghi ra cau_hinh_danh_gia.json gồm:
#   - sha256 của dn_day_du.pt (website chỉ dùng cấu hình nếu trùng checkpoint)
#   - hệ số Platt khớp trên VAL (giống ô 12/14: LogisticRegression(C=1e6) trên logit)
#   - hai ngưỡng chọn trên VAL (giống ô 10: nguong_tu_val → độ nhạy 90% và Youden)
#   - kiểm tra thứ tự trục khối 64³: AUC val khi đưa khối theo (z, y, x) như lúc
#     huấn luyện và theo (x, y, z) như khoi_1mm() ở ô 14 cắt từ ảnh (X, Y, Z)
# Tải file về và đặt vào lung-cancer-ai/models/.
import hashlib, json, os
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

for _n in ('MO_HINH', 'p_va', 'y_va', 'bo_nap_not', 'bo_nap_cap', 'nguong_tu_val', 'CFG', 'AMP', 'SP_NOT'):
    assert _n in globals(), f"Thiếu {_n} — chạy ô 0 trước."

# Mặc định xuất cho dn_day_du.pt. Muốn xuất cho checkpoint khác (vd dn_mau_am.pt của ô 20) thì đặt trước khi chạy:
#   CK_DANH_GIA = f"{CFG['CKPT']}/dn_mau_am.pt"
# Ô sẽ nạp checkpoint đó vào MO_HINH và tính lại p_va, y_va trên VAL (không chạm test).
_ck = globals().get('CK_DANH_GIA') or f"{CFG['CKPT']}/dn_day_du.pt"
if globals().get('CK_DANH_GIA'):
    MO_HINH = MangDaNhiem3D(dung_chu_y=True, dung_phan_doan=True, dung_tien_trien=True).to(DEV)
    MO_HINH.load_state_dict(torch.load(_ck, map_location=DEV, weights_only=False)); MO_HINH.eval()
    p_va, y_va, b_va = du_doan_not(MO_HINH, 'val')
    print(f"Xuất cấu hình cho {os.path.basename(_ck)} — AUC val {roc_auc_score(y_va, p_va):.4f}")
_h = hashlib.sha256()
with open(_ck, 'rb') as _f:
    for _b in iter(lambda: _f.read(1 << 22), b''):
        _h.update(_b)
SHA = _h.hexdigest()

def _logit(p, e=1e-6):
    p = np.clip(p, e, 1 - e); return np.log(p / (1 - p))

auc_val = float(roc_auc_score(y_va, p_va))
t_nhay, t_youden = nguong_tu_val(y_va, p_va, 0.90)
platt = LogisticRegression(C=1e6).fit(_logit(p_va).reshape(-1, 1), y_va)

@torch.no_grad()
def _auc_hoan_vi(tap='val'):
    """AUC khi khối nốt được hoán vị (z, y, x) → (x, y, z), trên cùng bộ nạp không xáo."""
    ps, ys = [], []
    for x, w, y in bo_nap_not(tap):
        x = x.permute(0, 1, 4, 3, 2).contiguous()        # (B,1,z,y,x) → (B,1,x,y,z)
        w = w.permute(0, 1, 4, 3, 2).contiguous()        # hình cầu đối xứng: không đổi
        with torch.autocast(**AMP):
            lg = MO_HINH(x.to(DEV), SP_NOT, w.to(DEV))[1]
        ps.append(torch.sigmoid(lg.float()).cpu()); ys.append(y)
    return float(roc_auc_score(torch.cat(ys).numpy(), torch.cat(ps).numpy()))

@torch.no_grad()
def _r_tien_trien(hoan_vi):
    pt, yt = [], []
    for v0, v1, dt, y, _ in bo_nap_cap('val'):
        if hoan_vi:
            v0, v1 = (v.permute(0, 1, 4, 3, 2).contiguous() for v in (v0, v1))
        with torch.autocast(**AMP):
            o = MO_HINH.tien_trien(v0.to(DEV), v1.to(DEV), dt.to(DEV), SP_NOT)
        pt.append(o.float().cpu()); yt.append(y)
    pt, yt = torch.cat(pt).numpy(), torch.cat(yt).numpy()
    return float(np.corrcoef(pt, yt)[0, 1])

auc_xyz = _auc_hoan_vi('val')
r_zyx, r_xyz = _r_tien_trien(False), _r_tien_trien(True)

CH = dict(
    checkpoint_sha256=SHA, checkpoint=os.path.basename(_ck),
    auc_val=auc_val, auc_val_da_bao_cao=0.9256,
    platt=dict(coef=float(platt.coef_[0, 0]), intercept=float(platt.intercept_[0]),
               cach_khop="LogisticRegression(C=1e6) trên logit(p_va) — như ô 12/14"),
    nguong=dict(do_nhay_90=float(t_nhay), youden=float(t_youden),
                cach_chon="nguong_tu_val(y_va, p_va, 0.90) — ô 10, áp lên xác suất THÔ"),
    n_val=int(len(y_va)), n_val_ac=int(np.sum(y_va)),
    kiem_tra_thu_tu_truc=dict(auc_val_zyx_nhu_huan_luyen=auc_val, auc_val_xyz_nhu_o14=auc_xyz,
                              r_tien_trien_val_zyx=r_zyx, r_tien_trien_val_xyz=r_xyz),
)
_out = f"{CFG['OUT']}/cau_hinh_danh_gia.json"
json.dump(CH, open(_out, 'w'), indent=2, ensure_ascii=False)
print(json.dumps(CH, indent=2, ensure_ascii=False))
print(f"\n✅ {_out}")
if abs(auc_val - 0.9256) > 5e-4:
    print(f"⚠ AUC val {auc_val:.4f} ≠ 0,9256 đã báo cáo: dn_day_du.pt hiện tại KHÔNG phải mô hình "
          f"trong luận văn (ô 18 ghi nhận checkpoint bị lần thử hướng C ghi đè).")
print(f"Thứ tự trục khối: AUC val (z,y,x) {auc_val:.4f} | (x,y,z) như ô 14 {auc_xyz:.4f}")
print("  → lệch > 0,01 thì nên đặt THU_TU_TRUC_KHOI=zyx khi chạy website.")
