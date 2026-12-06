# ===== Ô 19: Đối chiếu bản chạy trên website (numpy) với PyTorch trên GPU =====
# Chạy được ngay sau ô 18 trong cùng phiên (hoặc sau ô 0 nếu vừa khởi động lại). Ô tự nạp dn_day_du.pt từ Drive.
# Chép doi_chieu_numpy.npz (trong thư mục colab/ của gói website) lên Drive rồi sửa đường dẫn.
# File chứa 17 khối 64³ (1 mm) mà website cắt quanh 17 vùng mô hình khoanh ở BN NLST 100012 (02/01/2000),
# cùng logit ác tính, số voxel phân đoạn và log(V1/V0) do bản numpy tính.
# Nếu hai bên khớp (lệch chỉ do float16 của autocast) thì website KHÔNG làm sai mô hình —
# mạch máu bị gọi là "ác tính" là đúng hành vi của dn_day_du.pt.
import numpy as np, torch
# ---- Nạp ĐÚNG file website dùng (không dựa vào biến MO_HINH đang có trong phiên — sau ô 9/17/18 nó có thể khác) ----
import hashlib, gc as _gc
SHA_WEB = '7e1a7deb572bbb0d2135e1f1a4beaebafa02bb00943e73600b43d1a314d5b292'   # sha256 của dn_day_du.pt website đang chạy
_ck = f"{CFG['CKPT']}/dn_day_du.pt"
_sha = hashlib.sha256(open(_ck, 'rb').read()).hexdigest()
print(f"dn_day_du.pt trên Drive: sha256 {_sha[:16]}… — {'TRÙNG file website' if _sha == SHA_WEB else '⚠ KHÁC file website (đối chiếu sẽ không có nghĩa)'}")
for _t in ('m', 'ema', 'MO_HINH_AB'):                          # nhả GPU của mô hình nền ô 17–18 nếu còn
    globals().pop(_t, None)
_gc.collect(); torch.cuda.empty_cache()
MO_WEB = MangDaNhiem3D(dung_chu_y=True, dung_phan_doan=True, dung_tien_trien=True).to(DEV)
MO_WEB.load_state_dict(torch.load(_ck, map_location=DEV, weights_only=False)); MO_WEB.eval()

F = '/content/drive/MyDrive/tinh_chinh_da_2/doi_chieu/doi_chieu_numpy.npz'   # ← sửa nếu để chỗ khác
z = np.load(F)
w = torch.from_numpy(CAU_GOP)[None, None].to(DEV)
print(f"{'vùng':>5s} {'logit numpy':>12s} {'logit torch':>12s} {'p numpy':>8s} {'p torch':>8s} {'PĐ numpy':>9s} {'PĐ torch':>9s}")
lech_p, lech_pd = [], []
with torch.no_grad():
    for k, i in enumerate(z['id']):
        x = torch.from_numpy(z['khoi'][k].astype(np.float32))[None, None].to(DEV)
        with torch.autocast(**AMP):
            seg, lg = MO_WEB(x, SP_NOT, w, can_mask=True)[:2]
        lt, st = float(lg.float()), int((seg.float() > 0).sum())
        ln, sn = float(z['logit_ac'][k]), int(z['so_voxel_pd'][k])
        pn, pt = 1 / (1 + np.exp(-ln)), 1 / (1 + np.exp(-lt))
        lech_p.append(abs(pn - pt)); lech_pd.append(abs(sn - st) / max(sn, st, 1))
        print(f"  N{i:02d} {ln:12.4f} {lt:12.4f} {pn:8.3f} {pt:8.3f} {sn:9d} {st:9d}")
    x0 = torch.from_numpy(z['khoi_T0_u'].astype(np.float32))[None, None].to(DEV)
    x1 = torch.from_numpy(z['khoi'][list(z['id']).index(3)].astype(np.float32))[None, None].to(DEV)
    with torch.autocast(**AMP):
        r_t = float(MO_WEB.tien_trien(x0, x1, torch.tensor([365.0], device=DEV), SP_NOT).float())
print(f"\nTiến triển khối u (1999→2000): numpy {float(z['log_ty_le_u']):.4f} | torch {r_t:.4f}")
print(f"Lệch xác suất lớn nhất {max(lech_p):.4f} · lệch số voxel phân đoạn lớn nhất {max(lech_pd):.1%}")
ok = max(lech_p) < 0.01 and max(lech_pd) < 0.05 and abs(r_t - float(z['log_ty_le_u'])) < 0.01
print("✅ KHỚP — website chạy đúng mô hình" if ok else "✗ LỆCH — gửi lại bảng trên để tìm chỗ sai")
