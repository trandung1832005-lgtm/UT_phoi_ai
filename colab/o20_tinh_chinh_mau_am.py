# ===== Ô 20: Tinh chỉnh với MẪU ÂM (mạch máu, phế quản, rốn phổi) =====
# Vì sao: ở ô 9–10 mô hình chỉ được học và chấm trên khối cắt quanh NỐT THẬT (AUC test 0,9123,
# Dice nốt test 0,6592), chưa từng thấy một khối mạch máu. Khi dò tự động trên cả lá phổi
# (website, ô 14–16), nhánh phân đoạn khoanh cả mạch máu và nhánh phân loại cho chúng p ≈ 0,3–0,8.
# Trên BN NLST 100012 (02/01/2000): 17 vùng được khoanh, chỉ 1 là khối u thật.
#
# Ô này dạy nhánh PHÂN ĐOẠN rằng "khối không có nốt → mặt nạ rỗng", bằng mẫu âm khai thác từ chính
# các ca GD1 TRAIN của bạn (không thêm bộ dữ liệu mới, không đổi kiến trúc):
#   1. Tầng đề xuất (bộ lọc Hessian, giống website) tìm điểm nghi trên ca GD1; điểm cách mọi voxel
#      nhãn > 15 mm mà mô hình HIỆN TẠI vẫn khoanh được vùng chạm tâm → mẫu âm khó. Val làm riêng.
#   2. Tinh chỉnh từ dn_day_du.pt: giữ nguyên ba mất mát của ô 9 (phân đoạn GD1/LUNA25, phân loại,
#      tiến triển) và THÊM mất mát phân đoạn trên mẫu âm với nhãn toàn 0.
#      Nhánh phân loại KHÔNG học "mạch máu = lành tính" — mạch máu không phải nốt lành tính;
#      website chỉ phân loại vùng mà nhánh phân đoạn đã khoanh.
#   3. Lưu ra file MỚI dn_mau_am.pt (KHÔNG ghi đè dn_day_du.pt), chọn vòng tốt nhất theo
#      tỷ lệ mẫu âm val bị khoanh, với điều kiện AUC val và Dice nốt val không tụt quá mức cho phép.
#   4. Chấm cả hệ dò hai tầng trên ca GD1 TEST: độ nhạy và số dương tính giả mỗi ca, cũ so với mới.
#
# Chạy được ngay sau ô 18 trong cùng phiên nếu đã chạy ô 14 (cần khoi_1mm); nếu vừa khởi động lại: ô 0 rồi ô 14. Cần GPU. Ước lượng trên T4: khai thác ~1–2 phút/ca, tinh chỉnh ~10 phút/vòng.
# Sau khi xong, nếu dùng dn_mau_am.pt cho website: đặt CK_DANH_GIA = CK_MOI rồi chạy colab/o21_xuat_cau_hinh_danh_gia.py
# (chỉ dùng val) để có ngưỡng/hiệu chuẩn đúng của nó. Chạy lại ô 10/12 chỉ khi muốn báo cáo số test mới (chạm test thêm một lần).
import copy, gc, math, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fnn
from scipy import ndimage
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, Lambdad,
                              CropForegroundd, SpatialPadd, CastToTyped, ScaleIntensityRanged, EnsureTyped)

for _n in ('MangDaNhiem3D', 'khoi_1mm', '_ca_gd1', 'bo_nap_not', 'bo_nap_cap', 'bo_nap_seg', 'vo_han', 'vo_han_tron',
           'mat_mat_pd', 'mat_mat_pl', 'mat_mat_tt', 'danh_gia', 'dice_not_l25', 'EMA', 'lich_cosine', 'AMP'):
    if _n not in globals():
        raise RuntimeError(f"Thiếu {_n} — chạy ô 0 rồi ô 14 trước.")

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

SO_CA_AM_TRAIN, SO_CA_AM_VAL, SO_CA_CHAM = 100, 20, 20
AM_MOI_CA        = 25       # tối đa mẫu âm khó mỗi ca
CACH_NHAN_MM     = 15.0     # điểm cách mọi voxel nhãn > 15 mm mới coi là âm (GD1 có thể sót nốt nhỏ)
SO_VONG_TC       = 6
LR_TC            = CFG['SEG_LR'] * 0.1
P_LO_AM          = 0.35     # tỷ lệ bước có thêm một lô mẫu âm
LAMBDA_AM        = 1.0
CHO_PHEP_TUT_AUC = 0.01
CHO_PHEP_TUT_DICE = 0.02
CK_MOI = f"{CFG['CKPT']}/dn_mau_am.pt"
LUU = f"{W}/mau_am"; os.makedirs(LUU, exist_ok=True)          # trên Drive: mất kết nối vẫn còn
CK_TIEP = f"{CFG['CKPT']}/dn_mau_am_cuoi.pt"                   # trạng thái sau mỗi vòng, để chạy tiếp
SPG, SPN = tuple(SP_GD1), tuple(SP_NOT)
W_GOP = torch.from_numpy(CAU_GOP)[None, None].to(DEV)

# ---------- 20.1 Biến đổi giữ lại mặt nạ phổi (TF_SEG_VAL xoá khoá 'lung') ----------
TF_CO_PHOI = Compose([
    LoadImaged(keys=K3), EnsureChannelFirstd(keys=K3), Orientationd(keys=K3, axcodes='RAS'),
    Spacingd(keys=K3, pixdim=CFG['SP'], mode=('bilinear', 'nearest', 'nearest')),
    Lambdad(keys='label', func=lambda x: (x > 0) * 1.0),
    CropForegroundd(keys=K3, source_key='lung', margin=8),
    SpatialPadd(keys='image', spatial_size=KHOI, value=HU0), SpatialPadd(keys=['label', 'lung'], spatial_size=KHOI),
    CastToTyped(keys=K3, dtype=np.float32),
    ScaleIntensityRanged(keys='image', a_min=HU0, a_max=HU1, b_min=0.0, b_max=1.0, clip=True), EnsureTyped(keys=K3)])

# ---------- 20.2 Tầng đề xuất — CHÉP NGUYÊN từ backend/ung_vien.py của website ----------
def _hessian_trieng(v, sigma_mm, sp, chon):
    s = [sigma_mm / p for p in sp]; H = np.empty((chon.sum(), 3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            o = [0, 0, 0]; o[a] += 1; o[b] += 1
            d = ndimage.gaussian_filter(v, s, order=o).astype(np.float32)[chon] / (sp[a] * sp[b])
            H[:, a, b] = H[:, b, a] = d * sigma_mm ** 2
    return np.linalg.eigvalsh(H)

def de_xuat(hu, phoi, sp, so_toi_da=80, sigmas=(1.5, 2.5, 3.5, 5.0), nguong_hu=-650.0, khoang_cach_mm=6.0):
    vung = ndimage.binary_dilation(phoi, iterations=2) & (hu > nguong_hu)
    vung &= ndimage.binary_erosion(np.ones_like(phoi), iterations=3)
    if not vung.any():
        return []
    v = np.clip(hu, -1000, 400).astype(np.float32); diem = np.zeros(hu.shape, np.float32)
    for s in sigmas:
        l = _hessian_trieng(v, s, sp, vung); lon, nho = np.abs(l[:, 0]), np.abs(l[:, 2])
        z = np.where(l[:, 2] < 0, nho ** 2 / np.maximum(lon, 1e-6), 0.0).astype(np.float32)
        d = np.zeros(hu.shape, np.float32); d[vung] = z; diem = np.maximum(diem, d)
    kich = [max(int(round(khoang_cach_mm / p)), 1) * 2 + 1 for p in sp]
    dinh = (diem == ndimage.maximum_filter(diem, size=kich)) & (diem > 0)
    toa, gt = np.argwhere(dinh), diem[dinh]
    return [toa[i].astype(float) for i in np.argsort(-gt)[:so_toi_da]]

@torch.no_grad()
def khoanh(model, khois):
    """Chạy model trên lô khối 64³ (1 mm): trả (khoanh_duoc, p_ac, so_voxel) cho từng khối — đúng luật website."""
    x = torch.from_numpy(np.stack(khois).astype(np.float32))[:, None].to(DEV)
    with torch.autocast(**AMP):
        seg, lg = model(x, SPN, W_GOP.expand(len(khois), -1, -1, -1, -1), can_mask=True)[:2]
    seg, p = seg.float()[:, 0].cpu().numpy(), torch.sigmoid(lg.float()).cpu().numpy().ravel()
    out = []
    for k in range(len(khois)):
        lb, _ = ndimage.label(seg[k] > 0); ids = [i for i in np.unique(lb[29:35, 29:35, 29:35]) if i]
        v = max(((lb == i).sum() for i in ids), default=0)
        out.append((v >= VOXEL_TOI_THIEU, float(p[k]), int(v)))
    return out

# ---------- 20.3 Khai thác mẫu âm khó + điểm dương (để chấm) trên GD1 ----------
def khai_thac(tap, so_ca, chi_kho=True):
    f_k, f_b = f"{LUU}/am_{tap}.npy", f"{LUU}/am_{tap}.parquet"
    if os.path.exists(f_k):
        return np.load(f_k, mmap_mode='r'), pd.read_parquet(f_b)
    khoi, hang, t0 = [], [], time.time()
    MO_WEB.eval()
    for i, d in enumerate(_ca_gd1(tap)[:so_ca]):
        o = TF_CO_PHOI(d)
        anh = np.asarray(o['image'][0], np.float32); nhan = np.asarray(o['label'][0]) > 0.5; phoi = np.asarray(o['lung'][0]) > 0.5
        kc = ndimage.distance_transform_edt(~nhan, sampling=SPG) if nhan.any() else np.full(anh.shape, 1e9, np.float32)
        uv = [c for c in de_xuat(anh * (HU1 - HU0) + HU0, phoi, SPG) if kc[tuple(c.astype(int))] > CACH_NHAN_MM]
        bl = [khoi_1mm(anh, c) for c in uv]
        kq = [r for j in range(0, len(bl), 16) for r in khoanh(MO_WEB, bl[j:j + 16])]
        chon = [j for j, (ok, p, v) in enumerate(kq) if ok or not chi_kho][:AM_MOI_CA]
        for j in chon:
            khoi.append(bl[j].astype(np.float16)); hang.append(dict(ca=i, p_cu=kq[j][1], v_cu=kq[j][2], kho=kq[j][0]))
        print(f"  {tap} {i + 1}/{so_ca}: {len(uv)} điểm xa nhãn → {sum(r[0] for r in kq)} bị khoanh nhầm | tổng {len(hang)} | {time.time() - t0:.0f}s")
        del o, anh, nhan, phoi, kc; gc.collect()
    A = np.stack(khoi) if khoi else np.zeros((0, 64, 64, 64), np.float16); B = pd.DataFrame(hang)
    np.save(f_k, A); B.to_parquet(f_b)
    return np.load(f_k, mmap_mode='r'), B

print("▶ Khai thác mẫu âm GD1 train / val (chỉ giữ điểm mô hình hiện tại khoanh nhầm)")
AM_TR, BAM_TR = khai_thac('train', SO_CA_AM_TRAIN)
AM_VA, BAM_VA = khai_thac('val', SO_CA_AM_VAL)
print(f"✓ mẫu âm: train {len(BAM_TR):,} · val {len(BAM_VA):,} (mỗi mẫu là vùng mô hình cũ khoanh nhầm)")

class DuLieuAm(torch.utils.data.Dataset):
    def __init__(self, A, train=True): self.A, self.train = A, train
    def __len__(self): return len(self.A)
    def __getitem__(self, i):
        v = np.asarray(self.A[i], np.float32)
        if self.train:                                   # như DuLieuSegNot: chỉ lật + hoán vị trục, không nội suy
            for ax in range(3):
                if np.random.rand() < 0.5: v = np.flip(v, ax)
            v = np.transpose(v, np.random.permutation(3))
        return torch.from_numpy(np.ascontiguousarray(v))[None]

@torch.no_grad()
def ty_le_am_bi_khoanh(model, A=AM_VA):
    model.eval(); n = 0
    for j in range(0, len(A), 16):
        n += sum(r[0] for r in khoanh(model, [np.asarray(A[k], np.float32) for k in range(j, min(j + 16, len(A)))]))
    return n / max(len(A), 1)

# ---------- 20.4 Tinh chỉnh ----------
def tinh_chinh():
    co_dinh_hat()
    model = copy.deepcopy(MO_WEB).train(); ema = EMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_TC, weight_decay=1e-5)
    dl_not_tr, dl_not_va, dl_cap_tr, dl_cap_va = bo_nap_not('train'), bo_nap_not('val'), bo_nap_cap('train'), bo_nap_cap('val')
    co_l25 = bool(globals().get('CO_MASK_L25'))
    g_not, g_cap = vo_han(dl_not_tr), vo_han(dl_cap_tr)
    g_seg = vo_han_tron(bo_nap_seg('train'), bo_nap_seg_not('train', bs=4) if co_l25 else None, P_SEG_L25)
    g_am = vo_han(torch.utils.data.DataLoader(DuLieuAm(AM_TR), batch_size=4, shuffle=True, drop_last=True))
    bmv = len(dl_not_tr); tong = SO_VONG_TC * bmv
    sch = lich_cosine(opt, tong, max(1, bmv // 2)); scaler = torch.amp.GradScaler('cuda', enabled=DEV.type == 'cuda')

    vong0, tot, nhat_ky = 0, None, []
    if os.path.exists(CK_TIEP):                                       # Colab ngắt giữa chừng → chạy lại ô là tiếp tục
        st = torch.load(CK_TIEP, map_location=DEV, weights_only=False)
        model.load_state_dict(st['model']); ema.m.load_state_dict(st['ema']); opt.load_state_dict(st['opt'])
        sch.load_state_dict(st['sch']); scaler.load_state_dict(st['scaler'])
        vong0, tot, nhat_ky, (auc0, dice0, r0, am0) = st['vong'], st['tot'], st['nhat_ky'], st['moc']
        print(f"↻ Chạy tiếp từ vòng {vong0}/{SO_VONG_TC}")
    else:
        _, auc0, r0 = danh_gia(MO_WEB, dl_not_va, dl_cap_va, so_ca_seg=0)
        dice0, am0 = dice_not_l25(MO_WEB), ty_le_am_bi_khoanh(MO_WEB)
    print(f"Mốc dn_day_du.pt: AUC val {auc0:.4f} · Dice nốt val {dice0:.4f} · r {r0:.3f} · mẫu âm val bị khoanh {am0:.1%}")
    for vong in range(vong0, SO_VONG_TC):
        model.train(); t0 = time.time(); s = dict(pd=0.0, am=0.0, pl=0.0, tt=0.0); n = dict(pd=0, am=0, pl=0, tt=0)
        for buoc in range(bmv):
            opt.zero_grad(set_to_none=True)
            b = next(g_seg)                                                   # (a) phân đoạn như ô 9
            with torch.autocast(**AMP):
                lg = model(b['image'].to(DEV), b['sp'], None, can_mask=True)[0]
            l = LAMBDA['pd'] * mat_mat_pd(lg.float(), b['label'].to(DEV).float()); scaler.scale(l).backward(); s['pd'] += l.item(); n['pd'] += 1
            if np.random.rand() < P_LO_AM:                                    # (a') MẪU ÂM: nhãn toàn 0 → BCE (Dice không xác định khi nhãn rỗng)
                x = next(g_am).to(DEV)
                with torch.autocast(**AMP):
                    lg = model(x, SPN, None, can_mask=True)[0]
                l = LAMBDA_AM * Fnn.binary_cross_entropy_with_logits(lg.float(), torch.zeros_like(lg, dtype=torch.float32))
                scaler.scale(l).backward(); s['am'] += l.item(); n['am'] += 1
            x, w, y = next(g_not)                                             # (b) phân loại như ô 9 — chỉ trên nốt thật
            with torch.autocast(**AMP):
                lg = model(x.to(DEV), SPN, w.to(DEV))[1]
            l = LAMBDA['pl'] * mat_mat_pl(lg.float(), y.to(DEV).float()); scaler.scale(l).backward(); s['pl'] += l.item(); n['pl'] += 1
            if buoc % BUOC_CAP == 0:                                          # (c) tiến triển như ô 9
                v0, v1, dt, yt, wt = next(g_cap)
                with torch.autocast(**AMP):
                    o = model.tien_trien(v0.to(DEV), v1.to(DEV), dt.to(DEV), SPN)
                mse = mat_mat_tt(o.float(), yt.to(DEV), wt.to(DEV)); scaler.scale(LAMBDA['tt'] * mse).backward(); s['tt'] += mse.item(); n['tt'] += 1
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); ema.cap_nhat(model)
        _, auc, r = danh_gia(ema.m, dl_not_va, dl_cap_va, so_ca_seg=0)
        dice, am = dice_not_l25(ema.m), ty_le_am_bi_khoanh(ema.m)
        hop_le = auc >= auc0 - CHO_PHEP_TUT_AUC and dice >= dice0 - CHO_PHEP_TUT_DICE
        nhat_ky.append(dict(vong=vong, **{f'loss_{k}': s[k] / max(n[k], 1) for k in s}, auc=auc, dice_not=dice, r=r, am_bi_khoanh=am, hop_le=hop_le))
        print(f"  vòng {vong} | AUC {auc:.4f} Dice nốt {dice:.4f} r {r:.3f} | mẫu âm val bị khoanh {am:.1%} "
              f"| {'hợp lệ' if hop_le else 'TỤT quá mức cho phép'} | {time.time() - t0:.0f}s")
        if hop_le and (tot is None or am < tot):
            tot = am; torch.save(ema.m.state_dict(), CK_MOI); print(f"    ✓ lưu {os.path.basename(CK_MOI)}")
        torch.save(dict(model=model.state_dict(), ema=ema.m.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                        scaler=scaler.state_dict(), vong=vong + 1, tot=tot, nhat_ky=nhat_ky, moc=(auc0, dice0, r0, am0)), CK_TIEP)
    pd.DataFrame(nhat_ky).to_csv(f"{CFG['LOGS']}/dn_mau_am.csv", index=False)
    if tot is None or not os.path.exists(CK_MOI):
        print("⚠ Không vòng nào giữ được AUC/Dice — KHÔNG lưu checkpoint mới. Thử giảm LR_TC hoặc LAMBDA_AM.")
        return None
    m = MangDaNhiem3D(dung_chu_y=True, dung_phan_doan=True, dung_tien_trien=True).to(DEV)
    m.load_state_dict(torch.load(CK_MOI, map_location=DEV, weights_only=False)); return m.eval()

MO_HINH_AM = tinh_chinh()

# ---------- 20.5 Chấm cả hệ dò hai tầng trên ca GD1 TEST (như website, chưa có hậu lọc mạch máu) ----------
@torch.no_grad()
def cham_hai_tang(model, so_ca=SO_CA_CHAM):
    bat, tong, fp, t0 = 0, 0, 0, time.time()
    for i, d in enumerate(_ca_gd1('test')[:so_ca]):
        o = TF_CO_PHOI(d)
        anh = np.asarray(o['image'][0], np.float32); nhan = np.asarray(o['label'][0]) > 0.5; phoi = np.asarray(o['lung'][0]) > 0.5
        lb_t, n_t = ndimage.label(nhan)
        that = [(np.array(ndimage.center_of_mass(lb_t == j)), int((lb_t == j).sum())) for j in range(1, n_t + 1)]
        uv = de_xuat(anh * (HU1 - HU0) + HU0, phoi, SPG)
        kq = [r for j in range(0, len(uv), 16) for r in khoanh(model, [khoi_1mm(anh, c) for c in uv[j:j + 16]])]
        da_bat = [False] * len(that)
        for c, (ok, p, v) in zip(uv, kq):
            if not ok:
                continue
            trung = False
            for k, (tt, vt) in enumerate(that):
                bk = max((3 * vt * VOXEL_MM3 / (4 * np.pi)) ** (1 / 3), 3.0)
                if np.linalg.norm((c - tt) * np.array(SPG)) <= bk + 3.0:
                    da_bat[k] = True; trung = True
            fp += not trung
        bat += sum(da_bat); tong += len(that)
        del o, anh, nhan, phoi; gc.collect()
    return dict(do_nhay=bat / max(tong, 1), fp_moi_ca=fp / max(so_ca, 1), so_ca=so_ca, so_ton_thuong=tong, giay=round(time.time() - t0))

if MO_HINH_AM is not None:
    kq_cu, kq_moi = cham_hai_tang(MO_WEB), cham_hai_tang(MO_HINH_AM)
    print(pd.DataFrame([dict(mo_hinh='dn_day_du.pt', **kq_cu), dict(mo_hinh='dn_mau_am.pt', **kq_moi)]).to_string(index=False))
    print(f"\n✅ Checkpoint mới: {CK_MOI} (dn_day_du.pt giữ nguyên).")
    print("   Bước tiếp: đặt CK_DANH_GIA = CK_MOI rồi chạy o21_xuat_cau_hinh_danh_gia.py (chỉ dùng val) để có ngưỡng + Platt")
    print("   cho checkpoint mới; tải dn_mau_am.pt + cau_hinh_danh_gia.json về models/ và đặt CHECKPOINT=models/dn_mau_am.pt.")
