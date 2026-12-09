"""Kết quả của MỘT bệnh nhân TẬP TEST cho CSDL của trang (so sánh mô hình với thực tế).
  python tap_test_ket_qua.py ct  <thu_muc_ca> <pid> <test_15.json> <ra.json>     — bệnh nhân có CT đầy đủ (đã chạy dò nốt)
  python tap_test_ket_qua.py khoi <khoi_pid.npz> <pid> <luna25_iso64.parquet> <thu_muc_ra>  — bệnh nhân chỉ có khối 64³

Thực tế = nhãn ác/lành của từng nốt trong tập test (du_doan_test_hieu_chuan.csv). Kết quả mô hình trên tập test = xác suất p
mà ô 10 đã chấm cho đúng nốt đó; kết luận theo ngưỡng 0,0933 (độ nhạy 90% trên val). Không tính lại, không đổi số nào.
Với CT đầy đủ còn có thêm: trang quét toàn phổi bằng mô hình (dn_day_du.pt) có tìm ra nốt đó hay không."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, '/home/claude/tools')

NG = 0.09334687888622284
GHI_TEST = ('Tập test = các nốt trong ket_qua/du_doan_test_hieu_chuan.csv (ô 10; 1.148 nốt, 353 bệnh nhân, AUC 0,912). '
            '"Thực tế" là nhãn ác/lành của nốt; "mô hình" là xác suất ô 10 chấm cho đúng nốt đó; kết luận ác khi p ≥ 0,0933 '
            '(ngưỡng độ nhạy 90% trên val). Trang không tính lại các số này.')


def loai(y, p):
    ac = p >= NG
    return ('TP' if ac else 'FN') if y == 1 else ('FP' if ac else 'TN')


def mot_not(x, i):
    return dict(id=i, nodule=x['nodule'], ngay=x['ngay'], nhan=x['nhan'], y=x['y'], p=round(x['p'], 4),
                du_doan='ac_tinh' if x['p'] >= NG else 'lanh_tinh', ket_qua=loai(x['y'], x['p']), dung=loai(x['y'], x['p']) in ('TP', 'TN'))


if sys.argv[1] == 'ct':
    import nhung_ca
    d, pid, tj, ra = Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    hh = json.load(open(d / 'hinh_hoc.json')); nx, ny, nz = hh['dims']; sp = np.array(hh['spacing'], float); o = np.array(hh['origin'], float)
    ct = np.fromfile(d / 'ct_hu_i16.raw', np.int16).reshape(nz, ny, nx)
    phoi = np.fromfile(d / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx) > 0
    agr = np.fromfile(d / 'agree_u8.raw', np.uint8).reshape(nz, ny, nx)
    zz, yy, xx = np.nonzero(phoi)
    x_giua = o[0] + sp[0] * 0.5 * (np.percentile(xx, 1) + np.percentile(xx, 99))

    def vi_tri(p):
        trai = p[0] > x_giua                                               # LPS: x tăng về bên TRÁI bệnh nhân
        m = (o[0] + xx * sp[0] > x_giua) if trai else (o[0] + xx * sp[0] <= x_giua)
        z = o[2] + zz[m] * sp[2]; lo, hi = np.percentile(z, 1), np.percentile(z, 99)
        f = (p[2] - lo) / max(hi - lo, 1e-6)
        ben = 'Phổi trái' if trai else 'Phổi phải'
        return ben, f"{ben} · {'vùng trên' if f > 2 / 3 else 'vùng giữa' if f > 1 / 3 else 'vùng dưới'}"

    import os
    MOC = os.environ.get('MOC', 'T0'); TTJ = os.environ.get('TT')                      # hai lần chụp: MOC=T0|T1, TT=<thu_muc_T1>/tien_trien.json
    kq = nhung_ca.muc(d, MOC, json.load(open(TTJ)) if TTJ else None)
    if os.environ.get('MOC_HIEN'): kq['moc'] = os.environ['MOC_HIEN']                  # 3 lần chụp: tên mốc hiển thị (T0/T1/T2)
    if os.environ.get('SS'): kq['so_sanh_the_tich'] = json.load(open(os.environ['SS']))
    kq['ghi_chu'] = [g for g in kq['ghi_chu'] if 'TotalSegmentator' not in g] + [
        ('Ảnh: CT của bệnh nhân tập test lấy từ processed/gd1 (cùng lần chụp với nốt LUNA25 của tập test; tọa độ nốt khớp vùng bác sĩ khoanh). '
         if agr.any() else 'Ảnh: CT từ processed/gd2 — đúng series LUNA25 đã đánh dấu nốt của tập test (đuôi SeriesInstanceUID trùng tên tệp); '
         'mặt nạ phổi tách theo HU vì GD2 không có mặt nạ đi kèm. ')
        + 'GD1/GD2 không chia thùy nên vị trí ghi theo phổi phải/trái và vùng trên/giữa/dưới.', GHI_TEST]
    for n in kq['nots']:
        ben, n['thuy'] = vi_tri(np.array(n['tam_lps'])); n['phoi'] = ben.split()[-1].capitalize()
        n['doi_chieu'] = None
    for x in kq['da_loai']:
        x['thuy'] = None
    lab, _ = ndimage.label(agr > 0, np.ones((3, 3, 3)))
    tho = json.load(open(d / 'hai_tang_tho.json'))['nots']
    ds = json.load(open(tj))[pid]
    tt = []
    # lần chụp của ảnh này = ngày của nốt có tọa độ trùng vùng bác sĩ khoanh (agree) trên ảnh; nốt ngày khác thuộc lần chụp khác
    def co_agree(x):
        k3 = np.round(((np.array(x['lps']) - o) / sp)[::-1]).astype(int)
        if not (np.all(k3 >= 0) and np.all(k3 < [nz, ny, nx])): return False
        r = np.ceil(6 / sp).astype(int)
        return bool((lab[tuple(slice(max(c - rr, 0), c + rr + 1) for c, rr in zip(k3, r[::-1]))] > 0).any())
    ngay_khop = {x['ngay'] for x in ds if co_agree(x)}
    for i, x in enumerate(sorted(ds, key=lambda x: (x['ngay'], x['idx'])), 1):
        t = mot_not(x, i)
        lps = np.array(x['lps']); ijk = (lps - o) / sp; k3 = np.round(ijk[::-1]).astype(int)
        trong = bool(np.all(k3 >= 0) and np.all(k3 < [nz, ny, nx]))
        tren_anh, comp, ly_do = False, 0, 'tọa độ nằm ngoài ảnh CT này'
        if ngay_khop and x['ngay'] not in ngay_khop:
            trong = False; ly_do = f'nốt thuộc lần chụp ngày {x["ngay"]}, khác lần chụp của ảnh này ({", ".join(sorted(ngay_khop))})'
        if trong:
            r = np.ceil(6 / sp).astype(int)                                       # tìm vùng bác sĩ khoanh trong 6 mm quanh tọa độ
            sl = tuple(slice(max(c - rr, 0), c + rr + 1) for c, rr in zip(k3, r[::-1]))
            ids = lab[sl][lab[sl] > 0]
            hu = float(ct[sl].mean())
            if ids.size:
                comp = int(np.bincount(ids).argmax()); tren_anh = True; ly_do = ''
            elif not agr.any() and hh.get('ngay') == x['ngay']:                  # GD2: không có vùng bác sĩ khoanh, nhưng đúng series/ngày của nốt
                tren_anh = True; ly_do = ''
            else:                                                                  # không trùng vùng bác sĩ khoanh nào → không chắc nằm trên ảnh này
                ly_do = (f'tọa độ không trùng vùng bác sĩ khoanh nào trên ảnh này (HU tại đó {hu:.0f}) — '
                         f'nhiều khả năng nốt thuộc lần chụp khác ({x["ngay"]})')
        t.update(tren_anh=tren_anh, ly_do_khong_tren_anh=ly_do or None)
        if tren_anh:
            if comp:
                idx = np.argwhere(lab == comp); tam = o + idx.mean(0)[::-1] * sp
                t['duong_kinh_mm'] = round(float((6 * len(idx) * sp.prod() / np.pi) ** (1 / 3)), 1)
                t['so_bs'] = int(agr[lab == comp].max())
                flat = set((idx[:, 0] * ny * nx + idx[:, 1] * nx + idx[:, 2]).tolist())
            else:
                tam = lps; t['duong_kinh_mm'] = None; t['so_bs'] = 0; flat = set()
            t['tam_lps'] = [round(float(v), 2) for v in tam]; t['vi_tri'] = vi_tri(tam)[1]
            gan = None
            for n in kq['nots']:                                                   # mô hình quét toàn phổi có tìm ra nốt này?
                kc = float(np.linalg.norm(np.array(n['tam_lps']) - tam))
                cham = bool(flat) and bool(flat.intersection(n['voxel_goc']))
                if cham or kc <= max(8.0, n['duong_kinh_mm'] / 2):
                    if gan is None or kc < gan[1]: gan = (n['id'], kc)
            t['not_id'] = gan[0] if gan else None
            t['bi_loai'] = None
            if not gan:                                                            # có nằm trong các vùng mô hình khoanh nhưng bộ lọc mạch máu đã loại?
                loai_ = {x['id_goc']: x['ly_do'] for x in kq['da_loai']}
                for n in tho:
                    if n['id'] in loai_:
                        kc = float(np.linalg.norm(np.array(n['tam_lps']) - tam))
                        if (flat and flat.intersection(n['voxel_goc'])) or kc <= max(8.0, n['duong_kinh_mm'] / 2):
                            t['bi_loai'] = loai_[n['id']]; t['vung_loai_id'] = 100 + n['id']; break
            t['kc_mm'] = None if gan else (round(min(float(np.linalg.norm(np.array(n['tam_lps']) - tam)) for n in kq['nots']), 1) if kq['nots'] else None)
            if gan:
                n = next(n for n in kq['nots'] if n['id'] == gan[0])
                ten = 'ÁC TÍNH' if t['y'] else 'LÀNH TÍNH'
                n['doi_chieu'] = (f"Đây là nốt T{i} của tập test — thực tế: {ten}; ô 10 chấm p = {t['p']:.3f} → "
                                  f"{'đúng' if t['dung'] else 'SAI'} ({t['ket_qua']})").replace('.', ',', 1)
                n['the_dc'] = f"tập test T{i} · {'ác' if t['y'] else 'lành'}"; n['dc_khop'] = True
        tt.append(t)
    for n in kq['nots']:
        if n.get('doi_chieu') is None:
            n['doi_chieu'] = 'Ngoài tập test — không có nhãn để đối chiếu.'
            n['the_dc'] = 'ngoài tập test'; n['dc_khop'] = False
    import os
    if os.environ.get('CHI_TREN_ANH', '1') == '1':                                    # theo yêu cầu: chỉ giữ nốt có trên ảnh này
        kq['so_not_test_an'] = sum(not t['tren_anh'] for t in tt)
        tt = [t for t in tt if t['tren_anh']]
        for i, t in enumerate(tt, 1):
            for n in kq['nots']:
                if n.get('the_dc') == f"tập test T{t['id']} · {'ác' if t['y'] else 'lành'}":
                    n['the_dc'] = f"tập test T{i} · {'ác' if t['y'] else 'lành'}"; n['doi_chieu'] = n['doi_chieu'].replace(f"nốt T{t['id']} ", f"nốt T{i} ")
            t['id'] = i
    kq['tap_test'] = tt
    kq.pop('tham_chieu', None)
    # mọi vùng mô hình đã khoanh nhưng bộ lọc mạch máu loại — để trang hiện được (mặc định ẩn), không chọn theo nhãn
    loai_ = {x['id_goc']: x['ly_do'] for x in kq['da_loai']}
    kq['vung_loai'] = [dict(id=100 + n['id'], id_goc=n['id'], tam_lps=n['tam_lps'], duong_kinh_mm=n['duong_kinh_mm'], p_tho=n['p_tho'],
                            ly_do=loai_[n['id']], vi_tri=vi_tri(np.array(n['tam_lps']))[1], voxel_goc=n['voxel_goc'])
                       for n in tho if n['id'] in loai_]
    ngay_anh = next((t['ngay'] for t in tt if t['tren_anh'] and t.get('so_bs')), None)        # ngày của lần chụp này = ngày nốt khớp vùng bác sĩ khoanh
    if ngay_anh and not hh.get('ngay'):
        hh['ngay'] = ngay_anh; kq['ngay'] = ngay_anh
        json.dump(hh, open(d / 'hinh_hoc.json', 'w'), ensure_ascii=False)
    json.dump(kq, open(ra, 'w'), ensure_ascii=False, separators=(',', ':'))
    tren = [t for t in tt if t['tren_anh']]
    print(pid, f"{len(kq['nots'])} nốt mô hình quét · tập test {len(tt)} nốt ({len(tren)} trên ảnh này) · ô 10 đúng {sum(t['dung'] for t in tt)}/{len(tt)}"
          f" · quét toàn phổi tìm ra {sum(t['not_id'] is not None for t in tren)}/{len(tren)}",
          [(t['ngay'], t['nhan'], t['p'], t['ket_qua'], t['tren_anh'], t.get('not_id'), t.get('bi_loai'), t.get('ly_do_khong_tren_anh')) for t in tt])

else:                                                                              # khối 64³ từ cache
    from doc_parquet import doc
    from png16 import ma_hoa
    import hashlib
    f, pid, pq, ra = sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
    TIEN_TO = sys.argv[6] if len(sys.argv) > 6 else 'N'                        # 'K' = khối thêm cho bệnh nhân đã có CT đầy đủ
    z = np.load(f); L = doc(pq)
    lan = []
    for j, (a, idx, p, y) in enumerate(zip(z['anh'], z['idx'], z['p'], z['y'])):
        i = int(idx); assert str(L['pid'][i]) == pid and int(L['y'][i]) == int(y)
        x = dict(nodule=L['l25_NoduleID'][i], ngay=str(L['l25_StudyDate'][i]), nhan=L['nhan'][i], y=int(y), p=float(p), idx=i)
        t = mot_not(x, j + 1)
        lps = np.array([L['l25_CoordX'][i], L['l25_CoordY'][i], L['l25_CoordZ'][i]], float)
        t.update(tren_anh=True, tam_lps=[round(float(v), 2) for v in lps], vi_tri='tâm khối 64 mm', duong_kinh_mm=None, so_bs=None,
                 not_id=None, kc_mm=None, ly_do_khong_tren_anh=None)
        moc = ra / f'{TIEN_TO}{j + 1}'; moc.mkdir(parents=True, exist_ok=True)
        hu = np.asarray(a, np.int16)                                               # (z, y, x) 1 mm — đúng giá trị HU trong cache
        png = ma_hoa(hu)
        open(moc / 'anh_00.png', 'wb').write(png)
        hh = dict(dims=[64, 64, 64], spacing=[1.0, 1.0, 1.0], origin=[round(float(v - 31.5), 2) for v in lps], direction=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                  series=f'luna25-{pid}-{i}', study=f'luna25-{pid}', ngay=x['ngay'], patient=pid)
        kq = dict(series=hh['series'], study=hh['study'], ngay=x['ngay'], moc=f'{TIEN_TO}{j + 1}', checkpoint='dn_day_du.pt', sha256='', cach_chay='khối 64³ của ô 10',
                  so_de_xuat=0, so_mo_hinh_khoanh=0, thoi_gian_s=0, tong_quan=dict(tong=0, ac=0, lanh=0, chua_xac_dinh=0, phan_doan_thanh_cong=0),
                  nots=[], da_loai=[], tap_test=[t], chi_khoi=True,
                  ghi_chu=['Bệnh nhân này không có CT đầy đủ trên Drive: trang hiện đúng khối 64 × 64 × 64 mm (1 mm/voxel) quanh nốt mà ô 10 đã chấm điểm, '
                           'lấy nguyên giá trị HU từ cache luna25_iso64.npy. Vì không có cả lá phổi nên không chạy bước quét tìm nốt.', GHI_TEST])
        json.dump(kq, open(moc / 'ket_qua.json', 'w'), ensure_ascii=False, separators=(',', ':'))
        json.dump(dict(hinh_hoc=hh, anh=[dict(ten='anh_00.png', lat_dau=0, so_lat=64, bytes=len(png), sha256=hashlib.sha256(png).hexdigest())]),
                  open(moc / 'muc_luc.json', 'w'), ensure_ascii=False, indent=1)
        lan.append(t)
        print(pid, f'{TIEN_TO}{j + 1}', t['ngay'], t['nhan'], t['p'], t['ket_qua'])
