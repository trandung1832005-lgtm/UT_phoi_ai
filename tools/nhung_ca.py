"""Gộp kết quả dò (mỗi lần chụp) + tiến triển → frontend/src/ket_qua_nhung.json cho trang dùng thử.
python nhung_ca.py cap <thu_muc_T0> <thu_muc_T1> [don <thu_muc> ...]
  cap: một bệnh nhân có hai lần chụp (đã chạy tien_trien_ca.py, tien_trien.json nằm ở thu_muc_T1)
  don: một lần chụp đơn lẻ (không có dự đoán thể tích tương lai)
"""
import hashlib, json, os, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

CK = os.environ.get('CHECKPOINT', '/mnt/user-data/uploads/mo_hinh/dn_day_du.pt')
sha = hashlib.sha256(open(CK, 'rb').read()).hexdigest()
NG = dict(ten='do_nhay_90', mo_ta='độ nhạy 90% trên val — ô 10 (ket_qua_test.json)', gia_tri_tho=0.09334687888622284)
ngay = lambda s: date(int(s[:4]), int(s[4:6]), int(s[6:8]))

GHI_CHU = [
    'Mô hình: MangDaNhiem3D (ut_phoi.py) với đúng 105 tensor của dn_day_du.pt, chạy bằng numpy float32 trên CPU (máy chạy không có PyTorch).',
    'Bước 1 — đề xuất (KHÔNG phải mô hình): bộ lọc Hessian "dot" cổ điển chọn tối đa 80 điểm nghi trong phổi.',
    'Bước 2 — mô hình của bạn: mỗi điểm cắt khối 64³ ở 1 mm (như ô 16); chỉ giữ điểm mà nhánh phân đoạn khoanh được vùng chạm tâm (≥ 20 voxel).',
    'Bước 3 — loại mạch máu/phế quản/rốn phổi (backend/on_dinh.py): vùng phải nằm ≥ 80% trong nhu mô phổi, và phải ỔN ĐỊNH — dịch tâm khối ±5 mm '
    'theo từng trục (6 lần), mô hình vẫn khoanh lại đúng vùng đó (độ trùng trung bình ≥ 0,48). Nốt thật là vật thể riêng nên vẫn được khoanh; '
    'đoạn mạch máu thì vùng khoanh trôi theo khối. Bước này cũng loại chỗ mạch máu chia nhánh: lớp vỏ 3–7 mm quanh vùng phải gần như toàn khí (mô đặc ≤ 10%).',
    'Kiểm định: trên 3 lần chụp thật (BN 100012 ×2, BN 100002), mô hình khoanh 49 vùng; giữ đúng khối u NLSTSeg ở cả hai lần chụp, loại 47/47 vùng mạch máu/phế quản/rốn phổi. '
    'Trên 32 nốt nhân tạo chèn vào CT thật: tìm thấy 20/32 — nốt riêng biệt ≥ 8 mm 15/16, nốt 6 mm 2/4, nốt dính mạch máu 3/8, nốt sát màng phổi 0/4. '
    'Website ưu tiên KHÔNG báo nhầm mạch máu, nên có thể bỏ sót nốt nhỏ, nốt dính mạch máu hoặc sát màng phổi.',
    'Bước 4 — mô hình của bạn phân loại ác/lành vùng còn lại. Xác suất THÔ (chưa hiệu chuẩn Platt); ngưỡng 0,0933 = độ nhạy 90% trên val ở ô 10.',
    'Mặt nạ phổi/thùy lấy từ SEG TotalSegmentator có sẵn trong IDC (không có lungmask vì máy chạy không có mạng).',
]


def doi_chieu_nlstseg(d):
    """Khối u khoanh sẵn trong NLSTSeg (nếu đã xuất ref_nlstseg.raw cho lần chụp này)."""
    ref = d / 'ref_nlstseg.raw'
    if not ref.exists():
        return {}
    hh = json.load(open(d / 'hinh_hoc.json')); sp = np.array(hh['spacing']); nx, ny, nz = hh['dims']
    S = set(np.nonzero(np.fromfile(ref, np.uint8))[0].tolist()); idx = np.array(sorted(S))
    c = np.array([(idx % nx).mean(), ((idx // nx) % ny).mean(), (idx // (nx * ny)).mean()])
    out = {}
    for n in json.load(open(d / 'hai_tang.json'))['nots']:
        g = len(S.intersection(n['voxel_goc']))
        if g:
            dice = 2 * g / (len(S) + len(n['voxel_goc'])); lech = float(np.linalg.norm((np.array(n['tam_chi_so_goc']) - c) * sp))
            out[n['id']] = (f"Trùng khối u (Tumor) được khoanh sẵn trong bộ NLSTSeg của IDC: Dice {dice:.2f}, tâm lệch {lech:.1f} mm, "
                            f"thể tích tham chiếu {len(S) * sp.prod():.0f} mm³").replace('.', ',')
            print(f'  đối chiếu NLSTSeg {d.name} N{n["id"]:02d}: Dice {dice:.2f}, lệch {lech:.1f} mm')
    return out


def muc(d, moc, tt=None, dc=None, dc_kia=None):
    k = json.load(open(d / 'hai_tang.json')); nots = []
    ngay_dd = None if tt is None else (ngay(tt['ngay_T1']) + timedelta(days=tt['tuong_lai_ngay'])).strftime('%Y%m%d')
    for n in k['nots']:
        c = None if tt is None else next((c for c in tt['cap'] if c[f'id_{moc}'] == n['id']), None)
        n.update(nguong=NG, phan_loai='ac_tinh' if n['p_tho'] >= NG['gia_tri_tho'] else 'lanh_tinh', ly_do_chua_xac_dinh=None,
                 khoa=f"{moc}-{n['id']}", bbox_chi_so=None, doi_chieu=(dc or {}).get(n['id']) or (dc_kia or {}).get(n['id']),
                 moc_kia=None if not c else f"{'T1' if moc == 'T0' else 'T0'} N{c['id_T1' if moc == 'T0' else 'id_T0']:02d}",
                 tt=None if not c else dict(ngay0=tt['ngay_T0'], ngay1=tt['ngay_T1'], dt_ngay=c['dt_ngay'], V0=c['V0_mm3'], V1=c['V1_mm3'],
                                            id_T0=c['id_T0'], id_T1=c['id_T1'], ty_le_do=c['ty_le_do'], ty_le_mo_hinh=c['ty_le_mo_hinh'],
                                            tang_ro_mo_hinh=c['tang_ro_mo_hinh'], vdt_ngay_mo_hinh=c['vdt_ngay_mo_hinh'], vdt_ngay_do=c['vdt_ngay_do'],
                                            ngay_du_doan=ngay_dd, V_du_doan=c['V_du_doan_1nam_mm3'], D_du_doan=c['D_du_doan_1nam_mm']))
        n.pop('tam_lv', None)
        nots.append(n)
    print(f"{moc} {k['ngay']} BN {k['patient']}: {len(nots)} nốt, loại {len(k.get('da_loai', []))} vùng")
    return dict(series=k['series'], study=k['study'], ngay=k['ngay'], moc=moc, checkpoint='dn_day_du.pt', sha256=sha,
                cach_chay='numpy CPU · đề xuất Hessian → khối 64³ 1 mm → kiểm tra ổn định', so_de_xuat=k['so_de_xuat'],
                so_mo_hinh_khoanh=k['so_mo_hinh_khoanh'], thoi_gian_s=k['thoi_gian_s'],
                tong_quan=dict(tong=len(nots), ac=sum(x['phan_loai'] == 'ac_tinh' for x in nots), lanh=sum(x['phan_loai'] == 'lanh_tinh' for x in nots),
                               chua_xac_dinh=0, phan_doan_thanh_cong=sum(x['so_voxel_goc'] > 0 for x in nots)),
                nots=nots, da_loai=k.get('da_loai', []), ghi_chu=GHI_CHU + ([
                    f"Hai lần chụp được căn bằng tịnh tiến trọng tâm phổi; nốt ghép nếu tâm cách nhau ≤ {tt['nguong_ghep_mm']:.0f} mm. Thể tích tương lai = "
                    'thể tích lần chụp cuối × tốc độ tăng do nhánh tien_trien() ước từ cặp ảnh, kéo dài 365 ngày (giả định tăng theo hàm mũ).'] if tt else [
                    'Chỉ có một lần chụp nên chưa dự đoán được thể tích tương lai (nhánh tiến triển cần hai lần chụp).']))


if __name__ == '__main__':
    out, a = [], sys.argv[1:]
    while a:
        if a[0] == 'cap':
            d0, d1 = Path(a[1]), Path(a[2]); a = a[3:]
            tt = json.load(open(d1 / 'tien_trien.json'))
            dc1 = doi_chieu_nlstseg(d1)
            dc0 = {c['id_T0']: f"Cùng tổn thương với T1 N{c['id_T1']:02d} — khối u được khoanh trong NLSTSeg ở lần chụp sau"
                   for c in tt['cap'] if c['id_T1'] in dc1}
            out += [muc(d0, 'T0', tt, dc0), muc(d1, 'T1', tt, dc1)]
        elif a[0] == 'don':
            out.append(muc(Path(a[1]), 'T0')); a = a[2:]
        else:
            raise SystemExit(f'không hiểu tham số {a[0]}')
    json.dump(out, open('/home/claude/lung-cancer-ai/frontend/src/ket_qua_nhung.json', 'w'), ensure_ascii=False)
    print('ghi', len(out), 'lần chụp')
