"""Kết quả của MỘT bệnh nhân tập test GD1 cho CSDL của trang:
  python gd1_ket_qua.py <thu_muc_ca> <pid> <mau_nhanh_a.parquet> <ket_qua.json ra>
- nốt mô hình: như nhung_ca.muc() (đã chạy chay_hai_tang.py + loc_on_dinh.py), vị trí ghi theo phổi phải/trái + vùng trên/giữa/dưới
  (GD1 chỉ có mặt nạ phổi, không chia thùy);
- tham_chieu: từng nốt bác sĩ khoanh trong agree_u8.raw (thành phần liên thông), nhãn ác/lành lấy từ bảng nhãn của bạn
  (khớp theo đường kính tương đương, như trong bảng); mô hình "tìm thấy" nếu một nốt giữ lại chạm vào vùng khoanh.
Nhãn chỉ dùng để ĐỐI CHIẾU, không đưa vào mô hình và không đổi kết quả mô hình."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, '/home/claude/tools')
import nhung_ca
from doc_parquet import doc

d, pid, pq, ra = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
hh = json.load(open(d / 'hinh_hoc.json')); nx, ny, nz = hh['dims']; sp = np.array(hh['spacing'], float); o = np.array(hh['origin'], float)
assert hh['direction'] == [1, 0, 0, 0, 1, 0, 0, 0, 1]
phoi = np.fromfile(d / 'thuy_u8.raw', np.uint8).reshape(nz, ny, nx) > 0
agr = np.fromfile(d / 'agree_u8.raw', np.uint8).reshape(nz, ny, nx)
the_gioi = lambda ijk: (o + np.asarray(ijk, float) * sp)                  # (i, j, k) → LPS mm

# ---- vị trí: phổi phải/trái (LPS: x tăng về bên TRÁI bệnh nhân) + vùng trên/giữa/dưới theo chiều cao của phổi bên đó
zz, yy, xx = np.nonzero(phoi)
x_giua = o[0] + sp[0] * 0.5 * (np.percentile(xx, 1) + np.percentile(xx, 99))
def vi_tri(p):
    trai = p[0] > x_giua
    m = (o[0] + xx * sp[0] > x_giua) if trai else (o[0] + xx * sp[0] <= x_giua)
    z = o[2] + zz[m] * sp[2]; lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    f = (p[2] - lo) / max(hi - lo, 1e-6)
    vung = 'vùng trên' if f > 2 / 3 else 'vùng giữa' if f > 1 / 3 else 'vùng dưới'
    return ('Phổi trái' if trai else 'Phổi phải'), f"{'Phổi trái' if trai else 'Phổi phải'} · {vung}"

kq = nhung_ca.muc(d, 'T0')
kq['ghi_chu'] = [g for g in kq['ghi_chu'] if 'TotalSegmentator' not in g] + [
    'Ảnh: CT đã xử lý của GD1 (tập TEST, chưa dùng để huấn luyện), mặt nạ phổi đi kèm dữ liệu. GD1 không chia thùy nên vị trí ghi theo '
    'phổi phải/trái và vùng trên/giữa/dưới.',
    'Nhãn bác sĩ (khung "Nhãn tập test") chỉ dùng để đối chiếu sau khi mô hình chạy xong; không đưa vào mô hình.']
for n in kq['nots']:
    ben, n['thuy'] = vi_tri(np.array(n['tam_lps'])); n['phoi'] = ben.split()[-1].capitalize()
for x in kq['da_loai']:
    x['thuy'] = None

# ---- tham chiếu từ agree_u8 + bảng nhãn
T = doc(pq)
hang = [dict(dk=float(T['duong_kinh_mm'][i]), nhan=T['nhan'][i], so_bs=T['so_bs_max'][i])
        for i in range(len(T['pid'])) if str(T['pid'][i]) == pid and T['loai'][i] == 'duong']
lab, nc = ndimage.label(agr > 0, np.ones((3, 3, 3)))
vg = {}                                                                    # voxel nhãn → id nốt mô hình chạm vào
for n in kq['nots']:
    v = np.asarray(n['voxel_goc'], np.int64); l = lab.reshape(-1)[v]
    for c in np.unique(l[l > 0]): vg.setdefault(int(c), []).append(n['id'])
tc, dung = [], set()
sl = ndimage.find_objects(lab)
for c in range(1, nc + 1):
    m = lab[sl[c - 1]] == c; idx = np.argwhere(m) + [s.start for s in sl[c - 1]]          # (k, j, i)
    dk = float((6 * len(idx) * sp.prod() / np.pi) ** (1 / 3))
    so_bs = int(agr[sl[c - 1]][m].max())
    ung = [i for i, h in enumerate(hang) if i not in dung and abs(h['dk'] - dk) <= 0.02]
    ung.sort(key=lambda i: (abs(hang[i]['dk'] - dk), abs((hang[i]['so_bs'] or 0) - so_bs)))
    nhan = 'khong_xd'
    if ung: dung.add(ung[0]); nhan = hang[ung[0]]['nhan']
    tam = the_gioi(idx.mean(0)[::-1])
    ids = vg.get(c, [])
    kc = None
    if not ids and kq['nots']:                                              # không chạm: khoảng cách tới nốt mô hình gần nhất
        kc = float(min(np.linalg.norm(np.array(n['tam_lps']) - tam) for n in kq['nots']))
    tc.append(dict(id=0, nhan=nhan, so_bs=so_bs, duong_kinh_mm=round(dk, 2), tam_lps=[round(float(x), 2) for x in tam],
                   vi_tri=vi_tri(tam)[1], not_id=ids[0] if ids else None, kc_mm=None if kc is None else round(kc, 1)))
tc.sort(key=lambda t: -t['duong_kinh_mm'])
for i, t in enumerate(tc, 1): t['id'] = i
for n in kq['nots']:                                                        # đối chiếu ngắn trên thẻ nốt
    t = next((t for t in tc if t['not_id'] == n['id']), None)
    if t:
        ten = {'ac': 'ÁC TÍNH', 'lanh': 'LÀNH TÍNH'}.get(t['nhan'], 'chưa có hồ sơ giải phẫu bệnh')
        n['doi_chieu'] = (f"Trùng nốt R{t['id']} bác sĩ khoanh trong nhãn tập test ({t['so_bs']} bác sĩ, Ø {t['duong_kinh_mm']:.1f} mm) — "
                          f"nhãn: {ten}").replace('.', ',')
        n['the_dc'] = f"khớp R{t['id']} · {ten.lower() if t['nhan'] in ('ac', 'lanh') else 'chưa có GPB'}"; n['dc_khop'] = True
    else:
        n['doi_chieu'] = 'Không trùng nốt nào bác sĩ khoanh trong nhãn tập test (có thể là phát hiện sai, hoặc nốt bác sĩ không khoanh).'
        n['the_dc'] = 'ngoài nhãn'; n['dc_khop'] = False
kq['tham_chieu'] = tc
json.dump(kq, open(ra, 'w'), ensure_ascii=False, separators=(',', ':'))
print(pid, f"{len(kq['nots'])} nốt mô hình · {len(tc)} nốt nhãn ({sum(t['nhan'] == 'ac' for t in tc)} ác, {sum(t['nhan'] == 'lanh' for t in tc)} lành)"
      f" · tìm thấy {sum(t['not_id'] is not None for t in tc)}/{len(tc)} · ≥6 mm {sum(t['not_id'] is not None for t in tc if t['duong_kinh_mm'] >= 6)}/{sum(t['duong_kinh_mm'] >= 6 for t in tc)}")
