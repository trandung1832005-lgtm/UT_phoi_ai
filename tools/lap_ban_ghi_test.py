"""Lập bản ghi bảng benh_nhan cho các bệnh nhân TẬP TEST đã đóng gói:
  python lap_ban_ghi_test.py <thu_muc_csdl> <assets.json> <luna25_iso64.parquet> pid1 pid2 ... > ban_ghi.json
Mỗi bệnh nhân: <thu_muc_csdl>/<pid>/<moc>/{muc_luc.json, ket_qua.json, anh_XX.png}; assets.json ánh xạ '<pid>/<moc>/<tệp>' → URL."""
import json, os, sys
sys.path.insert(0, '/home/claude/tools')
from doc_parquet import doc

goc, amap, pq, pids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
A = json.load(open(amap)); L = doc(pq)
out = []
for pid in pids:
    rows = [i for i in range(len(L['pid'])) if str(L['pid'][i]) == pid]
    tuoi = max((L['l25_Age_at_StudyDate'][i] for i in rows), default=None); gioi = L['l25_Gender'][rows[0]] if rows else None
    lan, tat_ca = [], []
    for moc in sorted(os.listdir(os.path.join(goc, pid)), key=lambda m: (m[0] != 'T', m)):
        d = os.path.join(goc, pid, moc)
        ml = json.load(open(os.path.join(d, 'muc_luc.json'))); kq = json.load(open(os.path.join(d, 'ket_qua.json'))); hh = ml['hinh_hoc']
        pl = [n.get('phan_loai') for n in kq['nots']]; tt = kq.get('tap_test') or []
        tat_ca += tt
        if tt: tat_ca[-len(tt):] = [dict(t, tu_khoi=bool(kq.get("chi_khoi"))) for t in tt]
        tren = [t for t in tt if t['tren_anh']]
        lan.append({'moc': moc, 'ngay': hh.get('ngay', ''), 'series': hh['series'], 'dims': hh['dims'], 'spacing': hh['spacing'],
                    'origin': hh['origin'], 'direction': hh['direction'],
                    'anh': [{'url': A[f'{pid}/{moc}/{a["ten"]}'], 'lat_dau': a['lat_dau'], 'so_lat': a['so_lat'], 'bytes': a['bytes']} for a in ml['anh']],
                    'ket_qua_url': A[f'{pid}/{moc}/ket_qua.json'],
                    'khoa_not': (tt[0]['nodule'] + tt[0]['ngay']) if kq.get('chi_khoi') and tt else None, 'so_not': len(pl), 'so_ac': pl.count('ac_tinh'), 'so_lanh': pl.count('lanh_tinh'),
                    'so_loai': len(kq.get('da_loai', [])), 'chi_khoi': bool(kq.get('chi_khoi')),
                    'nhan_moc': (f"{'ác' if tt[0]['y'] else 'lành'} · p {tt[0]['p'] * 100:.1f}% · {'đúng' if tt[0]['dung'] else 'SAI'}".replace('.', ',')
                                 if kq.get('chi_khoi') and tt else None),
                    'tap_test': {'tong': len(tt), 'ac': sum(t['y'] for t in tt), 'lanh': sum(1 - t['y'] for t in tt), 'dung': sum(t['dung'] for t in tt),
                                 'tren_anh': len(tren), 'tim_thay': sum(t.get('not_id') is not None for t in tren),
                                 'khoanh': sum(t.get('not_id') is not None or bool(t.get('bi_loai')) for t in tren)}})
    chi_khoi = all(l['chi_khoi'] for l in lan)
    # một nốt có thể xuất hiện ở CT đầy đủ (dòng mờ) và ở khối K — chỉ đếm một lần, ưu tiên bản có ảnh
    gom = {}
    for t in tat_ca:
        k = (t['nodule'], t['ngay'])
        if k not in gom or (t['tren_anh'] and not gom[k]['tren_anh']): gom[k] = t
    tat_ca = list(gom.values())
    tren = [t for t in tat_ca if t['tren_anh'] and not t.get('tu_khoi')]
    co_ac = any(t['y'] for t in tat_ca)
    co_khoi = any(l['chi_khoi'] for l in lan)
    out.append({'ma': pid, 'ten': f'BN {pid}', 'nguon': 'Tập test · LUNA25/NLST' + (' · khối 64 mm' if chi_khoi else ' · CT đầy đủ' + (' + khối 64 mm' if co_khoi else '')),
                'nhom': 'test', 'nhan_bn': 'co_ac' if co_ac else 'chi_lanh', 'tuoi': tuoi, 'gioi': gioi,
                'mo_ta': ('Không có CT đầy đủ trên Drive; hiện khối 64 mm quanh từng nốt mà ô 10 đã chấm.' if chi_khoi else
                          'CT đầy đủ từ processed/gd1 (một lần chụp); nốt của tập test ở lần chụp khác vẫn được liệt kê.'),
                'test': {'tong': len(tat_ca), 'ac': sum(t['y'] for t in tat_ca), 'lanh': sum(1 - t['y'] for t in tat_ca),
                         'dung': sum(t['dung'] for t in tat_ca), 'tren_anh': len(tren), 'tim_thay': sum(t.get('not_id') is not None for t in tren),
                         'khoanh': sum(t.get('not_id') is not None or bool(t.get('bi_loai')) for t in tren),
                         'chi_khoi': chi_khoi},
                'lan_chup': lan})
print(json.dumps(out, ensure_ascii=False))
