"""Lập bản ghi bảng benh_nhan từ các thư mục đã đóng gói + bản đồ URL asset:
  python ban_ghi_csdl.py <thu_muc_csdl> <assets.json> <ma> <nhom> <nhan_bn> <nguon> <mo_ta> → in JSON bản ghi."""
import json, os, sys
goc, amap, ma, nhom, nhan_bn, nguon, mo_ta = sys.argv[1:8]
A = json.load(open(amap))
lan = []
for moc in sorted(os.listdir(os.path.join(goc, ma))):
    d = os.path.join(goc, ma, moc)
    ml = json.load(open(os.path.join(d, 'muc_luc.json'))); kq = json.load(open(os.path.join(d, 'ket_qua.json'))); hh = ml['hinh_hoc']
    pl = [n.get('phan_loai') for n in kq['nots']]
    tc = kq.get('tham_chieu')
    lan.append({'moc': moc, 'ngay': hh.get('ngay', ''), 'series': hh['series'], 'dims': hh['dims'], 'spacing': hh['spacing'],
                'origin': hh['origin'], 'direction': hh['direction'],
                'anh': [{'url': A[f'{ma}/{moc}/{a["ten"]}'], 'lat_dau': a['lat_dau'], 'so_lat': a['so_lat'], 'bytes': a['bytes']} for a in ml['anh']],
                'ket_qua_url': A[f'{ma}/{moc}/ket_qua.json'], 'so_not': len(pl), 'so_ac': pl.count('ac_tinh'), 'so_lanh': pl.count('lanh_tinh'),
                'so_loai': len(kq.get('da_loai', [])),
                'tham_chieu': None if not tc else {'tong': len(tc), 'ac': sum(t['nhan'] == 'ac' for t in tc), 'lanh': sum(t['nhan'] == 'lanh' for t in tc),
                                                   'khac': sum(t['nhan'] not in ('ac', 'lanh') for t in tc), 'tim_thay': sum(bool(t.get('not_id')) for t in tc)}})
print(json.dumps({'ma': ma, 'ten': f'BN {ma}', 'nguon': nguon, 'nhom': nhom, 'nhan_bn': nhan_bn, 'mo_ta': mo_ta, 'lan_chup': lan}, ensure_ascii=False))
