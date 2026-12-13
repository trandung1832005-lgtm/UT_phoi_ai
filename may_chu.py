"""LungScan AI — chạy trên máy: trang web + mô hình (numpy, CPU), chỉ cần Python + numpy + scipy.
  python may_chu.py [--cong 8765] [--khong-mo-trinh-duyet]
Mở http://localhost:8765 . Mô hình: models/dn_day_du.pt (hoặc biến CHECKPOINT, hoặc ../dn_day_du.pt)."""
import hashlib, http.server, json, os, queue, re, shutil, struct, subprocess, sys, threading, time, traceback, urllib.request, uuid, webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

GOC = Path(__file__).resolve().parent
TOOLS = GOC / 'tools'
sys.path.insert(0, str(TOOLS))
from dcm_mini import doc as doc_dcm  # noqa: E402

WEB = GOC / 'web' / 'index.html'
DL = GOC / 'du_lieu'; CSDL = DL / 'csdl'; BG = DL / 'ban_ghi'; CA = DL / 'ca'; TAI = DL / 'tai_len'
for p in (CSDL, BG, CA, TAI): p.mkdir(parents=True, exist_ok=True)
CK = next((str(p) for p in [os.environ.get('CHECKPOINT'), GOC / 'models' / 'dn_day_du.pt', GOC.parent / 'dn_day_du.pt'] if p and Path(p).is_file()), None)
PY = sys.executable
MOI_TRUONG = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', CHECKPOINT=CK or '')
# Chạy song song nhiều lần chụp: mỗi lần chụp một tiến trình, chia đều số nhân CPU (mỗi việc ≥ 2 luồng, tối đa 3 việc cùng lúc)
SO_CPU = os.cpu_count() or 2
SONG_SONG = int(os.environ.get('LUNGSCAN_SONG_SONG') or max(1, min(3, SO_CPU // 2)))
LUONG = str(max(1, SO_CPU // SONG_SONG))


def moi_truong(**them):
    return dict(MOI_TRUONG, OMP_NUM_THREADS=LUONG, OPENBLAS_NUM_THREADS=LUONG, MKL_NUM_THREADS=LUONG, LUNGSCAN_LUONG=LUONG, **them)

TANG_TOC = dict(trang_thai='dang_kiem')   # PyTorch có cho cùng kết quả với numpy trên máy này không
KIEM_XONG = threading.Event()
VIEC: dict = {}                      # id → trạng thái
TAI_DO: dict = {}                    # id → lượt tải lên đang dở (gửi từng phần ≤ 100 MB vì Cloudflare giới hạn mỗi yêu cầu)
LINK = {}                            # link chia sẻ công khai (Cloudflare Tunnel) nếu chạy với --chia-se
GH_YEU_CAU = 120 << 20; GH_TEP = 3000; GH_VIEC = 1500 << 20; GH_HANG = 20
HANG: "queue.Queue[str]" = queue.Queue()
KHOA = threading.Lock()              # một bệnh nhân được dựng lại tại một thời điểm


NHAT_KY = DL / 'nhat_ky.txt'


def log(s):
    dong = f"{datetime.now():%Y-%m-%d %H:%M:%S} {s}"
    print(dong, flush=True)
    try:
        with open(NHAT_KY, 'a', encoding='utf-8') as f: f.write(dong + '\n')
    except OSError: pass


def an_toan(s):
    return re.sub(r'[^0-9A-Za-z._-]', '_', s or '')[:80] or 'khong_ro'


# ------------------------------------------------------------------ chạy các bước mô hình
def chay(viec, buoc, lenh, log_file, pham_vi):
    """Chạy một bước (tiến trình con), cập nhật tiến độ từ dòng 'TIEN_DO i/n'."""
    a, b = pham_vi
    viec.update(buoc=buoc, phan_tram=a)
    with open(log_file, 'w', encoding='utf-8') as f:
        p = subprocess.Popen([PY, *map(str, lenh)], cwd=str(GOC), env=moi_truong(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace')
        for dong in p.stdout:
            f.write(dong); f.flush()
            m = re.match(r'TIEN_DO (\d+)/(\d+)', dong)
            if m and int(m.group(2)):
                viec['phan_tram'] = round(a + (b - a) * int(m.group(1)) / int(m.group(2)), 1)
            elif dong.strip():
                viec['dong_cuoi'] = dong.strip()[:200]
        p.wait()
    if p.returncode:
        duoi = open(log_file, encoding='utf-8', errors='replace').read()[-1500:]
        raise RuntimeError(f'{buoc} lỗi (mã {p.returncode}):\n{duoi}')
    viec['phan_tram'] = b


def tom_tat_ca(d):
    hh = json.load(open(d / 'hinh_hoc.json', encoding='utf-8'))
    return dict(d=d, ngay=hh.get('ngay') or '', series=hh['series'], hh=hh)


def chu_ca(d):
    f = d / 'chu.json'
    return json.load(open(f, encoding='utf-8')) if f.is_file() else ['may']


def dung_lai_benh_nhan(pid, chu, viec):
    """Sau khi thêm/đổi một lần chụp: tiến triển giữa các lần chụp, kết quả cho trang, đóng gói, bản ghi.
    Mỗi người dùng (chu) chỉ thấy bệnh nhân của mình; 'may' = người dùng ngay trên máy chủ."""
    ma = 'may_' + an_toan(pid) if chu == 'may' else 'k_' + hashlib.sha1(f'{chu}|{pid}'.encode()).hexdigest()[:16]
    cas = sorted([tom_tat_ca(d) for d in CA.iterdir() if (d / 'hai_tang.json').is_file() and chu in chu_ca(d)
                  and json.load(open(d / 'hinh_hoc.json', encoding='utf-8')).get('patient') == pid], key=lambda c: (c['ngay'], c['series']))
    # cặp tiến triển: mỗi lần chụp ghép với lần chụp NGÀY TRƯỚC gần nhất
    truoc = {}
    for i, c in enumerate(cas):
        ts = [j for j in range(i) if cas[j]['ngay'] and c['ngay'] and cas[j]['ngay'] < c['ngay']]
        if ts: truoc[i] = ts[-1]
    for i, j in truoc.items():
        d0, d1 = cas[j]['d'], cas[i]['d']
        tj = d1 / 'tien_trien.json'
        if not tj.is_file() or json.load(open(tj, encoding='utf-8')).get('series_T0') != cas[j]['series']:
            chay(viec, f'Tiến triển {cas[j]["ngay"]} → {cas[i]["ngay"]}', [TOOLS / 'tien_trien_ca.py', d0, d1, CK], d1 / 'tien_trien.log', (91, 94))
            t = json.load(open(tj, encoding='utf-8')); t['series_T0'] = cas[j]['series']; json.dump(t, open(tj, 'w', encoding='utf-8'), ensure_ascii=False)
    sau = {j: i for i, j in truoc.items()}
    shutil.rmtree(CSDL / ma, ignore_errors=True)
    lan = []
    for k, c in enumerate(cas):
        d = c['d']; moc = f'T{k}'
        env = moi_truong(MOC_HIEN=moc)
        if k in truoc: env.update(MOC='T1', TT=str(d / 'tien_trien.json'))
        elif k in sau: env.update(MOC='T0', TT=str(cas[sau[k]]['d'] / 'tien_trien.json'))
        viec.update(buoc=f'Ghi kết quả lần chụp {moc}', phan_tram=95)
        r = subprocess.run([PY, str(TOOLS / 'ket_qua_moi.py'), str(d), str(d / 'ket_qua_web.json')], cwd=str(GOC), env=env, capture_output=True,
                           text=True, encoding='utf-8', errors='replace')
        if r.returncode: raise RuntimeError('ket_qua_moi lỗi:\n' + r.stdout[-800:] + r.stderr[-1500:])
        ra = CSDL / ma / moc
        r = subprocess.run([PY, str(TOOLS / 'dong_goi_csdl.py'), str(d), str(d / 'ket_qua_web.json'), str(ra)], cwd=str(GOC), env=moi_truong(),
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        if r.returncode: raise RuntimeError('dong_goi lỗi:\n' + r.stdout[-800:] + r.stderr[-1500:])
        ml = json.load(open(ra / 'muc_luc.json', encoding='utf-8')); kq = json.load(open(ra / 'ket_qua.json', encoding='utf-8')); hh = ml['hinh_hoc']
        pl = [n.get('phan_loai') for n in kq['nots']]
        goc_url = f'/du_lieu/csdl/{ma}/{moc}/'
        lan.append(dict(moc=moc, ngay=hh.get('ngay', ''), series=hh['series'], dims=hh['dims'], spacing=hh['spacing'], origin=hh['origin'],
                        direction=hh['direction'], anh=[dict(url=goc_url + a['ten'], lat_dau=a['lat_dau'], so_lat=a['so_lat'], bytes=a['bytes']) for a in ml['anh']],
                        ket_qua_url=goc_url + 'ket_qua.json', khoa_not=None, so_not=len(pl), so_ac=pl.count('ac_tinh'), so_lanh=pl.count('lanh_tinh'),
                        so_loai=len(kq.get('da_loai', [])), chi_khoi=False, nhan_moc=None))
    hh = cas[-1]['hh']
    tuoi = re.match(r'0*(\d+)Y', hh.get('tuoi') or '')
    bg = dict(ma=ma, chu=chu, ten=f'BN {pid}', nguon='Phân tích trên máy chủ', nhom='moi', nhan_bn='co_ac' if lan[-1]['so_ac'] else 'chi_lanh',
              tuoi=int(tuoi.group(1)) if tuoi else None, gioi=hh.get('gioi'), mo_ta=f'{len(lan)} lần chụp, mô hình chạy trên máy chủ.',
              lan_chup=lan, cap_nhat=datetime.now().isoformat(timespec='seconds'))
    json.dump(bg, open(BG / f'{ma}.json', 'w', encoding='utf-8'), ensure_ascii=False)
    return ma, len(lan) - 1 if lan else 0


def xu_ly(vid):
    viec = VIEC[vid]; tai = TAI / vid
    try:
        viec.update(trang_thai='dang_chay', bat_dau=time.time())
        hs = [doc_dcm(p) for p in sorted((tai / 'dicom').iterdir())[:1]]
        h = hs[0]
        pid = (h.get('PatientID') or '').strip() or ('BN-' + (h.get('StudyInstanceUID') or vid)[-10:])
        series = h.get('SeriesInstanceUID') or vid
        d = CA / an_toan(series)
        viec.update(patient=pid, ngay=h.get('StudyDate')); chu = viec.get('chu', 'may')
        if not (d / 'hinh_hoc.json').is_file():
            chay(viec, 'Đọc DICOM', [TOOLS / 'dicom_sang_ca.py', tai / 'dicom', pid, d], tai / 'doc_dicom.log', (0, 4))
            hh = json.load(open(d / 'hinh_hoc.json', encoding='utf-8')); hh['patient'] = pid
            json.dump(hh, open(d / 'hinh_hoc.json', 'w', encoding='utf-8'), ensure_ascii=False)
        ds_chu = chu_ca(d) if (d / 'chu.json').is_file() else []
        if chu not in ds_chu: json.dump(ds_chu + [chu], open(d / 'chu.json', 'w', encoding='utf-8'))
        if not (d / 'anh_lv.npy').is_file():
            chay(viec, 'Tiền xử lý (lưới làm việc)', [TOOLS / 'chay_ca.py', d, '-'], d / 'tien_xu_ly.log', (4, 12))
        if not (d / 'hai_tang_tho.json').is_file():
            chay(viec, 'Mô hình dò & phân loại nốt', [TOOLS / 'chay_hai_tang.py', d, CK], d / 'hai_tang.log', (12, 60))
        if not (d / 'hai_tang.json').is_file():
            chay(viec, 'Lọc mạch máu (kiểm tra ổn định)', [TOOLS / 'loc_on_dinh.py', d], d / 'loc_on_dinh.log', (60, 90))
        with KHOA:
            ma, i = dung_lai_benh_nhan(pid, chu, viec)
        shutil.rmtree(tai, ignore_errors=True)
        viec.update(trang_thai='xong', phan_tram=100, buoc='Xong', ma=ma, lan=i, ket_thuc=time.time())
        log(f'XONG {vid}: BN {pid} → {ma}')
    except Exception as e:
        log(f'LỖI việc {vid}:\n' + traceback.format_exc())
        viec.update(trang_thai='loi', loi=str(e)[-2000:], ket_thuc=time.time())


def kiem_tang_toc():
    """Có PyTorch: chạy tools/kiem_torch.py một lần (so một lần forward torch ↔ numpy). Trùng → bật LUNGSCAN_TORCH cho các bước."""
    try:
        r = subprocess.run([PY, '-c', 'import torch; print(torch.__version__)'], capture_output=True, text=True, env=MOI_TRUONG)
        if r.returncode:
            TANG_TOC.update(trang_thai='khong_co_torch'); return
        ban = r.stdout.strip(); f = DL / 'kiem_torch.json'
        kq = json.load(open(f, encoding='utf-8')) if f.is_file() else {}
        if kq.get('torch') != ban or kq.get('ck') != CK:
            log(f'Kiểm tra tăng tốc PyTorch {ban} (so với numpy)...')
            r = subprocess.run([PY, str(TOOLS / 'kiem_torch.py'), CK], capture_output=True, text=True, env=MOI_TRUONG, encoding='utf-8', errors='replace')
            kq = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else dict(ok=False, loi=r.stderr[-500:])
            kq.update(torch=ban, ck=CK); json.dump(kq, open(f, 'w', encoding='utf-8'), ensure_ascii=False)
        if kq.get('ok'):
            MOI_TRUONG['LUNGSCAN_TORCH'] = '1'
            TANG_TOC.update(trang_thai='bat', torch=ban, giay_numpy=kq.get('giay_numpy'), giay_torch=kq.get('giay_torch'))
            log(f"Tăng tốc PyTorch: BẬT (một lần chạy mô hình {kq.get('giay_numpy')} s → {kq.get('giay_torch')} s, kết quả trùng numpy)")
        else:
            TANG_TOC.update(trang_thai='tat', ly_do=kq.get('loi') or 'kết quả lệch numpy'); log(f'Tăng tốc PyTorch: TẮT ({TANG_TOC["ly_do"]})')
    except Exception as e:
        TANG_TOC.update(trang_thai='tat', ly_do=str(e))
    finally:
        KIEM_XONG.set()


def tho():
    KIEM_XONG.wait()
    while True:
        vid = HANG.get()
        try: xu_ly(vid)
        finally: HANG.task_done()


# ------------------------------------------------------------------ HTTP
class XuLy(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *a):
        if '/api/viec/' not in self.path: log(f'{self.command} {self.path[:90]} {a[1] if len(a) > 1 else ""}')

    def tu_xa(self):
        return bool(self.headers.get('Cf-Connecting-Ip') or self.headers.get('Cf-Ray'))     # đi qua Cloudflare Tunnel = người dùng từ xa

    def chu(self):
        k = re.sub(r'[^0-9a-f]', '', (self.headers.get('X-Khach') or '').lower())[:40]
        return k if (self.tu_xa() and len(k) >= 16) else ('may' if not self.tu_xa() else 'an_danh')

    def gui(self, ma, du_lieu, kieu='application/json; charset=utf-8'):
        if isinstance(du_lieu, (dict, list)): du_lieu = json.dumps(du_lieu, ensure_ascii=False).encode()
        self.send_response(ma); self.send_header('Content-Type', kieu); self.send_header('Content-Length', str(len(du_lieu)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(du_lieu)

    def gui_tep(self, p: Path):
        kieu = {'.png': 'image/png', '.json': 'application/json', '.html': 'text/html; charset=utf-8'}.get(p.suffix, 'application/octet-stream')
        n = p.stat().st_size
        self.send_response(200); self.send_header('Content-Type', kieu); self.send_header('Content-Length', str(n)); self.end_headers()
        with open(p, 'rb') as f: shutil.copyfileobj(f, self.wfile, 1 << 20)

    def do_GET(self):
        u = urlparse(self.path); duong = unquote(u.path)
        if duong in ('/', '/index.html'):
            return self.gui_tep(WEB)
        if duong.startswith('/du_lieu/csdl/'):
            p = (CSDL / duong[len('/du_lieu/csdl/'):]).resolve()
            if CSDL.resolve() in p.parents and p.is_file(): return self.gui_tep(p)
            return self.gui(404, {'loi': 'không có tệp'})
        if duong == '/api/may_chu':
            return self.gui(200, dict(ok=True, mo_hinh=bool(CK), checkpoint=Path(CK).name if CK else None, so_cpu=os.cpu_count(),
                                      dang_cho=HANG.qsize(), song_song=SONG_SONG, tang_toc=TANG_TOC,
                                      link_chia_se=None if self.tu_xa() else LINK.get('url')))
        if duong == '/api/benh_nhan':
            chu = self.chu()
            ds = [b for b in (json.load(open(p, encoding='utf-8')) for p in sorted(BG.glob('*.json')))
                  if b.get('nhom') != 'moi' or chu == 'may' or b.get('chu', 'may') == chu]
            gc = DL / 'thong_tin.json'
            return self.gui(200, dict(benh_nhan=ds, ghi_chu=json.load(open(gc, encoding='utf-8')).get('ghi_chu') if gc.is_file() else None))
        if duong.startswith('/api/viec/'):
            v = VIEC.get(duong.rsplit('/', 1)[-1])
            if not v: return self.gui(404, {'loi': 'không có việc này'})
            r = dict(v); r['giay'] = round((r.get('ket_thuc') or time.time()) - r.get('bat_dau', r['tao']))
            r['truoc_minh'] = sum(1 for x in VIEC.values() if x['trang_thai'] == 'cho' and x['tao'] < v['tao']) if v['trang_thai'] == 'cho' else 0
            return self.gui(200, r)
        return self.gui(404, {'loi': 'không có'})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != '/api/phan_tich':
            return self.gui(404, {'loi': 'không có'})
        if not CK:
            return self.gui(500, {'loi': 'Không thấy dn_day_du.pt (đặt vào thư mục models/ hoặc thư mục cha).'})
        q = dict(x.split('=', 1) for x in u.query.split('&') if '=' in x)
        n = int(self.headers.get('Content-Length') or 0)
        if n > GH_YEU_CAU:
            return self.gui(413, {'loi': 'Mỗi lần gửi tối đa 120 MB.'})
        vid = re.sub(r'[^0-9a-f]', '', q.get('viec', ''))[:12]
        if vid:
            td = TAI_DO.get(vid)
            if not td or td['chu'] != self.chu(): return self.gui(404, {'loi': 'Lượt tải lên không còn — hãy bấm Phân tích lại.'})
        else:
            if HANG.qsize() >= GH_HANG: return self.gui(503, {'loi': 'Máy chủ đang bận (nhiều lần chụp đang chờ) — thử lại sau ít phút.'})
            vid = uuid.uuid4().hex[:12]; td = TAI_DO[vid] = dict(chu=self.chu(), so=0, byte=0, tao=time.time())
            (TAI / vid / 'dicom').mkdir(parents=True)
        thu_muc = TAI / vid / 'dicom'

        def doc(k):
            b = bytearray()
            while len(b) < k:
                x = self.rfile.read(min(k - len(b), 1 << 20))
                if not x: raise IOError('kết nối bị ngắt khi đang tải lên')
                b += x
            return bytes(b)
        try:
            so = struct.unpack('<I', doc(4))[0]
            for _ in range(so):
                lt = struct.unpack('<I', doc(4))[0]; doc(lt)
                kt = struct.unpack('<I', doc(4))[0]
                td['so'] += 1; td['byte'] += kt
                if td['so'] > GH_TEP or td['byte'] > GH_VIEC: raise IOError('series quá lớn (tối đa 3000 lát, 1,5 GB)')
                with open(thu_muc / f"{td['so']:05d}.dcm", 'wb') as f:
                    con_lai = kt
                    while con_lai:
                        x = doc(min(con_lai, 1 << 20)); f.write(x); con_lai -= len(x)
        except Exception as e:
            shutil.rmtree(TAI / vid, ignore_errors=True); TAI_DO.pop(vid, None)
            return self.gui(400, {'loi': f'Tải lên không thành công: {e}'})
        if q.get('xong') != '1':
            return self.gui(200, {'viec': vid, 'da_nhan': td['so']})
        TAI_DO.pop(vid, None)
        VIEC[vid] = dict(id=vid, trang_thai='cho', buoc='Đang chờ', phan_tram=0, so_tep=td['so'], tao=time.time(), chu=td['chu'])
        HANG.put(vid)
        log(f"nhận {td['so']} tệp DICOM ({td['byte'] / 2**20:.0f} MB) → việc {vid}" + (' [từ xa]' if self.tu_xa() else ''))
        return self.gui(200, {'viec': vid})


def mo_duong_ham(cong):
    """--chia-se: mở Cloudflare Quick Tunnel tới máy chủ này → link https://….trycloudflare.com cho mọi người."""
    exe = shutil.which('cloudflared') or str(GOC / ('cloudflared.exe' if os.name == 'nt' else 'cloudflared'))
    if not Path(exe).is_file():
        url = ('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' if os.name == 'nt'
               else 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64')
        log('Đang tải cloudflared (khoảng 20–40 MB, chỉ lần đầu)...')
        try:
            urllib.request.urlretrieve(url, exe + '.tmp'); os.replace(exe + '.tmp', exe)
            if os.name != 'nt': os.chmod(exe, 0o755)
        except Exception as e:
            log(f'KHÔNG tải được cloudflared: {e}'); return
    while True:
        p = subprocess.Popen([exe, 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{cong}'], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for dong in p.stdout:
            m = re.search(r'https://[-a-z0-9]+\.trycloudflare\.com', dong)
            if m and LINK.get('url') != m.group(0):
                LINK['url'] = m.group(0)
                (GOC / 'LINK_CHIA_SE.txt').write_text(LINK['url'] + '\n', encoding='utf-8')
                log('=' * 70); log(f'LINK CHIA SẺ CHO MỌI NGƯỜI:  {LINK["url"]}'); log('(đã ghi vào LINK_CHIA_SE.txt — link đổi mỗi lần bật lại)'); log('=' * 70)
        p.wait(); LINK.pop('url', None)
        log('Đường hầm Cloudflare bị ngắt — mở lại sau 10 giây...'); time.sleep(10)


def main():
    cong = int(sys.argv[sys.argv.index('--cong') + 1]) if '--cong' in sys.argv else 8765
    threading.Thread(target=kiem_tang_toc, daemon=True).start() if CK else KIEM_XONG.set()
    for _ in range(SONG_SONG):
        threading.Thread(target=tho, daemon=True).start()
    sv = http.server.ThreadingHTTPServer(('127.0.0.1', cong), XuLy)
    url = f'http://127.0.0.1:{cong}'
    log(f'LungScan AI đang chạy: {url}   (mô hình: {CK or "CHƯA CÓ dn_day_du.pt"})')
    log('Giữ cửa sổ này mở trong lúc dùng trang. Đóng cửa sổ = tắt web.')
    log(f'Máy có {SO_CPU} luồng CPU → chạy song song tối đa {SONG_SONG} lần chụp, mỗi lần {LUONG} luồng.')
    if '--chia-se' in sys.argv:
        threading.Thread(target=mo_duong_ham, args=(cong,), daemon=True).start()
    if '--khong-mo-trinh-duyet' not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        sv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
