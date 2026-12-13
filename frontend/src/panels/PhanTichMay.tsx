/**
 * Chức năng 2 khi trang chạy từ máy chủ trên máy (may_chu.py): gửi series CT của bệnh nhân mới cho mô hình,
 * theo dõi tiến độ, xong thì mở kết quả như một bệnh nhân trong CSDL.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { fmtNgay } from './Charts';
import type { SeriesInfo, StudyInfo } from '../dicom/series';
import { khach } from './CSDL';

export type Viec = { uid: string; ten: string; vid?: string; trang_thai: 'tai_len' | 'cho' | 'dang_chay' | 'xong' | 'loi';
  buoc?: string; phan_tram?: number; giay?: number; loi?: string; ma?: string; lan?: number; truoc_minh?: number; dong_cuoi?: string };

/** Gói các tệp DICOM thành một khối nhị phân: [số tệp][(độ dài tên, tên, kích thước, dữ liệu)…] — máy chủ đọc lần lượt. */
function goi(files: SeriesInfo['files']): Blob {
  const parts: BlobPart[] = [];
  const u32 = (n: number) => { const b = new ArrayBuffer(4); new DataView(b).setUint32(0, n, true); return b; };
  parts.push(u32(files.length));
  const enc = new TextEncoder();
  for (const f of files) { const t = enc.encode(f.ten.slice(-200)); parts.push(u32(t.length), t, u32(f.file.size), f.file); }
  return new Blob(parts, { type: 'application/octet-stream' });
}

/** Chia series thành các phần ≤ 40 MB (qua Cloudflare mỗi yêu cầu tối đa 100 MB). */
function chiaPhan(files: SeriesInfo['files'], gioiHan = 40 * 2 ** 20) {
  const out: SeriesInfo['files'][] = []; let cur: SeriesInfo['files'] = [], n = 0;
  for (const f of files) { if (cur.length && n + f.file.size > gioiHan) { out.push(cur); cur = []; n = 0; } cur.push(f); n += f.file.size; }
  if (cur.length) out.push(cur);
  return out;
}

export function usePhanTich(onXong: (ma: string, lan: number) => void) {
  const [ds, setDs] = useState<Viec[]>([]);
  const ref = useRef(onXong); ref.current = onXong;
  const capNhat = (uid: string, v: Partial<Viec>) => setDs(d => d.map(x => (x.uid === uid ? { ...x, ...v } : x)));

  const gui = useCallback(async (se: SeriesInfo, ten: string) => {
    setDs(d => [...d.filter(x => x.uid !== se.uid), { uid: se.uid, ten, trang_thai: 'tai_len', buoc: `Gửi ${se.files.length} lát cho máy chủ…` }]);
    try {
      const phan = chiaPhan(se.files), tong = se.files.reduce((a, f) => a + f.file.size, 0);
      let vid = '', da = 0;
      for (let i = 0; i < phan.length; i++) {
        const xong = i === phan.length - 1;
        const r = await fetch(`/api/phan_tich?xong=${xong ? 1 : 0}${vid ? `&viec=${vid}` : ''}`, { method: 'POST', body: goi(phan[i]), headers: { 'X-Khach': khach() } });
        const j = await r.json().catch(() => ({ loi: `HTTP ${r.status}` }));
        if (!r.ok) throw new Error(j.loi ?? `HTTP ${r.status}`);
        vid = j.viec; da += phan[i].reduce((a, f) => a + f.file.size, 0);
        capNhat(se.uid, { buoc: `Gửi ảnh ${(da / 2 ** 20).toFixed(0)}/${(tong / 2 ** 20).toFixed(0)} MB…`, phan_tram: 0 });
      }
      capNhat(se.uid, { vid, trang_thai: 'cho', buoc: 'Đang chờ' });
    } catch (e: any) { capNhat(se.uid, { trang_thai: 'loi', loi: e.message }); }
  }, []);

  useEffect(() => {
    const dang = ds.filter(x => x.vid && (x.trang_thai === 'cho' || x.trang_thai === 'dang_chay'));
    if (!dang.length) return;
    const t = setTimeout(async () => {
      for (const x of dang) {
        try {
          const j = await (await fetch(`/api/viec/${x.vid}`, { cache: 'no-store' })).json();
          capNhat(x.uid, { trang_thai: j.trang_thai, buoc: j.buoc, phan_tram: j.phan_tram, giay: j.giay, loi: j.loi, ma: j.ma, lan: j.lan,
            truoc_minh: j.truoc_minh, dong_cuoi: j.dong_cuoi });
          if (j.trang_thai === 'xong' && !ds.some(y => y !== x && y.vid && (y.trang_thai === 'cho' || y.trang_thai === 'dang_chay'))) ref.current(j.ma, j.lan);
        } catch { /* máy chủ bận — thử lại lần sau */ }
      }
    }, 2000);
    return () => clearTimeout(t);
  }, [ds]);
  return { ds, gui, xoa: () => setDs(d => d.filter(x => x.trang_thai !== 'xong' && x.trang_thai !== 'loi')) };
}

const phut = (s?: number) => (s == null ? '' : `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`);

export function PhanTichMayPanel({ studies, pt }: { studies: StudyInfo[]; pt: ReturnType<typeof usePhanTich> }) {
  const hang = studies.flatMap(st => st.series.filter(se => se.modality === 'CT' && se.files.length >= 20).map(se => ({ st, se })));
  const tot = studies.map(st => st.series.filter(se => se.modality === 'CT' && se.files.length >= 20).sort((a, b) => b.files.length - a.files.length)[0])
    .filter(Boolean) as SeriesInfo[];
  const tenCua = (st: StudyInfo, se: SeriesInfo) => `${fmtNgay(st.ngay)} · ${se.mo_ta || 'CT'} · ${se.files.length} lát`;
  const dangChay = pt.ds.some(x => x.trang_thai !== 'xong' && x.trang_thai !== 'loi');
  return (
    <div className="card phan-tich">
      <div className="card-h">PHÂN TÍCH BẰNG MÔ HÌNH (TRÊN MÁY NÀY)</div>
      {!hang.length ? <div className="nho">Không có series CT nào (≥ 20 lát) trong thư mục này.</div> : (<>
        <div className="nho">Mỗi lần chụp mất vài phút. Có từ 2 lần chụp trở lên thì mô hình dự đoán thêm thể tích nốt.
          Chỉ dùng ảnh đã ẩn danh; kết quả chỉ hiện trên trình duyệt này.</div>
        {tot.length > 1 && <button className="btn chinh" disabled={dangChay} onClick={() => tot.forEach(se => {
          const st = studies.find(s => s.series.includes(se))!; pt.gui(se, tenCua(st, se)); })}>Phân tích cả {tot.length} lần chụp</button>}
        <div className="ds-pt">{hang.map(({ st, se }) => {
          const v = pt.ds.find(x => x.uid === se.uid);
          return (<div key={se.uid} className="pt-hang">
            <div className="pt-1"><span>{tenCua(st, se)}</span>
              {!v || v.trang_thai === 'loi' ? <button className="btn" onClick={() => pt.gui(se, tenCua(st, se))}>{v ? 'Thử lại' : 'Phân tích'}</button>
                : v.trang_thai === 'xong' ? <b className="xanh">Xong</b> : <small>{phut(v.giay)}</small>}</div>
            {v && v.trang_thai !== 'loi' && v.trang_thai !== 'xong' && (<>
              <div className="pt-bar"><i style={{ width: `${v.phan_tram ?? 0}%` }} /></div>
              <div className="nho">{v.buoc}{v.trang_thai === 'cho' && v.truoc_minh ? ` (còn ${v.truoc_minh} lần chụp trước)` : ''} · {Math.round(v.phan_tram ?? 0)}%</div></>)}
            {v?.trang_thai === 'loi' && <div className="loi-box">{v.loi}</div>}
          </div>);
        })}</div></>)}
    </div>);
}
