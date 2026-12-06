// Khung giao diện: thanh trên, thanh công cụ trái, thanh trạng thái, hộp mở ca, lớp tiến độ.
import { useRef, useState } from 'react';
import type { CaDaLuu, CongViec, Meta, Tool } from '../types';
import { useHover } from '../services/hoverStore';
import type { Volume, Vec3 } from '../viewers/mpr';
import { fmtNgay } from '../panels/Charts';

const IC: Record<string, string> = {
  scroll: 'M12 3v18M8 7l4-4 4 4M8 17l4 4 4-4', zoom: 'M10 4a6 6 0 100 12 6 6 0 000-12zM15 15l5 5M7 10h6M10 7v6',
  pan: 'M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M12 21l-3-3M12 21l3-3M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3',
  wl: 'M12 3a9 9 0 100 18V3z', rotate: 'M20 12a8 8 0 11-3-6.2M20 4v5h-5',
  crosshair: 'M12 2v6M12 16v6M2 12h6M16 12h6M12 9a3 3 0 100 6 3 3 0 000-6z', measure: 'M4 20L20 4M7 17l2 2M10 14l2 2M13 11l2 2M16 8l2 2',
  seg: 'M12 4c5 0 8 3 8 8s-3 8-8 8-8-3-8-8 3-8 8-8z', bbox: 'M4 4h16v16H4z', labels: 'M4 6h16M4 12h10M4 18h13',
  reset: 'M4 12a8 8 0 108-8M4 4v5h5',
};
export const Icon = ({ n }: { n: string }) => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill={n === 'wl' ? 'currentColor' : 'none'} stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={IC[n]} /></svg>);

export function TopBar(p: { meta: Meta | null; coVol: boolean; daPhanTich: boolean; sanSang: boolean; dangChay: boolean;
  onOpen: () => void; onAnalyze: () => void; onSave: () => void; onReport: () => void }) {
  const b = p.meta?.benh_nhan;
  return (
    <header className="top">
      <div className="logo"><svg width="22" height="22" viewBox="0 0 24 24"><path d="M12 3v7M12 10c-3 0-4 2-6 5-1.5 2.3-1 5 1.5 5S11 17 12 13c1 4 2 7 4.5 7s3-2.7 1.5-5c-2-3-3-5-6-5z" fill="none" stroke="#5fb0ff" strokeWidth="1.8" /></svg>
        <span>LungScan<b>AI</b></span><span className="tag">NGHIÊN CỨU</span></div>
      <div className="bn">
        <div><span>Bệnh nhân</span><b>{b ? `${b.PatientID || '—'}${b.gioi ? ' · ' + b.gioi : ''}${b.tuoi ? ' · ' + b.tuoi + 't' : ''}` : '—'}</b></div>
        <div><span>Study</span><b title={p.meta?.study_uid}>{p.meta ? '…' + (p.meta.study_uid || '').slice(-18) : '—'}</b></div>
        <div><span>Series</span><b title={p.meta?.series_uid}>{p.meta ? '…' + p.meta.series_uid.slice(-18) : '—'}</b></div>
        <div><span>Ngày chụp</span><b>{b ? fmtNgay(b.ngay_chup) : '—'}</b></div>
      </div>
      <div className="nut">
        <button className="btn" onClick={p.onOpen}>Mở ảnh CT</button>
        <button className="btn chinh" disabled={!p.coVol || !p.sanSang || p.dangChay} onClick={p.onAnalyze}
          title={!p.sanSang ? 'Mô hình chưa sẵn sàng trên backend' : ''}>Chạy phân tích AI</button>
        <button className="btn" disabled={!p.daPhanTich} onClick={p.onSave}
          title="Gói .zip: các file CT DICOM gốc (không chỉnh sửa) + DICOM SEG chứa mặt nạ và nhãn nốt — mở được trong OHIF / IDC viewer / 3D Slicer">Lưu kết quả (DICOM)</button>
        <button className="btn" disabled={!p.daPhanTich} onClick={p.onReport}>Xuất báo cáo</button>
      </div>
    </header>
  );
}

const TOOLS: [Tool, string, string][] = [
  ['scroll', 'scroll', 'Cuộn lát (kéo dọc / lăn chuột)'], ['zoom', 'zoom', 'Phóng to (kéo dọc / Ctrl+lăn / chuột phải)'],
  ['pan', 'pan', 'Di chuyển (kéo / chuột giữa)'], ['wl', 'wl', 'Window/Level (kéo ngang = W, dọc = L)'],
  ['rotate', 'rotate', 'Xoay quanh pháp tuyến của khung đang kéo'], ['crosshair', 'crosshair', 'Crosshair: đặt điểm giao ba mặt phẳng'],
  ['measure', 'measure', 'Đo khoảng cách (mm)'],
];
export function ToolBar(p: { tool: Tool; setTool: (t: Tool) => void; toggles: { seg: boolean; bbox: boolean; labels: boolean };
  setToggle: (k: 'seg' | 'bbox' | 'labels') => void; onReset: () => void; onClearMeasure: () => void }) {
  return (
    <nav className="left">
      {TOOLS.map(([t, ic, ten]) => (<button key={t} className={'tb' + (p.tool === t ? ' on' : '')} title={ten} onClick={() => p.setTool(t)}>
        <Icon n={ic} /><span>{{ scroll: 'Scroll', zoom: 'Zoom', pan: 'Pan', wl: 'W/L', rotate: 'Rotate', crosshair: 'Cross', measure: 'Đo' }[t]}</span></button>))}
      <div className="sep" />
      {([['seg', 'AI Seg', 'Bật/tắt mặt nạ phân đoạn AI'], ['bbox', 'BBox', 'Bật/tắt bounding box'], ['labels', 'Nhãn', 'Bật/tắt nhãn nốt']] as const).map(([k, t, ten]) => (
        <button key={k} className={'tb' + (p.toggles[k] ? ' on2' : '')} title={ten} onClick={() => p.setToggle(k)}><Icon n={k} /><span>{t}</span></button>))}
      <div className="sep" />
      <button className="tb" title="Đặt lại hướng nhìn, phóng, W/L" onClick={p.onReset}><Icon n="reset" /><span>Reset</span></button>
      <button className="tb" title="Xoá các phép đo" onClick={p.onClearMeasure}><span style={{ fontSize: 16 }}>⌫</span><span>Xoá đo</span></button>
    </nav>
  );
}

export function StatusBar({ vol, soLat, cross, chon, tenNhan }: { vol: Volume | null; soLat: number | null; cross: Vec3; chon: string | null; tenNhan: (id: number) => string }) {
  const h = useHover();
  if (!vol || soLat == null) return <footer className="status"><span>Chưa mở ca CT</span></footer>;
  const ck = vol.worldToIndex(cross);
  const p = h?.world ?? cross, ci = h?.index ?? ck;
  return (
    <footer className="status">
      <span>Số lát <b>{soLat}</b></span>
      <span>Slice <b>{Math.round(ck[2]) + 1}</b>/<b>{vol.dims[2]}</b></span>
      <span>Spacing <b>{vol.spacing.map(s => s.toFixed(3)).join(' × ')}</b> mm</span>
      <span>Kích thước <b>{vol.dims.join(' × ')}</b></span>
      <span>HU <b>{h && Number.isFinite(h.hu) ? h.hu.toFixed(0) : '—'}</b></span>
      <span>X,Y,Z <b>{p.map(v => v.toFixed(1)).join(', ')}</b> mm</span>
      <span>i,j,k <b>{ci.map(v => v.toFixed(0)).join(', ')}</b></span>
      {h?.id ? <span className="nhan-hover">trên {tenNhan(h.id)}</span> : null}
      <span className="flex1" />
      {chon && <span>Đang chọn <b>{chon}</b></span>}
    </footer>
  );
}

export function JobOverlay({ job, onClose }: { job: CongViec | null; onClose: () => void }) {
  if (!job) return null;
  const ten: Record<string, string> = { tai_idc: 'Tải ca từ IDC', tai_len: 'Nhập DICOM', phan_tich: 'Phân tích AI', tien_trien: 'Đánh giá tiến triển', tai_volume: 'Tải volume' };
  return (
    <div className="job">
      <div className="job-h"><b>{ten[job.loai] ?? job.loai}</b><span>{Math.round(job.tien_do * 100)}%</span>
        {(job.trang_thai === 'loi' || job.trang_thai === 'xong') && <button className="x" onClick={onClose}>✕</button>}</div>
      <div className="bar"><div style={{ width: `${job.tien_do * 100}%`, background: job.trang_thai === 'loi' ? '#e5484d' : undefined }} /></div>
      <div className="nho">{job.buoc}</div>
      {job.loi && <div className="loi-box">{job.loi}</div>}
      <div className="log">{job.nhat_ky.slice(-6).map((l, i) => <div key={i}>{l}</div>)}</div>
    </div>
  );
}

export function OpenDialog(p: { ds: CaDaLuu[]; tuDong: boolean; setTuDong: (b: boolean) => void; onClose: () => void;
  onIDC: (s: string, r: string) => void; onFiles: (f: File[]) => void; onSaved: (id: string) => void; idcStudy: string; idcSeries: string }) {
  const [tab, setTab] = useState<'idc' | 'may' | 'luu'>('idc');
  const [s, setS] = useState(p.idcStudy), [r, setR] = useState(p.idcSeries);
  const dir = useRef<HTMLInputElement>(null), zip = useRef<HTMLInputElement>(null);
  return (
    <div className="modal" onClick={p.onClose}>
      <div className="dlg" onClick={e => e.stopPropagation()}>
        <div className="dlg-tabs">{([['idc', 'Ca IDC (Imaging Data Commons)'], ['may', 'Tải DICOM từ máy'], ['luu', `Ca đã lưu (${p.ds.length})`]] as const).map(([k, t]) => (
          <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{t}</button>))}</div>
        {tab === 'idc' && (<div className="dlg-b">
          <label>StudyInstanceUID<input value={s} onChange={e => setS(e.target.value.trim())} /></label>
          <label>SeriesInstanceUID (nếu không phải CT, hệ thống chọn series CT nhiều lát nhất của study)<input value={r} onChange={e => setR(e.target.value.trim())} /></label>
          <button className="btn chinh" disabled={!s} onClick={() => p.onIDC(s, r)}>Tải toàn bộ series</button>
        </div>)}
        {tab === 'may' && (<div className="dlg-b">
          <p className="nho">Chọn thư mục chứa toàn bộ file DICOM của một lần chụp (hoặc một file .zip). Hệ thống đọc mọi lát, chọn đúng series CT và kiểm tra trước khi đưa vào mô hình.</p>
          <input ref={dir} type="file" multiple style={{ display: 'none' }} {...({ webkitdirectory: '', directory: '' } as any)}
            onChange={e => e.target.files && p.onFiles([...e.target.files])} />
          <input ref={zip} type="file" accept=".zip,.dcm,application/dicom" multiple style={{ display: 'none' }} onChange={e => e.target.files && p.onFiles([...e.target.files])} />
          <div style={{ display: 'flex', gap: 8 }}><button className="btn chinh" onClick={() => dir.current?.click()}>Chọn thư mục DICOM</button>
            <button className="btn" onClick={() => zip.current?.click()}>Chọn file .zip / .dcm</button></div>
        </div>)}
        {tab === 'luu' && (<div className="dlg-b list">
          {!p.ds.length && <div className="nho">Chưa có ca nào trên máy chủ.</div>}
          {p.ds.map(c => (<button key={c.study_id} className="ca-row" onClick={() => p.onSaved(c.study_id)}>
            <b>{c.benh_nhan.PatientID || c.study_id}</b><span>{fmtNgay(c.benh_nhan.ngay_chup)}</span><span>{c.so_lat} lát</span>
            <span>{c.da_phan_tich ? `${c.so_not} nốt` : 'chưa phân tích'}</span></button>))}
        </div>)}
        <label className="chk"><input type="checkbox" checked={p.tuDong} onChange={e => p.setTuDong(e.target.checked)} /> Tự động quét toàn bộ phổi bằng AI sau khi tải</label>
      </div>
    </div>
  );
}
