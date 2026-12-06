import type { CaDaLuu, CongViec, KetQua, Meta, TienTrien } from '../types';

const env = (import.meta as any).env || {};
export const API: string = env.VITE_API ?? '';

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let m = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); m = j.detail || j.loi || m; } catch { /* ignore */ }
    throw new Error(m);
  }
  return r.json();
}
const post = (p: string, body: unknown) => fetch(API + p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const api = {
  system: () => fetch(API + '/api/system').then(r => json<any>(r)),
  studies: () => fetch(API + '/api/studies').then(r => json<CaDaLuu[]>(r)),
  loadIDC: (study_uid: string, series_uid: string | null, tu_dong_phan_tich: boolean) =>
    post('/api/studies/load', { study_uid, series_uid: series_uid || null, tu_dong_phan_tich }).then(r => json<{ job_id: string }>(r)),
  upload: (files: File[], tu_dong: boolean) => {
    const f = new FormData();
    files.forEach(x => f.append('files', x, (x as any).webkitRelativePath || x.name));
    f.append('tu_dong_phan_tich', String(tu_dong));
    return fetch(API + '/api/studies/upload', { method: 'POST', body: f }).then(r => json<{ job_id: string }>(r));
  },
  meta: (id: string) => fetch(`${API}/api/studies/${id}/metadata`).then(r => json<Meta>(r)),
  volume: async (id: string) => {
    const r = await fetch(`${API}/api/studies/${id}/volume`);
    if (!r.ok) throw new Error('Không tải được volume');
    const kieu = r.headers.get('X-Kieu') || 'int16';
    const b = await r.arrayBuffer();
    return kieu === 'float32' ? new Float32Array(b) : new Int16Array(b);
  },
  analyze: (study_id: string) => post('/api/ai/analyze', { study_id }).then(r => json<{ job_id: string }>(r)),
  results: (id: string) => fetch(`${API}/api/ai/results/${id}`).then(r => json<KetQua>(r)),
  labelmap: async (id: string) => {
    const r = await fetch(`${API}/api/ai/results/${id}/labelmap`);
    if (!r.ok) throw new Error('Không tải được volume nhãn');
    return new Uint16Array(await r.arrayBuffer());
  },
  progression: (study_ids: string[]) => post('/api/ai/progression', { study_ids }).then(r => json<{ job_id: string }>(r)),
  job: (id: string) => fetch(`${API}/api/jobs/${id}`).then(r => json<CongViec>(r)),
  exportReport: async (study_id: string, dinh_dang: 'dicom' | 'html' | 'json') => {
    const r = await post('/api/reports/export', { study_id, dinh_dang });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || 'Xuất báo cáo lỗi');
    const b = await r.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b);
    a.download = { dicom: `lungscan_${study_id}.zip`, html: `bao_cao_${study_id}.html`, json: `ket_qua_${study_id}.json` }[dinh_dang];
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  },
};

/** Theo dõi công việc: WebSocket, tự rơi về hỏi định kỳ nếu WS không mở được. */
export function theoDoi(jobId: string, cb: (v: CongViec) => void): () => void {
  let dung = false, timer: any = null;
  const hoi = async () => {
    if (dung) return;
    try {
      const v = await api.job(jobId); cb(v);
      if (v.trang_thai === 'xong' || v.trang_thai === 'loi') return;
    } catch { /* thử lại */ }
    timer = setTimeout(hoi, 700);
  };
  let ws: WebSocket | null = null;
  try {
    const base = API || window.location.origin;
    ws = new WebSocket(base.replace(/^http/, 'ws') + `/ws/jobs/${jobId}`);
    let mo = false;
    ws.onopen = () => { mo = true; };
    ws.onmessage = e => { if (!dung) cb(JSON.parse(e.data)); };
    ws.onerror = () => { if (!mo) hoi(); };
    ws.onclose = () => { if (!mo && !dung) hoi(); };
  } catch { hoi(); }
  return () => { dung = true; clearTimeout(timer); ws?.close(); };
}

export function choXong(jobId: string, cb: (v: CongViec) => void): Promise<CongViec> {
  return new Promise((res, rej) => {
    const huy = theoDoi(jobId, v => {
      cb(v);
      if (v.trang_thai === 'xong') { huy(); res(v); }
      if (v.trang_thai === 'loi') { huy(); rej(new Error(v.loi || 'Lỗi')); }
    });
  });
}
export type { TienTrien };
