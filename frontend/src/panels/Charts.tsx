// Biểu đồ SVG gọn, không phụ thuộc thư viện ngoài. Chỉ vẽ số liệu thật từ mô hình.
import type { Not } from '../types';
import { MAU_PL, rgb, xacSuat } from '../types';

const W = 360;

export function HistDuongKinh({ nots }: { nots: Not[] }) {
  const bins = [[0, 4], [4, 6], [6, 8], [8, 15], [15, 30], [30, Infinity]] as const;
  const dem = bins.map(([a, b]) => nots.filter(n => n.duong_kinh_mm >= a && n.duong_kinh_mm < b).length);
  const mx = Math.max(1, ...dem), H = 120, bw = (W - 40) / bins.length;
  return (
    <svg width={W} height={H + 34} className="chart">
      <text x={0} y={11} className="ct">Phân bố đường kính tương đương (mm)</text>
      {dem.map((d, i) => {
        const h = (d / mx) * (H - 30);
        return (<g key={i} transform={`translate(${30 + i * bw},0)`}>
          <rect x={4} y={H - h} width={bw - 8} height={h} fill="#4c8dff" rx={2} />
          <text x={bw / 2} y={H - h - 4} textAnchor="middle" className="cv">{d}</text>
          <text x={bw / 2} y={H + 14} textAnchor="middle" className="cx">{bins[i][1] === Infinity ? `≥${bins[i][0]}` : `${bins[i][0]}–${bins[i][1]}`}</text>
        </g>);
      })}
      <line x1={30} x2={W - 6} y1={H} y2={H} stroke="#3a424d" />
    </svg>
  );
}

export function XacSuatNot({ nots, nguongHc, selected, onSelect }: { nots: Not[]; nguongHc: number | null; selected: number | null; onSelect: (id: number) => void }) {
  const rowH = 16, H = nots.length * rowH + 40, x0 = 44, ww = W - x0 - 40;
  return (
    <svg width={W} height={H} className="chart">
      <text x={0} y={11} className="ct">Xác suất ác tính theo nốt {nots.some(n => n.p_hieu_chuan != null) ? '(hiệu chuẩn Platt)' : '(thô)'}</text>
      {nots.map((n, i) => {
        const y = 24 + i * rowH, p = xacSuat(n);
        return (<g key={n.id} onClick={() => onSelect(n.id)} style={{ cursor: 'pointer' }} opacity={selected == null || selected === n.id ? 1 : 0.55}>
          <text x={0} y={y + 10} className="cx">{n.ma.replace('Nodule ', 'N')}</text>
          <rect x={x0} y={y + 2} width={ww} height={rowH - 5} fill="#1b2027" rx={2} />
          <rect x={x0} y={y + 2} width={Math.max(1, p * ww)} height={rowH - 5} fill={rgb(MAU_PL[n.phan_loai])} rx={2} />
          <text x={x0 + ww + 4} y={y + 10} className="cv">{(p * 100).toFixed(1)}%</text>
        </g>);
      })}
      {nguongHc != null && (<g>
        <line x1={x0 + nguongHc * ww} x2={x0 + nguongHc * ww} y1={20} y2={H - 14} stroke="#fff" strokeDasharray="3 3" />
        <text x={x0 + nguongHc * ww} y={H - 3} textAnchor="middle" className="cx">ngưỡng {(nguongHc * 100).toFixed(1)}%</text>
      </g>)}
    </svg>
  );
}

export function DuongTheTich({ diem, nhan }: { diem: { ngay: string; the_tich_mm3: number }[]; nhan?: string[] }) {
  if (diem.length < 2) return null;
  const H = 140, pad = 34, xs = diem.map((_, i) => pad + (i * (W - 2 * pad)) / (diem.length - 1));
  const mx = Math.max(...diem.map(d => d.the_tich_mm3)) * 1.15;
  const y = (v: number) => H - 24 - (v / mx) * (H - 50);
  return (
    <svg width={W} height={H} className="chart">
      <text x={0} y={11} className="ct">Thể tích qua các lần chụp (mm³)</text>
      <polyline points={diem.map((d, i) => `${xs[i]},${y(d.the_tich_mm3)}`).join(' ')} fill="none" stroke="#4c8dff" strokeWidth={2} />
      {diem.map((d, i) => (<g key={i}>
        <circle cx={xs[i]} cy={y(d.the_tich_mm3)} r={4} fill="#4c8dff" />
        <text x={xs[i]} y={y(d.the_tich_mm3) - 8} textAnchor="middle" className="cv">{d.the_tich_mm3.toFixed(0)}</text>
        <text x={xs[i]} y={H - 8} textAnchor="middle" className="cx">{(nhan?.[i] ? nhan[i] + ' · ' : '') + fmtNgay(d.ngay)}</text>
      </g>))}
    </svg>
  );
}

export function SoSanhMoc({ moc }: { moc: { nhan: string; so_not: number }[] }) {
  if (moc.length < 2) return null;
  const H = 110, mx = Math.max(1, ...moc.map(m => m.so_not)), bw = (W - 40) / moc.length;
  return (
    <svg width={W} height={H} className="chart">
      <text x={0} y={11} className="ct">Số nốt mô hình tìm thấy ở mỗi lần chụp</text>
      {moc.map((m, i) => {
        const h = (m.so_not / mx) * (H - 44);
        return (<g key={i} transform={`translate(${30 + i * bw},0)`}>
          <rect x={6} y={H - 20 - h} width={bw - 12} height={h} fill="#7b6cff" rx={2} />
          <text x={bw / 2} y={H - 24 - h} textAnchor="middle" className="cv">{m.so_not}</text>
          <text x={bw / 2} y={H - 6} textAnchor="middle" className="cx">{m.nhan}</text>
        </g>);
      })}
    </svg>
  );
}

export const fmtNgay = (s: string) => (s && s.length >= 8 ? `${s.slice(6, 8)}/${s.slice(4, 6)}/${s.slice(0, 4)}` : s || '—');
