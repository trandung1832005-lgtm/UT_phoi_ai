/**
 * Bảng kết quả gọn cho người xem: có bao nhiêu nốt, nốt ở đâu, ác hay lành, thể tích sẽ ra sao.
 * Mọi con số ở đây lấy từ lần chạy thật của MangDaNhiem3D (dn_day_du.pt) — không có số minh họa.
 */
import type { Not } from '../types';
import { MAU_PL, TEN_PL, rgb, xacSuat } from '../types';
import { fmtNgay } from './Charts';

export type TienTrienNot = {
  ngay0: string; ngay1: string; dt_ngay: number; V0: number; V1: number; id_T0: number; id_T1: number;
  ty_le_do: number; ty_le_mo_hinh: number; tang_ro_mo_hinh: boolean;
  vdt_ngay_mo_hinh: number | null; vdt_ngay_do: number | null;
  ngay_du_doan: string; V_du_doan: number; D_du_doan: number;
};
export type NotNhung = Not & { voxel_goc: number[]; tt: TienTrienNot | null; moc_kia: string | null; doi_chieu: string | null; the_dc?: string; dc_khop?: boolean };

const TEN_THUY: Record<string, string> = { RUL: 'Thùy trên phổi phải', RML: 'Thùy giữa phổi phải', RLL: 'Thùy dưới phổi phải',
  LUL: 'Thùy trên phổi trái', LLL: 'Thùy dưới phổi trái' };
const so = (v: number, d = 0) => v.toLocaleString('vi-VN', { maximumFractionDigits: d, minimumFractionDigits: d });
const pct = (r: number) => `${r >= 1 ? '+' : ''}${so((r - 1) * 100, 0)}%`;
export const viTri = (n: Not) => (n.thuy ? `${TEN_THUY[n.thuy] ?? n.thuy}` : 'Ngoài mặt nạ thùy');

export function TomTat({ nots, ngay, soLoai = 0 }: { nots: NotNhung[]; ngay: string; soLoai?: number }) {
  const ac = nots.filter(n => n.phan_loai === 'ac_tinh').length, lanh = nots.filter(n => n.phan_loai === 'lanh_tinh').length;
  const cxd = nots.length - ac - lanh;
  return (
    <div className="card tom">
      <div className="tom-so"><b>{nots.length}</b><span>nốt phổi<br />phát hiện ngày {fmtNgay(ngay)}</span></div>
      <div className="tom-hang">
        <div style={{ color: rgb(MAU_PL.ac_tinh) }}><b>{ac}</b> ác tính</div>
        <div style={{ color: rgb(MAU_PL.lanh_tinh) }}><b>{lanh}</b> lành tính</div>
        {cxd > 0 && <div style={{ color: rgb(MAU_PL.chua_xac_dinh) }}><b>{cxd}</b> chưa xác định</div>}
      </div>
      {nots.length > 0 && nots[0].nguong && <div className="nho">Ngưỡng ác/lành {so(nots[0].nguong.gia_tri_tho * 100, 1)}% (độ nhạy 90% trên val, ô 10).
        Xác suất các nốt từ {so(Math.min(...nots.map(xacSuat)) * 100, 0)}% đến {so(Math.max(...nots.map(xacSuat)) * 100, 0)}%.</div>}
      {soLoai > 0 && <div className="nho">Đã loại {soLoai} vùng mô hình khoanh nhưng là mạch máu, phế quản hoặc rốn phổi (xem "Cách mô hình chạy").</div>}
    </div>
  );
}

export function DanhSachGon({ nots, chon, onChon, soLoai = 0 }: { nots: NotNhung[]; chon: number | null; onChon: (id: number) => void; soLoai?: number }) {
  if (!nots.length) return <div className="card nho">Không phát hiện nốt phổi ở lần chụp này.{soLoai > 0 &&
    ` Mô hình khoanh ${soLoai} vùng nhưng kiểm tra cho thấy tất cả là mạch máu, phế quản hoặc rốn phổi nên đã loại (xem "Cách mô hình chạy").`}</div>;
  return (
    <div className="ds-gon">{nots.map(n => {
      const c = rgb(MAU_PL[n.phan_loai]);
      return (
        <button key={n.id} className={'not-gon' + (chon === n.id ? ' chon' : '')} onClick={() => onChon(n.id)} style={{ borderLeftColor: c }}>
          <div className="ng-1"><b>N{String(n.id).padStart(2, '0')}{n.doi_chieu && <span className={'the-dc' + (n.dc_khop === false ? ' khong' : '')} title={n.doi_chieu}>{n.the_dc ?? 'khớp NLSTSeg'}</span>}</b><span className="nhan-pl" style={{ background: c }}>{TEN_PL[n.phan_loai]} {so(xacSuat(n) * 100, 0)}%</span></div>
          <div className="ng-2">{viTri(n)} · Ø {so(n.duong_kinh_mm, 1)} mm · lát {n.lat_tam + 1}</div>
          <div className="ng-3">{n.tt
            ? <>Thể tích {so(n.the_tich_mm3)} mm³ → dự đoán {fmtNgay(n.tt.ngay_du_doan)}: <b>{so(n.tt.V_du_doan)} mm³</b></>
            : <>Thể tích {so(n.the_tich_mm3)} mm³ · chưa dự đoán được (chỉ thấy ở 1 lần chụp)</>}</div>
        </button>);
    })}</div>
  );
}

function BieuDo({ tt }: { tt: TienTrienNot }) {
  const W = 330, H = 130, p = 34;
  const d = [{ ngay: tt.ngay0, v: tt.V0, k: 'đo' }, { ngay: tt.ngay1, v: tt.V1, k: 'đo' }, { ngay: tt.ngay_du_doan, v: tt.V_du_doan, k: 'dự đoán' }];
  const ms = (s: string) => Date.UTC(+s.slice(0, 4), +s.slice(4, 6) - 1, +s.slice(6, 8));
  const t0 = ms(d[0].ngay), t2 = ms(d[2].ngay), mx = Math.max(...d.map(x => x.v)) * 1.18;
  const x = (s: string) => p + ((ms(s) - t0) / (t2 - t0)) * (W - 2 * p), y = (v: number) => H - 22 - (v / mx) * (H - 44);
  return (
    <svg width={W} height={H} className="chart">
      <polyline points={d.slice(0, 2).map(q => `${x(q.ngay)},${y(q.v)}`).join(' ')} fill="none" stroke="#4c8dff" strokeWidth={2} />
      <line x1={x(d[1].ngay)} y1={y(d[1].v)} x2={x(d[2].ngay)} y2={y(d[2].v)} stroke="#ffb84c" strokeWidth={2} strokeDasharray="5 4" />
      {d.map((q, i) => (<g key={i}>
        <circle cx={x(q.ngay)} cy={y(q.v)} r={4} fill={i < 2 ? '#4c8dff' : '#ffb84c'} />
        <text x={x(q.ngay)} y={y(q.v) - 8} textAnchor="middle" className="cv">{so(q.v)}</text>
        <text x={i === 2 ? W - 2 : x(q.ngay)} y={H - 6} textAnchor={i === 2 ? 'end' : 'middle'} className="cx">{i === 2 ? 'dự đoán ' : ''}{fmtNgay(q.ngay)}</text>
      </g>))}
    </svg>
  );
}

const Dong = ({ k, v, t }: { k: string; v: React.ReactNode; t?: string }) => (<div className="kv" title={t}><span>{k}</span><span>{v}</span></div>);

export function ThongTinNot({ n, soLat, ngay }: { n: NotNhung; soLat: number; ngay: string }) {
  const c = rgb(MAU_PL[n.phan_loai]), tt = n.tt, p = xacSuat(n);
  return (
    <div className="card chi-tiet-gon" style={{ borderTopColor: c }}>
      <div className="ctg-dau"><b>Nốt N{String(n.id).padStart(2, '0')}</b><span className="nhan-pl lon" style={{ background: c }}>{TEN_PL[n.phan_loai].toUpperCase()}</span></div>
      <div className="thanh-p" title={`Ngưỡng ${n.nguong?.gia_tri_tho.toFixed(3)} (${n.nguong?.mo_ta})`}>
        <div style={{ width: `${p * 100}%`, background: c }} /><i style={{ left: `${(n.nguong?.gia_tri_tho ?? 0) * 100}%` }} />
      </div>
      <div className="nho">Xác suất ác tính do mô hình tính: <b>{so(p * 100, 1)}%</b> (thô, chưa hiệu chuẩn) · vạch đứng = ngưỡng {so((n.nguong?.gia_tri_tho ?? 0) * 100, 1)}%</div>
      {n.doi_chieu && <div className={'doi-chieu' + (n.dc_khop === false ? ' khong' : '')}>{n.dc_khop === false ? 'ℹ' : '✓'} {n.doi_chieu}</div>}
      <div className="nhom">Vị trí</div>
      <Dong k={n.thuy && TEN_THUY[n.thuy] ? 'Thùy' : 'Vị trí'} v={`${viTri(n)}${n.thuy && TEN_THUY[n.thuy] ? ` (${n.thuy})` : ''}`} />
      <Dong k="Lát chứa tâm nốt" v={`${n.lat_tam + 1} / ${soLat} · nốt trải ${n.so_lat} lát`} />
      <Dong k="Tọa độ (LPS)" v={n.tam_lps.map(v => v.toFixed(0)).join(', ') + ' mm'} />
      <div className="nhom">Kích thước ngày {fmtNgay(ngay)}</div>
      <Dong k="Đường kính tương đương" v={`${so(n.duong_kinh_mm, 1)} mm`} />
      <Dong k="Thể tích" v={`${so(n.the_tich_mm3)} mm³`} t="Từ mặt nạ phân đoạn của mô hình (khối 1 mm)" />
      <div className="nhom">Thể tích trong tương lai</div>
      {!tt ? <div className="nho">Nốt này chỉ thấy ở một lần chụp nên chưa có hai thời điểm để nhánh tiến triển của mô hình ước tốc độ tăng.</div> : (<>
        <div className="du-doan">Dự đoán đến {fmtNgay(tt.ngay_du_doan)}: <b>{so(tt.V_du_doan)} mm³</b> (Ø ≈ {so(tt.D_du_doan, 1)} mm)</div>
        <BieuDo tt={tt} />
        <Dong k={`Đo được ${fmtNgay(tt.ngay0)} → ${fmtNgay(tt.ngay1)}`} v={`${so(tt.V0)} → ${so(tt.V1)} mm³ (${pct(tt.ty_le_do)})`} />
        <Dong k={`Mô hình ước cho ${tt.dt_ngay} ngày`} v={`${pct(tt.ty_le_mo_hinh)}${tt.tang_ro_mo_hinh ? ' · tăng rõ (≥ 25%)' : ''}`} t="Đầu ra tien_trien() = log(V1/V0) từ hai khối ảnh và Δt" />
        <Dong k="Thời gian nhân đôi (theo mô hình)" v={tt.vdt_ngay_mo_hinh == null ? 'không đổi' : tt.vdt_ngay_mo_hinh < 0 ? 'đang nhỏ lại' : `${so(tt.vdt_ngay_mo_hinh)} ngày`} />
        <div className="nho">Dự đoán = thể tích lần chụp cuối × tốc độ tăng mô hình ước, kéo dài thêm 365 ngày (giả định tăng theo hàm mũ đều).</div>
      </>)}
    </div>
  );
}
