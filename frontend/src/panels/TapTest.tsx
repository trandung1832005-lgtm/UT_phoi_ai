/** So sánh mô hình với thực tế cho bệnh nhân tập test: nhãn thật của từng nốt ↔ xác suất ô 10 ↔ quét toàn phổi trên trang. */
import { fmtNgay } from './Charts';
import type { Vec3 } from '../viewers/mpr';

export type NotTest = {
  id: number; nodule: string; ngay: string; nhan: string; y: number; p: number; du_doan: 'ac_tinh' | 'lanh_tinh';
  ket_qua: 'TP' | 'FN' | 'FP' | 'TN'; dung: boolean; tren_anh: boolean; ly_do_khong_tren_anh: string | null;
  tam_lps?: Vec3; vi_tri?: string; duong_kinh_mm?: number | null; so_bs?: number | null; not_id?: number | null; kc_mm?: number | null; bi_loai?: string | null; vung_loai_id?: number | null;
};
export const NGUONG = 0.09334687888622284;
const TEN_KQ: Record<string, string> = {
  TP: 'Đúng — ác, mô hình báo ác', TN: 'Đúng — lành, mô hình báo lành', FP: 'Sai — lành nhưng mô hình báo ác', FN: 'Sai — ác nhưng mô hình báo lành',
};
const pct = (p: number) => (p * 100).toFixed(p < 0.01 ? 2 : 1).replace('.', ',') + '%';

export function TapTestPanel({ ds, chiKhoi, onToi, khoi }: { ds: NotTest[]; chiKhoi: boolean; onToi: (t: NotTest) => void;
  /** nốt (mã nodule + ngày) → tên nút khối 64 mm của bệnh nhân này, nếu có */ khoi?: Map<string, string> }) {
  const dung = ds.filter(t => t.dung).length, tren = ds.filter(t => t.tren_anh), tim = tren.filter(t => t.not_id != null).length;
  const khoanh = tren.filter(t => t.not_id != null || t.bi_loai).length;
  return (
    <div className="card p0 tap-test">
      <div style={{ padding: 10 }}>
        <div className="card-h">SO SÁNH VỚI THỰC TẾ — TẬP TEST</div>
        <div className="tt-tom">
          <div><b className={dung === ds.length ? 'xanh' : 'vang'}>{dung}/{ds.length}</b><span>phân loại đúng</span></div>
          {!chiKhoi && <div><b>{khoanh}/{tren.length}</b><span>phát hiện được{khoanh > tim ? ` (${khoanh - tim} bị lọc)` : ''}</span></div>}
        </div>
        <div className="nho">Mô hình báo <b>ác</b> khi p ≥ 9,33%. Bấm một dòng để tới nốt.</div>
      </div>
      <table className="bang">
        <thead><tr><th>#</th><th>Ngày chụp</th><th>Thực tế</th><th>Mô hình (ô 10)</th><th>Kết quả</th>{!chiKhoi && <th>Quét phổi</th>}</tr></thead>
        <tbody>{ds.map(t => (
          <tr key={t.id} className={t.tren_anh || khoi?.has(t.nodule + t.ngay) ? '' : 'mo'} onClick={() => (t.tren_anh || khoi?.has(t.nodule + t.ngay)) && onToi(t)} title={t.ly_do_khong_tren_anh ?? `${t.nodule} · ${t.vi_tri ?? ''}`}>
            <td>T{t.id}</td>
            <td>{fmtNgay(t.ngay)}</td>
            <td className={t.y ? 'tc-ac' : 'tc-lanh'}><b>{t.y ? 'Ác tính' : 'Lành tính'}</b></td>
            <td><span className={t.du_doan === 'ac_tinh' ? 'tc-ac' : 'tc-lanh'}>{t.du_doan === 'ac_tinh' ? 'Ác' : 'Lành'}</span><small> · p {pct(t.p)}</small></td>
            <td title={TEN_KQ[t.ket_qua]}><span className={'kq ' + (t.dung ? 'dung' : 'sai')}>{t.dung ? '✓ Đúng' : '✗ Sai'}</span><small> {t.ket_qua}</small></td>
            {!chiKhoi && <td>{!t.tren_anh ? (khoi?.has(t.nodule + t.ngay) ? <span className="tim">xem khối {khoi.get(t.nodule + t.ngay)}</span> : <small className="mo-chu">không có ảnh</small>)
              : t.not_id != null ? <b className="tim">N{String(t.not_id).padStart(2, '0')}</b>
              : t.bi_loai ? <span className="bi-loc" title={'Mô hình có khoanh vùng này nhưng bộ lọc mạch máu đã loại: ' + t.bi_loai}>khoanh được · bị lọc</span>
              : <span className="bo-sot" title="Mô hình không khoanh được vùng nào ở vị trí này">bỏ sót</span>}</td>}
          </tr>))}</tbody>
      </table>
      {!chiKhoi && ds.some(t => t.tren_anh && t.not_id == null) && <div className="nho" style={{ padding: '6px 10px' }}>Bị lọc: mô hình khoanh được nhưng bộ lọc mạch máu đã loại.</div>}
      {ds.some(t => !t.tren_anh) && <div className="nho" style={{ padding: '6px 10px' }}>Dòng mờ: nốt ở lần chụp không có ảnh.</div>}
    </div>
  );
}

export type SoSanhTheTich = {
  ngay: string[]; dt01_ngay: number; dt12_ngay: number;
  cap: { id_T0: number; id_T1: number; id_T2: number | null; V0_mm3: number; V1_mm3: number; ty_le_mo_hinh_nam: number;
    V2_du_doan_mm3: number; D2_du_doan_mm: number; V2_thuc_te_mm3: number | null; D2_thuc_te_mm: number | null;
    sai_so_pct?: number; sai_so_giu_nguyen_pct?: number }[];
};
const so = (v: number) => Math.round(v).toLocaleString('vi-VN');
const pt = (v: number) => (v > 0 ? '+' : '') + v.toFixed(0) + '%';

/** Dự đoán thể tích (chỉ dùng T0, T1) ↔ thể tích đo trên ảnh T2 thật. */
export function SoSanhTheTichPanel({ s, moc, onChon }: { s: SoSanhTheTich; moc: string; onChon: (id: number) => void }) {
  const idCua = (c: SoSanhTheTich['cap'][0]) => (moc === 'T0' ? c.id_T0 : moc === 'T1' ? c.id_T1 : c.id_T2);
  return (
    <div className="card p0 tap-test">
      <div style={{ padding: 10 }}>
        <div className="card-h">DỰ ĐOÁN THỂ TÍCH ↔ THỰC TẾ</div>
        <div className="nho">Dự đoán từ ảnh {fmtNgay(s.ngay[0]).slice(-4)} + {fmtNgay(s.ngay[1]).slice(-4)}; thực tế đo trên ảnh {fmtNgay(s.ngay[2]).slice(-4)}. “Giữ nguyên” = đoán không đổi.</div>
      </div>
      <table className="bang">
        <thead><tr><th>Nốt</th><th>{fmtNgay(s.ngay[0]).slice(-4)}</th><th>{fmtNgay(s.ngay[1]).slice(-4)}</th>
          <th>Dự đoán {fmtNgay(s.ngay[2]).slice(-4)}</th><th>Thực tế {fmtNgay(s.ngay[2]).slice(-4)}</th><th>Sai số</th><th>Giữ nguyên</th></tr></thead>
        <tbody>{s.cap.map((c, i) => { const id = idCua(c); return (
          <tr key={i} onClick={() => id != null && onChon(id)}>
            <td>{id != null ? <b className="tim">N{String(id).padStart(2, '0')}</b> : '—'}</td>
            <td>{so(c.V0_mm3)}</td><td>{so(c.V1_mm3)}</td>
            <td><b>{so(c.V2_du_doan_mm3)}</b><small> · Ø{c.D2_du_doan_mm.toFixed(1)}</small></td>
            <td>{c.V2_thuc_te_mm3 != null ? <><b>{so(c.V2_thuc_te_mm3)}</b><small> · Ø{c.D2_thuc_te_mm!.toFixed(1)}</small></> : <small className="mo-chu">không ghép được</small>}</td>
            <td>{c.sai_so_pct != null ? <span className={'kq ' + (Math.abs(c.sai_so_pct) <= 25 ? 'dung' : 'sai')}>{pt(c.sai_so_pct)}</span> : '—'}</td>
            <td>{c.sai_so_giu_nguyen_pct != null ? <small>{pt(c.sai_so_giu_nguyen_pct)}</small> : '—'}</td>
          </tr>); })}</tbody>
      </table>
      <div className="nho" style={{ padding: '6px 10px' }}>Đơn vị mm³ · xanh: sai số ≤ 25%.</div>
    </div>
  );
}
