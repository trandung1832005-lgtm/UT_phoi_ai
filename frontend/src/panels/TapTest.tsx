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
            <td>{t.id}</td>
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
      {!chiKhoi && ds.some(t => t.tren_anh && t.not_id == null && t.bi_loai) && <div className="nho" style={{ padding: '6px 10px' }}>Bị lọc: mô hình khoanh được nhưng bộ lọc mạch máu đã loại.</div>}
      {ds.some(t => !t.tren_anh) && <div className="nho" style={{ padding: '6px 10px' }}>Dòng mờ: nốt ở lần chụp không có ảnh.</div>}
    </div>
  );
}

export type SoSanhTheTich = {
  ngay: string[]; dt01_ngay: number; dt12_ngay: number; theo?: string;
  cap: { nodule?: string; nhan?: string; id_T0: number | null; id_T1: number | null; id_T2: number | null;
    V0_mm3: number | null; V1_mm3: number | null; ty_le_mo_hinh_nam: number | null;
    V2_du_doan_mm3: number | null; D2_du_doan_mm: number | null; V2_thuc_te_mm3: number | null; D2_thuc_te_mm: number | null;
    sai_so_pct?: number; sai_so_giu_nguyen_pct?: number; ly_do?: string | null }[];
};
const so = (v: number | null) => (v == null ? '—' : Math.round(v).toLocaleString('vi-VN'));
const pt = (v: number) => (v > 0 ? '+' : '') + v.toFixed(0) + '%';
const tenId = (id: number) => (id >= 100 ? `#${String(id - 100).padStart(2, '0')}` : `N${String(id).padStart(2, '0')}`);

/** Dự đoán thể tích (chỉ dùng T0, T1) ↔ thể tích đo trên ảnh T2 thật. */
export function SoSanhTheTichPanel({ s, moc, onChon }: { s: SoSanhTheTich; moc: string; onChon: (id: number) => void }) {
  const idCua = (c: SoSanhTheTich['cap'][0]) => (moc === 'T0' ? c.id_T0 : moc === 'T1' ? c.id_T1 : c.id_T2);
  const y = s.ngay.map(n => n.slice(0, 4));
  return (
    <div className="card p0 tap-test">
      <div style={{ padding: 10 }}>
        <div className="card-h">DỰ ĐOÁN THỂ TÍCH ↔ THỰC TẾ</div>
        <div className="nho">Mô hình chỉ dùng ảnh {y[0]} + {y[1]} để dự đoán thể tích năm {y[2]}; thực tế đo trên ảnh {y[2]}. “Giữ nguyên” = đoán không đổi.</div>
      </div>
      <table className="bang">
        <thead><tr><th>Nốt</th><th>{y[0]}</th><th>{y[1]}</th><th>Dự đoán {y[2]}</th><th>Thực tế {y[2]}</th><th>Sai số</th><th>Giữ nguyên</th></tr></thead>
        <tbody>{s.cap.map((c, i) => { const id = idCua(c); return (<>
          <tr key={i} onClick={() => id != null && onChon(id)}>
            <td>{c.nhan && <span className={c.nhan === 'ac' ? 'tc-ac' : 'tc-lanh'}>{c.nhan === 'ac' ? 'Ác' : 'Lành'} </span>}
              {id != null ? <b className="tim">{tenId(id)}</b> : <small className="mo-chu">—</small>}</td>
            <td>{so(c.V0_mm3)}</td><td>{so(c.V1_mm3)}</td>
            <td>{c.V2_du_doan_mm3 != null ? <><b>{so(c.V2_du_doan_mm3)}</b><small> · Ø{c.D2_du_doan_mm!.toFixed(1)}</small></> : '—'}</td>
            <td>{c.V2_thuc_te_mm3 != null ? <><b>{so(c.V2_thuc_te_mm3)}</b><small> · Ø{c.D2_thuc_te_mm!.toFixed(1)}</small></> : '—'}</td>
            <td>{c.sai_so_pct != null ? <span className={'kq ' + (Math.abs(c.sai_so_pct) <= 25 ? 'dung' : 'sai')}>{pt(c.sai_so_pct)}</span> : '—'}</td>
            <td>{c.sai_so_giu_nguyen_pct != null ? <small>{pt(c.sai_so_giu_nguyen_pct)}</small> : '—'}</td>
          </tr>
          {c.ly_do && <tr key={i + 'l'} className="mo"><td colSpan={7}><small>Không so được: {c.ly_do}.</small></td></tr>}</>); })}</tbody>
      </table>
      <div className="nho" style={{ padding: '6px 10px' }}>Đơn vị mm³ · xanh: sai số ≤ 25%{s.cap.some(c => [c.id_T0, c.id_T1, c.id_T2].some(x => x != null && x >= 100)) ? ' · #xx: vùng bị bộ lọc mạch máu loại' : ''}.</div>
    </div>
  );
}
