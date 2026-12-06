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
          <div><b className={dung === ds.length ? 'xanh' : 'vang'}>{dung}/{ds.length}</b><span>nốt mô hình phân loại đúng (ô 10)</span></div>
          {!chiKhoi && <div><b>{khoanh}/{tren.length}</b><span>nốt trên ảnh mô hình quét toàn phổi khoanh được{khoanh > tim ? ` (bộ lọc mạch máu giữ ${tim})` : ''}</span></div>}
        </div>
        <div className="nho">Thực tế = nhãn ác/lành của nốt trong tập test. Mô hình = xác suất ác ô 10 chấm cho đúng nốt đó;
          báo <b>ác</b> khi p ≥ 9,33% (ngưỡng độ nhạy 90% trên val). Bấm một dòng để tới nốt.</div>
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
      {!chiKhoi && ds.some(t => t.tren_anh && t.not_id == null) && <div className="nho" style={{ padding: '6px 10px' }}>
        "Bỏ sót": quét toàn phổi trên trang không khoanh được nốt này. "Khoanh được · bị lọc": mô hình đã khoanh đúng nốt nhưng bước loại mạch máu
        (thêm trên trang, không phải của mô hình) đã bỏ nó — bấm dòng đó để xem vùng mô hình khoanh, rê chuột để xem lý do.
        Kết quả phân loại ô 10 ở cột bên trái không phụ thuộc bước quét này.</div>}
      {ds.some(t => !t.tren_anh) && <div className="nho" style={{ padding: '6px 10px' }}>
        Dòng mờ: nốt chụp ở lần chụp khác ({[...new Set(ds.filter(t => !t.tren_anh).map(t => fmtNgay(t.ngay)))].join(', ')}) — CSDL chỉ có ảnh của một lần chụp,
        nhưng kết quả ô 10 của nốt đó vẫn được ghi để đối chiếu.</div>}
    </div>
  );
}
