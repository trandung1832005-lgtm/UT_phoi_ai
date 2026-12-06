import type { KetQua, Meta, Not } from '../types';
import { MAU_PL, TEN_PL, rgb, xacSuat } from '../types';
import { DuongTheTich, fmtNgay } from './Charts';

const f1 = (v: number | null | undefined, d = 1) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(d));

export function TongQuan({ kq }: { kq: KetQua }) {
  const t = kq.tong_quan!;
  const o = [
    ['Tổng số nốt', t.tong, '#e8edf2'], ['Lành tính', t.lanh, rgb(MAU_PL.lanh_tinh)],
    ['Ác tính', t.ac, rgb(MAU_PL.ac_tinh)], ['Chưa xác định', t.chua_xac_dinh, rgb(MAU_PL.chua_xac_dinh)],
    ['Phân đoạn thành công', t.phan_doan_thanh_cong, '#8fb8ff'],
  ] as const;
  return (
    <div className="card">
      <div className="card-h">TỔNG QUAN KẾT QUẢ AI</div>
      <div className="tq">
        {o.map(([k, v, c], i) => (<div key={k} className={'tq-o' + (i === 0 ? ' lon' : '')}>
          <div className="tq-v" style={{ color: c }}>{String(v).padStart(2, '0')}</div><div className="tq-k">{k}</div></div>))}
      </div>
      <div className="nho">Đếm theo tổn thương riêng biệt trong 3D (thành phần liên thông), không theo số lát.
        {kq.tien_xu_ly && ` Ứng viên: ${kq.tien_xu_ly.ung_vien_tho} thô → ${kq.tien_xu_ly.ung_vien_trong_phoi} trong phổi → ${kq.tien_xu_ly.ung_vien_sau_loc_kich_thuoc} sau lọc ≥ 20 voxel.`}</div>
    </div>
  );
}

export function DanhSachNot({ nots, selected, onSelect }: { nots: Not[]; selected: number | null; onSelect: (id: number) => void }) {
  if (!nots.length) return <div className="card nho">Mô hình không tìm thấy ứng viên nào sau lọc.</div>;
  return (
    <div className="card p0">
      <table className="bang">
        <thead><tr><th>ID</th><th>Vị trí</th><th>ĐK mm</th><th>TT mm³</th><th>HU TB</th><th>P ác</th><th>Phân loại</th><th>PĐ</th></tr></thead>
        <tbody>{nots.map(n => {
          const hu = n.hu_goc ?? n.hu_mo_hinh;
          return (<tr key={n.id} className={selected === n.id ? 'chon' : ''} onClick={() => onSelect(n.id)}>
            <td><span className="cham" style={{ background: rgb(MAU_PL[n.phan_loai]) }} />{n.ma.replace('Nodule ', 'N')}</td>
            <td>{n.thuy ?? '—'}</td><td>{f1(n.duong_kinh_mm)}</td><td>{f1(n.the_tich_mm3, 0)}</td><td>{f1(hu.tb, 0)}</td>
            <td>{(xacSuat(n) * 100).toFixed(1)}%</td>
            <td style={{ color: rgb(MAU_PL[n.phan_loai]) }}>{TEN_PL[n.phan_loai]}</td>
            <td title={n.trang_thai_phan_doan === 'thanh_cong' ? 'Phân đoạn thành công' : 'Mặt nạ không hiện trên lưới DICOM gốc'}>
              {n.trang_thai_phan_doan === 'thanh_cong' ? '✓' : '!'}</td>
          </tr>);
        })}</tbody>
      </table>
    </div>
  );
}

const Dong = ({ k, v, t }: { k: string; v: React.ReactNode; t?: string }) => (<div className="kv" title={t}><span>{k}</span><span>{v}</span></div>);

export function ChiTietNot({ n, meta, kq, area }: { n: Not; meta: Meta; kq: KetQua; area: number | null }) {
  const hu = n.hu_goc ?? n.hu_mo_hinh;
  const ng = n.nguong;
  const tt = kq.tien_trien;
  const track = tt?.tracks.find(t => t.diem.some(d => d.study_id === kq.study_id && d.nodule_id === n.id));
  const cap = tt?.cap.flatMap(c => c.cap_not).filter(c => c.track === track?.track) ?? [];
  const nhanMoc = (sid: string) => tt?.thoi_diem.find(t => t.study_id === sid)?.nhan ?? '';
  return (
    <div className="card">
      <div className="card-h" style={{ display: 'flex', justifyContent: 'space-between' }}>
        <span>{n.ma}</span><span style={{ color: rgb(MAU_PL[n.phan_loai]) }}>{TEN_PL[n.phan_loai]}</span></div>
      <div className="nhom">1 · Định danh</div>
      <Dong k="Vị trí giải phẫu" v={n.thuy ? `${n.thuy} · phổi ${n.phoi?.toLowerCase()}` : 'ngoài mặt nạ thùy'} t="Thùy chiếm đa số trong mặt nạ nốt (lungmask LTRCLobes)" />
      <Dong k="Tọa độ X, Y, Z (LPS)" v={n.tam_lps.map(v => v.toFixed(1)).join(', ') + ' mm'} />
      <Dong k="Voxel i, j, k" v={n.tam_chi_so_goc.map(v => v.toFixed(1)).join(', ')} />
      <Dong k="Lát chứa tâm nốt" v={`${n.lat_tam + 1} / ${meta.so_lat}`} />
      <Dong k="Số lát chứa nốt" v={`${n.so_lat}${n.cac_lat.length ? ` (lát ${n.cac_lat[0] + 1}–${n.cac_lat[n.cac_lat.length - 1] + 1})` : ''}`} />
      <div className="nhom">2 · Hình thái</div>
      <Dong k="Đường kính tương đương" v={`${f1(n.duong_kinh_mm)} mm`} t="2·(3V/4π)^(1/3), V trên lưới 0,7×0,7×2,0 mm — như ô 14" />
      <Dong k="Thể tích" v={`${f1(n.the_tich_mm3, 0)} mm³`} t={`${n.so_voxel_lv} voxel × 0,98 mm³ (lưới làm việc); trên lưới DICOM gốc: ${f1(n.the_tich_goc_mm3, 0)} mm³`} />
      <Dong k="HU TB / nhỏ nhất / lớn nhất" v={`${f1(hu.tb, 0)} / ${f1(hu.min, 0)} / ${f1(hu.max, 0)}`}
        t={n.hu_goc ? `Đo trên CT gốc. Trong không gian mô hình (cắt −1000..400): ${f1(n.hu_mo_hinh.tb, 0)} / ${f1(n.hu_mo_hinh.min, 0)} / ${f1(n.hu_mo_hinh.max, 0)}` : 'Trong không gian mô hình (cắt −1000..400 HU)'} />
      <Dong k="Kích thước bounding box" v={n.bbox_mm ? n.bbox_mm.map(v => v.toFixed(1)).join(' × ') + ' mm' : '—'} t="Theo trục chỉ số i × j × k của series" />
      <Dong k="Diện tích PĐ trên lát đang xem" v={area == null ? '—' : `${area.toFixed(1)} mm²`} t="Đếm trên mặt cắt của khung Nodule Detail" />
      <div className="nhom">3 · Dự đoán AI</div>
      <Dong k="Xác suất ác tính" v={<b>{(xacSuat(n) * 100).toFixed(1)}%</b>} t={n.p_hieu_chuan != null ? 'Đã hiệu chuẩn Platt trên tập val' : 'Xác suất thô, chưa hiệu chuẩn'} />
      <Dong k="Xác suất thô (sigmoid)" v={n.p_tho.toFixed(4)} />
      <Dong k="Nhãn phân loại" v={TEN_PL[n.phan_loai]} />
      <Dong k="Ngưỡng sử dụng" v={ng ? `${ng.gia_tri_tho.toFixed(4)} (thô)${ng.gia_tri_hieu_chuan != null ? ` ≈ ${(ng.gia_tri_hieu_chuan * 100).toFixed(1)}%` : ''}` : 'chưa thiết lập ngưỡng'} t={ng?.mo_ta} />
      <Dong k="Trạng thái dự đoán" v={n.ly_do_chua_xac_dinh ?? 'đã phân loại'} />
      <Dong k="Hiệu chuẩn" v={kq.mo_hinh?.hieu_chuan ? `Platt (val) · AUC val ${f1(kq.mo_hinh.checkpoint.auc_val ?? null, 4)}` : 'chưa có'} />
      <Dong k="Điểm phân đoạn TB" v={n.diem_pd.toFixed(3)} t="Xác suất trung bình của nhánh phân đoạn trong mặt nạ" />
      <Dong k="Trạng thái phân đoạn" v={n.trang_thai_phan_doan === 'thanh_cong' ? 'thành công' : 'không hiện trên lưới gốc'} />
      <div className="nhom">4 · Đánh giá tiến triển</div>
      {!track ? <div className="nho">Chưa đủ dữ liệu đánh giá tiến triển.</div> : (<>
        {track.diem.map(d => (<Dong key={d.study_id} k={`Thể tích ${nhanMoc(d.study_id)} (${fmtNgay(d.ngay)})`} v={`${d.the_tich_mm3.toFixed(0)} mm³`} />))}
        {cap.map((c, i) => (<div key={i} className="cap">
          <Dong k={`${nhanMoc(c.tu.study_id)} → ${nhanMoc(c.den.study_id)} · ${c.dt_ngay} ngày`} v={`${c.pct_do >= 0 ? '+' : ''}${c.pct_do.toFixed(1)}% (${{ tang: 'tăng', giam: 'giảm', on_dinh: 'ổn định' }[c.xu_huong_do]})`} t="Đo từ mặt nạ của mô hình" />
          <Dong k="Mô hình dự đoán log(V1/V0)" v={`${c.log_ty_le_mo_hinh.toFixed(3)} ≈ ${c.pct_mo_hinh >= 0 ? '+' : ''}${c.pct_mo_hinh.toFixed(1)}% · ${c.tang_truong_mo_hinh ? 'tăng trưởng ≥25%' : 'không tăng ≥25%'}`} />
          <Dong k="VDT (từ thể tích đo)" v={c.vdt_ngay == null ? 'không đổi' : `${c.vdt_ngay.toFixed(0)} ngày`} />
        </div>))}
        <DuongTheTich diem={track.diem} nhan={track.diem.map(d => nhanMoc(d.study_id))} />
      </>)}
    </div>
  );
}
