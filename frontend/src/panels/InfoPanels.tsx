import { useEffect, useState } from 'react';
import { api } from '../services/api';
import type { CaDaLuu, KetQua, KiemTra, Meta } from '../types';
import { DuongTheTich, SoSanhMoc, fmtNgay } from './Charts';

export function BangKiemTra({ ds }: { ds: KiemTra[] }) {
  const ky = { dat: '✓', canh_bao: '!', loi: '✗' } as const;
  return (<div className="kiemtra">{ds.map(k => (
    <div key={k.ma} className={'kt ' + k.ket_qua} title={k.chi_tiet}><span className="kt-i">{ky[k.ket_qua]}</span>
      <div><div>{k.ten}</div><div className="nho">{k.chi_tiet}</div></div></div>))}</div>);
}

export function ThongTinMoHinh({ sys, meta, kq }: { sys: any; meta: Meta | null; kq: KetQua | null }) {
  const m = sys?.mo_hinh;
  return (<>
    <div className="card">
      <div className="card-h">MÔ HÌNH</div>
      {!sys ? <div className="nho">Đang hỏi backend…</div> : !sys.san_sang ? (
        <div className="loi-box">Mô hình chưa sẵn sàng: {sys.loi}<div className="nho">{sys.huong_dan}</div></div>) : (<>
        <div className="kv"><span>Kiến trúc</span><span>MangDaNhiem3D · {(m.so_tham_so / 1e6).toFixed(2)} tr tham số</span></div>
        <div className="kv"><span>Nhánh</span><span>{Object.entries(m.nhanh).filter(([, v]) => v).map(([k]) => k).join(' · ')}</span></div>
        <div className="kv"><span>Checkpoint</span><span title={m.checkpoint.sha256}>{m.checkpoint.duong_dan.split('/').pop()} · {m.checkpoint.sha256.slice(0, 10)}…</span></div>
        <div className="kv"><span>AUC val (checkpoint này)</span><span>{m.checkpoint.auc_val?.toFixed(4) ?? 'chưa có cấu hình'}</span></div>
        <div className="kv"><span>Ngưỡng</span><span>{m.nguong ? `${m.nguong.mo_ta}: ${m.nguong.gia_tri_tho.toFixed(4)}` : 'chưa thiết lập'}</span></div>
        <div className="kv"><span>Tiền xử lý</span><span>{m.tien_xu_ly.buoc_luoi_mm.join('×')} mm · HU {m.tien_xu_ly.cua_so_hu.join('..')}</span></div>
        <div className="kv"><span>Khối trượt</span><span>{m.tien_xu_ly.khoi_truot.join('×')} · ngưỡng {m.tien_xu_ly.nguong_quet}</span></div>
        <div className="kv"><span>Thứ tự trục khối 64³</span><span>{m.thu_tu_truc_khoi}</span></div>
        <div className="kv"><span>Thiết bị</span><span>{m.thiet_bi}</span></div>
        <details><summary className="nho">Định nghĩa nạp từ ut_phoi.py ({m.dinh_nghia_da_nap.length})</summary>
          <div className="nho mono">{m.dinh_nghia_da_nap.map((d: any) => `dòng ${d.dong}: ${d.ten}`).join(' · ')}</div></details>
      </>)}
    </div>
    {meta && (<div className="card"><div className="card-h">KIỂM TRA DỮ LIỆU ĐẦU VÀO</div>
      {meta.ghi_chu.map((g, i) => <div key={i} className="nho canh">{g}</div>)}
      <BangKiemTra ds={meta.kiem_tra} /></div>)}
    {kq?.kiem_tra && (<div className="card"><div className="card-h">KIỂM TRA ĐỒNG BỘ KẾT QUẢ</div><BangKiemTra ds={kq.kiem_tra} />
      {kq.tien_xu_ly && <div className="nho">Lưới làm việc {kq.tien_xu_ly.luoi_lam_viec.join('×')} · {kq.tien_xu_ly.so_cua_so} cửa sổ quét ·
        mặt nạ lọc: {kq.tien_xu_ly.nguon_mat_na_phoi} · {kq.thoi_gian_s}s</div>}</div>)}
  </>);
}

export function TienTrienPanel({ meta, kq, onRun }: { meta: Meta; kq: KetQua | null; onRun: (ids: string[]) => void }) {
  const [ds, setDs] = useState<CaDaLuu[]>([]);
  const [chon, setChon] = useState<Set<string>>(new Set([meta.study_id]));
  useEffect(() => { api.studies().then(setDs).catch(() => setDs([])); }, [meta.study_id, kq?.thoi_diem]);
  const cung = ds.filter(c => c.benh_nhan.PatientID === meta.benh_nhan.PatientID).sort((a, b) => a.benh_nhan.ngay_chup.localeCompare(b.benh_nhan.ngay_chup));
  const tt = kq?.tien_trien;
  const toggle = (id: string) => setChon(s => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const hopLe = [...chon].filter(id => cung.find(c => c.study_id === id)?.da_phan_tich);
  return (<>
    <div className="card">
      <div className="card-h">CÁC LẦN CHỤP CỦA BỆNH NHÂN {meta.benh_nhan.PatientID}</div>
      {cung.map((c, i) => (<label key={c.study_id} className="ca">
        <input type="checkbox" checked={chon.has(c.study_id)} disabled={!c.da_phan_tich} onChange={() => toggle(c.study_id)} />
        <span>T{i} · {fmtNgay(c.benh_nhan.ngay_chup)}</span><span className="nho">{c.so_lat} lát · {c.da_phan_tich ? `${c.so_not} nốt` : 'chưa phân tích'}</span>
      </label>))}
      {hopLe.length < 2 && <div className="nho canh">Chưa đủ dữ liệu đánh giá tiến triển: cần ít nhất hai lần chụp đã phân tích
        của cùng bệnh nhân. Tải thêm các lần chụp T1, T2 (mở ca IDC hoặc tải DICOM), phân tích, rồi chọn ở đây.</div>}
      <button className="btn" disabled={hopLe.length < 2} onClick={() => onRun(hopLe)}>Chạy nhánh tiến triển</button>
      <div className="nho">Đăng ký cứng (Euler 3D, thông tin tương hỗ, trong phổi) · ghép nốt cách ≤ {String(tt?.quy_uoc?.nguong_ghep_mm ?? 10)} mm ·
        model.tien_trien(T0, T1, Δt) trên khối 64³ 1 mm quanh từng nốt.</div>
    </div>
    {tt && (<div className="card">
      <div className="card-h">KẾT QUẢ TIẾN TRIỂN</div>
      <SoSanhMoc moc={tt.thoi_diem} />
      {tt.cap.map((c, i) => (<div key={i} className="nho">{tt.thoi_diem.find(t => t.study_id === c.tu)?.nhan} → {tt.thoi_diem.find(t => t.study_id === c.den)?.nhan}:
        {' '}{c.dt_ngay} ngày · ghép {c.cap_not.length} nốt · MI {c.dang_ky.metric_mattes.toFixed(3)}</div>))}
      <table className="bang"><thead><tr><th>Track</th><th>Thể tích</th><th>Đo</th><th>Mô hình</th></tr></thead>
        <tbody>{tt.cap.flatMap(c => c.cap_not).map((c, i) => (<tr key={i}>
          <td>#{c.track}</td><td>{c.tu.the_tich_mm3.toFixed(0)} → {c.den.the_tich_mm3.toFixed(0)}</td>
          <td>{c.pct_do >= 0 ? '+' : ''}{c.pct_do.toFixed(0)}%</td><td>{c.pct_mo_hinh >= 0 ? '+' : ''}{c.pct_mo_hinh.toFixed(0)}%{c.tang_truong_mo_hinh ? ' ↑' : ''}</td></tr>))}</tbody></table>
      {tt.tracks.filter(t => t.diem.length > 1).slice(0, 4).map(t => (<DuongTheTich key={t.track} diem={t.diem}
        nhan={t.diem.map(d => tt.thoi_diem.find(x => x.study_id === d.study_id)?.nhan ?? '')} />))}
    </div>)}
  </>);
}
