/**
 * Cơ sở dữ liệu bệnh nhân của trang: bảng `benh_nhan` (db của artifact) + ảnh/kết quả trong kho tệp (assets).
 * Mỗi bản ghi là MỘT bệnh nhân; mỗi lần chụp có ảnh CT gốc (PNG 16-bit không mất dữ liệu, HU + 32768) và
 * một tệp JSON kết quả mô hình đã chạy sẵn (cùng định dạng KQN của trang).
 */
import { useEffect, useMemo, useState } from 'react';
import { fmtNgay } from './Charts';
import { giaiMaPng16 } from '../dicom/png16';
import { Volume, Vec3 } from '../viewers/mpr';
import type { CaCT } from '../dicom/series';
import type { KiemTra } from '../types';

export type AnhLat = { url: string; lat_dau: number; so_lat: number; bytes?: number };
export type LanChup = {
  moc: string; ngay: string; series: string; dims: number[]; spacing: number[]; origin: number[]; direction: number[];
  anh: AnhLat[]; ket_qua_url: string; so_not: number; so_ac: number; so_lanh: number; so_loai: number;
  /** Tóm tắt so sánh với tập test của lần chụp này. */
  tap_test?: { tong: number; ac: number; lanh: number; dung: number; tren_anh: number; tim_thay: number } | null;
  nhan_moc?: string; chi_khoi?: boolean; /** khối 64 mm: mã nốt LUNA25 + ngày */ khoa_not?: string | null;
};
export type BenhNhan = { ma: string; ten: string; nguon: string; nhom: 'test' | 'vi_du'; nhan_bn: string; mo_ta: string; lan_chup: LanChup[];
  tuoi?: number | null; gioi?: string | null;
  /** Mọi nốt của bệnh nhân trong tập test (kể cả nốt ở lần chụp không có ảnh). */
  test?: { tong: number; ac: number; lanh: number; dung: number; tren_anh: number; tim_thay: number; khoanh?: number; chi_khoi: boolean } | null };

export const TEN_NHAN_BN: Record<string, string> = {
  vi_du_nlst: 'Ví dụ NLST (DICOM gốc)', co_ac: 'Tập test · có nốt ÁC', chi_lanh: 'Tập test · chỉ nốt LÀNH', ung_thu: 'Ung thư phổi (NLST)', khong_ro: 'Chưa rõ',
};

/** Đọc bảng benh_nhan một lần cho cả phiên (subscribe trong effect, có hẹn giờ 10 s). */
export function useCSDL() {
  const [ds, setDs] = useState<BenhNhan[] | null>(null);
  const [tt, setTt] = useState<'dang' | 'ok' | 'khong_co' | 'cham' | 'loi'>('dang');
  const [ghiChu, setGhiChu] = useState<string | null>(null);
  useEffect(() => {
    let huy: (() => void) | undefined, huy2: (() => void) | undefined, xong = false;
    const hen = setTimeout(() => { if (!xong) setTt('cham'); }, 10000);
    (async () => {
      const db: any = await (window as any).claude?.use?.('db');
      if (!db) { xong = true; clearTimeout(hen); setTt('khong_co'); return; }
      huy2 = db.collection('thong_tin').onSnapshot((s: any) => {
        const d = s.docs.map((x: any) => x.data()).find((x: any) => x?.ma === 'tap_test'); setGhiChu(d?.ghi_chu ?? null);
      }, () => {});
      huy = db.collection('benh_nhan').onSnapshot((s: any) => {
        const v = s.docs.map((d: any) => d.data() as BenhNhan);
        setDs(v);
        if (!s.metadata.fromCache) { xong = true; clearTimeout(hen); setTt('ok'); }
      }, () => { xong = true; clearTimeout(hen); setTt('loi'); });
    })();
    return () => { clearTimeout(hen); huy?.(); huy2?.(); };
  }, []);
  return { ds, tt, ghiChu };
}

export function DanhSachBenhNhan({ ds, tt, dangMo, onMo, ghiChu }: { ds: BenhNhan[] | null; tt: string; dangMo: string | null; onMo: (b: BenhNhan, i: number) => void; ghiChu?: string | null }) {
  const [loc, setLoc] = useState<'tat_ca' | 'co_ac' | 'chi_lanh' | 'vi_du'>('tat_ca');
  const v = useMemo(() => (ds ?? []).filter(b => loc === 'tat_ca' || (loc === 'vi_du' ? b.nhom === 'vi_du' : b.nhan_bn === loc))
    .sort((a, b) => (a.nhom !== b.nhom ? (a.nhom === 'test' ? -1 : 1) : a.nhan_bn !== b.nhan_bn ? (a.nhan_bn === 'co_ac' ? -1 : 1)
      : (a.test?.chi_khoi ? 1 : 0) - (b.test?.chi_khoi ? 1 : 0) || a.ma.localeCompare(b.ma))), [ds, loc]);
  if (tt === 'khong_co') return <div className="card nho">Không đọc được cơ sở dữ liệu ở chế độ xem này (cần đăng nhập Claude và mở trang trong Claude).</div>;
  if (tt === 'loi') return <div className="card nho">Cơ sở dữ liệu đang không trả lời. Thử tải lại trang sau ít phút.</div>;
  if (!ds) return <div className="card nho">{tt === 'cham' ? 'Cơ sở dữ liệu trả lời chậm, đang chờ…' : 'Đang đọc cơ sở dữ liệu…'}</div>;
  const dem = (f: (b: BenhNhan) => boolean) => ds.filter(f).length;
  const tg = ds.filter(b => b.test).reduce((a, b) => ({ n: a.n + b.test!.tong, d: a.d + b.test!.dung, ac: a.ac + b.test!.ac }), { n: 0, d: 0, ac: 0 });
  return (<>
    {tg.n > 0 && <div className="tong-test">{dem(b => !!b.test)} bệnh nhân tập test · {tg.n} nốt ({tg.ac} ác, {tg.n - tg.ac} lành) ·
      mô hình (ô 10) phân loại đúng <b>{tg.d}/{tg.n}</b> nốt. Bấm một bệnh nhân để xem từng nốt: thực tế ↔ mô hình.
      {ghiChu && <div className="nho" style={{ marginTop: 4 }}>{ghiChu}</div>}</div>}
    <div className="loc-bn">{([['tat_ca', `Tất cả (${ds.length})`], ['co_ac', `Có nốt ác (${dem(b => b.nhan_bn === 'co_ac')})`],
      ['chi_lanh', `Chỉ nốt lành (${dem(b => b.nhan_bn === 'chi_lanh')})`], ['vi_du', `Ví dụ khác (${dem(b => b.nhom === 'vi_du')})`]] as const).map(([k, t]) => (
      <button key={k} className={'chip' + (loc === k ? ' on' : '')} onClick={() => setLoc(k)}>{t}</button>))}</div>
    <div className="ds-bn">{v.map(b => {
      const l = b.lan_chup[b.lan_chup.length - 1], tt = b.test;
      return (
        <button key={b.ma} className={'the-bn' + (dangMo === b.ma ? ' dang' : '')} disabled={!!dangMo} onClick={() => onMo(b, b.lan_chup.length - 1)}>
          <div className="tb-1"><b>{b.ten}</b><span className={'nhan-bn ' + b.nhan_bn}>{TEN_NHAN_BN[b.nhan_bn] ?? b.nhan_bn}</span></div>
          <div className="tb-2">{b.nguon}{b.gioi ? ` · ${b.gioi === 'Male' ? 'Nam' : b.gioi === 'Female' ? 'Nữ' : b.gioi}` : ''}{b.tuoi ? ` · ${b.tuoi} tuổi` : ''}
            {b.lan_chup.length > 1 ? ` · ${b.lan_chup.length} ${l.chi_khoi ? 'khối' : 'lần chụp'}` : l.ngay ? ` · ${fmtNgay(l.ngay)}` : ''} · {l.dims[0]}×{l.dims[1]}×{l.dims[2]}</div>
          {tt ? <div className="tb-3">Tập test: {tt.tong} nốt ({tt.ac} ác · {tt.lanh} lành) · mô hình phân loại đúng <b className={tt.dung === tt.tong ? 'xanh' : 'vang'}>{tt.dung}/{tt.tong}</b>
            {tt.chi_khoi ? ' · chỉ có khối 64 mm quanh nốt' : <> · quét toàn phổi khoanh được <b>{tt.khoanh ?? tt.tim_thay}/{tt.tren_anh}</b> nốt trên ảnh
              {(tt.khoanh ?? 0) > tt.tim_thay ? ` (bộ lọc mạch máu giữ ${tt.tim_thay})` : ''}</>}</div>
            : <div className="tb-3">Mô hình: <b>{l.so_not}</b> nốt ({l.so_ac} ác · {l.so_lanh} lành){l.so_loai ? ` · loại ${l.so_loai} vùng mạch máu` : ''}</div>}
          {dangMo === b.ma && <div className="tb-3 dang-tai">Đang tải ảnh…</div>}
        </button>);
    })}</div>
  </>);
}

/** Tải một lần chụp từ CSDL: ghép các PNG 16-bit thành khối HU gốc (không nội suy), đọc tệp kết quả mô hình. */
export async function taiLanChup(b: BenhNhan, l: LanChup, bao: (s: string) => void): Promise<{ ca: CaCT; kq: any }> {
  const [nx, ny, nz] = l.dims, N = nx * ny;
  const hu = new Int16Array(N * nz), daCo = new Uint8Array(nz);
  const tong = l.anh.reduce((a, x) => a + (x.bytes ?? 0), 0);
  let daTai = 0;
  const kqP = fetch(l.ket_qua_url).then(r => { if (!r.ok) throw new Error(`kết quả: HTTP ${r.status}`); return r.json(); });
  await Promise.all(l.anh.map(async a => {
    const r = await fetch(a.url);
    if (!r.ok) throw new Error(`ảnh lát ${a.lat_dau}: HTTP ${r.status}`);
    const buf = await r.arrayBuffer();
    daTai += buf.byteLength;
    bao(`Tải ảnh CT ${(daTai / 2 ** 20).toFixed(0)}${tong ? '/' + (tong / 2 ** 20).toFixed(0) : ''} MB…`);
    const g = await giaiMaPng16(buf);
    if (g.w !== nx || g.h !== ny * a.so_lat) throw new Error(`ảnh lát ${a.lat_dau}: kích thước ${g.w}×${g.h} không khớp ${nx}×${ny}×${a.so_lat}`);
    hu.set(g.hu, a.lat_dau * N);
    daCo.fill(1, a.lat_dau, a.lat_dau + a.so_lat);
  }));
  bao('Đọc kết quả mô hình…');
  const kq = await kqP;
  const thieu = nz - daCo.reduce((x, y) => x + y, 0);
  const kt: KiemTra[] = [
    { ma: 'nguon', ten: 'Nguồn ảnh', ket_qua: 'dat', chi_tiet: `${b.nguon} · lưu trong CSDL của trang dưới dạng PNG 16-bit không mất dữ liệu (HU + 32768)` },
    { ma: 'so_lat', ten: 'Đủ lát', ket_qua: thieu ? 'loi' : 'dat', chi_tiet: `${nz - thieu}/${nz} lát · ${l.anh.length} tệp ảnh` },
    { ma: 'kich_thuoc', ten: 'Kích thước & khoảng cách', ket_qua: 'dat', chi_tiet: `${nx}×${ny}×${nz} · ${l.spacing.map(x => +x.toFixed(4)).join(' × ')} mm` },
    { ma: 'series', ten: 'Kết quả mô hình thuộc đúng series', ket_qua: kq.series === l.series ? 'dat' : 'loi', chi_tiet: '…' + l.series.slice(-18) },
  ];
  if (thieu) throw new Error(`Thiếu ${thieu} lát khi ghép ảnh`);
  const vol = new Volume({ dims: l.dims as Vec3, spacing: l.spacing as Vec3, origin: l.origin as Vec3, direction: l.direction }, hu);
  const ca: CaCT = { vol, kiemTra: kt, so_lat: nz, khoang_cach: l.spacing[2], study: kq.study ?? '', series: l.series, ngay: l.ngay,
    patient: b.ma, gioi: b.gioi === 'Male' ? 'Nam' : b.gioi === 'Female' ? 'Nữ' : (b.gioi ?? ''), tuoi: b.tuoi ? `${b.tuoi} tuổi` : '', mo_ta: b.nguon, kernel: '', hang: '' };
  return { ca, kq };
}
