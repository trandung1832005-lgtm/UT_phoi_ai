/**
 * Trang dùng thử: đọc thư mục DICOM ngay trong trình duyệt (không tải lên đâu cả), dựng volume từ
 * các lát CT gốc, MPR có xoay trục, và chồng mọi DICOM SEG của cùng lần chụp — gồm SEG giải phẫu của
 * IDC (TotalSegmentator) và SEG kết quả AI do backend LungScan xuất ra.
 * Trang này KHÔNG chạy được mô hình (cần PyTorch + GPU ở backend) và không hiển thị số liệu AI nào khi chưa có.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { KetQua, Measure, Tool, ViewKey } from '../types';
import { MAU_PL, TEN_PL, xacSuat } from '../types';
import { DanhSachGon, NotNhung, ThongTinNot, TomTat } from '../panels/KetQuaDonGian';
import KQ_NHUNG from '../ket_qua_nhung.json';
import { PlaneKind, Vec3, Volume, LabelVolume, eulerToMatrix } from '../viewers/mpr';
import Viewport, { NhanHienThi } from '../viewers/Viewport';
import { StatusBar, ToolBar } from '../components/Chrome';
import { BangKiemTra } from '../panels/InfoPanels';
import { fmtNgay } from '../panels/Charts';
import { BenhNhan, DanhSachBenhNhan, taiLanChup, useCSDL } from '../panels/CSDL';
import { NotTest, TapTestPanel } from '../panels/TapTest';
import { CaCT, KetQuaSEG, SeriesInfo, StudyInfo, docNhanAI, docSEG, dungCT, lapChiMuc, tamNhan } from '../dicom/series';

const KEYS: ViewKey[] = ['axial', 'coronal', 'sagittal', 'detail'];
const bon = <T,>(v: T) => ({ axial: v, coronal: v, sagittal: v, detail: v });
const vongGoc = (d: number) => ((((d + 180) % 360) + 360) % 360) - 180;
const laPhoi = (s: string) => /lung|lobe/i.test(s);
/** Kết quả mô hình đã chạy sẵn (numpy, trọng số dn_day_du.pt) cho các series trong KQ_NHUNG — áp khi mở đúng series. */
type KQN = { series: string; study: string; ngay: string; moc: string; checkpoint: string; sha256: string; cach_chay: string;
  so_de_xuat: number; so_mo_hinh_khoanh: number; thoi_gian_s: number; da_loai: { id_goc: number; thuy: string | null; ly_do: string }[]; tong_quan: KetQua['tong_quan']; nots: NotNhung[]; ghi_chu: string[];
  /** Chỉ có ở bệnh nhân tập test: từng nốt của tập test — nhãn thật, xác suất ô 10, trang quét phổi có tìm ra không. */
  tap_test?: NotTest[]; chi_khoi?: boolean;
  /** Vùng mô hình đã khoanh nhưng bộ lọc mạch máu loại (hiện khi bật "Hiện vùng bị lọc"). */
  vung_loai?: { id: number; id_goc: number; tam_lps: Vec3; duong_kinh_mm: number; p_tho: number; ly_do: string; vi_tri: string; voxel_goc: number[] }[] };
const DS_KQ = (KQ_NHUNG as unknown as KQN[]);

async function layTuDrop(dt: DataTransfer): Promise<File[]> {
  const out: File[] = [];
  const di = async (e: any): Promise<void> => {
    if (e.isFile) { out.push(await new Promise<File>((r, j) => e.file(r, j))); return; }
    const rd = e.createReader();
    for (;;) {
      const lo: any[] = await new Promise((r, j) => rd.readEntries(r, j));
      if (!lo.length) break;
      for (const x of lo) await di(x);
    }
  };
  for (const it of [...dt.items]) { const e = (it as any).webkitGetAsEntry?.(); if (e) await di(e); }
  return out;
}

export default function TrialPage() {
  const [studies, setStudies] = useState<StudyInfo[]>([]);
  const [boQua, setBoQua] = useState(0);
  const [ca, setCa] = useState<CaCT | null>(null);
  const [seg, setSeg] = useState<{ se: SeriesInfo; kq: KetQuaSEG; cungSeries: boolean } | null>(null);
  const [lab, setLab] = useState<LabelVolume | null>(null);
  const [hien, setHien] = useState<Set<number>>(new Set());
  const [cross, setCross] = useState<Vec3>([0, 0, 0]);
  const [focus, setFocus] = useState<Record<ViewKey, Vec3>>(bon<Vec3>([0, 0, 0]));
  const [zoom, setZoom] = useState<Record<ViewKey, number>>(bon(1));
  const [rot, setRot] = useState({ x: 0, y: 0, z: 0 });
  const [wl, setWl] = useState({ w: 1500, l: -600 });
  const [tool, setTool] = useState<Tool>('crosshair');
  const [toggles, setToggles] = useState({ seg: true, bbox: false, labels: false });
  const [pixelGoc, setPixelGoc] = useState(true);
  const [sel, setSel] = useState<number | null>(null);
  const [measures, setMeasures] = useState<Measure[]>([]);
  const [detailPlane, setDetailPlane] = useState<PlaneKind>('axial');
  const [tab, setTab] = useState<'bn' | 'dl' | 'nhan' | 'ai' | 'kt'>('ai');
  const [ban, setBan] = useState<string | null>(null);
  const [loi, setLoi] = useState<string | null>(null);
  const [keo, setKeo] = useState(false);
  const [tamSeg, setTamSeg] = useState<Map<number, Vec3>>(new Map());
  const [lop, setLop] = useState<'ai' | 'seg'>('ai');
  const [area, setArea] = useState<number | null>(null);
  const [cheDo, setCheDo] = useState<'csdl' | 'moi'>('csdl');          // 2 chức năng: bệnh nhân trong CSDL / bệnh nhân mới
  const [bnDang, setBnDang] = useState<BenhNhan | null>(null);
  const [kqRieng, setKqRieng] = useState<KQN | null>(null);
  const [dangMo, setDangMo] = useState<string | null>(null);
  const [hienLoai, setHienLoai] = useState(false);
  const csdl = useCSDL();
  const thuMuc = useRef<HTMLInputElement>(null);
  const R = useMemo(() => eulerToMatrix(rot.x, rot.y, rot.z), [rot]);
  const vol = ca?.vol ?? null;
  const kqn = useMemo(() => (ca ? (kqRieng?.series === ca.series ? kqRieng : DS_KQ.find(k => k.series === ca.series) ?? null) : null), [ca, kqRieng]);
  const aiKq = useMemo(() => kqn && { nots: kqn.nots }, [kqn]);
  // các lần chụp trong thư mục đã mở có kết quả mô hình chạy sẵn → nút chuyển T0/T1
  const mocCo = useMemo(() => studies.flatMap(st => st.series.filter(se => se.modality === 'CT' && DS_KQ.some(k => k.series === se.uid))
    .map(se => ({ st, se, k: DS_KQ.find(k => k.series === se.uid)! }))), [studies]);
  const labAI = useMemo(() => {
    if (!kqn || !ca) return null;
    const d = new Uint16Array(ca.vol.data.length);
    if (hienLoai) for (const v of kqn.vung_loai ?? []) for (const q of v.voxel_goc) if (!d[q]) d[q] = v.id;
    for (const n of kqn.nots) for (const q of n.voxel_goc) d[q] = n.id;
    return new LabelVolume(ca.vol.dims, d);
  }, [kqn, ca, hienLoai]);
  const dungAI = lop === 'ai' && !!labAI;
  /** khối 64 mm (K1, K2…) của bệnh nhân đang mở: mã nốt + ngày → tên nút */
  const khoiCua = useMemo(() => new Map((bnDang?.lan_chup ?? []).filter(l => l.chi_khoi && l.khoa_not).map(l => [l.khoa_not!, l.moc] as [string, string])), [bnDang]);

  const datLai = useCallback((v: Volume | null = vol) => {
    if (!v) return;
    const c = v.center();
    setCross(c); setFocus(bon(c)); setZoom(bon(1)); setRot({ x: 0, y: 0, z: 0 }); setWl({ w: 1500, l: -600 });
  }, [vol]);

  const moSEG = useCallback(async (se: SeriesInfo, ct: CaCT) => {
    setBan(`Giải mã ${se.mo_ta || 'DICOM SEG'}…`); setLoi(null);
    try {
      const kq = await docSEG(se.files[0].file, ct.vol);
      setSeg({ se, kq, cungSeries: se.refSeries.includes(ct.series) });
      setLab(new LabelVolume(ct.vol.dims, kq.nhan));
      setHien(new Set(kq.segs.filter(s => s.soVoxel > 0 && (kq.laAI || laPhoi(s.nhan))).map(s => s.so)));
      setTamSeg(new Map());
      if (!DS_KQ.some(k => k.series === ct.series)) {           // series có kết quả mô hình: giữ màn hình nốt AI
        setToggles(t => ({ ...t, seg: true, bbox: kq.laAI, labels: kq.laAI })); setSel(null); setTab(kq.laAI ? 'ai' : 'nhan');
      }
    } catch (e: any) { setLoi(`Không chồng được SEG: ${e.message}`); }
    setBan(null);
  }, []);

  const moCT = useCallback(async (se: SeriesInfo, st: StudyInfo, tuDongSeg = true) => {
    setLoi(null); setSeg(null); setLab(null); setSel(null); setMeasures([]);
    try {
      const c = await dungCT(se, (d, n) => setBan(`Đọc ${d}/${n} lát CT gốc…`));
      setCa(c); datLai(c.vol); setBan(null);
      const s2 = st.series.filter(x => x.modality === 'SEG');
      const uu = s2.find(x => x.refSeries.includes(se.uid)) ?? (tuDongSeg ? s2[0] : undefined);
      if (uu && tuDongSeg) await moSEG(uu, c);
    } catch (e: any) { setLoi(e.message); setBan(null); }
  }, [datLai, moSEG]);

  /** Chức năng 1: mở bệnh nhân đã lưu trong CSDL — không cần chọn thư mục. */
  const moBN = useCallback(async (b: BenhNhan, i: number) => {
    setDangMo(b.ma); setLoi(null); setSeg(null); setLab(null); setSel(null); setMeasures([]); setStudies([]);
    try {
      const { ca: c, kq } = await taiLanChup(b, b.lan_chup[i], setBan);
      setCheDo('csdl'); setBnDang(b); setKqRieng(kq as KQN); setCa(c); datLai(c.vol); setTab('ai');
    } catch (e: any) { setLoi(`Không mở được ${b.ten}: ${e.message}`); }
    setBan(null); setDangMo(null);
  }, [datLai]);

  const napThuMuc = useCallback(async (files: File[]) => {
    if (!files.length) return;
    setCheDo('moi'); setBnDang(null); setKqRieng(null);
    setLoi(null); setCa(null); setSeg(null); setLab(null);
    const { studies: s, boQua: b } = await lapChiMuc(files, (d, n) => setBan(`Đọc header ${d}/${n} file…`));
    setStudies(s); setBoQua(b); setBan(null); setTab('ai');
    if (!s.length) { setLoi('Không tìm thấy file DICOM nào trong thư mục.'); return; }
    // Có kết quả mô hình chạy sẵn → mở lần chụp MỚI NHẤT có kết quả (nơi có dự đoán thể tích tương lai)
    const coKq = s.flatMap(st => st.series.filter(se => se.modality === 'CT' && DS_KQ.some(k => k.series === se.uid)).map(se => ({ st, se })));
    if (coKq.length) { const m = coKq[coKq.length - 1]; await moCT(m.se, m.st); return; }
    // Không có: mở CT đầu tiên của lần chụp sớm nhất — ưu tiên series có SEG tham chiếu tới
    const st = s[0], cts = st.series.filter(x => x.modality === 'CT' && x.files.length > 5);
    const coSeg = cts.find(c => st.series.some(x => x.modality === 'SEG' && x.refSeries.includes(c.uid)));
    if (coSeg ?? cts[0]) await moCT(coSeg ?? cts[0], st);
  }, [moCT]);

  const nhan = useMemo(() => {
    const m = new Map<number, NhanHienThi>();
    if (dungAI && aiKq) {
      if (hienLoai) for (const v of kqn?.vung_loai ?? []) m.set(v.id, { mau: [150, 150, 160], dong1: `#${String(v.id_goc).padStart(2, '0')} bị lọc`,
        dong2: sel === v.id ? `Ø ${v.duong_kinh_mm.toFixed(1)} mm · p ${(v.p_tho * 100).toFixed(0)}%` : undefined });
      for (const n of aiKq.nots) m.set(n.id, { mau: MAU_PL[n.phan_loai], dong1: `N${String(n.id).padStart(2, '0')}  ${TEN_PL[n.phan_loai]} ${(xacSuat(n) * 100).toFixed(0)}%`,
        dong2: `Ø ${n.duong_kinh_mm.toFixed(1)} mm${n.tt ? ` · 1 năm: ${n.tt.V_du_doan.toFixed(0)} mm³` : ''}` });
      return m;
    }
    if (!seg || !ca) return m;
    const vox = ca.vol.spacing[0] * ca.vol.spacing[1] * ca.vol.spacing[2];
    for (const s of seg.kq.segs) {
      if (!hien.has(s.so)) continue;
      const ai = docNhanAI(s.nhan);
      m.set(s.so, ai ? { mau: MAU_PL[ai.phan_loai] ?? s.mau, dong1: `N${String(ai.id).padStart(2, '0')}  ${TEN_PL[ai.phan_loai] ?? ai.phan_loai}`, dong2: `${(ai.p * 100).toFixed(1)}% · ${ai.dk.toFixed(1)} mm` }
        : { mau: s.mau, dong1: s.nhan, dong2: `${(s.soVoxel * vox / 1000).toFixed(1)} mL` });
    }
    return m;
  }, [seg, hien, ca, dungAI, aiKq, hienLoai, kqn, sel]);

  const chon = useCallback((so: number) => {
    if (dungAI && aiKq) {
      const v = kqn?.vung_loai?.find(x => x.id === so);
      if (v) { setSel(so); setCross(v.tam_lps); setFocus(bon(v.tam_lps)); return; }
      const n = aiKq.nots.find(x => x.id === so); if (!n) return;
      setSel(so); setCross(n.tam_lps); setFocus(bon(n.tam_lps)); setZoom(z => ({ ...z, detail: 1 })); setTab('ai'); return;
    }
    if (!seg || !ca) return;
    let t = tamSeg.get(so);
    if (!t) { const r = tamNhan(seg.kq.nhan, ca.vol, so); if (!r) return; t = r.tam; setTamSeg(m => new Map(m).set(so, t!)); }
    setSel(so); setCross(t); setFocus(bon(t)); setHien(h => new Set(h).add(so));
  }, [seg, ca, tamSeg, dungAI, aiKq, kqn]);

  const vp = (kind: ViewKey) => {
    if (!vol) return null;
    const d = kind === 'detail';
    const nAI = dungAI && sel != null ? (aiKq?.nots?.find(x => x.id === sel) ?? kqn?.vung_loai?.find(x => x.id === sel)) : undefined;
    const tamChon = nAI ? nAI.tam_lps : sel != null ? tamSeg.get(sel) : undefined;
    return (
      <Viewport key={kind} kind={kind} plane={d ? detailPlane : (kind as PlaneKind)} vol={vol} lab={dungAI ? labAI : lab} R={R}
        cross={cross} focus={d ? (tamChon ?? cross) : focus[kind]} zoom={zoom[kind]}
        fovMM={d ? (nAI ? Math.min(90, Math.max(25, nAI.duong_kinh_mm * 3.5)) : 70) : undefined} onArea={d ? setArea : undefined}
        wl={wl} tool={tool} pixelGoc={pixelGoc} toggles={toggles} nhan={nhan} selected={sel} measures={measures}
        onCross={setCross} onFocus={p => setFocus(f => ({ ...f, [kind]: p }))} onZoom={z => setZoom(o => ({ ...o, [kind]: Math.min(40, Math.max(0.2, z)) }))}
        onWL={(w, l) => setWl({ w, l })} onRotate={(a, g) => setRot(r => ({ ...r, [a]: vongGoc(r[a] + g) }))}
        onSelect={chon} onMeasure={m => setMeasures(x => [...x, m])}
        extra={d ? (<span className="vp-sw">{(['axial', 'coronal', 'sagittal'] as PlaneKind[]).map(k => (
          <button key={k} className={detailPlane === k ? 'on' : ''} onClick={() => setDetailPlane(k)}>{k[0].toUpperCase()}</button>))}</span>) : undefined} />
    );
  };

  useEffect(() => {
    setHienLoai(false);
    if (kqn) { setLop('ai'); setToggles(t => ({ ...t, seg: true, bbox: true, labels: true })); setTab('ai'); setSel(null); }
    const t0 = kqn?.tap_test?.find(t => t.tren_anh && t.tam_lps);
    if (t0?.tam_lps) { setCross(t0.tam_lps); setFocus(bon(t0.tam_lps)); return; }   // bệnh nhân tập test: mở ở nốt của tập test
    if (kqn?.nots.length) {                                     // mở sẵn ở nốt có xác suất ác cao nhất để thấy ngay nốt nằm đâu
      const n = [...kqn.nots].sort((a, b) => xacSuat(b) - xacSuat(a))[0];
      setCross(n.tam_lps); setFocus(bon(n.tam_lps));
    }
  }, [kqn]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') setSel(null); };
    window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k);
  }, []);

  const stCa = studies.find(s => s.uid === ca?.study);
  const aiNots = seg?.kq.laAI ? seg.kq.segs.map(s => ({ s, ai: docNhanAI(s.nhan) })).filter(x => x.ai) : [];
  const vox = vol ? vol.spacing[0] * vol.spacing[1] * vol.spacing[2] : 0;
  return (
    <div className="app" onDragOver={e => { e.preventDefault(); setKeo(true); }} onDragLeave={() => setKeo(false)}
      onDrop={async e => { e.preventDefault(); setKeo(false); napThuMuc(await layTuDrop(e.dataTransfer)); }}>
      <header className="top">
        <div className="logo"><svg width="22" height="22" viewBox="0 0 24 24"><path d="M12 3v7M12 10c-3 0-4 2-6 5-1.5 2.3-1 5 1.5 5S11 17 12 13c1 4 2 7 4.5 7s3-2.7 1.5-5c-2-3-3-5-6-5z" fill="none" stroke="#5fb0ff" strokeWidth="1.8" /></svg>
          <span>LungScan<b>AI</b></span><span className="tag">DÙNG THỬ</span></div>
        <div className="bn">
          <div><span>Bệnh nhân</span><b>{ca ? `${ca.patient || '—'}${ca.gioi ? ' · ' + ca.gioi : ''}${ca.tuoi ? ' · ' + ca.tuoi : ''}` : '—'}</b></div>
          <div><span>Study</span><b title={ca?.study}>{ca ? '…' + ca.study.slice(-18) : '—'}</b></div>
          <div><span>Series</span><b title={ca?.series}>{ca ? '…' + ca.series.slice(-18) : '—'}</b></div>
          <div><span>Ngày chụp</span><b>{ca ? fmtNgay(ca.ngay) : '—'}</b></div>
        </div>
        <div className="nut">
          <input ref={thuMuc} type="file" multiple style={{ display: 'none' }} {...({ webkitdirectory: '', directory: '' } as any)}
            onChange={e => { if (e.target.files) napThuMuc([...e.target.files]); e.target.value = ''; }} />
          <button className={'btn' + (cheDo === 'csdl' ? ' chinh' : '')} onClick={() => { if (vol) setTab('bn'); else setCheDo('csdl'); }}>Bệnh nhân tập test (CSDL)</button>
          <button className={'btn' + (cheDo === 'moi' ? ' chinh' : '')} onClick={() => thuMuc.current?.click()}>Bệnh nhân mới…</button>
        </div>
      </header>
      <ToolBar tool={tool} setTool={setTool} toggles={toggles} setToggle={k => setToggles(t => ({ ...t, [k]: !t[k] }))}
        onReset={() => datLai()} onClearMeasure={() => setMeasures([])} />
      <main className="center">
        <div className="strip">
          {(['x', 'y', 'z'] as const).map(a => (<label key={a} className="rot">Xoay {a.toUpperCase()}
            <input type="range" min={-180} max={180} value={rot[a]} onChange={e => setRot(r => ({ ...r, [a]: +e.target.value }))} />
            <span>{rot[a].toFixed(0)}°</span></label>))}
          <span className="sp" />
          <button className={'chip' + (pixelGoc ? ' on' : '')} onClick={() => setPixelGoc(true)} title="Mỗi pixel = giá trị HU của một voxel gốc">Pixel gốc</button>
          <button className={'chip' + (!pixelGoc ? ' on' : '')} onClick={() => setPixelGoc(false)}>Nội suy mượt</button>
          <span className="vach" />
          {([['Phổi', 1500, -600], ['Trung thất', 400, 40], ['Xương', 1800, 400]] as const).map(([t, w, l]) => (
            <button key={t} className={'chip' + (wl.w === w && wl.l === l ? ' on' : '')} onClick={() => setWl({ w, l })}>{t}</button>))}
        </div>
        {!vol ? (
          <div className="trang-dau">
            <section className="cn">
              <div className="cn-h"><span className="so">1</span><div><h2>Bệnh nhân tập test (CSDL)</h2>
                <p>Ảnh CT gốc và kết quả mô hình đã lưu sẵn trong cơ sở dữ liệu của trang. Bấm một bệnh nhân để mở — không cần chọn thư mục.</p></div></div>
              {ban && dangMo && <div className="canh-box">{ban}</div>}
              {loi && cheDo === 'csdl' && <div className="loi-box">{loi}</div>}
              <DanhSachBenhNhan ds={csdl.ds} tt={csdl.tt} dangMo={dangMo} onMo={moBN} ghiChu={csdl.ghiChu} />
            </section>
            <section className={'cn tha' + (keo ? ' keo' : '')} onClick={() => !dangMo && thuMuc.current?.click()}>
              <div className="cn-h"><span className="so">2</span><div><h2>Bệnh nhân mới</h2>
                <p>Chọn hoặc kéo thả thư mục DICOM. Tệp được đọc ngay trên máy bạn, không tải lên đâu cả.</p></div></div>
              <h3>{!dangMo && ban ? ban : 'Kéo thả thư mục vào đây'}</h3>
              <p className="nho">Trang này hiện ảnh gốc của bệnh nhân mới nhưng <b>không chạy được mô hình</b> (cần PyTorch ở backend):
                kết quả ghi "chưa phân tích" cho tới khi backend chạy xong. Nếu thư mục có DICOM SEG do backend xuất ra, trang đọc kết quả từ đó.</p>
              <button className="btn chinh" disabled={!!dangMo}>Chọn thư mục…</button>
              {loi && cheDo === 'moi' && <div className="loi-box">{loi}</div>}
            </section>
          </div>
        ) : <div className="grid">{KEYS.map(vp)}</div>}
      </main>
      <aside className="right">
        <div className="tabs">{([['bn', 'Bệnh nhân'], ['ai', 'Kết quả'], ['dl', 'Dữ liệu'], ['kt', 'Kiểm tra']] as const).map(([k, t]) => (
          <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{t}</button>))}</div>
        <div className="scroll">
          {ban && (vol || dangMo) && <div className="canh-box">{ban}</div>}
          {loi && vol && <div className="loi-box" onClick={() => setLoi(null)}>{loi}</div>}
          {tab === 'bn' && <DanhSachBenhNhan ds={csdl.ds} tt={csdl.tt} dangMo={dangMo} onMo={moBN} ghiChu={csdl.ghiChu} />}
          {tab === 'dl' && bnDang && <div className="card nho">{bnDang.ten} · {bnDang.nguon}. {bnDang.mo_ta} Ảnh lấy từ CSDL của trang, không cần thư mục.</div>}
          {tab === 'dl' && !bnDang && (!studies.length ? <div className="card nho">Chưa mở thư mục.</div> : (<>
            <div className="card nho">{studies.reduce((a, s) => a + s.series.reduce((b, x) => b + x.files.length, 0), 0)} file DICOM ·
              {' '}{studies.length} lần chụp{boQua ? ` · bỏ qua ${boQua} file không phải DICOM (vd .crswap)` : ''}</div>
            {studies.map((st, i) => (<div key={st.uid} className="card">
              <div className="card-h">T{i} · {fmtNgay(st.ngay)} · BN {st.patient}</div>
              {st.series.map(se => {
                const dang = ca?.series === se.uid, segDang = seg?.se.uid === se.uid;
                return (<div key={se.uid} className={'se' + (dang || segDang ? ' dang' : '')}>
                  <span className={'mod m-' + se.modality}>{se.modality}</span>
                  <div className="se-t"><div>{se.mo_ta || '(không mô tả)'}</div>
                    <div className="nho">{se.files.length} file{se.refSeries.length ? ` · tham chiếu …${se.refSeries[0].slice(-8)}` : ''} · …{se.uid.slice(-8)}</div></div>
                  {se.modality === 'CT' && <button className="btn nho2" disabled={dang} onClick={() => moCT(se, st)}>{dang ? 'Đang xem' : 'Mở'}</button>}
                  {se.modality === 'SEG' && ca?.study === st.uid && <button className="btn nho2" disabled={segDang} onClick={() => moSEG(se, ca)}>{segDang ? 'Đang chồng' : 'Chồng lên'}</button>}
                </div>);
              })}
            </div>))}
          </>))}
          {tab === 'nhan' && (!seg ? <div className="card nho">Chưa chồng DICOM SEG nào. Chọn "Chồng lên" ở tab Dữ liệu.</div> : (<div className="card p0">
            <div style={{ padding: 10 }}>
              <div className="card-h">{seg.se.mo_ta || 'DICOM SEG'}</div>
              <div className="nho">{seg.kq.segs.length} cấu trúc · {seg.kq.khung} khung · {seg.kq.khungLech} khung không khớp lát ·
                {seg.cungSeries ? ' tham chiếu đúng series CT đang xem' : ' tham chiếu series CT khác cùng lần chụp — mọi khung trùng lưới voxel của series này'}</div>
              {!seg.kq.laAI && <div className="nho canh">Đây là phân đoạn GIẢI PHẪU có sẵn trong dữ liệu IDC, không phải kết quả mô hình nốt phổi của bạn.</div>}
              <div className="hang2">
                <button className="chip" onClick={() => setHien(new Set(seg.kq.segs.filter(s => s.soVoxel && laPhoi(s.nhan)).map(s => s.so)))}>Chỉ phổi</button>
                <button className="chip" onClick={() => setHien(new Set(seg.kq.segs.filter(s => s.soVoxel).map(s => s.so)))}>Tất cả</button>
                <button className="chip" onClick={() => setHien(new Set())}>Ẩn hết</button>
              </div>
            </div>
            <table className="bang"><thead><tr><th></th><th>Cấu trúc</th><th>Thể tích</th></tr></thead>
              <tbody>{seg.kq.segs.filter(s => s.soVoxel > 0).map(s => (<tr key={s.so} className={sel === s.so ? 'chon' : ''}>
                <td><input type="checkbox" checked={hien.has(s.so)} onChange={() => setHien(h => { const n = new Set(h); n.has(s.so) ? n.delete(s.so) : n.add(s.so); return n; })} /></td>
                <td onClick={() => chon(s.so)}><span className="cham" style={{ background: `rgb(${s.mau})` }} />{s.nhan}</td>
                <td onClick={() => chon(s.so)}>{(s.soVoxel * vox / 1000).toFixed(1)} mL</td></tr>))}</tbody></table>
          </div>))}
          {tab === 'ai' && aiKq && kqn && ca ? (<>
            {bnDang && bnDang.lan_chup.length > 1 && <div className="moc-sw">{bnDang.lan_chup.map((l, i) => (
              <button key={l.series} className={ca.series === l.series ? 'on' : ''} disabled={ca.series === l.series || !!dangMo} onClick={() => moBN(bnDang, i)}>
                {l.moc} · {fmtNgay(l.ngay)}<small>{l.nhan_moc ?? `${l.so_not} nốt`}</small></button>))}</div>}
            {!bnDang && mocCo.length > 1 && <div className="moc-sw">{mocCo.map(m => (
              <button key={m.se.uid} className={ca.series === m.se.uid ? 'on' : ''} disabled={ca.series === m.se.uid} onClick={() => moCT(m.se, m.st)}>
                {m.k.moc} · {fmtNgay(m.k.ngay)}<small>{m.k.nots.length} nốt</small></button>))}</div>}
            {kqn.tap_test && <TapTestPanel ds={kqn.tap_test} chiKhoi={!!kqn.chi_khoi} khoi={khoiCua} onToi={t => {
              if (!t.tren_anh && bnDang && khoiCua.has(t.nodule + t.ngay)) { const m = khoiCua.get(t.nodule + t.ngay); moBN(bnDang, bnDang.lan_chup.findIndex(l => l.moc === m)); return; }
              const v = t.vung_loai_id != null ? kqn.vung_loai?.find(x => x.id === t.vung_loai_id) : undefined;
              if (t.not_id != null) { setLop('ai'); chon(t.not_id); }
              else if (v) { setLop('ai'); setHienLoai(true); setToggles(o => ({ ...o, seg: true, bbox: true, labels: true })); setSel(v.id); setCross(v.tam_lps); setFocus(bon(v.tam_lps)); }
              else if (t.tam_lps) { setSel(null); setCross(t.tam_lps); setFocus(bon(t.tam_lps)); }
            }} />}
            {!!kqn.vung_loai?.length && <div className="hang2 loai-sw">
              <button className={'chip' + (hienLoai ? ' on' : '')} onClick={() => setHienLoai(h => !h)}>
                {hienLoai ? 'Ẩn' : 'Hiện'} {kqn.vung_loai.length} vùng mô hình khoanh nhưng bộ lọc mạch máu đã loại</button></div>}
            {sel != null && kqn.vung_loai?.find(x => x.id === sel) && (() => { const v = kqn.vung_loai!.find(x => x.id === sel)!; return (
              <div className="card vung-loc"><div className="card-h">VÙNG #{String(v.id_goc).padStart(2, '0')} — MÔ HÌNH KHOANH, BỘ LỌC ĐÃ LOẠI</div>
                <div className="nho">{v.vi_tri} · Ø {v.duong_kinh_mm.toFixed(1).replace('.', ',')} mm · xác suất ác mô hình tính trên trang {(v.p_tho * 100).toFixed(1).replace('.', ',')}%</div>
                <div className="canh">Lý do bộ lọc loại: {v.ly_do}</div>
                <div className="nho">Bộ lọc này do trang thêm vào để không báo nhầm mạch máu, không phải một phần của mô hình.</div></div>); })()}
            {kqn.chi_khoi ? <div className="card nho">Bệnh nhân này không có CT đầy đủ: ảnh là khối 64 × 64 × 64 mm quanh nốt mà ô 10 đã chấm điểm
              (giá trị HU gốc từ cache <code>luna25_iso64.npy</code>, 1 mm/voxel). Nốt nằm ở tâm khối (giao điểm hai đường chữ thập).
              Không có cả lá phổi nên trang không chạy bước quét tìm nốt cho bệnh nhân này.</div> : (<>
            {kqn.tap_test && <div className="card-h ngan">KẾT QUẢ QUÉT TOÀN PHỔI TRÊN TRANG</div>}
            <TomTat nots={kqn.nots} ngay={kqn.ngay} soLoai={kqn.da_loai.length} />
            {dungAI && sel != null && kqn.nots.find(x => x.id === sel) &&
              <ThongTinNot n={kqn.nots.find(x => x.id === sel)!} soLat={ca.so_lat} ngay={kqn.ngay} />}
            {kqn.nots.length > 0 && <div className="nho goi-y">Bấm một nốt trong danh sách hoặc trên ảnh để xem thông tin.</div>}
            <DanhSachGon nots={kqn.nots} soLoai={kqn.da_loai.length} chon={dungAI ? sel : null} onChon={id => { setLop('ai'); chon(id); }} />
            </>)}
            <details className="card nho">
              <summary>Cách mô hình chạy & giới hạn</summary>
              <div>MangDaNhiem3D (<code>ut_phoi.py</code>) · <code>{kqn.checkpoint}</code> sha256 {kqn.sha256.slice(0, 12)}… · {kqn.cach_chay} ·
                {' '}{kqn.so_de_xuat} điểm đề xuất → {kqn.so_mo_hinh_khoanh} điểm mô hình khoanh được → {kqn.nots.length + kqn.da_loai.length} vùng sau gộp trùng → loại {kqn.da_loai.length} vùng mạch máu/rốn phổi → {kqn.nots.length} nốt · {Math.round(kqn.thoi_gian_s / 60)} phút</div>
              {kqn.ghi_chu.map((g, i) => <div key={i} className="canh">⚠ {g}</div>)}
              {kqn.da_loai.length > 0 && <div className="da-loai"><b>Vùng đã loại ({kqn.da_loai.length}):</b>
                {kqn.da_loai.map(x => <div key={x.id_goc}>#{String(x.id_goc).padStart(2, '0')} {x.thuy ?? '—'}: {x.ly_do}</div>)}</div>}
              <div className="hang2">
                <button className={'chip' + (lop === 'ai' ? ' on' : '')} onClick={() => { setLop('ai'); setToggles(t => ({ ...t, bbox: true, labels: true })); }}>Hiện nốt</button>
                <button className={'chip' + (lop === 'seg' ? ' on' : '')} disabled={!seg} onClick={() => { setLop('seg'); setSel(null); }}>Hiện thùy phổi (SEG IDC)</button>
              </div>
            </details>
          </>) : tab === 'ai' && !ca ? (<div className="card nho">Chưa mở bệnh nhân nào. Chọn một bệnh nhân trong CSDL (khung 1) hoặc mở thư mục bệnh nhân mới (khung 2).</div>)
          : tab === 'ai' && (aiNots.length ? (<div className="card p0">
            <div style={{ padding: 10 }}><div className="card-h">KẾT QUẢ MÔ HÌNH (đọc từ DICOM SEG của backend)</div>
              <div className="nho">{aiNots.length} nốt · {aiNots.filter(x => x.ai!.phan_loai === 'ac_tinh').length} ác tính · {aiNots.filter(x => x.ai!.phan_loai === 'lanh_tinh').length} lành tính</div></div>
            <table className="bang"><thead><tr><th>ID</th><th>Thùy</th><th>ĐK mm</th><th>P ác</th><th>Phân loại</th></tr></thead>
              <tbody>{aiNots.map(({ s, ai }) => (<tr key={s.so} className={sel === s.so ? 'chon' : ''} onClick={() => chon(s.so)}>
                <td>N{String(ai!.id).padStart(2, '0')}</td><td>{ai!.thuy}</td><td>{ai!.dk.toFixed(1)}</td><td>{(ai!.p * 100).toFixed(1)}%</td>
                <td style={{ color: `rgb(${MAU_PL[ai!.phan_loai]})` }}>{TEN_PL[ai!.phan_loai]}</td></tr>))}</tbody></table>
          </div>) : (<div className="card">
            <div className="card-h">CHƯA CÓ KẾT QUẢ MÔ HÌNH CHO SERIES NÀY</div>
            <p className="nho">Mô hình <b>MangDaNhiem3D</b> (<code>ut_phoi.py</code> + <code>dn_day_du.pt</code>) cần PyTorch và GPU nên chạy ở backend,
              không chạy được trong trang này. Trang không hiển thị bất kỳ số liệu AI nào khi chưa có kết quả thật.</p>
            <ol className="nho buoc">
              <li>Trên máy có GPU: <code>uvicorn backend.main:app --port 8000</code>, rồi mở <code>http://localhost:8000</code>.</li>
              <li>"Mở ảnh CT" → "Tải DICOM từ máy" → chọn chính thư mục này. Backend tự quét toàn bộ phổi.</li>
              <li>"Lưu kết quả (DICOM)" → giải nén → mở thư mục đó ở trang này: CT gốc + SEG kết quả AI sẽ hiện lên với ID, nhãn lành/ác, xác suất.</li>
            </ol>
            {stCa && stCa.series.filter(x => x.modality === 'CT').length > 0 && <div className="nho">Bệnh nhân này có {studies.length} lần chụp
              ({studies.map(s => fmtNgay(s.ngay)).join(', ')}) — đủ để chạy nhánh tiến triển sau khi phân tích từng lần.</div>}
          </div>))}
          {tab === 'kt' && (ca ? (<div className="card"><div className="card-h">KIỂM TRA SERIES CT</div><BangKiemTra ds={ca.kiemTra} />
            {seg && <BangKiemTra ds={[{ ma: 'seg', ten: 'Mọi khung SEG trùng một lát CT', ket_qua: seg.kq.khungLech ? 'loi' : 'dat',
              chi_tiet: `${seg.kq.khung - seg.kq.khungLech}/${seg.kq.khung} khung đặt đúng lát theo ImagePositionPatient + hướng riêng của SEG` }]} />}</div>)
            : <div className="card nho">Chưa mở series CT.</div>)}
          <div className="mien-tru">Công cụ nghiên cứu — không thay thế chẩn đoán của bác sĩ.</div>
        </div>
      </aside>
      <StatusBar vol={vol} soLat={ca?.so_lat ?? null} cross={cross}
        chon={sel != null && seg ? seg.kq.segs.find(s => s.so === sel)?.nhan ?? null : null}
        tenNhan={id => seg?.kq.segs.find(s => s.so === id)?.nhan ?? `nhãn ${id}`} />
    </div>
  );
}
