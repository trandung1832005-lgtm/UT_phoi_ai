import { useCallback, useEffect, useMemo, useState } from 'react';
import { api, choXong } from '../services/api';
import type { CaDaLuu, CongViec, KetQua, Measure, Meta, Not, Tool, ViewKey } from '../types';
import { LabelVolume, PlaneKind, Vec3, Volume, eulerToMatrix } from '../viewers/mpr';
import Viewport, { NhanHienThi } from '../viewers/Viewport';
import { MAU_PL, TEN_PL, xacSuat } from '../types';
import { JobOverlay, OpenDialog, StatusBar, ToolBar, TopBar } from '../components/Chrome';
import { ChiTietNot, DanhSachNot, TongQuan } from '../panels/NodulePanels';
import { HistDuongKinh, XacSuatNot } from '../panels/Charts';
import { ThongTinMoHinh, TienTrienPanel } from '../panels/InfoPanels';

const IDC_STUDY = '1.2.840.113654.2.55.187766322555605983451267194286230980878';
const IDC_SERIES = '1.2.276.0.7230010.3.1.3.313263360.40027.1706310312.485948';
const WL_PHOI = { w: 1500, l: -600 };
const KEYS: ViewKey[] = ['axial', 'coronal', 'sagittal', 'detail'];
const bon = <T,>(v: T) => ({ axial: v, coronal: v, sagittal: v, detail: v });
const vongGoc = (d: number) => ((((d + 180) % 360) + 360) % 360) - 180;

export default function ViewerPage() {
  const [sys, setSys] = useState<any>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [vol, setVol] = useState<Volume | null>(null);
  const [lab, setLab] = useState<LabelVolume | null>(null);
  const [kq, setKq] = useState<KetQua | null>(null);
  const [cross, setCross] = useState<Vec3>([0, 0, 0]);
  const [focus, setFocus] = useState<Record<ViewKey, Vec3>>(bon<Vec3>([0, 0, 0]));
  const [zoom, setZoom] = useState<Record<ViewKey, number>>(bon(1));
  const [rot, setRot] = useState({ x: 0, y: 0, z: 0 });
  const [wl, setWl] = useState(WL_PHOI);
  const [pixelGoc, setPixelGoc] = useState(true);
  const [tool, setTool] = useState<Tool>('crosshair');
  const [toggles, setToggles] = useState({ seg: true, bbox: true, labels: true });
  const [sel, setSel] = useState<number | null>(null);
  const [measures, setMeasures] = useState<Measure[]>([]);
  const [detailPlane, setDetailPlane] = useState<PlaneKind>('axial');
  const [job, setJob] = useState<CongViec | null>(null);
  const [moDlg, setMoDlg] = useState(false);
  const [ds, setDs] = useState<CaDaLuu[]>([]);
  const [tuDong, setTuDong] = useState(true);
  const [area, setArea] = useState<number | null>(null);
  const [tab, setTab] = useState<'kq' | 'bd' | 'tt' | 'mh'>('kq');
  const [loi, setLoi] = useState<string | null>(null);

  useEffect(() => { api.system().then(setSys).catch(e => setSys({ san_sang: false, loi: String(e.message || e) })); }, []);
  const R = useMemo(() => eulerToMatrix(rot.x, rot.y, rot.z), [rot]);
  const nots = useMemo(() => new Map<number, Not>((kq?.nots ?? []).map(n => [n.id, n])), [kq]);
  const dsNot = kq?.nots ?? [];
  const nhan = useMemo(() => new Map<number, NhanHienThi>(dsNot.map(n => [n.id, {
    mau: MAU_PL[n.phan_loai], dong1: `${n.ma.replace('Nodule ', 'N')}  ${TEN_PL[n.phan_loai]}`,
    dong2: `${(xacSuat(n) * 100).toFixed(1)}% · ${n.duong_kinh_mm.toFixed(1)} mm` }])), [kq])
  const nSel = sel != null ? nots.get(sel) ?? null : null;

  const datLai = useCallback((v: Volume | null = vol) => {
    if (!v) return;
    const c = v.center();
    setCross(c); setFocus(bon(c)); setZoom(bon(1)); setRot({ x: 0, y: 0, z: 0 }); setWl(WL_PHOI);
  }, [vol]);

  const chay = useCallback(async (jobId: string) => {
    try { return await choXong(jobId, setJob); }
    catch (e: any) { setLoi(e.message); throw e; }
  }, []);

  const napKetQua = useCallback(async (id: string, v: Volume) => {
    const r = await api.results(id);
    if (r.trang_thai === 'da_phan_tich') {
      const lm = await api.labelmap(id);
      setLab(new LabelVolume(v.dims, lm));
    } else setLab(null);
    setKq(r); setSel(null);
  }, []);

  const napCa = useCallback(async (id: string) => {
    setJob({ job_id: '-', loai: 'tai_volume', trang_thai: 'dang_chay', tien_do: 0.3, buoc: 'Tải volume CT nhị phân', nhat_ky: [], ket_qua: null, loi: null });
    const m = await api.meta(id);
    const data = await api.volume(id);
    const v = new Volume({ dims: m.kich_thuoc, spacing: m.spacing, origin: m.origin, direction: m.direction }, data);
    setMeta(m); setVol(v); setLab(null); setKq(null); setSel(null); setMeasures([]); datLai(v);
    await napKetQua(id, v);
    setJob(j => (j?.loai === 'tai_volume' ? null : j));
    return v;
  }, [datLai, napKetQua]);

  const sauKhiNhap = useCallback(async (j: CongViec) => {
    const v = await napCa(j.ket_qua.study_id);
    if (j.ket_qua.job_phan_tich) { await chay(j.ket_qua.job_phan_tich); await napKetQua(j.ket_qua.study_id, v); setJob(null); }
  }, [napCa, chay, napKetQua]);

  const moIDC = async (s: string, r: string) => {
    setMoDlg(false); setLoi(null);
    try { const { job_id } = await api.loadIDC(s, r, tuDong); await sauKhiNhap(await chay(job_id)); } catch (e: any) { setLoi(e.message); }
  };
  const taiLen = async (f: File[]) => {
    setMoDlg(false); setLoi(null);
    try { const { job_id } = await api.upload(f, tuDong); await sauKhiNhap(await chay(job_id)); } catch (e: any) { setLoi(e.message); }
  };
  const moLuu = async (id: string) => { setMoDlg(false); try { await napCa(id); } catch (e: any) { setLoi(e.message); } };
  const phanTich = async () => {
    if (!meta || !vol) return;
    try { const { job_id } = await api.analyze(meta.study_id); await chay(job_id); await napKetQua(meta.study_id, vol); setJob(null); }
    catch (e: any) { setLoi(e.message); }
  };
  const tienTrien = async (ids: string[]) => {
    if (!meta || !vol) return;
    try { const { job_id } = await api.progression(ids); await chay(job_id); await napKetQua(meta.study_id, vol); setJob(null); setTab('tt'); }
    catch (e: any) { setLoi(e.message); }
  };

  const chonNot = useCallback((id: number) => {
    const n = nots.get(id);
    if (!n) return;
    setSel(id); setCross(n.tam_lps); setFocus(bon(n.tam_lps)); setZoom(z => ({ ...z, detail: 1 })); setTab('kq');
  }, [nots]);

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT') return;
      if (e.key === 'Escape') setSel(null);
      if (!dsNot.length) return;
      const i = dsNot.findIndex(n => n.id === sel);
      if (e.key === 'n') chonNot(dsNot[(i + 1) % dsNot.length].id);
      if (e.key === 'p') chonNot(dsNot[(i - 1 + dsNot.length) % dsNot.length].id);
    };
    window.addEventListener('keydown', k);
    return () => window.removeEventListener('keydown', k);
  }, [dsNot, sel, chonNot]);

  const vp = (kind: ViewKey) => {
    if (!vol) return null;
    const detail = kind === 'detail';
    const fov = detail ? (nSel ? Math.min(90, Math.max(25, nSel.duong_kinh_mm * 3.5)) : 60) : undefined;
    return (
      <Viewport key={kind} kind={kind} plane={detail ? detailPlane : (kind as PlaneKind)} vol={vol} lab={lab} R={R}
        cross={cross} focus={detail ? (nSel?.tam_lps ?? cross) : focus[kind]} zoom={zoom[kind]} fovMM={fov}
        wl={wl} tool={tool} pixelGoc={pixelGoc} toggles={toggles} nhan={nhan} selected={sel} measures={measures}
        onCross={setCross} onFocus={p => setFocus(f => ({ ...f, [kind]: p }))} onZoom={z => setZoom(o => ({ ...o, [kind]: Math.min(40, Math.max(0.2, z)) }))}
        onWL={(w, l) => setWl({ w, l })} onRotate={(a, d) => setRot(r => ({ ...r, [a]: vongGoc(r[a] + d) }))}
        onSelect={chonNot} onMeasure={m => setMeasures(x => [...x, m])} onArea={detail ? setArea : undefined}
        extra={detail ? (<span className="vp-sw">{(['axial', 'coronal', 'sagittal'] as PlaneKind[]).map(k => (
          <button key={k} className={detailPlane === k ? 'on' : ''} onClick={() => setDetailPlane(k)}>{k[0].toUpperCase()}</button>))}</span>) : undefined} />
    );
  };

  const canhBao = kq?.mo_hinh?.canh_bao ?? sys?.mo_hinh?.canh_bao ?? [];
  return (
    <div className="app">
      <TopBar meta={meta} coVol={!!vol} daPhanTich={kq?.trang_thai === 'da_phan_tich'} sanSang={!!sys?.san_sang}
        dangChay={!!job && job.trang_thai !== 'xong' && job.trang_thai !== 'loi'}
        onOpen={() => { setMoDlg(true); api.studies().then(setDs).catch(() => setDs([])); }} onAnalyze={phanTich}
        onSave={() => meta && api.exportReport(meta.study_id, 'dicom').catch(e => setLoi(e.message))}
        onReport={() => meta && api.exportReport(meta.study_id, 'html').catch(e => setLoi(e.message))} />
      <ToolBar tool={tool} setTool={setTool} toggles={toggles} setToggle={k => setToggles(t => ({ ...t, [k]: !t[k] }))}
        onReset={() => datLai()} onClearMeasure={() => setMeasures([])} />
      <main className="center">
        <div className="strip">
          {(['x', 'y', 'z'] as const).map(a => (<label key={a} className="rot">Xoay {a.toUpperCase()}
            <input type="range" min={-180} max={180} value={rot[a]} onChange={e => setRot(r => ({ ...r, [a]: +e.target.value }))} />
            <span>{rot[a].toFixed(0)}°</span></label>))}
          <span className="sp" />
          <button className={'chip' + (pixelGoc ? ' on' : '')} onClick={() => setPixelGoc(true)}
            title="Mỗi pixel hiển thị là giá trị HU của một voxel trong các lát DICOM gốc">Pixel gốc</button>
          <button className={'chip' + (!pixelGoc ? ' on' : '')} onClick={() => setPixelGoc(false)}
            title="Nội suy tam tuyến giữa các voxel gốc — mượt hơn khi phóng to, nhưng tạo giá trị trung gian">Nội suy mượt</button>
          <span className="vach" />
          {([['Phổi', 1500, -600], ['Trung thất', 400, 40], ['Xương', 1800, 400]] as const).map(([t, w, l]) => (
            <button key={t} className={'chip' + (wl.w === w && wl.l === l ? ' on' : '')} onClick={() => setWl({ w, l })}>{t}</button>))}
        </div>
        {!vol ? (
          <div className="trong">
            <h2>Mở một ca CT để bắt đầu</h2>
            <p>Hệ thống đọc toàn bộ các lát của series, dựng volume voxel 3D, tái tạo Axial · Coronal · Sagittal
              và (nếu chọn) tự động quét toàn bộ phổi bằng mô hình MangDaNhiem3D trong <code>ut_phoi.py</code>.</p>
            <div className="hang"><button className="btn chinh" onClick={() => moIDC(IDC_STUDY, IDC_SERIES)}>Mở ca IDC tham khảo</button>
              <button className="btn" onClick={() => { setMoDlg(true); api.studies().then(setDs).catch(() => setDs([])); }}>Tải DICOM / ca đã lưu</button></div>
            {sys && !sys.san_sang && <div className="loi-box">Backend: mô hình chưa sẵn sàng — {sys.loi}</div>}
          </div>
        ) : (<div className="grid">{KEYS.map(vp)}</div>)}
      </main>
      <aside className="right">
        <div className="tabs">{([['kq', 'Kết quả'], ['bd', 'Biểu đồ'], ['tt', 'Tiến triển'], ['mh', 'Mô hình & kiểm tra']] as const).map(([k, t]) => (
          <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{t}</button>))}</div>
        <div className="scroll">
          {loi && <div className="loi-box" onClick={() => setLoi(null)}>{loi}</div>}
          {kq?.trang_thai === 'da_phan_tich' && canhBao.length > 0 && tab === 'kq' && (
            <div className="canh-box">{canhBao.map((c: string, i: number) => <div key={i}>⚠ {c}</div>)}</div>)}
          {tab === 'kq' && (!meta ? <div className="card nho">Chưa mở ca.</div> : kq?.trang_thai !== 'da_phan_tich' ? (
            <div className="card"><div className="card-h">CHƯA PHÂN TÍCH</div>
              <div className="nho">Chưa có kết quả mô hình cho ca này — không hiển thị số liệu nào.</div>
              <button className="btn chinh" disabled={!sys?.san_sang} onClick={phanTich}>Chạy phân tích AI</button></div>
          ) : (<>
            <TongQuan kq={kq} />
            <DanhSachNot nots={dsNot} selected={sel} onSelect={chonNot} />
            {nSel ? <ChiTietNot n={nSel} meta={meta} kq={kq} area={area} />
              : dsNot.length > 0 && <div className="card nho">Nhấn một nốt trong danh sách hoặc trên ảnh để xem chi tiết (phím n / p để chuyển nốt).</div>}
          </>))}
          {tab === 'bd' && (kq?.trang_thai === 'da_phan_tich' && dsNot.length ? (<div className="card">
            <HistDuongKinh nots={dsNot} />
            <XacSuatNot nots={dsNot} selected={sel} onSelect={chonNot}
              nguongHc={kq.mo_hinh?.nguong ? (kq.mo_hinh.hieu_chuan ? kq.mo_hinh.nguong.gia_tri_hieu_chuan : kq.mo_hinh.nguong.gia_tri_tho) : null} />
          </div>) : <div className="card nho">Chưa có kết quả để vẽ.</div>)}
          {tab === 'tt' && (meta ? <TienTrienPanel meta={meta} kq={kq} onRun={tienTrien} /> : <div className="card nho">Chưa mở ca.</div>)}
          {tab === 'mh' && <ThongTinMoHinh sys={sys} meta={meta} kq={kq} />}
          <div className="mien-tru">Công cụ nghiên cứu hỗ trợ phân tích hình ảnh — không thay thế chẩn đoán của bác sĩ.</div>
        </div>
      </aside>
      <StatusBar vol={vol} soLat={meta?.so_lat ?? null} cross={cross}
        chon={nSel ? `${nSel.ma} · ${nSel.thuy ?? '—'} · ${nSel.duong_kinh_mm.toFixed(1)} mm · ${TEN_PL[nSel.phan_loai]}` : null}
        tenNhan={id => `Nodule ${String(id).padStart(2, '0')}`} />
      {moDlg && <OpenDialog ds={ds} tuDong={tuDong} setTuDong={setTuDong} onClose={() => setMoDlg(false)} onIDC={moIDC}
        onFiles={taiLen} onSaved={moLuu} idcStudy={IDC_STUDY} idcSeries={IDC_SERIES} />}
      <JobOverlay job={job} onClose={() => setJob(null)} />
    </div>
  );
}
