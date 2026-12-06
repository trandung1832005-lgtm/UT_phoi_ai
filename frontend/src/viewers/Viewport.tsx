import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  LabelVolume, Mat3, PlaneKind, TRUC_XOAY, Vec3, Volume, ViewGeom, add, compose, cross, dominantAxis, dot, frameFor,
  makeBuf, normalize, orientationLabels, planeOrigin, sampleSlice, scale, screenToWorld, sliceBoxes, sliceStep, sub, worldToScreen,
  Box, SliceBuf, fitMmpp,
} from './mpr';
import type { Measure, Tool, ViewKey } from '../types';
import { hoverStore } from '../services/hoverStore';
import { rgb } from '../types';

/** Cách hiển thị một ID nhãn: màu + hai dòng chữ (nốt AI hoặc cấu trúc trong DICOM SEG). */
export interface NhanHienThi { mau: [number, number, number]; dong1: string; dong2?: string }

export const ACCENT: Record<ViewKey, string> = { axial: '#3d9bff', coronal: '#3ddc84', sagittal: '#ffb020', detail: '#d46bff' };
const TEN: Record<PlaneKind, string> = { axial: 'Axial', coronal: 'Coronal', sagittal: 'Sagittal' };

export interface ViewportProps {
  kind: ViewKey; plane: PlaneKind;
  vol: Volume; lab: LabelVolume | null; R: Mat3;
  cross: Vec3; focus: Vec3; zoom: number; fovMM?: number;
  wl: { w: number; l: number }; tool: Tool; pixelGoc: boolean;
  toggles: { seg: boolean; bbox: boolean; labels: boolean };
  nhan: Map<number, NhanHienThi>; selected: number | null; measures: Measure[];
  onCross: (p: Vec3) => void; onFocus: (p: Vec3) => void; onZoom: (z: number) => void;
  onWL: (w: number, l: number) => void; onRotate: (axis: 'x' | 'y' | 'z', deg: number) => void;
  onSelect: (id: number) => void; onMeasure: (m: Measure) => void;
  onArea?: (mm2: number | null) => void;
  extra?: React.ReactNode;
}

export default function Viewport(p: ViewportProps) {
  const wrap = useRef<HTMLDivElement>(null), cv = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ W: 0, H: 0 });
  const st = useRef({ buf: null as SliceBuf | null, img: null as ImageData | null, boxes: new Map<number, Box>(), v: null as ViewGeom | null,
    drag: null as null | { x: number; y: number; lx: number; ly: number; btn: number; moved: boolean; m?: Vec3 }, tmp: null as Measure | null,
    raf: 0, fast: false, area: -1 });
  const props = useRef(p); props.current = p;

  useEffect(() => {
    const ro = new ResizeObserver(e => {
      const r = e[0].contentRect;
      setSize({ W: Math.max(16, Math.floor(r.width)), H: Math.max(16, Math.floor(r.height)) });
    });
    if (wrap.current) ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);

  const geom = (): ViewGeom | null => {
    const { W, H } = size; const q = props.current;
    if (!W || !H) return null;
    const f = frameFor(q.plane, q.R);
    const mmpp = (q.fovMM ? q.fovMM / Math.min(W, H) : fitMmpp(q.vol, f, W, H)) / q.zoom;
    return { W, H, mmpp, origin: planeOrigin(q.focus, q.cross, f.normal), frame: f };
  };

  const ve = () => {
    st.current.raf = 0;
    const c = cv.current, q = props.current, v = geom();
    if (!c || !v) return;
    if (c.width !== v.W || c.height !== v.H) { c.width = v.W; c.height = v.H; }
    const s = st.current;
    if (!s.buf || s.buf.W !== v.W || s.buf.H !== v.H) { s.buf = makeBuf(v.W, v.H); s.img = new ImageData(v.W, v.H); }
    s.v = v;
    sampleSlice(q.vol, q.lab, v, s.buf, s.fast || q.pixelGoc);
    const colors = new Map<number, [number, number, number]>();
    q.nhan.forEach((n, id) => colors.set(id, n.mau));
    compose(s.buf, s.img!.data, q.wl.w, q.wl.l, { show: q.toggles.seg, colors, selected: q.selected, alphaSel: 0.42, alphaOther: 0.2 });
    const ctx = c.getContext('2d')!;
    ctx.putImageData(s.img!, 0, 0);
    s.boxes = sliceBoxes(s.buf);
    if (q.onArea) {
      const n = q.selected != null ? s.boxes.get(q.selected)?.n ?? 0 : -1;
      const a = n < 0 ? -1 : n * v.mmpp * v.mmpp;
      if (Math.abs(a - s.area) > 1e-6) { s.area = a; q.onArea(a < 0 ? null : a); }
    }
    veLop(ctx, v, q, s.boxes, s.tmp);
  };
  const hen = (fast = false) => {
    st.current.fast = fast;
    if (!st.current.raf) st.current.raf = requestAnimationFrame(ve);
  };
  useLayoutEffect(() => { hen(st.current.drag?.moved ?? false); });

  // ---- tương tác ----
  const diem = (e: { clientX: number; clientY: number }) => {
    const r = cv.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const cuon = (buoc: number) => {
    const q = props.current, f = frameFor(q.plane, q.R);
    q.onCross(add(q.cross, scale(f.normal, buoc * sliceStep(q.vol, f.normal))));
  };
  useEffect(() => {
    const c = cv.current!;
    const wh = (e: WheelEvent) => {
      e.preventDefault();
      const q = props.current;
      if (e.ctrlKey || q.tool === 'zoom') q.onZoom(q.zoom * Math.exp(-e.deltaY * 0.0015));
      else cuon(e.deltaY > 0 ? 1 : -1);
    };
    c.addEventListener('wheel', wh, { passive: false });
    return () => c.removeEventListener('wheel', wh);
  }, []);

  const trungNot = (x: number, y: number): number => {
    const s = st.current;
    if (!s.buf) return 0;
    const id = s.buf.lab[Math.floor(y) * s.buf.W + Math.floor(x)];
    if (id) return id;
    for (const [k, b] of s.boxes) if (x >= b.x0 - 4 && x <= b.x1 + 4 && y >= b.y0 - 4 && y <= b.y1 + 4) return k;
    return 0;
  };

  const down = (e: React.PointerEvent) => {
    const { x, y } = diem(e);
    cv.current!.setPointerCapture(e.pointerId);
    const s = st.current, q = props.current;
    s.drag = { x, y, lx: x, ly: y, btn: e.button, moved: false };
    if (q.tool === 'measure' && e.button === 0 && s.v) { const w = screenToWorld(s.v, x, y); s.tmp = { a: w, b: w }; }
  };
  const move = (e: React.PointerEvent) => {
    const { x, y } = diem(e);
    const s = st.current, q = props.current, v = s.v;
    if (!v) return;
    const w = screenToWorld(v, x, y), ci = q.vol.worldToIndex(w);
    hoverStore.set({ view: q.kind, world: w, index: ci, hu: q.vol.sample(...ci), id: q.lab ? q.lab.at(...ci) : 0 });
    const d = s.drag;
    if (!d) return;
    const dx = x - d.lx, dy = y - d.ly;
    if (Math.abs(x - d.x) + Math.abs(y - d.y) > 3) d.moved = true;
    if (!d.moved) return;
    d.lx = x; d.ly = y;
    const t: Tool = d.btn === 2 ? 'zoom' : d.btn === 1 ? 'pan' : q.tool;
    if (t === 'crosshair') q.onCross(w);
    else if (t === 'pan') q.onFocus(sub(q.focus, add(scale(v.frame.right, dx * v.mmpp), scale(v.frame.down, dy * v.mmpp))));
    else if (t === 'zoom') q.onZoom(q.zoom * Math.exp(-dy * 0.01));
    else if (t === 'wl') q.onWL(Math.max(1, q.wl.w + dx * 4), q.wl.l + dy * 2);
    else if (t === 'rotate') q.onRotate(TRUC_XOAY[q.plane], dx * 0.5);
    else if (t === 'scroll') { const k = Math.trunc((y - d.y) / 6); if (k) { d.y += k * 6; cuon(k); } }
    else if (t === 'measure' && s.tmp) { s.tmp = { a: s.tmp.a, b: w }; hen(); }
  };
  const up = (e: React.PointerEvent) => {
    const s = st.current, q = props.current, d = s.drag;
    s.drag = null;
    if (!d || !s.v) return;
    const { x, y } = diem(e);
    if (q.tool === 'measure' && d.btn === 0) {
      if (s.tmp && Math.hypot(...sub(s.tmp.b, s.tmp.a)) > 0.5) q.onMeasure(s.tmp);
      s.tmp = null; hen(); return;
    }
    if (!d.moved && d.btn === 0) {
      const id = trungNot(x, y);
      if (id) q.onSelect(id);
      else if (q.tool === 'crosshair' || q.tool === 'scroll') q.onCross(screenToWorld(s.v, x, y));
    }
    hen();
  };

  const f = frameFor(p.plane, p.R);
  const dom = dominantAxis(p.vol, f.normal);
  const idx = p.vol.worldToIndex(p.cross)[dom.axis];
  const xien = dom.cos < 0.9999;
  const nguon = xien ? 'Tái tạo xiên' : p.plane === 'axial' ? 'Lát gốc' : 'Ghép từ lát gốc';
  const giai = xien ? 'Mặt cắt xiên lấy mẫu từ volume các lát gốc'
    : p.plane === 'axial' ? 'Đúng một lát DICOM gốc của series'
      : 'Mỗi hàng ảnh lấy từ một lát DICOM gốc khác nhau';
  return (
    <div className="vp" style={{ borderColor: ACCENT[p.kind] + '66' }}>
      <div className="vp-head">
        <span className="vp-title" style={{ color: ACCENT[p.kind] }}>{p.kind === 'detail' ? `Nodule Detail · ${TEN[p.plane]}` : TEN[p.plane]}</span>
        <span className={'vp-src' + (xien ? ' xien' : '')} title={giai + (p.pixelGoc ? ' · giá trị voxel gốc, không nội suy' : ' · đang nội suy tam tuyến')}>{nguon}{p.pixelGoc ? '' : ' · nội suy'}</span>
        <span className="vp-meta">Lát {Math.round(idx) + 1}/{p.vol.dims[dom.axis]} · {dot(p.cross, f.normal).toFixed(1)} mm</span>
        {p.extra}
      </div>
      <div className="vp-body" ref={wrap}>
        <canvas ref={cv} onPointerDown={down} onPointerMove={move} onPointerUp={up}
          onPointerLeave={() => hoverStore.set(null)} onContextMenu={e => e.preventDefault()}
          style={{ cursor: p.tool === 'pan' ? 'grab' : p.tool === 'measure' || p.tool === 'crosshair' ? 'crosshair' : 'default' }} />
      </div>
    </div>
  );
}

function veLop(ctx: CanvasRenderingContext2D, v: ViewGeom, q: ViewportProps, boxes: Map<number, Box>, tmp: Measure | null) {
  const { W, H } = v;
  ctx.save();
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'top';
  // Đường giao với hai mặt phẳng còn lại
  const c = worldToScreen(v, q.cross);
  if (q.kind !== 'detail') {
    for (const k of ['axial', 'coronal', 'sagittal'] as PlaneKind[]) {
      if (k === q.plane) continue;
      const nb = frameFor(k, q.R).normal;
      const d = normalize(cross(v.frame.normal, nb));
      const sx = dot(d, v.frame.right), sy = dot(d, v.frame.down), L = Math.hypot(sx, sy);
      if (L < 1e-6) continue;
      const ux = sx / L, uy = sy / L, gap = 14, xa = W + H;
      ctx.strokeStyle = ACCENT[k]; ctx.globalAlpha = 0.75; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(c.x - ux * xa, c.y - uy * xa); ctx.lineTo(c.x - ux * gap, c.y - uy * gap);
      ctx.moveTo(c.x + ux * gap, c.y + uy * gap); ctx.lineTo(c.x + ux * xa, c.y + uy * xa);
      ctx.stroke();
    }
  } else {
    ctx.strokeStyle = ACCENT.detail; ctx.globalAlpha = 0.8;
    ctx.beginPath(); ctx.moveTo(c.x - 10, c.y); ctx.lineTo(c.x - 4, c.y); ctx.moveTo(c.x + 4, c.y); ctx.lineTo(c.x + 10, c.y);
    ctx.moveTo(c.x, c.y - 10); ctx.lineTo(c.x, c.y - 4); ctx.moveTo(c.x, c.y + 4); ctx.lineTo(c.x, c.y + 10); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  // Khung bao + nhãn: chỉ cho nốt có pixel trên mặt cắt này
  for (const [id, b] of boxes) {
    const n = q.nhan.get(id);
    if (!n) continue;
    const sel = q.selected === id, col = n.mau, dim = q.selected != null && !sel;
    const pad = 4;
    if (q.toggles.bbox) {
      ctx.strokeStyle = rgb(col, dim ? 0.45 : 1); ctx.lineWidth = sel ? 2 : 1;
      ctx.setLineDash(dim ? [3, 3] : []);
      ctx.strokeRect(b.x0 - pad + 0.5, b.y0 - pad + 0.5, b.x1 - b.x0 + 2 * pad, b.y1 - b.y0 + 2 * pad);
      ctx.setLineDash([]);
    }
    if (q.toggles.labels) {
      const t1 = n.dong1, t2 = n.dong2 ?? '', h = t2 ? 28 : 15;
      const w = Math.max(ctx.measureText(t1).width, ctx.measureText(t2).width) + 8;
      let lx = b.x1 + pad + 4, ly = b.y0 - pad - 2;
      if (lx + w > W) lx = b.x0 - pad - 4 - w;
      if (ly + h + 2 > H) ly = H - h - 2;
      ly = Math.max(ly, 0);
      ctx.globalAlpha = dim ? 0.55 : 1;
      ctx.fillStyle = 'rgba(10,12,15,0.82)'; ctx.fillRect(lx, ly, w, h);
      ctx.fillStyle = rgb(col); ctx.fillRect(lx, ly, 3, h);
      ctx.fillStyle = '#f3f6f9'; ctx.fillText(t1, lx + 6, ly + 2);
      if (t2) { ctx.fillStyle = '#b9c2cc'; ctx.fillText(t2, lx + 6, ly + 15); }
      ctx.globalAlpha = 1;
    }
  }
  // Phép đo: gắn tọa độ thế giới, chỉ hiện khi hai đầu nằm gần mặt cắt
  const tol = Math.max(sliceStep(q.vol, v.frame.normal) * 0.75, 0.5);
  for (const m of [...q.measures, ...(tmp ? [tmp] : [])]) {
    const a = worldToScreen(v, m.a), b = worldToScreen(v, m.b);
    if (Math.abs(a.depth) > tol || Math.abs(b.depth) > tol) continue;
    ctx.strokeStyle = '#7fe3ff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    for (const e of [a, b]) { ctx.beginPath(); ctx.arc(e.x, e.y, 2.5, 0, 7); ctx.fillStyle = '#7fe3ff'; ctx.fill(); }
    const t = `${Math.hypot(...sub(m.b, m.a)).toFixed(1)} mm`;
    ctx.fillStyle = 'rgba(0,0,0,.7)'; ctx.fillRect(b.x + 6, b.y - 7, ctx.measureText(t).width + 6, 15);
    ctx.fillStyle = '#7fe3ff'; ctx.fillText(t, b.x + 9, b.y - 5);
  }
  // Nhãn hướng, thước, W/L
  const o = orientationLabels(v.frame);
  ctx.fillStyle = '#e8c55c'; ctx.font = 'bold 12px ui-sans-serif, system-ui';
  ctx.textAlign = 'center'; ctx.fillText(o.top, W / 2, 6); ctx.textBaseline = 'bottom'; ctx.fillText(o.bottom, W / 2, H - 4);
  ctx.textBaseline = 'middle'; ctx.textAlign = 'left'; ctx.fillText(o.left, 6, H / 2); ctx.textAlign = 'right'; ctx.fillText(o.right, W - 6, H / 2);
  const cm = 10 / v.mmpp;
  ctx.strokeStyle = '#c9d1da'; ctx.lineWidth = 1; ctx.beginPath();
  ctx.moveTo(W - 14 - cm, H - 14); ctx.lineTo(W - 14, H - 14); ctx.moveTo(W - 14 - cm, H - 18); ctx.lineTo(W - 14 - cm, H - 10);
  ctx.moveTo(W - 14, H - 18); ctx.lineTo(W - 14, H - 10); ctx.stroke();
  ctx.font = '10px ui-monospace, monospace'; ctx.fillStyle = '#c9d1da'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
  ctx.fillText('1 cm', W - 14, H - 20);
  ctx.textAlign = 'left'; ctx.fillText(`W ${Math.round(q.wl.w)} L ${Math.round(q.wl.l)} · ${v.mmpp.toFixed(2)} mm/px`, 8, H - 6);
  ctx.restore();
}
