/**
 * Bộ đọc DICOM Part 10 trong trình duyệt — Explicit/Implicit VR Little Endian, không nén.
 * Đủ cho CT (pixel 16 bit) và DICOM SEG (khung nhị phân đóng gói bit, chuỗi lồng nhau).
 * Không giải mã ảnh nén: gặp transfer syntax nén thì báo lỗi rõ ràng, không đoán.
 */
export interface Elem { tag: number; vr: string; off: number; len: number; items?: DataSet[] }
export type DataSet = Map<number, Elem>;
export interface Parsed { ds: DataSet; meta: DataSet; ts: string; bytes: Uint8Array; truncated: boolean }

export const T = (g: number, e: number) => ((g << 16) | e) >>> 0;
export const TAG = {
  TransferSyntaxUID: T(0x0002, 0x0010), SOPClassUID: T(0x0008, 0x0016), SOPInstanceUID: T(0x0008, 0x0018),
  StudyDate: T(0x0008, 0x0020), Modality: T(0x0008, 0x0060), Manufacturer: T(0x0008, 0x0070),
  SeriesDescription: T(0x0008, 0x103e), ReferencedSeriesSequence: T(0x0008, 0x1115),
  PatientName: T(0x0010, 0x0010), PatientID: T(0x0010, 0x0020), PatientSex: T(0x0010, 0x0040), PatientAge: T(0x0010, 0x1010),
  SliceThickness: T(0x0018, 0x0050), ConvolutionKernel: T(0x0018, 0x1210),
  StudyInstanceUID: T(0x0020, 0x000d), SeriesInstanceUID: T(0x0020, 0x000e), SeriesNumber: T(0x0020, 0x0011),
  InstanceNumber: T(0x0020, 0x0013), ImagePositionPatient: T(0x0020, 0x0032), ImageOrientationPatient: T(0x0020, 0x0037),
  PlanePositionSequence: T(0x0020, 0x9113), PlaneOrientationSequence: T(0x0020, 0x9116),
  PixelMeasuresSequence: T(0x0028, 0x9110), SharedFunctionalGroups: T(0x5200, 0x9229),
  NumberOfFrames: T(0x0028, 0x0008), Rows: T(0x0028, 0x0010), Columns: T(0x0028, 0x0011), PixelSpacing: T(0x0028, 0x0030),
  BitsAllocated: T(0x0028, 0x0100), PixelRepresentation: T(0x0028, 0x0103),
  RescaleIntercept: T(0x0028, 0x1052), RescaleSlope: T(0x0028, 0x1053),
  SegmentSequence: T(0x0062, 0x0002), SegmentNumber: T(0x0062, 0x0004), SegmentLabel: T(0x0062, 0x0005),
  SegmentDescription: T(0x0062, 0x0006), SegmentIdentificationSequence: T(0x0062, 0x000a),
  ReferencedSegmentNumber: T(0x0062, 0x000b), RecommendedDisplayCIELab: T(0x0062, 0x000d),
  SegmentationType: T(0x0062, 0x0001), ContentLabel: T(0x0070, 0x0080), ContentDescription: T(0x0070, 0x0081),
  PerFrameFunctionalGroups: T(0x5200, 0x9230), PixelData: T(0x7fe0, 0x0010),
};
const LONG_VR = new Set(['OB', 'OW', 'OF', 'SQ', 'UT', 'UN', 'OD', 'OL', 'UC', 'UR', 'OV', 'SV', 'UV']);
const ITEM = T(0xfffe, 0xe000), ITEM_END = T(0xfffe, 0xe00d), SEQ_END = T(0xfffe, 0xe0dd);
export const TS_KHONG_NEN = new Set(['1.2.840.10008.1.2', '1.2.840.10008.1.2.1']);

export function parseDicom(buf: ArrayBuffer, stopAtPixels = false): Parsed {
  const b = new Uint8Array(buf), v = new DataView(buf);
  if (b.length < 132 || String.fromCharCode(b[128], b[129], b[130], b[131]) !== 'DICM') throw new Error('Không phải file DICOM Part 10');
  let truncated = false;
  const meta: DataSet = new Map();
  let p = 132;
  while (p + 8 <= b.length && v.getUint16(p, true) === 0x0002) p = docPhanTu(p, true, meta);
  const ts = chuoi(b, meta.get(TAGTS()));
  const explicit = ts !== '1.2.840.10008.1.2';
  const ds: DataSet = new Map();
  docTap(p, b.length);
  return { ds, meta, ts, bytes: b, truncated };

  function TAGTS() { return TAG.TransferSyntaxUID; }
  function docTap(start: number, end: number, out: DataSet = ds): number {
    let q = start;
    while (q + 8 <= end) {
      const tag = ((v.getUint16(q, true) << 16) | v.getUint16(q + 2, true)) >>> 0;
      if (tag === ITEM_END || tag === SEQ_END) return q + 8;
      if (stopAtPixels && tag === TAG.PixelData) { out.set(tag, { tag, vr: 'OW', off: q, len: 0 }); return end; }
      const q2 = docPhanTu(q, explicit, out);
      if (q2 < 0) { truncated = true; return end; }
      q = q2;
    }
    return q;
  }
  function docPhanTu(q: number, exp: boolean, out: DataSet): number {
    const tag = ((v.getUint16(q, true) << 16) | v.getUint16(q + 2, true)) >>> 0;
    let vr = '', len: number, off: number;
    if (exp) {
      vr = String.fromCharCode(b[q + 4], b[q + 5]);
      if (LONG_VR.has(vr)) { if (q + 12 > b.length) return -1; len = v.getUint32(q + 8, true); off = q + 12; }
      else { len = v.getUint16(q + 6, true); off = q + 8; }
    } else { len = v.getUint32(q + 4, true); off = q + 8; }
    const khongXacDinh = len === 0xffffffff;
    const laSQ = vr === 'SQ' || (!exp && (khongXacDinh || (len >= 8 && off + 4 <= b.length && v.getUint16(off, true) === 0xfffe && v.getUint16(off + 2, true) === 0xe000)));
    if (laSQ && tag !== TAG.PixelData) {
      const items: DataSet[] = [];
      let r = off;
      const het = khongXacDinh ? b.length : Math.min(off + len, b.length);
      while (r + 8 <= het) {
        const t = ((v.getUint16(r, true) << 16) | v.getUint16(r + 2, true)) >>> 0;
        if (t === SEQ_END) { r += 8; break; }
        if (t !== ITEM) break;
        const il = v.getUint32(r + 4, true);
        const it: DataSet = new Map();
        r = docTapCon(r + 8, il === 0xffffffff ? b.length : r + 8 + il, it, il === 0xffffffff);
        items.push(it);
      }
      out.set(tag, { tag, vr: 'SQ', off, len: (khongXacDinh ? r : off + len) - off, items });
      return khongXacDinh ? r : off + len;
    }
    if (khongXacDinh) throw new Error('Dữ liệu pixel nén (encapsulated) — trang dùng thử chỉ đọc DICOM không nén.');
    if (off + len > b.length) { out.set(tag, { tag, vr, off, len: -1 }); return -1; }
    out.set(tag, { tag, vr, off, len });
    return off + len;
  }
  function docTapCon(s: number, e: number, it: DataSet, khongXacDinh: boolean): number {
    let q = s;
    while (q + 8 <= e) {
      const tag = ((v.getUint16(q, true) << 16) | v.getUint16(q + 2, true)) >>> 0;
      if (tag === ITEM_END) return q + 8;
      const q2 = docPhanTu(q, explicit, it);
      if (q2 < 0) { truncated = true; return b.length; }
      q = q2;
    }
    return khongXacDinh ? q : e;
  }
}

const dec = new TextDecoder('latin1');
export function chuoi(b: Uint8Array, el?: Elem): string {
  if (!el || el.len <= 0) return '';
  return dec.decode(b.subarray(el.off, el.off + el.len)).replace(/[\0 ]+$/, '').trim();
}
export const str = (p: Parsed, t: number, ds = p.ds) => chuoi(p.bytes, ds.get(t));
export const nums = (p: Parsed, t: number, ds = p.ds) => {
  const s = str(p, t, ds); return s ? s.split('\\').map(Number) : [];
};
export const num = (p: Parsed, t: number, ds = p.ds) => { const a = nums(p, t, ds); return a.length ? a[0] : NaN; };
export function u16(p: Parsed, t: number, ds = p.ds): number {
  const el = ds.get(t); if (!el || el.len < 2) return NaN;
  return p.bytes[el.off] | (p.bytes[el.off + 1] << 8);
}
export function u16s(p: Parsed, t: number, ds = p.ds): number[] {
  const el = ds.get(t); if (!el || el.len < 2) return [];
  const o: number[] = [];
  for (let i = 0; i + 1 < el.len; i += 2) o.push(p.bytes[el.off + i] | (p.bytes[el.off + i + 1] << 8));
  return o;
}
/** IS/US tuỳ VR: SEG dùng US cho số segment, IS cho số khung. */
export function soNguyen(p: Parsed, t: number, ds = p.ds): number {
  const el = ds.get(t); if (!el) return NaN;
  return el.vr === 'US' || (el.vr === '' && el.len === 2 && t !== TAG.NumberOfFrames) ? u16(p, t, ds) : num(p, t, ds);
}

/** CIELab DICOM (0..65535) → sRGB. */
export function labSangRgb(lab: number[]): [number, number, number] {
  const L = (lab[0] / 65535) * 100, a = (lab[1] / 65535) * 255 - 128, bb = (lab[2] / 65535) * 255 - 128;
  const fy = (L + 16) / 116, fx = fy + a / 500, fz = fy - bb / 200;
  const g = (t: number) => (t ** 3 > 0.008856 ? t ** 3 : (t - 16 / 116) / 7.787);
  const X = 0.95047 * g(fx), Y = g(fy), Z = 1.08883 * g(fz);
  const r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z, gg = -0.9689 * X + 1.8758 * Y + 0.0415 * Z, b2 = 0.0557 * X - 0.204 * Y + 1.057 * Z;
  const c = (x: number) => Math.round(255 * Math.min(1, Math.max(0, x > 0.0031308 ? 1.055 * x ** (1 / 2.4) - 0.055 : 12.92 * x)));
  return [c(r), c(gg), c(b2)];
}
