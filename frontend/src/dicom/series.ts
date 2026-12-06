/**
 * Từ một thư mục DICOM trên máy (đọc trong trình duyệt, không tải lên đâu cả):
 *   1. lập chỉ mục study → series (CT, SEG, SR...),
 *   2. dựng volume CT từ TOÀN BỘ lát của series, kiểm tra như backend,
 *   3. giải mã DICOM SEG (khung nhị phân) thành volume nhãn trên CÙNG lưới CT.
 */
import { Volume, Vec3, cross, mulMV, scale } from '../viewers/mpr';
import type { KiemTra } from '../types';
import { Parsed, TAG, TS_KHONG_NEN, labSangRgb, num, nums, parseDicom, soNguyen, str, u16 } from './parser';

export interface TepChiMuc {
  file: File; ten: string; modality: string; study: string; series: string; ngay: string; mo_ta: string;
  patient: string; seriesNumber: number; refSeries: string[]; ts: string;
}
export interface SeriesInfo { uid: string; modality: string; mo_ta: string; files: TepChiMuc[]; refSeries: string[]; seriesNumber: number }
export interface StudyInfo { uid: string; ngay: string; patient: string; series: SeriesInfo[] }

const docPhan = (f: File, n: number) => f.slice(0, n).arrayBuffer();

export async function lapChiMuc(files: File[], bao: (d: number, n: number) => void): Promise<{ studies: StudyInfo[]; boQua: number }> {
  const ung = files.filter(f => !/\.(crswap|tmp|part|json|txt|zip|html?)$/i.test(f.name) && f.size > 132);
  const out: TepChiMuc[] = [];
  let boQua = files.length - ung.length, xong = 0;
  const lam = async (f: File) => {
    try {
      const p = parseDicom(await docPhan(f, 96 * 1024), true);
      const ref = p.ds.get(TAG.ReferencedSeriesSequence)?.items?.map(it => str(p, TAG.SeriesInstanceUID, it)).filter(Boolean) ?? [];
      out.push({ file: f, ten: (f as any).webkitRelativePath || f.name, modality: str(p, TAG.Modality), study: str(p, TAG.StudyInstanceUID),
        series: str(p, TAG.SeriesInstanceUID), ngay: str(p, TAG.StudyDate), mo_ta: str(p, TAG.SeriesDescription),
        patient: str(p, TAG.PatientID), seriesNumber: num(p, TAG.SeriesNumber), refSeries: ref, ts: p.ts });
    } catch { boQua++; }
    bao(++xong, ung.length);
  };
  for (let i = 0; i < ung.length; i += 24) await Promise.all(ung.slice(i, i + 24).map(lam));
  const st = new Map<string, StudyInfo>();
  for (const t of out) {
    if (!st.has(t.study)) st.set(t.study, { uid: t.study, ngay: t.ngay, patient: t.patient, series: [] });
    const s = st.get(t.study)!;
    let se = s.series.find(x => x.uid === t.series);
    if (!se) s.series.push(se = { uid: t.series, modality: t.modality, mo_ta: t.mo_ta, files: [], refSeries: [], seriesNumber: t.seriesNumber });
    se.files.push(t);
    for (const r of t.refSeries) if (!se.refSeries.includes(r)) se.refSeries.push(r);
  }
  const studies = [...st.values()].sort((a, b) => a.ngay.localeCompare(b.ngay));
  for (const s of studies) s.series.sort((a, b) => (a.modality === 'CT' ? 0 : 1) - (b.modality === 'CT' ? 0 : 1) || b.files.length - a.files.length);
  return { studies, boQua };
}

// --------------------------------------------------------------------------
export interface CaCT {
  vol: Volume; kiemTra: KiemTra[]; so_lat: number; khoang_cach: number;
  study: string; series: string; ngay: string; patient: string; gioi: string; tuoi: string; mo_ta: string; kernel: string; hang: string;
}
const kq = (ma: string, ten: string, ket_qua: KiemTra['ket_qua'], chi_tiet: string): KiemTra => ({ ma, ten, ket_qua, chi_tiet });

export async function dungCT(se: SeriesInfo, bao: (d: number, n: number) => void): Promise<CaCT> {
  const kt: KiemTra[] = [];
  const lat: { p: Parsed; ipp: Vec3 }[] = [];
  let xong = 0;
  const ts0 = new Set(se.files.map(f => f.ts));
  if ([...ts0].some(t => !TS_KHONG_NEN.has(t))) throw new Error(`Series dùng transfer syntax nén (${[...ts0].join(', ')}) — trang dùng thử chỉ đọc DICOM không nén; backend đọc được loại này.`);
  for (let i = 0; i < se.files.length; i += 16) {
    await Promise.all(se.files.slice(i, i + 16).map(async t => {
      const p = parseDicom(await t.file.arrayBuffer());
      lat.push({ p, ipp: nums(p, TAG.ImagePositionPatient) as Vec3 });
      bao(++xong, se.files.length);
    }));
  }
  const p0 = lat[0].p;
  kt.push(kq('series_uid', 'SeriesInstanceUID khớp', lat.every(l => str(l.p, TAG.SeriesInstanceUID) === se.uid) ? 'dat' : 'loi', `${lat.length} file thuộc ${se.uid}`));
  const mod = new Set(lat.map(l => str(l.p, TAG.Modality)));
  kt.push(kq('modality', 'Modality là CT', mod.size === 1 && mod.has('CT') ? 'dat' : 'loi', [...mod].join(', ')));
  const iop = nums(p0, TAG.ImageOrientationPatient);
  const lechIop = Math.max(...lat.map(l => Math.max(...nums(l.p, TAG.ImageOrientationPatient).map((x, i) => Math.abs(x - iop[i])))));
  kt.push(kq('huong', 'ImageOrientationPatient đồng nhất', lechIop < 1e-4 ? 'dat' : 'loi', `IOP = [${iop.map(x => +x.toFixed(4)).join(', ')}]`));
  const hang: Vec3 = [iop[0], iop[1], iop[2]], cot: Vec3 = [iop[3], iop[4], iop[5]], n = cross(hang, cot);
  lat.sort((a, b) => (a.ipp[0] * n[0] + a.ipp[1] * n[1] + a.ipp[2] * n[2]) - (b.ipp[0] * n[0] + b.ipp[1] * n[1] + b.ipp[2] * n[2]));
  const d = lat.map(l => l.ipp[0] * n[0] + l.ipp[1] * n[1] + l.ipp[2] * n[2]);
  const gap = d.slice(1).map((x, i) => x - d[i]);
  const tv = [...gap].sort((a, b) => a - b)[gap.length >> 1] ?? NaN;
  const trung = gap.filter(g => g < 1e-3).length, thieu = gap.filter(g => g > 1.5 * tv).length;
  const lech = Math.max(0, ...gap.map(g => Math.abs(g - tv)));
  kt.push(kq('so_lat', 'Số lát = số file, không trùng vị trí', trung ? 'loi' : 'dat', `${lat.length} lát${trung ? ` · ${trung} cặp trùng` : ''}`));
  kt.push(kq('khoang_cach', 'Khoảng cách lát đều, không thiếu lát', thieu ? 'loi' : lech < 0.01 * tv + 1e-3 ? 'dat' : 'canh_bao',
    `trung vị ${tv.toFixed(3)} mm · lệch tối đa ${lech.toFixed(3)} mm · ${thieu} chỗ thiếu lát · phủ ${(d[d.length - 1] - d[0] + tv).toFixed(0)} mm`));
  const ps = nums(p0, TAG.PixelSpacing), R = u16(p0, TAG.Rows), C = u16(p0, TAG.Columns);
  const dongNhat = lat.every(l => u16(l.p, TAG.Rows) === R && u16(l.p, TAG.Columns) === C && nums(l.p, TAG.PixelSpacing).every((x, i) => Math.abs(x - ps[i]) < 1e-4));
  kt.push(kq('kich_thuoc', 'Rows × Columns và PixelSpacing đồng nhất', dongNhat ? 'dat' : 'loi', `${C}×${R} · ${ps.join(' × ')} mm`));
  const bits = u16(p0, TAG.BitsAllocated);
  if (bits !== 16) throw new Error(`BitsAllocated = ${bits}: chỉ hỗ trợ CT 16 bit`);
  const sl = lat.map(l => num(l.p, TAG.RescaleSlope)), ic = lat.map(l => num(l.p, TAG.RescaleIntercept));
  const coRS = sl.every(Number.isFinite) && ic.every(Number.isFinite);
  const nguyen = sl.every(s => !Number.isFinite(s) || s === 1) && ic.every(x => !Number.isFinite(x) || Number.isInteger(x));
  kt.push(kq('rescale', 'Có RescaleSlope/Intercept (chuyển HU)', coRS ? 'dat' : 'canh_bao', `slope ${sl[0]} · intercept ${ic[0]}`));

  // Volume: HU = giá trị lưu × slope + intercept — đúng từng lát, không nội suy, không làm tròn ngầm
  const N = R * C, data = nguyen ? new Int16Array(N * lat.length) : new Float32Array(N * lat.length);
  lat.forEach((l, k) => {
    const el = l.p.ds.get(TAG.PixelData)!;
    if (el.len < N * 2) throw new Error('PixelData ngắn hơn Rows × Columns');
    const dv = new DataView(l.p.bytes.buffer, l.p.bytes.byteOffset + el.off, N * 2);
    const sgn = u16(l.p, TAG.PixelRepresentation) === 1, s = Number.isFinite(sl[k]) ? sl[k] : 1, c0 = Number.isFinite(ic[k]) ? ic[k] : 0;
    for (let i = 0; i < N; i++) data[k * N + i] = (sgn ? dv.getInt16(i * 2, true) : dv.getUint16(i * 2, true)) * s + c0;
  });
  kt.push(kq('hu_goc', 'Volume hiển thị = HU của DICOM gốc', 'dat', `${nguyen ? 'int16, khớp tuyệt đối' : 'float32'} · ${lat.length} lát gốc × ${C}×${R} pixel`));
  const vol = new Volume({ dims: [C, R, lat.length], spacing: [ps[1], ps[0], tv], origin: lat[0].ipp,
    direction: [hang[0], cot[0], n[0], hang[1], cot[1], n[1], hang[2], cot[2], n[2]] }, data);
  return { vol, kiemTra: kt, so_lat: lat.length, khoang_cach: tv, study: str(p0, TAG.StudyInstanceUID), series: se.uid,
    ngay: str(p0, TAG.StudyDate), patient: str(p0, TAG.PatientID), gioi: str(p0, TAG.PatientSex), tuoi: str(p0, TAG.PatientAge),
    mo_ta: str(p0, TAG.SeriesDescription), kernel: str(p0, TAG.ConvolutionKernel), hang: str(p0, TAG.Manufacturer) };
}

// --------------------------------------------------------------------------
export interface Segment { so: number; nhan: string; mo_ta: string; mau: [number, number, number]; soVoxel: number }
export interface KetQuaSEG { segs: Segment[]; nhan: Uint16Array; noiDung: string; moTa: string; khung: number; khungLech: number; laAI: boolean }

const BANG_MAU: [number, number, number][] = [[230, 97, 72], [72, 160, 230], [110, 200, 120], [236, 186, 60], [180, 110, 220], [70, 200, 200], [240, 140, 180], [150, 170, 90]];

/** Giải mã SEG nhị phân/fractional, đặt từng khung đúng vào lát CT theo ImagePositionPatient. */
export async function docSEG(f: File, vol: Volume): Promise<KetQuaSEG> {
  const p = parseDicom(await f.arrayBuffer());
  if (str(p, TAG.Modality) !== 'SEG') throw new Error('Không phải DICOM SEG');
  const R = u16(p, TAG.Rows), C = u16(p, TAG.Columns), nf = num(p, TAG.NumberOfFrames);
  const kieu = str(p, TAG.SegmentationType);
  const segs: Segment[] = (p.ds.get(TAG.SegmentSequence)?.items ?? []).map((it, i) => {
    const lab = it.get(TAG.RecommendedDisplayCIELab);
    const labv = lab ? [0, 2, 4].map(o => p.bytes[lab.off + o] | (p.bytes[lab.off + o + 1] << 8)) : null;
    return { so: soNguyen(p, TAG.SegmentNumber, it), nhan: str(p, TAG.SegmentLabel, it), mo_ta: str(p, TAG.SegmentDescription, it),
      mau: labv ? labSangRgb(labv) : BANG_MAU[i % BANG_MAU.length], soVoxel: 0 };
  });
  const pf = p.ds.get(TAG.PerFrameFunctionalGroups)?.items ?? [];
  if (pf.length !== nf) throw new Error(`Số khung ${nf} ≠ số mục per-frame ${pf.length}`);
  // Hướng và bước pixel CỦA SEG (có thể khác CT, vd dcmqi hay lưu lật dọc): lấy từ nhóm chung hoặc khung đầu
  const sh = p.ds.get(TAG.SharedFunctionalGroups)?.items?.[0];
  const nhom = (t: number) => sh?.get(t)?.items?.[0] ?? pf[0]?.get(t)?.items?.[0];
  const iop = nums(p, TAG.ImageOrientationPatient, nhom(TAG.PlaneOrientationSequence) ?? new Map());
  const psg = nums(p, TAG.PixelSpacing, nhom(TAG.PixelMeasuresSequence) ?? new Map());
  if (iop.length !== 6 || psg.length !== 2) throw new Error('SEG thiếu ImageOrientationPatient / PixelSpacing');
  // Bước chỉ số CT khi đi một cột / một hàng trên khung SEG — phải là ±1 theo trục i hoặc j, không đổi k
  const du = mulMV(vol.Ainv, scale([iop[0], iop[1], iop[2]], psg[1])), dv = mulMV(vol.Ainv, scale([iop[3], iop[4], iop[5]], psg[0]));
  const nguyen = (a: Vec3) => a.every(x => Math.abs(x - Math.round(x)) < 1e-3) && Math.abs(a[2]) < 1e-3 && Math.abs(Math.abs(a[0]) + Math.abs(a[1]) - 1) < 1e-3;
  if (!nguyen(du) || !nguyen(dv)) throw new Error(`Lưới SEG không trùng lưới voxel CT (bước ${du.map(x => x.toFixed(3))} / ${dv.map(x => x.toFixed(3))}) — không đặt nhãn để tránh lệch vị trí.`);
  const [ui, uj, vi, vj] = [du[0], du[1], dv[0], dv[1]].map(Math.round);
  const [NX, NY] = [vol.dims[0], vol.dims[1]];
  const px = p.ds.get(TAG.PixelData)!;
  const N = R * C, nhan = new Uint16Array(vol.data.length);
  const viTri = new Int32Array(N);                           // pixel khung (r, c) → offset trong lát CT, −1 nếu ra ngoài
  const dem = new Map<number, number>();
  let lech = 0;
  for (let f2 = 0; f2 < nf; f2++) {
    const it = pf[f2];
    const seg = soNguyen(p, TAG.ReferencedSegmentNumber, it.get(TAG.SegmentIdentificationSequence)?.items?.[0] ?? new Map());
    const ipp = nums(p, TAG.ImagePositionPatient, it.get(TAG.PlanePositionSequence)?.items?.[0] ?? new Map()) as Vec3;
    const c = vol.worldToIndex(ipp), k = Math.round(c[2]), i0 = Math.round(c[0]), j0 = Math.round(c[1]);
    if (Math.abs(c[0] - i0) > 0.05 || Math.abs(c[1] - j0) > 0.05 || Math.abs(c[2] - k) > 0.05 || k < 0 || k >= vol.dims[2]) { lech++; continue; }
    for (let r = 0, o = 0; r < R; r++) for (let cc = 0; cc < C; cc++, o++) {
      const i = i0 + cc * ui + r * vi, j = j0 + cc * uj + r * vj;
      viTri[o] = i < 0 || j < 0 || i >= NX || j >= NY ? -1 : i + NX * j;
    }
    const base = k * NX * NY;
    let n2 = 0;
    if (kieu === 'FRACTIONAL') {
      for (let o = 0; o < N; o++) if (p.bytes[px.off + f2 * N + o] > 127 && viTri[o] >= 0) { nhan[base + viTri[o]] = seg; n2++; }
    } else {
      // Khung nối liền nhau theo bit, bit thấp trước. Bỏ qua nhanh các byte toàn 0.
      const b0 = f2 * N;
      for (let o = 0; o < N;) {
        const bit = b0 + o;
        if ((bit & 7) === 0 && o + 8 <= N && p.bytes[px.off + (bit >> 3)] === 0) { o += 8; continue; }
        if ((p.bytes[px.off + (bit >> 3)] & (1 << (bit & 7))) && viTri[o] >= 0) { nhan[base + viTri[o]] = seg; n2++; }
        o++;
      }
    }
    dem.set(seg, (dem.get(seg) ?? 0) + n2);
  }
  segs.forEach(s => { s.soVoxel = dem.get(s.so) ?? 0; });
  const noiDung = str(p, TAG.ContentLabel), moTa = str(p, TAG.ContentDescription);
  return { segs, nhan, noiDung, moTa, khung: nf, khungLech: lech,
    laAI: noiDung === 'AI_NODULES' || segs.some(s => /^Nodule \d+/.test(s.nhan)) };
}

/** Tâm (LPS) và số voxel của một nhãn trong volume nhãn — để điều hướng tới cấu trúc. */
export function tamNhan(nhan: Uint16Array, vol: Volume, so: number): { tam: Vec3; n: number } | null {
  const [nx, ny] = vol.dims;
  let si = 0, sj = 0, sk = 0, n = 0;
  for (let q = 0; q < nhan.length; q++) if (nhan[q] === so) { si += q % nx; sj += ((q / nx) | 0) % ny; sk += (q / (nx * ny)) | 0; n++; }
  return n ? { tam: vol.indexToWorld([si / n, sj / n, sk / n]), n } : null;
}

/** Nhãn segment do backend LungScan ghi: "Nodule 01 | ac tinh | p=0.783 | RLL | 6.3mm". */
export function docNhanAI(s: string) {
  const m = s.match(/^Nodule (\d+) \| ([a-z ]+) \| p=([\d.]+) \| (\S+) \| ([\d.]+)mm/);
  return m ? { id: +m[1], phan_loai: m[2].replace(/ /g, '_') as 'ac_tinh' | 'lanh_tinh' | 'chua_xac_dinh', p: +m[3], thuy: m[4], dk: +m[5] } : null;
}
