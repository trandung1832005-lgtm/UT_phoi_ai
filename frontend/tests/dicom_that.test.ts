// Chạy trên dữ liệu thật (nếu có): DICOM_DIR=/đường/dẫn npx tsx tests/dicom_that.test.ts
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { lapChiMuc, dungCT, docSEG } from '../src/dicom/series';

const goc = process.env.DICOM_DIR!;
const tat: File[] = [];
const di = (d: string) => { for (const n of readdirSync(d)) { const p = join(d, n); statSync(p).isDirectory() ? di(p) : tat.push(new File([readFileSync(p)], n)); } };
di(goc);
const t0 = Date.now();
const { studies, boQua } = await lapChiMuc(tat, () => {});
console.log(`${tat.length} file, bỏ qua ${boQua}, ${studies.length} study (${Date.now() - t0} ms)`);
for (const s of studies) for (const se of s.series) console.log(`  ${s.ngay} ${se.modality.padEnd(4)} ${se.files.length} file  ${se.mo_ta.slice(0, 50)}  ref→${se.refSeries.map(r => r.slice(-8)).join(',')}`);
const ct = studies[0].series.find(x => x.modality === 'CT')!;
const ca = await dungCT(ct, () => {});
for (const k of ca.kiemTra) console.log(`  ${k.ket_qua === 'dat' ? '✓' : k.ket_qua === 'loi' ? '✗' : '!'} ${k.ten} — ${k.chi_tiet}`);
console.log('dims', ca.vol.dims, 'spacing', ca.vol.spacing, 'origin', ca.vol.origin, 'dir', ca.vol.direction);
const v = ca.vol; const at = (i: number, j: number, k: number) => v.data[i + v.dims[0] * (j + v.dims[1] * k)];
console.log('HU mẫu (k=0, j=256, i=100/256):', at(100, 256, 0), at(256, 256, 0), '| k=64 i=256 j=256:', at(256, 256, 64));
const seg = studies[0].series.find(x => x.modality === 'SEG' && x.refSeries.includes(ct.uid));
if (seg) {
  const t1 = Date.now(); const r = await docSEG(seg.files[0].file, v);
  console.log(`SEG: ${r.segs.length} segment, ${r.khung} khung, ${r.khungLech} khung lệch, ${Date.now() - t1} ms, nội dung "${r.noiDung}"`);
  for (const s of r.segs.filter(s => /lung|lobe/i.test(s.nhan))) console.log('   ', s.so, s.nhan, s.soVoxel, s.mau);
}
