// Chạy: npx tsx tests/mpr.test.ts — kiểm tra nhãn bám đúng vị trí giải phẫu khi xoay/cuộn/đổi mặt phẳng.
import { Volume, LabelVolume, eulerToMatrix, frameFor, planeOrigin, screenToWorld, worldToScreen, sampleSlice,
  makeBuf, sliceBoxes, sliceStep, dominantAxis, orientationLabels, Vec3, PlaneKind, add, scale, norm, sub, IDENTITY } from '../src/viewers/mpr';

let loi = 0;
const ok = (c: boolean, m: string) => { if (!c) { loi++; console.error('✗', m); } };

// Volume bất đẳng hướng, hướng trục z ngược (như nhiều series DICOM), origin lệch
const dims: Vec3 = [96, 80, 40], spacing: Vec3 = [0.7, 0.75, 2.5];
const geo = { dims, spacing, origin: [-30, -25, 60] as Vec3, direction: [1, 0, 0, 0, 1, 0, 0, 0, -1] };
const ct = new Int16Array(dims[0] * dims[1] * dims[2]).fill(-900);
const lab = new Uint16Array(ct.length);
const vol = new Volume(geo, ct);
// Hai "nốt" cầu bán kính 4 mm tại hai vị trí thế giới khác nhau
const nots: [number, Vec3][] = [[1, vol.indexToWorld([30, 30, 12])], [2, vol.indexToWorld([70, 55, 28])]];
for (let k = 0; k < dims[2]; k++) for (let j = 0; j < dims[1]; j++) for (let i = 0; i < dims[0]; i++) {
  const p = vol.indexToWorld([i, j, k]);
  for (const [id, c] of nots) if (norm(sub(p, c)) <= 4) { lab[i + dims[0] * (j + dims[1] * k)] = id; ct[i + dims[0] * (j + dims[1] * k)] = 40; }
}
const lv = new LabelVolume(dims, lab);

// 1. index ↔ world khứ hồi
for (const c of [[0, 0, 0], [95, 79, 39], [12.3, 44.1, 7.7]] as Vec3[]) {
  const b = vol.worldToIndex(vol.indexToWorld(c));
  ok(Math.abs(b[0] - c[0]) + Math.abs(b[1] - c[1]) + Math.abs(b[2] - c[2]) < 1e-9, 'khứ hồi chỉ số');
}
// 2. Với mọi góc xoay và mọi mặt phẳng: đặt crosshair tại tâm nốt → nốt hiện ra,
//    tâm khung bao 2D ánh xạ ngược về đúng tâm nốt; ID không đổi.
let lan = 0;
for (const [rx, ry, rz] of [[0, 0, 0], [30, 0, 0], [0, 45, 0], [0, 0, 60], [25, -40, 110], [90, 90, 0], [-170, 35, -80]]) {
  const R = eulerToMatrix(rx, ry, rz);
  for (const kind of ['axial', 'coronal', 'sagittal'] as PlaneKind[]) {
    for (const [id, c] of nots) {
      const f = frameFor(kind, R);
      const focus = add(c, [7, -5, 3]);                    // tiêu điểm lệch: nốt không ở tâm khung
      const v = { W: 200, H: 160, mmpp: 0.25, origin: planeOrigin(focus, c, f.normal), frame: f };
      const buf = makeBuf(v.W, v.H);
      sampleSlice(vol, lv, v, buf);
      const box = sliceBoxes(buf).get(id);
      ok(!!box, `nốt ${id} phải hiện ở ${kind} xoay ${[rx, ry, rz]}`);
      if (box) {
        const p = screenToWorld(v, (box.x0 + box.x1 + 1) / 2, (box.y0 + box.y1 + 1) / 2);
        ok(norm(sub(p, c)) < 1.6, `tâm khung bao lệch ${norm(sub(p, c)).toFixed(2)} mm (${kind}, ${[rx, ry, rz]})`);
        const s = worldToScreen(v, c);
        ok(Math.abs(s.depth) < 1e-9, 'crosshair nằm trên mặt phẳng');
        ok(lv.at(...vol.worldToIndex(screenToWorld(v, s.x, s.y))) === id, 'nhãn tại vị trí tâm đúng ID');
      }
      // 3. Cuộn ra xa 3 bước (≥ bán kính) → không còn nhãn, không còn khung bao giả
      const st = sliceStep(vol, f.normal);
      const xa = add(c, scale(f.normal, Math.max(6, 3 * st)));
      const v2 = { ...v, origin: planeOrigin(focus, xa, f.normal) };
      sampleSlice(vol, lv, v2, buf);
      ok(!sliceBoxes(buf).has(id), `không được còn khung bao nốt ${id} khi đã cuộn qua (${kind})`);
      lan++;
    }
  }
}
// 4. Bước cuộn = một voxel: dọc trục z (spacing 2.5) khi chưa xoay
ok(Math.abs(sliceStep(vol, frameFor('axial', IDENTITY).normal) - 2.5) < 1e-9, 'bước cuộn axial = 2.5 mm');
ok(dominantAxis(vol, frameFor('coronal', IDENTITY).normal).axis === 1, 'coronal ↔ trục j');
// 5. Nhãn hướng: axial chưa xoay — trái BN ở bên phải màn hình (quy ước X-quang)
const o = orientationLabels(frameFor('axial', IDENTITY));
ok(o.right === 'L' && o.left === 'R' && o.top === 'A' && o.bottom === 'P', 'nhãn hướng axial');
const oc = orientationLabels(frameFor('coronal', IDENTITY));
ok(oc.top === 'S' && oc.bottom === 'I', 'nhãn hướng coronal');

// 6. Chế độ pixel gốc: MỌI giá trị hiển thị = đúng giá trị một voxel của lát DICOM gốc (không sinh giá trị mới),
//    kể cả khi xoay xiên; mặt cắt axial chưa xoay = đúng một lát gốc.
{
  const ct2 = new Int16Array(dims[0] * dims[1] * dims[2]);
  for (let q = 0; q < ct2.length; q++) ct2[q] = ((q * 2654435761) >>> 20) % 3000 - 1000;   // giá trị "khó đoán"
  const v2 = new Volume(geo, ct2), goc = new Set(ct2);
  for (const R of [IDENTITY, eulerToMatrix(23, -37, 61)]) for (const kind of ['axial', 'coronal', 'sagittal'] as PlaneKind[]) {
    const f = frameFor(kind, R), c = v2.center();
    const v = { W: 120, H: 90, mmpp: 0.37, origin: planeOrigin(c, c, f.normal), frame: f };
    const buf = makeBuf(v.W, v.H); sampleSlice(v2, null, v, buf, true);
    let moi = 0; for (const x of buf.ct) if (x === x && !goc.has(x)) moi++;
    ok(moi === 0, `${moi} giá trị không có trong ảnh gốc (${kind})`);
  }
  const f = frameFor('axial', IDENTITY), k = 17, c = v2.indexToWorld([40, 40, k]);
  const v = { W: dims[0], H: dims[1], mmpp: spacing[0], origin: planeOrigin(v2.indexToWorld([(dims[0] - 1) / 2, (dims[1] - 1) / 2, k]), c, f.normal), frame: f };
  // dims[1]*0.75 ≠ dims[1]*0.7 nên chỉ so pixel trùng tâm voxel theo hàng: kiểm tra lát được lấy là lát k
  const buf = makeBuf(v.W, v.H); sampleSlice(v2, null, v, buf, true);
  const ij = v2.worldToIndex(screenToWorld(v, 10.5, 10.5));
  ok(Math.round(ij[2]) === k && buf.ct[10 * v.W + 10] === ct2[Math.round(ij[0]) + dims[0] * (Math.round(ij[1]) + dims[1] * k)], 'axial = đúng lát gốc k');
}
console.log(loi ? `✗ ${loi} lỗi` : `✓ MPR: ${lan} trường hợp xoay/mặt phẳng/nốt — nhãn bám đúng vị trí, ID giữ nguyên, không có khung bao giả`);
process.exit(loi ? 1 : 0);
