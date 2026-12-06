/**
 * Bộ dựng MPR (tái tạo đa mặt phẳng) trên volume voxel CT thật.
 *
 * Nguyên tắc bảo toàn nhãn khi xoay trục:
 *  - Ảnh CT và volume nhãn nốt (uint16, mỗi voxel = ID nốt) nằm trên CÙNG một lưới
 *    voxel DICOM, cùng ma trận A = direction · diag(spacing), cùng origin.
 *  - Mỗi điểm ảnh trên màn hình được đổi sang tọa độ bệnh nhân LPS (mm), rồi sang chỉ số
 *    voxel bằng A⁻¹. CT (nội suy tam tuyến) và nhãn (lân cận gần nhất) được lấy mẫu
 *    tại CÙNG chỉ số đó. Không có nhãn nào lưu dưới dạng tọa độ pixel màn hình.
 *  - Khung bao, viền, chữ ID đều suy ra từ ảnh nhãn vừa lấy mẫu trên mặt cắt hiện tại,
 *    nên chỉ xuất hiện ở mặt cắt thực sự cắt qua nốt, ở mọi góc xoay.
 *
 * Hệ tọa độ: LPS (+x trái BN, +y sau, +z đầu). Hiển thị theo quy ước X-quang.
 */
export type Vec3 = [number, number, number];
export type Mat3 = number[]; // 9 phần tử, theo hàng

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
export const normalize = (a: Vec3): Vec3 => scale(a, 1 / (norm(a) || 1));
export const mulMV = (m: Mat3, v: Vec3): Vec3 => [
  m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
  m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
  m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
export const mulMM = (a: Mat3, b: Mat3): Mat3 => {
  const o = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
    for (let k = 0; k < 3; k++) o[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
  return o;
};
export function inv3(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) throw new Error('Ma trận suy biến');
  return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
          B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
          C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
}

export interface Geometry { dims: Vec3; spacing: Vec3; origin: Vec3; direction: number[] }

/** Volume CT: HU của chính các lát DICOM gốc, trên lưới gốc. data[i + nx*(j + ny*k)]. */
export class Volume {
  readonly dims: Vec3; readonly spacing: Vec3; readonly origin: Vec3; readonly direction: Mat3;
  readonly A: Mat3; readonly Ainv: Mat3; readonly data: Int16Array | Float32Array;
  constructor(g: Geometry, data: Int16Array | Float32Array) {
    this.dims = g.dims; this.spacing = g.spacing; this.origin = g.origin; this.direction = g.direction;
    const [sx, sy, sz] = g.spacing, d = g.direction;
    this.A = [d[0] * sx, d[1] * sy, d[2] * sz, d[3] * sx, d[4] * sy, d[5] * sz, d[6] * sx, d[7] * sy, d[8] * sz];
    this.Ainv = inv3(this.A);
    if (data.length !== g.dims[0] * g.dims[1] * g.dims[2])
      throw new Error(`Volume ${data.length} voxel ≠ kích thước ${g.dims.join('×')}`);
    this.data = data;
  }
  indexToWorld(c: Vec3): Vec3 { return add(this.origin, mulMV(this.A, c)); }
  worldToIndex(p: Vec3): Vec3 { return mulMV(this.Ainv, sub(p, this.origin)); }
  center(): Vec3 { return this.indexToWorld([(this.dims[0] - 1) / 2, (this.dims[1] - 1) / 2, (this.dims[2] - 1) / 2]); }
  /** Kích thước lớn nhất của volume (mm) — để khớp khung nhìn. */
  extentMM(): number { return Math.max(this.dims[0] * this.spacing[0], this.dims[1] * this.spacing[1], this.dims[2] * this.spacing[2]); }
  inside(c: Vec3): boolean {
    return c[0] >= -0.5 && c[1] >= -0.5 && c[2] >= -0.5 &&
      c[0] <= this.dims[0] - 0.5 && c[1] <= this.dims[1] - 0.5 && c[2] <= this.dims[2] - 0.5;
  }
  /** HU nội suy tam tuyến tại chỉ số liên tục; NaN nếu ngoài volume. */
  sample(ci: number, cj: number, ck: number): number {
    const [nx, ny, nz] = this.dims;
    if (ci < -0.5 || cj < -0.5 || ck < -0.5 || ci > nx - 0.5 || cj > ny - 0.5 || ck > nz - 0.5) return NaN;
    const x = Math.min(Math.max(ci, 0), nx - 1), y = Math.min(Math.max(cj, 0), ny - 1), z = Math.min(Math.max(ck, 0), nz - 1);
    const x0 = Math.floor(x), y0 = Math.floor(y), z0 = Math.floor(z);
    const x1 = x0 + 1 < nx ? x0 + 1 : x0, y1 = y0 + 1 < ny ? y0 + 1 : y0, z1 = z0 + 1 < nz ? z0 + 1 : z0;
    const fx = x - x0, fy = y - y0, fz = z - z0, d = this.data, sxy = nx * ny;
    const b00 = y0 * nx + z0 * sxy, b10 = y1 * nx + z0 * sxy, b01 = y0 * nx + z1 * sxy, b11 = y1 * nx + z1 * sxy;
    const c00 = d[b00 + x0] + (d[b00 + x1] - d[b00 + x0]) * fx;
    const c10 = d[b10 + x0] + (d[b10 + x1] - d[b10 + x0]) * fx;
    const c01 = d[b01 + x0] + (d[b01 + x1] - d[b01 + x0]) * fx;
    const c11 = d[b11 + x0] + (d[b11 + x1] - d[b11 + x0]) * fx;
    const c0 = c00 + (c10 - c00) * fy, c1 = c01 + (c11 - c01) * fy;
    return c0 + (c1 - c0) * fz;
  }
}

/** Volume nhãn nốt (uint16) — CÙNG lưới với Volume CT. */
export class LabelVolume {
  constructor(readonly dims: Vec3, readonly data: Uint16Array) {
    if (data.length !== dims[0] * dims[1] * dims[2]) throw new Error('Volume nhãn lệch kích thước CT');
  }
  at(ci: number, cj: number, ck: number): number {
    const i = Math.round(ci), j = Math.round(cj), k = Math.round(ck);
    const [nx, ny, nz] = this.dims;
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 0;
    return this.data[i + nx * (j + ny * k)];
  }
}

// --------------------------------------------------------------------------
// Mặt phẳng và phép xoay
// --------------------------------------------------------------------------
export type PlaneKind = 'axial' | 'coronal' | 'sagittal';
/** Hướng "sang phải" và "xuống dưới" màn hình của mỗi mặt phẳng khi chưa xoay (LPS). */
export const CANON: Record<PlaneKind, { right: Vec3; down: Vec3 }> = {
  axial: { right: [1, 0, 0], down: [0, 1, 0] },        // trái BN bên phải màn hình, sau ở dưới
  coronal: { right: [1, 0, 0], down: [0, 0, -1] },     // đầu ở trên
  sagittal: { right: [0, 1, 0], down: [0, 0, -1] },    // trước bên trái, sau bên phải
};
/** Trục xoay ứng với pháp tuyến của mỗi mặt phẳng (công cụ Rotate). */
export const TRUC_XOAY: Record<PlaneKind, 'x' | 'y' | 'z'> = { axial: 'z', coronal: 'y', sagittal: 'x' };

const rad = (d: number) => (d * Math.PI) / 180;
export function eulerToMatrix(rx: number, ry: number, rz: number): Mat3 {
  const [cx, sx, cy, sy, cz, sz] = [Math.cos(rad(rx)), Math.sin(rad(rx)), Math.cos(rad(ry)), Math.sin(rad(ry)), Math.cos(rad(rz)), Math.sin(rad(rz))];
  const Rx = [1, 0, 0, 0, cx, -sx, 0, sx, cx], Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy], Rz = [cz, -sz, 0, sz, cz, 0, 0, 0, 1];
  return mulMM(Rz, mulMM(Ry, Rx));
}
export const IDENTITY: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export interface Frame { right: Vec3; down: Vec3; normal: Vec3 }
export function frameFor(kind: PlaneKind, R: Mat3): Frame {
  const right = normalize(mulMV(R, CANON[kind].right));
  const down = normalize(mulMV(R, CANON[kind].down));
  return { right, down, normal: normalize(cross(right, down)) };
}

export interface ViewGeom { W: number; H: number; mmpp: number; origin: Vec3; frame: Frame }

/** Điểm hiển thị ở tâm khung: hình chiếu của tiêu điểm lên mặt phẳng đi qua crosshair. */
export function planeOrigin(focus: Vec3, crosshair: Vec3, n: Vec3): Vec3 {
  return sub(focus, scale(n, dot(sub(focus, crosshair), n)));
}
export function screenToWorld(v: ViewGeom, sx: number, sy: number): Vec3 {
  return add(v.origin, add(scale(v.frame.right, (sx - v.W / 2) * v.mmpp), scale(v.frame.down, (sy - v.H / 2) * v.mmpp)));
}
export function worldToScreen(v: ViewGeom, p: Vec3) {
  const d = sub(p, v.origin);
  return { x: dot(d, v.frame.right) / v.mmpp + v.W / 2, y: dot(d, v.frame.down) / v.mmpp + v.H / 2, depth: dot(d, v.frame.normal) };
}

/** Bước cuộn = đúng một voxel theo phương pháp tuyến (mm). */
export function sliceStep(vol: Volume, n: Vec3): number {
  return 1 / (norm(mulMV(vol.Ainv, n)) || 1);
}
/** Trục chỉ số gần song song nhất với pháp tuyến → để hiện "Lát k / N". */
export function dominantAxis(vol: Volume, n: Vec3): { axis: number; cos: number } {
  let best = 0, c = 0;
  for (let a = 0; a < 3; a++) {
    const col: Vec3 = [vol.direction[a], vol.direction[3 + a], vol.direction[6 + a]];
    const v = Math.abs(dot(col, n));
    if (v > c) { c = v; best = a; }
  }
  return { axis: best, cos: c };
}

const chu = (v: Vec3) => {
  const k = [0, 1, 2].reduce((a, b) => (Math.abs(v[b]) > Math.abs(v[a]) ? b : a), 0);
  return [['R', 'L'], ['A', 'P'], ['I', 'S']][k][v[k] > 0 ? 1 : 0];
};
export function orientationLabels(f: Frame) {
  return { right: chu(f.right), left: chu(scale(f.right, -1)), bottom: chu(f.down), top: chu(scale(f.down, -1)) };
}

// --------------------------------------------------------------------------
// Lấy mẫu mặt cắt
// --------------------------------------------------------------------------
export interface SliceBuf { W: number; H: number; ct: Float32Array; lab: Uint16Array }
export function makeBuf(W: number, H: number): SliceBuf {
  return { W, H, ct: new Float32Array(W * H), lab: new Uint16Array(W * H) };
}

/** nearest = true: mỗi pixel hiển thị là giá trị của MỘT voxel gốc (không tạo giá trị mới).
 *  nearest = false: nội suy tam tuyến để mượt hơn khi phóng to / xoay xiên. */
export function sampleSlice(vol: Volume, lab: LabelVolume | null, v: ViewGeom, buf: SliceBuf, nearest = false) {
  const { W, H } = v;
  const i0 = vol.worldToIndex(screenToWorld(v, 0.5, 0.5));
  const du = mulMV(vol.Ainv, scale(v.frame.right, v.mmpp));
  const dv = mulMV(vol.Ainv, scale(v.frame.down, v.mmpp));
  const [nx, ny, nz] = vol.dims, d = vol.data, sxy = nx * ny;
  const ld = lab ? lab.data : null;
  for (let y = 0; y < H; y++) {
    let ci = i0[0] + y * dv[0], cj = i0[1] + y * dv[1], ck = i0[2] + y * dv[2];
    let o = y * W;
    for (let x = 0; x < W; x++, o++, ci += du[0], cj += du[1], ck += du[2]) {
      if (ci < -0.5 || cj < -0.5 || ck < -0.5 || ci > nx - 0.5 || cj > ny - 0.5 || ck > nz - 0.5) {
        buf.ct[o] = NaN; buf.lab[o] = 0; continue;
      }
      const ri = ci < 0 ? 0 : ci > nx - 1 ? nx - 1 : Math.round(ci);
      const rj = cj < 0 ? 0 : cj > ny - 1 ? ny - 1 : Math.round(cj);
      const rk = ck < 0 ? 0 : ck > nz - 1 ? nz - 1 : Math.round(ck);
      buf.lab[o] = ld ? ld[ri + nx * rj + sxy * rk] : 0;
      if (nearest) { buf.ct[o] = d[ri + nx * rj + sxy * rk]; continue; }
      buf.ct[o] = vol.sample(ci, cj, ck);
    }
  }
}

export interface Box { x0: number; y0: number; x1: number; y1: number; n: number }
/** Khung bao 2D của từng ID nốt TRÊN mặt cắt đang xem (không có pixel → không có khung). */
export function sliceBoxes(buf: SliceBuf): Map<number, Box> {
  const m = new Map<number, Box>();
  const { W, H, lab } = buf;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const id = lab[y * W + x];
    if (!id) continue;
    const b = m.get(id);
    if (!b) m.set(id, { x0: x, y0: y, x1: x, y1: y, n: 1 });
    else { if (x < b.x0) b.x0 = x; if (x > b.x1) b.x1 = x; if (y < b.y0) b.y0 = y; if (y > b.y1) b.y1 = y; b.n++; }
  }
  return m;
}

export interface OverlayOpts {
  show: boolean;
  colors: Map<number, [number, number, number]>;
  selected: number | null;
  alphaSel: number; alphaOther: number;
}
/** CT theo cửa sổ W/L + tô mặt nạ bán trong suốt + viền mặt nạ. */
export function compose(buf: SliceBuf, out: Uint8ClampedArray, ww: number, wl: number, ov: OverlayOpts) {
  const { W, H, ct, lab } = buf, lo = wl - ww / 2, k = 255 / ww;
  for (let o = 0, p = 0; o < W * H; o++, p += 4) {
    const v = ct[o];
    let g = v !== v ? 0 : (v - lo) * k;
    g = g < 0 ? 0 : g > 255 ? 255 : g;
    let r = g, gg = g, b = g;
    const id = lab[o];
    const c = id ? ov.colors.get(id) : undefined;            // ID không có màu = đang ẩn
    if (c && ov.show) {
      const x = o % W, y = (o / W) | 0;
      const vien = x === 0 || y === 0 || x === W - 1 || y === H - 1 ||
        lab[o - 1] !== id || lab[o + 1] !== id || lab[o - W] !== id || lab[o + W] !== id;
      const sel = ov.selected === null || ov.selected === id;
      const a = vien ? (sel ? 1 : 0.7) : (sel ? ov.alphaSel : ov.alphaOther);
      r = r + (c[0] - r) * a; gg = gg + (c[1] - gg) * a; b = b + (c[2] - b) * a;
    }
    out[p] = r; out[p + 1] = gg; out[p + 2] = b; out[p + 3] = 255;
  }
}

/** mm/pixel để toàn bộ volume (chiếu lên mặt phẳng) vừa khung W×H — không méo vì mm/pixel như nhau hai chiều. */
export function fitMmpp(vol: Volume, f: Frame, W: number, H: number): number {
  const rong = (d: Vec3) => [0, 1, 2].reduce((s, a) =>
    s + Math.abs(dot(d, [vol.direction[a], vol.direction[3 + a], vol.direction[6 + a]])) * vol.dims[a] * vol.spacing[a], 0);
  return Math.max(rong(f.right) / W, rong(f.down) / H) * 1.04;
}
