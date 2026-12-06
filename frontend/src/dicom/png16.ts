/**
 * Giải mã PNG xám 16-bit (do tools/png16.py tạo) thành HU nguyên vẹn: HU = giá trị PNG − 32768.
 * Không dùng <img>/canvas (canvas chỉ giữ 8 bit) — tự đọc chunk, giải nén zlib bằng DecompressionStream,
 * rồi đảo bộ lọc PNG (0–4) theo từng dòng.
 */
export async function giaiMaPng16(buf: ArrayBuffer): Promise<{ w: number; h: number; hu: Int16Array }> {
  const b = new Uint8Array(buf), dv = new DataView(buf);
  const kyHieu = [137, 80, 78, 71, 13, 10, 26, 10];
  if (!kyHieu.every((v, i) => b[i] === v)) throw new Error('Không phải PNG');
  let i = 8, w = 0, h = 0, sau = 0, mau = -1;
  const idat: Uint8Array[] = [];
  while (i < b.length) {
    const n = dv.getUint32(i), t = String.fromCharCode(b[i + 4], b[i + 5], b[i + 6], b[i + 7]);
    if (t === 'IHDR') { w = dv.getUint32(i + 8); h = dv.getUint32(i + 12); sau = b[i + 16]; mau = b[i + 17]; }
    else if (t === 'IDAT') idat.push(b.subarray(i + 8, i + 8 + n));
    else if (t === 'IEND') break;
    i += 12 + n;
  }
  if (sau !== 16 || mau !== 0) throw new Error(`PNG phải là xám 16-bit (đang ${sau}-bit, kiểu màu ${mau})`);
  const ds = new Blob(idat as BlobPart[]).stream().pipeThrough(new DecompressionStream('deflate'));
  const raw = new Uint8Array(await new Response(ds).arrayBuffer());
  const hang = w * 2;
  if (raw.length !== h * (hang + 1)) throw new Error('Dữ liệu PNG không đủ độ dài');
  const out = new Uint8Array(h * hang);
  for (let r = 0; r < h; r++) {
    const f = raw[r * (hang + 1)], s = r * (hang + 1) + 1, d = r * hang, p = d - hang;
    for (let x = 0; x < hang; x++) {
      const v = raw[s + x], a = x >= 2 ? out[d + x - 2] : 0, up = r > 0 ? out[p + x] : 0, c = r > 0 && x >= 2 ? out[p + x - 2] : 0;
      let pr = 0;
      if (f === 1) pr = a; else if (f === 2) pr = up; else if (f === 3) pr = (a + up) >> 1;
      else if (f === 4) { const q = a + up - c, pa = Math.abs(q - a), pb = Math.abs(q - up), pc = Math.abs(q - c); pr = pa <= pb && pa <= pc ? a : pb <= pc ? up : c; }
      out[d + x] = (v + pr) & 255;
    }
  }
  const hu = new Int16Array(w * h);
  for (let k = 0; k < w * h; k++) hu[k] = ((out[2 * k] << 8) | out[2 * k + 1]) - 32768;
  return { w, h, hu };
}
