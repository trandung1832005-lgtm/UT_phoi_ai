"""Lưu khối CT int16 thành các ảnh PNG xám 16-bit KHÔNG MẤT DỮ LIỆU (giá trị PNG = HU + 32768), mỗi ảnh là một
chồng lát (rộng = nx, cao = ny × số lát), ≤ GIOI_HAN byte. Website giải nén lại đúng từng giá trị HU (frontend/src/dicom/png16.ts)."""
import struct, zlib
import numpy as np

GIOI_HAN = 30 * 1024 * 1024


def _chunk(t, d):
    return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)


def ma_hoa(khoi_zyx):
    """khoi (z, y, x) int16 → bytes PNG 16-bit."""
    nz, ny, nx = khoi_zyx.shape
    u = (khoi_zyx.astype(np.int32) + 32768).astype('>u2').reshape(nz * ny, nx)
    b = u.view(np.uint8).reshape(nz * ny, nx * 2)
    up = b.copy(); up[1:] = (b[1:].astype(np.int16) - b[:-1].astype(np.int16)).astype(np.uint8)   # bộ lọc Up (2)
    loc = np.full((nz * ny, 1), 2, np.uint8); loc[0] = 0; up[0] = b[0]
    raw = np.hstack([loc, up]).tobytes()
    ihdr = struct.pack('>IIBBBBB', nx, nz * ny, 16, 0, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', ihdr) + _chunk(b'tEXt', b'hu_offset\x0032768') + \
        _chunk(b'IDAT', zlib.compress(raw, 7)) + _chunk(b'IEND', b'')


def giai_ma(b, nx):
    """Kiểm tra: PNG (do ma_hoa tạo) → mảng int16 (z*y, x)."""
    i, idat = 8, b''
    while i < len(b):
        n = struct.unpack('>I', b[i:i + 4])[0]; t = b[i + 4:i + 8]
        if t == b'IDAT': idat += b[i + 8:i + 8 + n]
        i += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(-1, nx * 2 + 1)
    f, d = raw[:, 0], raw[:, 1:].astype(np.int32)
    out = np.empty_like(d)
    for r in range(len(d)):
        out[r] = d[r] if f[r] == 0 else (d[r] + out[r - 1]) % 256
    v = (out[:, 0::2] << 8 | out[:, 1::2]) - 32768
    return v.astype(np.int16)


def chia_khoi(ct_zyx, gioi_han=GIOI_HAN):
    """Chia theo lát thành các PNG ≤ gioi_han byte. Trả [(lát_đầu, số_lát, bytes)]."""
    nz = ct_zyx.shape[0]; out = []; k = 0
    buoc = max(1, nz)
    while k < nz:
        n = min(buoc, nz - k)
        while True:
            png = ma_hoa(ct_zyx[k:k + n])
            if len(png) <= gioi_han or n == 1:
                break
            n = max(1, int(n * gioi_han / len(png) * 0.92))
        out.append((k, n, png)); k += n; buoc = n
    return out
