"""Chạy MangDaNhiem3D (ut_phoi.py, ô 8) bằng numpy — CHỈ dùng khi máy không có PyTorch.

Bản tham chiếu vẫn là PyTorch (model_loader.py). Module này tái hiện forward pass phép
toán theo phép toán, dùng đúng trọng số trong dn_day_du.pt (đọc bằng unpickler giới hạn,
không cần torch), float32 thay vì autocast float16 của GPU. Kết quả phải được đối chiếu
với PyTorch bằng colab/o22_doi_chieu_voi_o14.py trước khi dùng cho báo cáo.

Ánh xạ lớp (tên khoá state_dict ↔ ut_phoi.py):
  xuong.i / day / hop.i : KhoiConv3D  — conv3×3×3 (không bias) → GroupNorm(min(8,C)) → SiLU
                          → conv3×3×3 → GroupNorm, + tat(x) (conv1×1 nếu đổi số kênh) → SiLU
  chu_y                 : ChuY3D      — mã hoá vị trí sin/cos theo mm, LN → MHA(8 đầu) → LN → FFN(SiLU)
  len_.i                : ConvTranspose3d(k=2, s=2)
  dau_pd                : Conv3d 1×1  → logit mặt nạ
  dau_pl                : LayerNorm → Linear(512,128) → SiLU → Dropout → Linear(128,1)
  dau_tt                : DauTienTrien — cross-attention T1↔T0 + FiLM theo Δt
"""
from __future__ import annotations

import math
import pickle
import zipfile
import collections

import numpy as np

F32 = np.float32


# --------------------------------------------------------------------------
# Đọc checkpoint không cần torch
# --------------------------------------------------------------------------
def doc_checkpoint(duong_dan) -> dict[str, np.ndarray]:
    z = zipfile.ZipFile(duong_dan)
    goc = z.namelist()[0].split("/")[0]
    kieu = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
            "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}

    class K:
        def __init__(s, t): s.t = t

    def dung(storage, offset, size, stride, *a):
        arr, = storage
        if not size:
            return arr[offset]
        return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                               strides=tuple(s * arr.itemsize for s in stride)).copy()

    class U(pickle.Unpickler):
        def find_class(s, mod, ten):
            if (mod, ten) == ("torch._utils", "_rebuild_tensor_v2"):
                return dung
            if (mod, ten) == ("torch._utils", "_rebuild_parameter"):
                return lambda d, rg, h: d
            if (mod, ten) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if mod == "torch" and ten.endswith("Storage"):
                return K(ten)
            raise pickle.UnpicklingError(f"không cho phép {mod}.{ten}")

        def persistent_load(s, pid):
            _, k, khoa, _, n = pid
            return (np.frombuffer(z.read(f"{goc}/data/{khoa}"), dtype=kieu[k.t]),)

    sd = U(z.open(f"{goc}/data.pkl")).load()
    if isinstance(sd, dict) and "ema" in sd and "model" in sd:
        sd = sd["ema"]
    return {k: np.asarray(v, F32) if np.asarray(v).dtype.kind == "f" else np.asarray(v) for k, v in sd.items()}


# --------------------------------------------------------------------------
# Phép toán cơ bản (x có dạng (C, X, Y, Z), batch = 1)
# --------------------------------------------------------------------------
def conv3d(x, w, b=None):
    """Conv3d stride 1, padding = k//2. GEMM theo từng (dx, dy), gom 3 độ dời dz vào chiều K."""
    co, ci, k = w.shape[0], w.shape[1], w.shape[2]
    X, Y, Z = x.shape[1:]
    if k == 1:
        out = w.reshape(co, ci) @ x.reshape(ci, -1)
    else:
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1)))
        out = np.zeros((co, X * Y * Z), F32)
        for a in range(3):
            for c in range(3):
                cot = np.stack([xp[:, a:a + X, c:c + Y, d:d + Z] for d in range(3)], 1).reshape(ci * 3, -1)
                out += w[:, :, a, c, :].reshape(co, ci * 3) @ cot
    out = out.reshape(co, X, Y, Z)
    if b is not None:
        out += b[:, None, None, None]
    return out


def group_norm(x, g, w, b, eps=1e-5):
    C = x.shape[0]
    xr = x.reshape(g, -1)
    m = xr.mean(1, dtype=np.float64)[:, None]
    v = ((xr - m) ** 2).mean(1, dtype=np.float64)[:, None]
    y = ((xr - m) / np.sqrt(v + eps)).astype(F32).reshape(x.shape)
    return y * w[:, None, None, None] + b[:, None, None, None]


def layer_norm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True, dtype=np.float64)
    v = ((x - m) ** 2).mean(-1, keepdims=True, dtype=np.float64)
    return ((x - m) / np.sqrt(v + eps)).astype(F32) * w + b


def silu(x):
    return x / (1.0 + np.exp(-x))


def max_pool2(x):
    C, X, Y, Z = x.shape
    return x.reshape(C, X // 2, 2, Y // 2, 2, Z // 2, 2).max((2, 4, 6))


def conv_t2(x, w, b):
    """ConvTranspose3d(kernel 2, stride 2): w (Cin, Cout, 2, 2, 2)."""
    ci, X, Y, Z = x.shape
    co = w.shape[1]
    y = np.einsum("ixyz,ioabc->oxaybzc", x, w, optimize=True).reshape(co, 2 * X, 2 * Y, 2 * Z)
    return y + b[:, None, None, None]


def linear(x, w, b):
    return x @ w.T + b


# --------------------------------------------------------------------------
# Tăng tốc tuỳ chọn: nếu máy có PyTorch và biến LUNGSCAN_TORCH=1, các phép nặng nhất (conv3d, conv_t2, group_norm, silu)
# chạy bằng torch trên CPU (oneDNN, đa luồng). Cùng trọng số, cùng phép toán (float32); máy chủ chỉ bật sau khi
# tools/kiem_torch.py xác nhận kết quả trùng bản numpy.
# --------------------------------------------------------------------------
import os as _os
if _os.environ.get("LUNGSCAN_TORCH") == "1":
    try:
        import torch as _t
        import torch.nn.functional as _F
        _t.set_grad_enabled(False)
        if _os.environ.get("LUNGSCAN_LUONG"):
            _t.set_num_threads(int(_os.environ["LUNGSCAN_LUONG"]))
        _T = lambda a: _t.from_numpy(np.ascontiguousarray(a))

        def conv3d(x, w, b=None):  # noqa: F811
            return _F.conv3d(_T(x)[None], _T(w), None if b is None else _T(b), padding=w.shape[2] // 2)[0].numpy()

        def conv_t2(x, w, b):  # noqa: F811
            return _F.conv_transpose3d(_T(x)[None], _T(w), _T(b), stride=2)[0].numpy()

        def group_norm(x, g, w, b, eps=1e-5):  # noqa: F811
            return _F.group_norm(_T(x)[None], g, _T(w), _T(b), eps)[0].numpy()

        def silu(x):  # noqa: F811
            return _F.silu(_T(x)).numpy()

        DUNG_TORCH = True
    except Exception as _e:  # không có torch → giữ bản numpy
        DUNG_TORCH = False
else:
    DUNG_TORCH = False


def mha(q, k, v, P, ten, so_dau=8):
    """nn.MultiheadAttention(batch_first=True), q/k/v: (N, C)."""
    C = q.shape[-1]
    W, B = P[f"{ten}.in_proj_weight"], P[f"{ten}.in_proj_bias"]
    Q, K_, V = q @ W[:C].T + B[:C], k @ W[C:2 * C].T + B[C:2 * C], v @ W[2 * C:].T + B[2 * C:]
    d = C // so_dau
    Q, K_, V = (t.reshape(t.shape[0], so_dau, d).transpose(1, 0, 2) for t in (Q, K_, V))
    a = Q @ K_.transpose(0, 2, 1) / math.sqrt(d)
    a = np.exp(a - a.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    o = (a @ V).transpose(1, 0, 2).reshape(-1, C)
    return linear(o, P[f"{ten}.out_proj.weight"], P[f"{ten}.out_proj.bias"])


# --------------------------------------------------------------------------
class MangNumpy:
    def __init__(self, P: dict, sau=4):
        self.P, self.sau = P, sau
        self.c = [P[f"xuong.{i}.c1.weight"].shape[0] for i in range(sau)] + [P["day.c1.weight"].shape[0]]
        self._pe = {}

    def khoi(self, x, ten):
        P = self.P
        co = P[f"{ten}.c1.weight"].shape[0]
        g = min(8, co)
        h = silu(group_norm(conv3d(x, P[f"{ten}.c1.weight"]), g, P[f"{ten}.n1.weight"], P[f"{ten}.n1.bias"]))
        h = group_norm(conv3d(h, P[f"{ten}.c2.weight"]), g, P[f"{ten}.n2.weight"], P[f"{ten}.n2.bias"])
        tat = conv3d(x, P[f"{ten}.tat.weight"]) if f"{ten}.tat.weight" in P else x
        return silu(h + tat)

    def ma_vi_tri(self, hinh, buoc):
        khoa = (hinh, tuple(round(float(s), 4) for s in buoc))
        if khoa not in self._pe:
            c = self.c[-1]
            toa = [np.arange(n, dtype=F32) * s for n, s in zip(hinh, buoc)]
            g = np.stack(np.meshgrid(*toa, indexing="ij"), -1).reshape(-1, 3).astype(F32)
            c3 = max(c // 6 * 2, 2)
            i = np.arange(0, c3, 2, dtype=F32)
            chia = np.exp(-math.log(10000.0) * i / c3).astype(F32)
            pe = np.concatenate([np.concatenate([np.sin(g[:, k:k + 1] * chia), np.cos(g[:, k:k + 1] * chia)], -1)
                                 for k in range(3)], -1)
            pe = np.pad(pe, ((0, 0), (0, c - pe.shape[1]))) if pe.shape[1] < c else pe[:, :c]
            self._pe[khoa] = pe.astype(F32)
        return self._pe[khoa]

    def chu_y(self, d, buoc):
        P = self.P
        C, X, Y, Z = d.shape
        t = d.reshape(C, -1).T + self.ma_vi_tri((X, Y, Z), buoc)
        q = layer_norm(t, P["chu_y.chuan1.weight"], P["chu_y.chuan1.bias"])
        t = t + mha(q, q, q, P, "chu_y.mha")
        h = layer_norm(t, P["chu_y.chuan2.weight"], P["chu_y.chuan2.bias"])
        t = t + linear(silu(linear(h, P["chu_y.ffn.0.weight"], P["chu_y.ffn.0.bias"])), P["chu_y.ffn.2.weight"], P["chu_y.ffn.2.bias"])
        return t.T.reshape(C, X, Y, Z)

    def ma_hoa(self, x, buoc_mm):
        bo = []
        for i in range(self.sau):
            x = self.khoi(x, f"xuong.{i}")
            bo.append(x)
            x = max_pool2(x)
        d = self.khoi(x, "day")
        if "chu_y.mha.in_proj_weight" in self.P:
            d = self.chu_y(d, [s * 2 ** self.sau for s in buoc_mm])
        return d, bo

    def phan_doan(self, d, bo):
        P, h = self.P, d
        for i in range(self.sau):
            u = conv_t2(h, P[f"len_.{i}.weight"], P[f"len_.{i}.bias"])
            h = self.khoi(np.concatenate([u, bo[self.sau - 1 - i]], 0), f"hop.{i}")
        return conv3d(h, P["dau_pd.weight"], P["dau_pd.bias"])[0]

    def phan_loai(self, d, trong_so):
        P = self.P
        C, X, Y, Z = d.shape
        ws = trong_so.reshape(X, trong_so.shape[0] // X, Y, trong_so.shape[1] // Y, Z, trong_so.shape[2] // Z).max((1, 3, 5))
        s = (d * ws).sum((1, 2, 3)) / (ws.sum() + 1e-6)          # adaptive_max_pool3d chia hết → max theo khối
        h = layer_norm(s, P["dau_pl.0.weight"], P["dau_pl.0.bias"])
        h = silu(linear(h, P["dau_pl.1.weight"], P["dau_pl.1.bias"]))
        return float(linear(h, P["dau_pl.4.weight"], P["dau_pl.4.bias"])[0])

    def tien_trien(self, x0, x1, dt, buoc_mm=(1.0, 1.0, 1.0)):
        P = self.P
        d0, d1 = self.ma_hoa(x0[None], buoc_mm)[0], self.ma_hoa(x1[None], buoc_mm)[0]
        C = d0.shape[0]
        t0, t1 = d0.reshape(C, -1).T, d1.reshape(C, -1).T
        ln = lambda t: layer_norm(t, P["dau_tt.chuan.weight"], P["dau_tt.chuan.bias"])
        a = mha(ln(t1), ln(t0), ln(t0), P, "dau_tt.mha")
        f = np.concatenate([(t1 + a).mean(0), t0.mean(0)])
        nt = P["dau_tt.tem.0.weight"].shape[1]
        tan = np.exp(np.linspace(0.0, 4.0, nt // 2, dtype=F32))
        g = (dt / 365.0) * tan
        e = np.concatenate([np.sin(g), np.cos(g)]).astype(F32)
        e = linear(silu(linear(e, P["dau_tt.tem.0.weight"], P["dau_tt.tem.0.bias"])), P["dau_tt.tem.2.weight"], P["dau_tt.tem.2.bias"])
        gg, bb = e[:2 * C], e[2 * C:]
        h = silu(linear(f * (1 + gg) + bb, P["dau_tt.ra.0.weight"], P["dau_tt.ra.0.bias"]))
        return float(linear(h, P["dau_tt.ra.3.weight"], P["dau_tt.ra.3.bias"])[0])

    def logit_mat_na(self, x, buoc_mm):
        d, bo = self.ma_hoa(x[None], buoc_mm)
        return self.phan_doan(d, bo)

    def logit_ac(self, x, buoc_mm, trong_so):
        return self.phan_loai(self.ma_hoa(x[None], buoc_mm)[0], trong_so)


# --------------------------------------------------------------------------
# Thay cho các hàm MONAI / torch dùng khi suy luận
# --------------------------------------------------------------------------
def vi_tri_cua_so(kt, roi, overlap=0.25):
    """Đúng monai.inferers.utils dense_patch_slices + _get_scan_interval."""
    out = []
    for s, r in zip(kt, roi):
        b = r if r == s else max(int(r * (1 - overlap)), 1)
        n = next((d for d in range(math.ceil(s / b)) if d * b + r >= s), 0) + 1
        out.append([max(i * b - max(i * b + r - s, 0), 0) for i in range(n)])
    return out


def truot(mang, anh, roi, buoc_mm, bao=None):
    """sliding_window_inference(mode='constant', overlap=0.25): trung bình các cửa sổ chồng nhau."""
    vt = vi_tri_cua_so(anh.shape, roi)
    tong = np.zeros(anh.shape, F32)
    dem = np.zeros(anh.shape, F32)
    ds = [(a, b, c) for a in vt[0] for b in vt[1] for c in vt[2]]
    for n, (a, b, c) in enumerate(ds):
        sl = (slice(a, a + roi[0]), slice(b, b + roi[1]), slice(c, c + roi[2]))
        tong[sl] += mang.logit_mat_na(anh[sl], buoc_mm)
        dem[sl] += 1
        if bao:
            bao(n + 1, len(ds))
    return tong / dem


def noi_suy_tt(t, moi):
    """torch.nn.functional.interpolate(mode='trilinear', align_corners=False) cho mảng 3D."""
    for ax, m in enumerate(moi):
        n = t.shape[ax]
        if m == n:
            continue
        src = np.maximum((np.arange(m) + 0.5) * (n / m) - 0.5, 0)
        i0 = np.minimum(np.floor(src).astype(int), n - 1)
        i1 = np.minimum(i0 + 1, n - 1)
        w = (src - i0).astype(F32)
        sh = [1] * t.ndim
        sh[ax] = m
        t = np.take(t, i0, ax) * (1 - w.reshape(sh)) + np.take(t, i1, ax) * w.reshape(sh)
    return t.astype(F32)


def khoi_1mm(anh, tam_vox, n, sp):
    """Ô 14 khoi_1mm(): cắt quanh tâm, nội suy về 1 mm đẳng hướng, đặt vào khung n³ (đệm 0)."""
    nua = [int(np.ceil((n / 2 + 4) / s)) for s in sp]
    sl, pad = [], []
    for k in range(3):
        a, b = int(tam_vox[k]) - nua[k], int(tam_vox[k]) + nua[k]
        pad.append((max(0, -a), max(0, b - anh.shape[k])))
        sl.append(slice(max(0, a), min(anh.shape[k], b)))
    v = np.pad(anh[tuple(sl)], pad, constant_values=0.0)
    moi = [max(int(round(s * k)), 1) for s, k in zip(sp, v.shape)]
    t = noi_suy_tt(v.astype(F32), moi)
    out = np.zeros((n, n, n), F32)
    s_, d_ = [], []
    for k in moi:
        if k >= n:
            a0 = (k - n) // 2; s_.append(slice(a0, a0 + n)); d_.append(slice(0, n))
        else:
            b0 = (n - k) // 2; s_.append(slice(0, k)); d_.append(slice(b0, b0 + k))
    out[tuple(d_)] = t[tuple(s_)]
    return out
