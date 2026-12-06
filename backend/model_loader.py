"""Nạp mô hình TRỰC TIẾP từ ut_phoi.py — không chép lại kiến trúc.

ut_phoi.py là notebook Colab xuất ra: có lệnh `!pip`, gắn Google Drive, và chạy
huấn luyện ngay khi import. Vì vậy không `import` nó được. Module này đọc mã
nguồn, phân tích cú pháp (ast) rồi CHỈ thực thi các định nghĩa cần cho suy
luận, đúng nguyên văn trong file, giữ nguyên số dòng để lỗi chỉ thẳng về
ut_phoi.py:

  - Kiến trúc: KhoiConv3D, ChuY3D, DauTienTrien, MangDaNhiem3D           (ô 8)
  - Tiền xử lý: CFG, HU0/HU1, KHOI, K3/K2, TF_SEG_XAC_DINH, TF_SEG_VAL  (ô 1, ô 7)
  - Khối nốt & trọng số gộp: SP_NOT, SP_GD1, cau_giua, CAU_GOP, N_CLS   (ô 5, ô 8)
  - Quét toàn khối: NGUONG_QUET, VOXEL_TOI_THIEU, NOI_PHOI_MM, VOXEL_MM3,
    mat_na_phoi, khoi_1mm                                               (ô 14)
  - Tiến triển: NGUONG_TANG, vdt_ngay                                   (ô 2)
  - Tên thùy: TEN_THUY                                                  (ô 4)

Nếu một tên không còn trong ut_phoi.py, việc nạp DỪNG và báo lỗi, không có
phương án dự phòng tự chế.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

DINH_NGHIA_CAN = [
    "KhoiConv3D", "ChuY3D", "DauTienTrien", "MangDaNhiem3D",
    "cau_giua", "khoi_1mm", "mat_na_phoi", "vdt_ngay",
]
GAN_CAN = [
    "CFG", "NGUONG_TANG", "TEN_THUY", "N_CLS", "HU0", "HU1", "KHOI", "K3", "K2",
    "TF_SEG_XAC_DINH", "TF_SEG_VAL", "SP_NOT", "SP_GD1", "BK_GOP_MM", "CAU_GOP",
    "NGUONG_QUET", "VOXEL_TOI_THIEU", "NOI_PHOI_MM", "VOXEL_MM3",
]


def _ten_gan(node) -> list[str]:
    """Tên biến được gán TRỰC TIẾP (bỏ qua gán vào phần tử như CFG['X'] = ...)."""
    out = []
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name):
                out.append(t.id)
            elif isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
                out += [e.id for e in t.elts]
    return out


def doc_ma_nguon(duong_dan: Path) -> str:
    src = Path(duong_dan).read_text(encoding="utf-8")
    # Lệnh IPython (!pip, %magic) không phải cú pháp Python: biến thành chú thích,
    # giữ nguyên số dòng.
    return "\n".join(("#" + l) if re.match(r"^\s*[!%]", l) else l for l in src.split("\n"))


def trich_xuat(duong_dan: Path) -> dict[str, tuple[int, ast.AST]]:
    """Tìm định nghĩa CUỐI CÙNG của mỗi tên cần (notebook có ô bị chép hai lần)."""
    cay = ast.parse(doc_ma_nguon(duong_dan), filename=str(duong_dan))
    tim: dict[str, tuple[int, ast.AST]] = {}
    for node in cay.body:                                  # chỉ cấp cao nhất
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DINH_NGHIA_CAN:
            tim[node.name] = (node.lineno, node)
        for ten in _ten_gan(node):
            if ten in GAN_CAN:
                tim[ten] = (node.lineno, node)
    thieu = [t for t in DINH_NGHIA_CAN + GAN_CAN if t not in tim]
    if thieu:
        raise RuntimeError(f"ut_phoi.py thiếu định nghĩa: {', '.join(thieu)} — "
                           f"không thể tích hợp mà không đoán.")
    return tim


def thuc_thi(duong_dan: Path, ns: dict) -> list[dict]:
    """Thực thi các nút đã chọn theo đúng thứ tự dòng trong file."""
    tim = trich_xuat(duong_dan)
    nut = sorted({id(n): (ln, n) for ln, n in tim.values()}.values(), key=lambda x: x[0])
    nhat_ky = []
    for ln, n in nut:
        mod = ast.Module(body=[n], type_ignores=[])
        exec(compile(mod, str(duong_dan), "exec"), ns)
        ten = getattr(n, "name", None) or ", ".join(_ten_gan(n))
        nhat_ky.append(dict(dong=ln, ten=ten, loai=type(n).__name__))
    return nhat_ky


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class MoHinh:
    ns: dict
    model: object
    dev: object
    amp: dict
    tf_linh: object
    nhat_ky_trich: list
    checkpoint: dict
    cau_hinh: dict | None
    canh_bao: list = field(default_factory=list)
    so_tham_so: int = 0

    # ---- hiệu chuẩn Platt và ngưỡng (đã khớp trên VAL ở Colab) ----
    def hieu_chuan(self, p_tho: float):
        if not self.cau_hinh:
            return None
        e = 1e-6
        z = min(max(p_tho, e), 1 - e)                     # đúng _logit() ô 12/14
        x = math.log(z / (1 - z))
        pl = self.cau_hinh["platt"]
        return 1.0 / (1.0 + math.exp(-(pl["coef"] * x + pl["intercept"])))

    def nguong(self):
        if not self.cau_hinh:
            return None
        t = self.cau_hinh["nguong"][config.NGUONG_CHINH]
        return dict(ten=config.NGUONG_CHINH,
                    mo_ta={"do_nhay_90": "độ nhạy 90% trên tập val",
                           "youden": "Youden trên tập val"}[config.NGUONG_CHINH],
                    gia_tri_tho=float(t), gia_tri_hieu_chuan=self.hieu_chuan(float(t)))

    def thong_tin(self) -> dict:
        m = self.model
        return dict(
            kien_truc="MangDaNhiem3D(kenh_goc=32, sau=4) — bộ mã hoá chung + ChuY3D, "
                      "ba đầu ra: phân đoạn (dau_pd), phân loại (dau_pl), tiến triển (dau_tt)",
            nhanh=dict(chu_y=m.chu_y is not None, phan_doan=bool(m.dung_phan_doan),
                       tien_trien=m.dau_tt is not None),
            so_tham_so=self.so_tham_so,
            checkpoint=self.checkpoint,
            ut_phoi_py=str(config.UT_PHOI_PY),
            dinh_nghia_da_nap=self.nhat_ky_trich,
            tien_xu_ly=dict(buoc_luoi_mm=list(self.ns["SP_GD1"]), cua_so_hu=list(self.ns["CFG"]["HU"]),
                            khoi_truot=list(self.ns["KHOI"]), nguong_quet=self.ns["NGUONG_QUET"],
                            voxel_toi_thieu=self.ns["VOXEL_TOI_THIEU"], noi_phoi_mm=self.ns["NOI_PHOI_MM"]),
            thu_tu_truc_khoi=config.THU_TU_TRUC_KHOI,
            hieu_chuan=self.cau_hinh,
            nguong=self.nguong(),
            thiet_bi=str(self.dev),
            canh_bao=self.canh_bao,
        )


_KHOA = threading.Lock()
_MO_HINH: MoHinh | None = None
_LOI: str | None = None


def nap_mo_hinh() -> MoHinh:
    """Nạp một lần, dùng chung cho mọi yêu cầu."""
    global _MO_HINH, _LOI
    with _KHOA:
        if _MO_HINH is not None:
            return _MO_HINH
        try:
            _MO_HINH = _nap()
            _LOI = None
        except Exception as e:  # ghi lại để /api/system báo đúng nguyên nhân
            _LOI = f"{type(e).__name__}: {e}"
            raise
        return _MO_HINH


def loi_nap() -> str | None:
    return _LOI


def _nap() -> MoHinh:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy import ndimage
    from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
                                  ScaleIntensityRanged, CropForegroundd, SpatialPadd, Lambdad,
                                  DeleteItemsd, CastToTyped, EnsureTyped)

    if not config.UT_PHOI_PY.exists():
        raise FileNotFoundError(f"Không thấy {config.UT_PHOI_PY}")
    if not config.CHECKPOINT.exists():
        raise FileNotFoundError(f"Không thấy checkpoint {config.CHECKPOINT} — chép dn_day_du.pt từ "
                                f"Drive (tinh_chinh_da_2/checkpoints) vào thư mục models/.")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = dict(
        np=np, torch=torch, nn=nn, F=F, math=math, ndimage=ndimage,
        R="", W="",                 # CFG tham chiếu hai đường dẫn Drive; không dùng khi suy luận
        Compose=Compose, LoadImaged=LoadImaged, EnsureChannelFirstd=EnsureChannelFirstd,
        Orientationd=Orientationd, Spacingd=Spacingd, ScaleIntensityRanged=ScaleIntensityRanged,
        CropForegroundd=CropForegroundd, SpatialPadd=SpatialPadd, Lambdad=Lambdad,
        DeleteItemsd=DeleteItemsd, CastToTyped=CastToTyped, EnsureTyped=EnsureTyped,
        DEV=dev,
    )
    nhat_ky = thuc_thi(config.UT_PHOI_PY, ns)

    # TF_LINH — đúng ô 14: bản sao TF_SEG_VAL cho phép thiếu khoá (ca chỉ có ảnh + phổi)
    tf_linh = copy.deepcopy(ns["TF_SEG_VAL"])
    for t in tf_linh.transforms:
        if hasattr(t, "allow_missing_keys"):
            t.allow_missing_keys = True

    # Mô hình đề xuất — đúng ô 0 / ô 11
    model = ns["MangDaNhiem3D"](dung_chu_y=True, dung_phan_doan=True, dung_tien_trien=True).to(dev)
    sd = torch.load(config.CHECKPOINT, map_location=dev, weights_only=True)
    nguon = "state_dict EMA (torch.save(ema.m.state_dict()) — ô 9)"
    if isinstance(sd, dict) and "ema" in sd and "model" in sd:
        sd, nguon = sd["ema"], "khoá 'ema' trong checkpoint *_cuoi.pt"
    model.load_state_dict(sd, strict=True)              # strict: sai kiến trúc là dừng
    model.eval()
    so_ts = sum(p.numel() for p in model.parameters())

    ck_sha = sha256(config.CHECKPOINT)
    checkpoint = dict(duong_dan=str(config.CHECKPOINT), sha256=ck_sha, nguon_trong_so=nguon)
    canh_bao = []

    # Hiệu chuẩn + ngưỡng: CHỈ dùng nếu khớp đúng checkpoint này
    cau_hinh = None
    if config.CAU_HINH_DANH_GIA.exists():
        ch = json.loads(config.CAU_HINH_DANH_GIA.read_text(encoding="utf-8"))
        if ch.get("checkpoint_sha256") != ck_sha:
            canh_bao.append("cau_hinh_danh_gia.json được tạo cho checkpoint khác (sha256 lệch) — "
                            "KHÔNG dùng hiệu chuẩn và ngưỡng của nó. Chạy lại colab/xuat_cau_hinh_danh_gia.py.")
        else:
            cau_hinh = ch
            checkpoint["auc_val"] = ch.get("auc_val")
    else:
        canh_bao.append("Chưa có models/cau_hinh_danh_gia.json: hiển thị xác suất THÔ, chưa hiệu chuẩn, "
                        "và CHƯA THIẾT LẬP NGƯỠNG phân loại.")
    canh_bao.append("Ô 15/16 của ut_phoi.py đo trần độ nhạy của nhánh dò tự động chỉ 15–24%: "
                    "danh sách nốt có thể bỏ sót phần lớn tổn thương và chứa dương tính giả.")

    amp = dict(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda"))
    return MoHinh(ns=ns, model=model, dev=dev, amp=amp, tf_linh=tf_linh, nhat_ky_trich=nhat_ky,
                  checkpoint=checkpoint, cau_hinh=cau_hinh, canh_bao=canh_bao, so_tham_so=so_ts)
