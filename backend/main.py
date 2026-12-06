"""FastAPI — website AI hỗ trợ đọc CT phổi.

Chạy:  uvicorn backend.main:app --host 0.0.0.0 --port 8000   (từ thư mục lung-cancer-ai/)

Mọi tác vụ nặng (tải IDC, tách thùy, quét volume, tiến triển) chạy tuần tự
trong một luồng nền duy nhất (một GPU). Tiến độ: GET /api/jobs/{id} hoặc
WebSocket /ws/jobs/{id}.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config, storage
from .model_loader import loi_nap, nap_mo_hinh
from .schemas import YeuCauBaoCao, YeuCauPhanTich, YeuCauTaiIDC, YeuCauTienTrien

app = FastAPI(title="Lung CT AI — nốt phổi", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Kich-Thuoc", "X-Kieu"])
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=4)

# --------------------------------------------------------------------------
# Hàng đợi công việc
# --------------------------------------------------------------------------
_THUC_THI = ThreadPoolExecutor(max_workers=1)
_VIEC: dict[str, dict] = {}
_KHOA = threading.Lock()


def _tao_viec(loai: str) -> dict:
    v = dict(job_id=uuid.uuid4().hex[:12], loai=loai, trang_thai="cho", tien_do=0.0, buoc="Đang chờ",
             nhat_ky=[], ket_qua=None, loi=None)
    with _KHOA:
        _VIEC[v["job_id"]] = v
    return v


def _bao(v):
    def f(p: float, s: str):
        with _KHOA:
            v["tien_do"] = round(float(p), 4)
            if s != v["buoc"]:
                v["buoc"] = s
                if not s.startswith("Quét phân đoạn: cửa sổ"):
                    v["nhat_ky"].append(f"[{time.strftime('%H:%M:%S')}] {s}")
    return f


def _chay(v, ham, *a):
    def boc():
        v["trang_thai"] = "dang_chay"
        try:
            v["ket_qua"] = ham(_bao(v), *a)
            v["trang_thai"], v["tien_do"] = "xong", 1.0
        except Exception as e:
            v["trang_thai"], v["loi"] = "loi", f"{e}"
            v["nhat_ky"].append(f"LỖI: {e}")
            traceback.print_exc()
    _THUC_THI.submit(boc)
    return {k: v[k] for k in ("job_id", "loai", "trang_thai")}


def _phan_tich(bao, study_id: str):
    from .inference import phan_tich_ca
    meta = storage.doc_meta(study_id)
    kq = phan_tich_ca(storage.thu_muc_ca(study_id), meta, bao)
    return dict(study_id=study_id, tong_quan=kq["tong_quan"])


def _sau_khi_nhap(meta: dict, tu_dong: bool) -> dict:
    out = dict(study_id=meta["study_id"], series_uid=meta["series_uid"], ghi_chu=meta["ghi_chu"])
    if tu_dong:
        v = _tao_viec("phan_tich")
        out["job_phan_tich"] = _chay(v, _phan_tich, meta["study_id"])["job_id"]
    return out


# --------------------------------------------------------------------------
# Hệ thống
# --------------------------------------------------------------------------
@app.get("/api/system")
def he_thong():
    try:
        mh = nap_mo_hinh()
        return dict(san_sang=True, mo_hinh=mh.thong_tin())
    except Exception as e:
        return dict(san_sang=False, loi=loi_nap() or str(e),
                    huong_dan="Cần: PyTorch, MONAI, SimpleITK, lungmask; models/ut_phoi.py; models/dn_day_du.pt.")


@app.get("/api/jobs/{job_id}")
def cong_viec(job_id: str):
    v = _VIEC.get(job_id)
    if v is None:
        raise HTTPException(404, "Không có công việc này")
    return v


@app.websocket("/ws/jobs/{job_id}")
async def ws_cong_viec(ws: WebSocket, job_id: str):
    await ws.accept()
    try:
        while True:
            v = _VIEC.get(job_id)
            if v is None:
                await ws.send_json(dict(loi="Không có công việc này", trang_thai="loi"))
                break
            await ws.send_json(v)
            if v["trang_thai"] in ("xong", "loi"):
                break
            await asyncio.sleep(0.4)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Ca chụp
# --------------------------------------------------------------------------
@app.post("/api/studies/load")
def tai_ca(yc: YeuCauTaiIDC):
    from .dicom_loader import tai_tu_idc

    def lam(bao):
        thu_muc, uid, ghi = tai_tu_idc(yc.study_uid, yc.series_uid, bao)
        meta = storage.nhap_thu_muc(thu_muc, uid, "idc", bao)
        meta["ghi_chu"] = ghi + meta["ghi_chu"]
        (storage.thu_muc_ca(meta["study_id"]) / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return _sau_khi_nhap(meta, yc.tu_dong_phan_tich)

    return _chay(_tao_viec("tai_idc"), lam)


@app.post("/api/studies/upload")
async def tai_len(files: list[UploadFile] = File(...), series_uid: str | None = Form(None),
                  tu_dong_phan_tich: bool = Form(True)):
    tam = config.THU_MUC_TAM / uuid.uuid4().hex
    tam.mkdir(parents=True)
    for i, f in enumerate(files):
        ten = Path(f.filename or f"f{i}").name or f"f{i}"
        dich = tam / f"{i:05d}_{ten}"
        with open(dich, "wb") as o:
            shutil.copyfileobj(f.file, o)
        if ten.lower().endswith(".zip"):
            from .dicom_loader import giai_nen_an_toan
            giai_nen_an_toan(dich, tam / f"zip_{i}")
            dich.unlink()

    def lam(bao):
        try:
            meta = storage.nhap_thu_muc(tam, series_uid, "tai_len", bao)
        finally:
            shutil.rmtree(tam, ignore_errors=True)
        return _sau_khi_nhap(meta, tu_dong_phan_tich)

    return _chay(_tao_viec("tai_len"), lam)


@app.get("/api/studies")
def cac_ca():
    return storage.danh_sach()


@app.get("/api/studies/{study_id}/metadata")
def metadata(study_id: str):
    try:
        return storage.doc_meta(study_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


@app.get("/api/studies/{study_id}/volume")
def volume(study_id: str):
    """HU của các lát DICOM gốc, nhị phân little-endian, thứ tự C (k, j, i); kiểu ở header X-Kieu
    (int16, hoặc float32 nếu RescaleSlope không nguyên). Hình học lấy ở /metadata."""
    p = storage.thu_muc_ca(study_id) / "volume.npy"
    if not p.exists():
        raise HTTPException(404, "Chưa có volume")
    import numpy as np
    a = np.load(p, mmap_mode="r")
    kieu = "int16" if a.dtype == np.int16 else "float32"
    return Response(content=np.ascontiguousarray(a).astype("<i2" if kieu == "int16" else "<f4").tobytes(),
                    media_type="application/octet-stream",
                    headers={"X-Kich-Thuoc": ",".join(map(str, a.shape[::-1])), "X-Kieu": kieu})


# --------------------------------------------------------------------------
# AI
# --------------------------------------------------------------------------
@app.post("/api/ai/analyze")
def phan_tich(yc: YeuCauPhanTich):
    storage.doc_meta(yc.study_id)
    return _chay(_tao_viec("phan_tich"), _phan_tich, yc.study_id)


@app.get("/api/ai/results/{study_id}")
def ket_qua(study_id: str):
    kq = storage.doc_ket_qua(study_id)
    if kq is None:
        return JSONResponse(dict(study_id=study_id, trang_thai="chua_phan_tich"))
    tt = storage.thu_muc_ca(study_id) / "tien_trien.json"
    kq["tien_trien"] = json.loads(tt.read_text(encoding="utf-8")) if tt.exists() else None
    return kq


@app.get("/api/ai/results/{study_id}/labelmap")
def labelmap(study_id: str):
    """Volume nhãn nốt (uint16, cùng lưới và thứ tự với /volume; 0 = nền, k = Nodule k)."""
    p = storage.thu_muc_ca(study_id) / "nhan.npy"
    if not p.exists():
        raise HTTPException(404, "Chưa phân tích")
    import numpy as np
    a = np.load(p, mmap_mode="r")
    return Response(content=np.ascontiguousarray(a).astype("<u2").tobytes(), media_type="application/octet-stream",
                    headers={"X-Kich-Thuoc": ",".join(map(str, a.shape[::-1])), "X-Kieu": "uint16"})


@app.post("/api/ai/progression")
def tien_trien(yc: YeuCauTienTrien):
    if len(set(yc.study_ids)) < 2:
        raise HTTPException(400, "Chưa đủ dữ liệu đánh giá tiến triển: cần ít nhất hai lần chụp khác nhau.")
    from .progression import danh_gia
    return _chay(_tao_viec("tien_trien"), lambda bao: danh_gia(list(dict.fromkeys(yc.study_ids)), storage.doc_meta, bao))


@app.get("/api/ai/nodules/{nodule_id}")
def not_phoi(nodule_id: str):
    """nodule_id dạng '<study_id>-N03' (trường `khoa` trong kết quả)."""
    sid, _, so = nodule_id.partition("-N")
    kq = storage.doc_ket_qua(sid)
    if kq is None or not so.isdigit():
        raise HTTPException(404, "Không có nốt này")
    n = next((n for n in kq["nots"] if n["id"] == int(so)), None)
    if n is None:
        raise HTTPException(404, "Không có nốt này")
    return n


@app.post("/api/reports/export")
def bao_cao(yc: YeuCauBaoCao):
    if yc.dinh_dang == "dicom":
        from starlette.background import BackgroundTask
        from .dicom_export import don, xuat_goi_dicom
        try:
            p = xuat_goi_dicom(yc.study_id, yc.kem_ct)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return FileResponse(p, media_type="application/zip", filename=p.name, background=BackgroundTask(don, p))
    if yc.dinh_dang == "json":
        kq = storage.doc_ket_qua(yc.study_id)
        if kq is None:
            raise HTTPException(400, "Ca chưa được phân tích")
        return JSONResponse(dict(metadata=storage.doc_meta(yc.study_id), ket_qua=kq),
                            headers={"Content-Disposition": f'attachment; filename="ket_qua_{yc.study_id}.json"'})
    from .reports import xuat_html
    try:
        h = xuat_html(yc.study_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return HTMLResponse(h, headers={"Content-Disposition": f'attachment; filename="bao_cao_{yc.study_id}.html"'})


# Frontend đã build (frontend/dist) — phục vụ cùng cổng nếu có
_DIST = config.GOC / "frontend" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="web")
