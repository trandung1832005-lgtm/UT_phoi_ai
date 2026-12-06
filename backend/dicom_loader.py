"""Đọc DICOM (thư mục tải lên hoặc tải từ IDC), chọn đúng series CT và kiểm tra.

Ảnh đưa vào mô hình đọc bằng đúng cách ô 3 (doc_dicom): SimpleITK
ImageSeriesReader + GDCM, GDCM tự áp RescaleSlope/Intercept → HU float32.
Phần kiểm tra (số lát, thứ tự, khoảng cách, hướng...) làm trên header pydicom
và đối chiếu với ảnh SimpleITK sau khi đọc.
"""
from __future__ import annotations

import os
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config

TRUONG = ["SeriesInstanceUID", "StudyInstanceUID", "Modality", "ImagePositionPatient",
          "ImageOrientationPatient", "PixelSpacing", "SliceThickness", "RescaleSlope",
          "RescaleIntercept", "Rows", "Columns", "InstanceNumber", "PatientID", "PatientSex",
          "PatientAge", "PatientName", "StudyDate", "SeriesDescription", "Manufacturer",
          "ConvolutionKernel", "SOPClassUID"]


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
def _gia_tri(v):
    if v is None:
        return None
    try:
        from pydicom.multival import MultiValue
        if isinstance(v, (list, tuple, MultiValue)):
            return [float(x) for x in v]
    except Exception:
        pass
    if hasattr(v, "original_string") or type(v).__name__ in ("DSfloat", "DSdecimal", "IS"):
        return float(v)
    if isinstance(v, (int, float)):
        return v
    return str(v)


def doc_header(p: Path) -> dict | None:
    import pydicom
    try:
        ds = pydicom.dcmread(str(p), stop_before_pixels=True)
    except Exception:
        return None
    if "SeriesInstanceUID" not in ds:
        return None
    h = {k: _gia_tri(getattr(ds, k, None)) for k in TRUONG}
    h["_file"] = str(p)
    return h


def quet_thu_muc(goc: Path) -> dict[str, list[dict]]:
    """Mọi file DICOM dưới goc, nhóm theo SeriesInstanceUID."""
    nhom: dict[str, list[dict]] = defaultdict(list)
    for thu_muc, _, files in os.walk(goc):
        for f in files:
            h = doc_header(Path(thu_muc) / f)
            if h is not None:
                nhom[h["SeriesInstanceUID"]].append(h)
    return dict(nhom)


def tom_tat_series(nhom: dict[str, list[dict]]) -> list[dict]:
    out = []
    for uid, hs in nhom.items():
        h = hs[0]
        out.append(dict(series_uid=uid, study_uid=h.get("StudyInstanceUID"), modality=h.get("Modality"),
                        so_file=len(hs), mo_ta=h.get("SeriesDescription")))
    return sorted(out, key=lambda d: (d["modality"] != "CT", -d["so_file"]))


def chon_series(nhom: dict[str, list[dict]], series_uid: str | None) -> tuple[str, list[str]]:
    """Chọn series CT. Nếu UID được chỉ định không phải CT (vd SEG/SR dẫn xuất),
    chọn series CT nhiều lát nhất của cùng study — đúng logic chon_series_ct ở ô 3."""
    ghi = []
    if series_uid and series_uid in nhom and nhom[series_uid][0].get("Modality") == "CT":
        return series_uid, ghi
    if series_uid:
        if series_uid in nhom:
            ghi.append(f"Series {series_uid} có Modality = {nhom[series_uid][0].get('Modality')}, "
                       f"không phải CT — không đưa vào mô hình.")
        else:
            ghi.append(f"Không có series {series_uid} trong dữ liệu đã tải.")
    ct = [(len(v), u) for u, v in nhom.items() if v[0].get("Modality") == "CT"]
    if not ct:
        raise ValueError("Không có series CT nào trong dữ liệu. " + " ".join(ghi))
    n, uid = max(ct)
    ghi.append(f"Đã chọn series CT nhiều lát nhất: {uid} ({n} lát).")
    return uid, ghi


# --------------------------------------------------------------------------
# Kiểm tra trên header (thuần Python — kiểm thử được không cần pydicom)
# --------------------------------------------------------------------------
def _kq(ma, ten, ket_qua, chi_tiet):
    return dict(ma=ma, ten=ten, ket_qua=ket_qua, chi_tiet=chi_tiet)


def kiem_tra_header(hs: list[dict], series_uid: str) -> tuple[list[dict], list[dict], dict]:
    """Trả (danh sách kiểm tra, header đã sắp theo vị trí, thông số hình học)."""
    kt = []
    sai_uid = [h for h in hs if h.get("SeriesInstanceUID") != series_uid]
    kt.append(_kq("series_uid", "SeriesInstanceUID khớp", "dat" if not sai_uid else "loi",
                  f"{len(hs)} file thuộc {series_uid}" if not sai_uid else f"{len(sai_uid)} file lệch UID"))
    mod = {h.get("Modality") for h in hs}
    kt.append(_kq("modality", "Modality là CT", "dat" if mod == {"CT"} else "loi", ", ".join(map(str, mod))))

    thieu_hh = [h for h in hs if not h.get("ImagePositionPatient") or not h.get("ImageOrientationPatient")]
    if thieu_hh:
        kt.append(_kq("hinh_hoc", "Có ImagePositionPatient / ImageOrientationPatient", "loi",
                      f"{len(thieu_hh)} file thiếu thông tin hình học"))
        return kt, hs, {}

    iop = np.array([h["ImageOrientationPatient"] for h in hs], float)
    lech_iop = float(np.abs(iop - iop[0]).max())
    kt.append(_kq("huong", "ImageOrientationPatient đồng nhất", "dat" if lech_iop < 1e-4 else "loi",
                  f"IOP = {np.round(iop[0], 4).tolist()} | lệch tối đa {lech_iop:.2e}"))
    hang, cot = iop[0][:3], iop[0][3:]
    phap = np.cross(hang, cot)
    vt = np.array([h["ImagePositionPatient"] for h in hs], float)
    d = vt @ phap
    thu_tu = np.argsort(d)
    hs_sx = [hs[i] for i in thu_tu]
    d = d[thu_tu]

    trung = int((np.diff(d) < 1e-3).sum())
    kt.append(_kq("so_lat", "Số lát = số file, không trùng vị trí", "dat" if trung == 0 else "loi",
                  f"{len(hs)} lát" + (f" | {trung} cặp trùng vị trí" if trung else "")))

    khoang = np.diff(d)
    tv = float(np.median(khoang)) if len(khoang) else float("nan")
    lech = float(np.abs(khoang - tv).max()) if len(khoang) else 0.0
    thieu = int((khoang > config.HE_SO_THIEU_LAT * tv).sum()) if len(khoang) else 0
    kt.append(_kq("khoang_cach", "Khoảng cách lát đều, không thiếu lát",
                  "dat" if (thieu == 0 and lech < 0.01 * max(tv, 1e-6) + 1e-3) else ("loi" if thieu else "canh_bao"),
                  f"trung vị {tv:.3f} mm | lệch tối đa {lech:.3f} mm | {thieu} chỗ thiếu lát"))

    # Thứ tự InstanceNumber (chỉ thông tin): nhiều máy đánh số ngược chiều
    inst = [h.get("InstanceNumber") for h in hs_sx]
    if all(isinstance(x, (int, float)) for x in inst):
        tang = all(a < b for a, b in zip(inst, inst[1:]))
        giam = all(a > b for a, b in zip(inst, inst[1:]))
        kt.append(_kq("thu_tu", "Thứ tự lát theo vị trí không gian", "dat",
                      "sắp theo ImagePositionPatient chiếu lên pháp tuyến; InstanceNumber "
                      + ("tăng cùng chiều" if tang else "giảm ngược chiều" if giam else "KHÔNG đơn điệu")))

    ps = np.array([h.get("PixelSpacing") or [np.nan, np.nan] for h in hs], float)
    lech_ps = float(np.nanmax(np.abs(ps - ps[0]))) if len(ps) else 0
    kt.append(_kq("pixel_spacing", "PixelSpacing đồng nhất",
                  "dat" if np.isfinite(ps).all() and lech_ps < 1e-4 else "loi",
                  f"{ps[0].tolist()} mm"))
    kich = {(h.get("Rows"), h.get("Columns")) for h in hs}
    kt.append(_kq("kich_thuoc", "Rows × Columns đồng nhất", "dat" if len(kich) == 1 else "loi",
                  ", ".join(f"{r}×{c}" for r, c in kich)))
    co_rs = sum(1 for h in hs if h.get("RescaleSlope") is not None and h.get("RescaleIntercept") is not None)
    kt.append(_kq("rescale", "Có RescaleSlope/Intercept (chuyển HU)", "dat" if co_rs == len(hs) else "canh_bao",
                  f"{co_rs}/{len(hs)} file | slope {hs[0].get('RescaleSlope')} intercept {hs[0].get('RescaleIntercept')}"))
    dd = hs[0].get("SliceThickness")
    kt.append(_kq("do_day", "SliceThickness (thông tin)", "dat", f"{dd} mm | khoảng cách tâm lát {tv:.3f} mm"))

    hh = dict(so_lat=len(hs), khoang_cach_lat=tv, pixel_spacing=ps[0].tolist(), iop=iop[0].tolist(),
              phap_tuyen=phap.tolist(), do_day_lat=dd)
    return kt, hs_sx, hh


def kiem_tra_sitk(kt: list, img, hh: dict, file_gdcm: list[str], hs_sx: list[dict]) -> list:
    """Đối chiếu ảnh SimpleITK đã đọc với header."""
    sz, sp = img.GetSize(), img.GetSpacing()
    d = np.array(img.GetDirection()).reshape(3, 3)
    dung_kt = sz[2] == hh["so_lat"]
    kt.append(_kq("sitk_so_lat", "Volume đọc đủ mọi lát", "dat" if dung_kt else "loi",
                  f"kích thước (x, y, z) = {sz} | header {hh['so_lat']} lát"))
    sai_sp = abs(sp[2] - hh["khoang_cach_lat"])
    kt.append(_kq("sitk_spacing", "Spacing của volume khớp header",
                  "dat" if sai_sp < 0.01 + 0.01 * hh["khoang_cach_lat"] else "loi",
                  f"spacing (x, y, z) = {tuple(round(s, 4) for s in sp)} mm"))
    iop = np.array(hh["iop"])
    sai_d = max(np.abs(d[:, 0] - iop[:3]).max(), np.abs(d[:, 1] - iop[3:]).max())
    kt.append(_kq("sitk_huong", "Hướng volume khớp ImageOrientationPatient", "dat" if sai_d < 1e-3 else "loi",
                  f"direction = {np.round(d, 4).tolist()}"))
    thu_tu_ta = [Path(h["_file"]).name for h in hs_sx]
    thu_tu_gdcm = [Path(f).name for f in file_gdcm]
    cung = thu_tu_ta == thu_tu_gdcm or thu_tu_ta == thu_tu_gdcm[::-1]
    kt.append(_kq("sitk_thu_tu", "GDCM sắp lát cùng thứ tự với ImagePositionPatient",
                  "dat" if cung else "loi", "khớp" if cung else "thứ tự lệch"))
    return kt


def co_loi(kt: list) -> list[str]:
    return [f"{k['ten']}: {k['chi_tiet']}" for k in kt if k["ket_qua"] == "loi"]


# --------------------------------------------------------------------------
# Đọc volume
# --------------------------------------------------------------------------
def doc_series(thu_muc: Path, series_uid: str):
    """Đúng ô 3 (doc_dicom) nhưng chỉ định rõ series thay vì lấy series đầu tiên."""
    import SimpleITK as sitk
    r = sitk.ImageSeriesReader()
    ids = r.GetGDCMSeriesIDs(str(thu_muc))
    khop = [i for i in ids if i == series_uid] or [i for i in ids if i.startswith(series_uid)]
    if not khop:
        raise ValueError(f"GDCM không thấy series {series_uid} trong {thu_muc}")
    files = r.GetGDCMSeriesFileNames(str(thu_muc), khop[0])
    r.SetFileNames(files)
    return sitk.Cast(r.Execute(), sitk.sitkFloat32), list(files)


def thong_tin_benh_nhan(h: dict) -> dict:
    tuoi = str(h.get("PatientAge") or "")
    return dict(PatientID=str(h.get("PatientID") or ""), PatientName=str(h.get("PatientName") or ""),
                gioi=h.get("PatientSex") or None, tuoi=int(tuoi[:3]) if tuoi[:3].isdigit() else None,
                ngay_chup=str(h.get("StudyDate") or ""), kernel=str(h.get("ConvolutionKernel") or ""),
                hang_may=str(h.get("Manufacturer") or ""), mo_ta_series=str(h.get("SeriesDescription") or ""))


# --------------------------------------------------------------------------
# Nguồn dữ liệu
# --------------------------------------------------------------------------
def giai_nen_an_toan(zip_path: Path, dich: Path):
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            p = (dich / m.filename).resolve()
            if not str(p).startswith(str(dich.resolve())):
                raise ValueError(f"Đường dẫn không an toàn trong zip: {m.filename}")
            if m.is_dir():
                p.mkdir(parents=True, exist_ok=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as a, open(p, "wb") as b:
                    shutil.copyfileobj(a, b)


def tai_tu_idc(study_uid: str, series_uid: str | None, bao) -> tuple[Path, str, list[str]]:
    """Tải series CT từ IDC bằng idc-index (đúng ô 3: lay_idc, chon_series_ct, tai_series)."""
    from idc_index import IDCClient
    c = IDCClient()
    bao(0.05, "Truy vấn chỉ mục IDC")
    bang = c.sql_query(f"""
        SELECT SeriesInstanceUID, Modality, SeriesDescription, instanceCount
        FROM index WHERE StudyInstanceUID = '{study_uid.replace("'", "")}'
        ORDER BY Modality, instanceCount DESC""")
    if len(bang) == 0:
        raise ValueError(f"IDC không có study {study_uid}")
    ghi = []
    ds = {r.SeriesInstanceUID: (r.Modality, int(r.instanceCount)) for r in bang.itertuples()}
    if series_uid and ds.get(series_uid, (None,))[0] == "CT":
        uid = series_uid
    else:
        if series_uid:
            ghi.append(f"Series {series_uid} có Modality = {ds.get(series_uid, ('không có trong study',))[0]}, "
                       "không phải CT (notebook đặt tên SERIES_UID_PHAI_SINH).")
        ct = bang[bang.Modality == "CT"].sort_values("instanceCount", ascending=False)
        if not len(ct):
            raise ValueError("Study không có series CT")
        uid = ct.iloc[0].SeriesInstanceUID
        ghi.append(f"Chọn series CT nhiều lát nhất của study: {uid} ({int(ct.iloc[0].instanceCount)} lát) — "
                   "đúng chon_series_ct ở ô 3.")
    dich = config.THU_MUC_IDC / uid
    if not any(dich.rglob("*.dcm")):
        bao(0.1, f"Tải {ds[uid][1]} lát từ IDC")
        dich.mkdir(parents=True, exist_ok=True)
        c.download_from_selection(downloadDir=str(dich), seriesInstanceUID=[uid])
    return dich, uid, ghi
