"""Đánh giá tiến triển giữa các lần chụp bằng nhánh tien_trien() của MangDaNhiem3D.

ut_phoi.py có kiến trúc (DauTienTrien: cross-attention T1↔T0 + FiLM theo Δt) và
quy trình huấn luyện (cặp khối 64³ 1 mm, mỗi khối cắt quanh nốt CỦA lần chụp
đó, nhãn y = log(V1/V0)), nhưng không có hàm suy luận cho ca mới. Lớp tích hợp
này dựng đúng đầu vào đó:
  1. Mỗi lần chụp phải đã được phân tích (danh sách nốt + ảnh lưới làm việc).
  2. Đăng ký cứng (Euler 3D, Mattes MI, giới hạn trong phổi) lần sau → lần trước,
     để đưa tâm nốt về cùng hệ tọa độ.
  3. Ghép nốt bằng thuật toán Hungary trên khoảng cách sau đăng ký, chỉ nhận cặp
     cách nhau ≤ NGUONG_GHEP_NOT_MM (quy ước của website, hiển thị trên giao diện).
  4. Mỗi cặp: khoi_1mm() quanh tâm nốt ở từng lần chụp → model.tien_trien(x0, x1, Δt).
Một lần chụp duy nhất → từ chối, không dự đoán.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .model_loader import nap_mo_hinh


def _ngay(s: str):
    try:
        return datetime.strptime(str(s)[:8], "%Y%m%d")
    except Exception:
        return None


def dang_ky_cung(thu_muc_co_dinh: Path, thu_muc_di_dong: Path) -> dict:
    """Trả phép biến đổi ánh xạ điểm LPS lần trước (cố định) → lần sau (di động)."""
    import SimpleITK as sitk
    f = sitk.Clamp(sitk.ReadImage(str(thu_muc_co_dinh / "ct.nii.gz"), sitk.sitkFloat32), sitk.sitkFloat32, -1000, 400)
    m = sitk.Clamp(sitk.ReadImage(str(thu_muc_di_dong / "ct.nii.gz"), sitk.sitkFloat32), sitk.sitkFloat32, -1000, 400)
    phoi = sitk.ReadImage(str(thu_muc_co_dinh / "lung.nii.gz"), sitk.sitkUInt8)
    phoi = sitk.BinaryDilate(phoi, [5, 5, 2])
    init = sitk.CenteredTransformInitializer(f, m, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    r.SetMetricFixedMask(phoi)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.05, seed=42)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=200,
                                               relaxationFactor=0.5)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2])
    r.SetSmoothingSigmasPerLevel([2.0, 1.0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetInitialTransform(init, inPlace=False)
    tf = r.Execute(f, m)            # TransformPoint: điểm lần trước → điểm lần sau
    try:
        ts = [float(v) for v in tf.GetParameters()]
    except Exception:
        ts = []
    return dict(tf=tf, tham_so=ts, metric=float(r.GetMetricValue()), vong=int(r.GetOptimizerIteration()),
                dung=r.GetOptimizerStopConditionDescription())


def ghep_not(a: list[dict], b: list[dict], tf, nguong_mm: float):
    from scipy.optimize import linear_sum_assignment
    if not a or not b:
        return []
    pa = np.array([tf.TransformPoint(tuple(n["tam_lps"])) for n in a])
    pb = np.array([n["tam_lps"] for n in b])
    c = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    ri, ci = linear_sum_assignment(c)
    return [(int(i), int(j), float(c[i, j])) for i, j in zip(ri, ci) if c[i, j] <= nguong_mm]


def danh_gia(study_ids: list[str], doc_meta, bao) -> dict:
    import torch

    if len(study_ids) < 2:
        raise ValueError("Chưa đủ dữ liệu đánh giá tiến triển: cần ít nhất hai lần chụp.")
    ca = []
    for sid in study_ids:
        thu_muc = config.THU_MUC_CA / sid
        meta = doc_meta(sid)
        kq_p = thu_muc / "ket_qua.json"
        if not kq_p.exists() or not (thu_muc / "anh_lv.npy").exists():
            raise ValueError(f"Ca {sid} chưa được phân tích AI — chạy phân tích trước.")
        ngay = _ngay(meta["benh_nhan"]["ngay_chup"])
        if ngay is None:
            raise ValueError(f"Ca {sid} thiếu StudyDate hợp lệ — không tính được Δt.")
        ca.append(dict(id=sid, thu_muc=thu_muc, meta=meta, ngay=ngay,
                       kq=json.loads(kq_p.read_text(encoding="utf-8"))))
    bn = {c["meta"]["benh_nhan"]["PatientID"] for c in ca}
    if len(bn) > 1:
        raise ValueError(f"Các lần chụp thuộc nhiều bệnh nhân khác nhau ({', '.join(bn)}).")
    ca.sort(key=lambda c: c["ngay"])
    for x, y in zip(ca, ca[1:]):
        if (y["ngay"] - x["ngay"]).days <= 0:
            raise ValueError("Hai lần chụp cùng ngày — Δt = 0, không đánh giá tiến triển được.")

    mh = nap_mo_hinh()
    ns, model, DEV = mh.ns, mh.model, mh.dev
    cap_kq, theo_doi = [], {}                                  # (sid, id) → track
    so_track = 0
    for b_i, (x, y) in enumerate(zip(ca, ca[1:])):
        bao(0.1 + 0.8 * b_i / (len(ca) - 1), f"Đăng ký {x['meta']['benh_nhan']['ngay_chup']} → "
                                              f"{y['meta']['benh_nhan']['ngay_chup']}")
        dk = dang_ky_cung(x["thu_muc"], y["thu_muc"])
        ghep = ghep_not(x["kq"]["nots"], y["kq"]["nots"], dk["tf"], config.NGUONG_GHEP_NOT_MM)
        dt = float((y["ngay"] - x["ngay"]).days)
        anh0, anh1 = np.load(x["thu_muc"] / "anh_lv.npy"), np.load(y["thu_muc"] / "anh_lv.npy")
        cac = []
        for i, j, dmm in ghep:
            n0, n1 = x["kq"]["nots"][i], y["kq"]["nots"][j]
            b0, b1 = ns["khoi_1mm"](anh0, np.array(n0["tam_lv"])), ns["khoi_1mm"](anh1, np.array(n1["tam_lv"]))
            if config.THU_TU_TRUC_KHOI == "zyx":
                b0, b1 = (np.ascontiguousarray(np.transpose(b, (2, 1, 0))) for b in (b0, b1))
            with torch.no_grad():
                t0 = torch.as_tensor(b0)[None, None].to(DEV)
                t1 = torch.as_tensor(b1)[None, None].to(DEV)
                with torch.autocast(**mh.amp):
                    o = model.tien_trien(t0, t1, torch.tensor([dt], device=DEV), ns["SP_NOT"])
                log_md = float(o.float().cpu()[0])
            log_do = math.log(n1["the_tich_mm3"] / n0["the_tich_mm3"])
            ty_le = n1["the_tich_mm3"] / n0["the_tich_mm3"]
            k0 = (x["id"], n0["id"])
            if k0 not in theo_doi:
                so_track += 1
                theo_doi[k0] = so_track
            theo_doi[(y["id"], n1["id"])] = theo_doi[k0]
            vdt = float(ns["vdt_ngay"](log_do, dt))
            cac.append(dict(
                track=theo_doi[k0], tu=dict(study_id=x["id"], nodule_id=n0["id"], the_tich_mm3=n0["the_tich_mm3"]),
                den=dict(study_id=y["id"], nodule_id=n1["id"], the_tich_mm3=n1["the_tich_mm3"]),
                khoang_cach_sau_dang_ky_mm=round(dmm, 2), dt_ngay=dt,
                log_ty_le_do=log_do, pct_do=(ty_le - 1) * 100,
                xu_huong_do="tang" if ty_le >= 1.25 else ("giam" if ty_le <= 0.8 else "on_dinh"),
                log_ty_le_mo_hinh=log_md, pct_mo_hinh=math.expm1(log_md) * 100,
                tang_truong_mo_hinh=bool(log_md >= ns["NGUONG_TANG"]),
                vdt_ngay=None if not math.isfinite(vdt) else vdt))
        cap_kq.append(dict(tu=x["id"], den=y["id"], dt_ngay=dt,
                           dang_ky=dict(metric_mattes=dk["metric"], so_vong=dk["vong"], dung=dk["dung"],
                                        tham_so=dk["tham_so"]),
                           so_not_tu=len(x["kq"]["nots"]), so_not_den=len(y["kq"]["nots"]),
                           cap_not=cac))

    tracks = {}
    for (sid, nid), tid in theo_doi.items():
        tracks.setdefault(tid, []).append(dict(study_id=sid, nodule_id=nid))
    thoi_diem = [dict(study_id=c["id"], ngay=c["meta"]["benh_nhan"]["ngay_chup"], nhan=f"T{k}",
                      so_not=len(c["kq"]["nots"])) for k, c in enumerate(ca)]
    for t in tracks.values():
        for p in t:
            c = next(c for c in ca if c["id"] == p["study_id"])
            n = next(n for n in c["kq"]["nots"] if n["id"] == p["nodule_id"])
            p.update(ngay=c["meta"]["benh_nhan"]["ngay_chup"], the_tich_mm3=n["the_tich_mm3"],
                     duong_kinh_mm=n["duong_kinh_mm"], ma=n["ma"])
        t.sort(key=lambda p: p["ngay"])
    kq = dict(thoi_diem=thoi_diem, cap=cap_kq,
              tracks=[dict(track=k, diem=v) for k, v in sorted(tracks.items())],
              quy_uoc=dict(nguong_ghep_mm=config.NGUONG_GHEP_NOT_MM,
                           tang_truong=f"log(V1/V0) ≥ log(1.25) — NGUONG_TANG trong ut_phoi.py",
                           xu_huong_do="tăng ≥ +25% · giảm ≤ −20% · còn lại ổn định (quy ước hiển thị)",
                           thu_tu_truc_khoi=config.THU_TU_TRUC_KHOI),
              thoi_gian=time.strftime("%Y-%m-%d %H:%M:%S"))
    for c in ca:
        (c["thu_muc"] / "tien_trien.json").write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
    bao(1.0, f"Xong: {len(kq['tracks'])} nốt theo dõi được qua các lần chụp")
    return kq
