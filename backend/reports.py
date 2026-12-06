"""Xuất báo cáo kết quả (HTML tự chứa hoặc JSON). Chỉ dùng số liệu đã lưu từ mô hình."""
from __future__ import annotations

import base64
import html
import io

import numpy as np

from .storage import doc_ket_qua, doc_meta, thu_muc_ca

TEN_PL = {"ac_tinh": "Ác tính (≥ ngưỡng)", "lanh_tinh": "Lành tính (< ngưỡng)", "chua_xac_dinh": "Chưa xác định"}


def _png(a: np.ndarray) -> str:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def _lat(vol, nhan, nid, tam_kji, truc, sp_kji, flip, fov_mm=60.0, kt=220):
    """Một mặt cắt qua tâm nốt, cửa sổ phổi W1500/L-600, viền mặt nạ màu đỏ."""
    from PIL import Image
    from scipy import ndimage
    c = [int(round(v)) for v in tam_kji]
    c = [min(max(c[a], 0), vol.shape[a] - 1) for a in range(3)]
    if truc == 0:
        im, lb, sp = vol[c[0]], nhan[c[0]], (sp_kji[1], sp_kji[2]); hang, cot = 1, 2
    elif truc == 1:
        im, lb, sp = vol[:, c[1]], nhan[:, c[1]], (sp_kji[0], sp_kji[2]); hang, cot = 0, 2
    else:
        im, lb, sp = vol[:, :, c[2]], nhan[:, :, c[2]], (sp_kji[0], sp_kji[1]); hang, cot = 0, 1
    r = [int(fov_mm / 2 / sp[0]), int(fov_mm / 2 / sp[1])]
    r0 = (max(c[hang] - r[0], 0), min(c[hang] + r[0] + 1, im.shape[0]))
    r1 = (max(c[cot] - r[1], 0), min(c[cot] + r[1] + 1, im.shape[1]))
    im, lb = im[r0[0]:r0[1], r1[0]:r1[1]].astype(np.float32), lb[r0[0]:r0[1], r1[0]:r1[1]]
    g = np.clip((im - (-600 - 750)) / 1500, 0, 1)
    rgb = np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)
    m = lb == nid
    vien = m & ~ndimage.binary_erosion(m)
    rgb[vien] = (255, 70, 50)
    if flip[hang]:
        rgb = rgb[::-1]
    if flip[cot]:
        rgb = rgb[:, ::-1]
    if hang == 0 and truc != 0:                               # trục k (S) hướng lên trên màn hình
        rgb = rgb[::-1]
    h, w = rgb.shape[0] * sp[0], rgb.shape[1] * sp[1]
    s = kt / max(h, w)
    return _png(np.asarray(Image.fromarray(rgb).resize((max(int(w * s), 1), max(int(h * s), 1)), Image.NEAREST)))


def xuat_html(study_id: str) -> str:
    meta, kq = doc_meta(study_id), doc_ket_qua(study_id)
    if kq is None:
        raise ValueError("Ca chưa được phân tích — không có kết quả để xuất.")
    d = thu_muc_ca(study_id)
    vol, nhan = np.load(d / "volume.npy", mmap_mode="r"), np.load(d / "nhan.npy", mmap_mode="r")
    sp = meta["spacing"]
    sp_kji = (sp[2], sp[1], sp[0])
    dirm = np.array(meta["direction"]).reshape(3, 3)
    flip = (dirm[2, 2] < 0, dirm[1, 1] < 0, dirm[0, 0] < 0)    # để hiển thị theo quy ước X-quang
    bn, tq = meta["benh_nhan"], kq["tong_quan"]
    e = html.escape
    dong = []
    for n in kq["nots"]:
        tam = n["tam_chi_so_goc"][::-1]
        anh = "".join(f'<img src="data:image/png;base64,{_lat(vol, nhan, n["id"], tam, t, sp_kji, flip)}">'
                      for t in (0, 1, 2)) if n["so_voxel_goc"] else "<i>mặt nạ không hiện trên lưới gốc</i>"
        p = n["p_hieu_chuan"] if n["p_hieu_chuan"] is not None else n["p_tho"]
        hu = n["hu_goc"] or n["hu_mo_hinh"]
        dong.append(f"""<section><h3>{e(n['ma'])} — {e(n['thuy'] or '—')} · {e(TEN_PL[n['phan_loai']])}</h3>
<table><tr><td>Tâm (LPS, mm)</td><td>{', '.join(f'{v:.1f}' for v in n['tam_lps'])}</td>
<td>Lát chứa tâm</td><td>{n['lat_tam'] + 1} / {meta['so_lat']} · {n['so_lat']} lát chứa nốt</td></tr>
<tr><td>Đường kính tương đương</td><td>{n['duong_kinh_mm']:.1f} mm</td><td>Thể tích</td><td>{n['the_tich_mm3']:.0f} mm³</td></tr>
<tr><td>HU TB / min / max</td><td>{hu['tb']:.0f} / {hu['min']:.0f} / {hu['max']:.0f}</td>
<td>Xác suất ác tính</td><td>{p * 100:.1f}% {'(hiệu chuẩn Platt)' if n['p_hieu_chuan'] is not None else '(thô, chưa hiệu chuẩn)'}</td></tr>
</table><div class="anh">{anh}</div></section>""")
    ng = kq["mo_hinh"]["nguong"]
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo AI nốt phổi — {e(bn['PatientID'])}</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:24px auto;color:#1d232b;padding:0 16px}}
h1{{font-size:22px}}table{{border-collapse:collapse;width:100%;margin:6px 0}}td{{border:1px solid #d5dbe3;padding:4px 8px}}
section{{border-top:1px solid #ccd3dc;padding-top:10px;margin-top:16px}}.anh img{{margin:4px 6px 0 0;background:#000}}
.canh{{background:#fff6e0;border:1px solid #e8c56b;padding:8px 12px;border-radius:6px}}</style></head><body>
<h1>Báo cáo hỗ trợ phân tích nốt phổi bằng AI</h1>
<p class="canh">Công cụ nghiên cứu, không thay thế chẩn đoán của bác sĩ. {' '.join(e(c) for c in kq['mo_hinh']['canh_bao'])}</p>
<table><tr><td>PatientID</td><td>{e(bn['PatientID'])}</td><td>Ngày chụp</td><td>{e(bn['ngay_chup'])}</td></tr>
<tr><td>Study UID</td><td colspan=3>{e(meta['study_uid'] or '')}</td></tr>
<tr><td>Series UID</td><td colspan=3>{e(meta['series_uid'])}</td></tr>
<tr><td>Volume</td><td>{meta['kich_thuoc']} · spacing {[round(s, 3) for s in sp]} mm</td><td>Số lát</td><td>{meta['so_lat']}</td></tr>
<tr><td>Checkpoint</td><td colspan=3>{e(kq['mo_hinh']['checkpoint']['sha256'][:16])}… · thứ tự trục khối: {e(kq['mo_hinh']['thu_tu_truc_khoi'])}</td></tr>
<tr><td>Ngưỡng phân loại</td><td colspan=3>{'chưa thiết lập' if not ng else f"{e(ng['mo_ta'])}: p thô ≥ {ng['gia_tri_tho']:.4f}"}</td></tr></table>
<h2>Tổng quan</h2><p>Tổng {tq['tong']} nốt · lành tính {tq['lanh']} · ác tính {tq['ac']} · chưa xác định {tq['chua_xac_dinh']}
· phân đoạn thành công {tq['phan_doan_thanh_cong']}</p>
{''.join(dong) or '<p>Mô hình không tìm thấy ứng viên nào sau lọc.</p>'}
<p style="color:#667;margin-top:24px">Ảnh thứ nhất là <b>lát CT gốc</b> chứa tâm nốt (pixel nguyên bản của DICOM, chỉ cắt khung 60 mm);
hai ảnh sau là mặt đứng ngang / đứng dọc ghép từ các lát gốc (lấy giá trị voxel gốc, không nội suy).
Cửa sổ phổi W1500/L−600; viền đỏ = mặt nạ của mô hình, vẽ trên bản sao để xem, file DICOM gốc không bị sửa.
Sinh lúc {e(kq['thoi_diem'])}.</p></body></html>"""
