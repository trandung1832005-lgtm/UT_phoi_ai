"""So sánh DỰ ĐOÁN THỂ TÍCH với THỰC TẾ cho bệnh nhân có 3 lần chụp (T0, T1, T2):
  python so_sanh_the_tich.py <T0> <T1> <T2>      (đã chạy tien_trien_ca.py cho cặp T0→T1 và T1→T2)
Mô hình chỉ dùng T0 và T1: tốc độ r̂ = tien_trien(T0, T1, Δt01) → thể tích dự đoán tại ngày chụp T2:
    V̂2 = V1 · exp(r̂ · Δt12 / Δt01)
"Thực tế" = thể tích của chính nốt đó đo trên ảnh T2 (vùng mô hình khoanh trên ảnh T2 — LUNA25 không có nhãn thể tích).
Ghi <T2>/so_sanh_the_tich.json."""
import json, math, sys
from pathlib import Path

d0, d1, d2 = map(Path, sys.argv[1:4])
t01 = json.load(open(d1 / 'tien_trien.json')); t12 = json.load(open(d2 / 'tien_trien.json'))
n1 = {n['id']: n for n in json.load(open(d1 / 'hai_tang.json'))['nots']}
n2 = {n['id']: n for n in json.load(open(d2 / 'hai_tang.json'))['nots']}
dt01, dt12 = t01['dt_ngay'], t12['dt_ngay']
kq = []
for c in t01['cap']:
    sau = next((x for x in t12['cap'] if x['id_T0'] == c['id_T1']), None)                 # cùng nốt ở T1 → T2
    r_hat = c['log_ty_le_mo_hinh']
    v_hat = c['V1_mm3'] * math.exp(r_hat * dt12 / dt01)
    muc = dict(id_T0=c['id_T0'], id_T1=c['id_T1'], id_T2=sau['id_T1'] if sau else None, dt01_ngay=dt01, dt12_ngay=dt12,
               V0_mm3=c['V0_mm3'], V1_mm3=c['V1_mm3'], log_ty_le_mo_hinh=r_hat, ty_le_mo_hinh_nam=math.exp(r_hat * 365 / dt01),
               V2_du_doan_mm3=v_hat, D2_du_doan_mm=2 * (3 * v_hat / (4 * math.pi)) ** (1 / 3),
               V2_thuc_te_mm3=sau['V1_mm3'] if sau else None,
               D2_thuc_te_mm=n2[sau['id_T1']]['duong_kinh_mm'] if sau else None)
    if sau:
        muc['sai_so_pct'] = 100 * (v_hat - sau['V1_mm3']) / sau['V1_mm3']
        muc['ty_le_do_01'] = c['ty_le_do']; muc['ty_le_do_12'] = sau['ty_le_do']
        # dự đoán "không đổi" (V̂2 = V1) làm mốc so sánh
        muc['sai_so_giu_nguyen_pct'] = 100 * (c['V1_mm3'] - sau['V1_mm3']) / sau['V1_mm3']
    kq.append(muc)
    print(f"T0#{c['id_T0']}→T1#{c['id_T1']}→T2#{muc['id_T2']}: V {c['V0_mm3']:.0f}→{c['V1_mm3']:.0f} · dự đoán T2 {v_hat:.0f} mm³"
          + (f" · thực tế {sau['V1_mm3']:.0f} mm³ · sai số {muc['sai_so_pct']:+.0f}% (giữ nguyên V1: {muc['sai_so_giu_nguyen_pct']:+.0f}%)" if sau else ' · T2 không ghép được'))
json.dump(dict(ngay=[t01['ngay_T0'], t01['ngay_T1'], t12['ngay_T1']], dt01_ngay=dt01, dt12_ngay=dt12, cap=kq),
          open(d2 / 'so_sanh_the_tich.json', 'w'), ensure_ascii=False, indent=1)
