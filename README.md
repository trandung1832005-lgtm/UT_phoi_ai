# LungScan AI — website hỗ trợ đọc CT phổi, phát hiện và đánh giá nốt phổi

Công cụ nghiên cứu. Không thay thế chẩn đoán của bác sĩ.

Người dùng mở một ca CT (tải từ IDC hoặc tải thư mục DICOM từ máy). Hệ thống đọc **toàn bộ** các lát của series, kiểm tra hình học, dựng volume voxel 3D, tái tạo Axial · Coronal · Sagittal (có thể xoay trục), rồi tự động quét toàn bộ phổi bằng mạng `MangDaNhiem3D` trong `ut_phoi.py` với checkpoint `dn_day_du.pt`. Nốt tìm được hiển thị bằng mặt nạ, khung bao, ID và xác suất ác tính, gắn với tọa độ giải phẫu.

```
lung-cancer-ai/
├── backend/                 FastAPI + PyTorch + MONAI + SimpleITK
│   ├── main.py              các endpoint REST + WebSocket tiến độ
│   ├── config.py            đường dẫn và lựa chọn vận hành (không chứa hằng số mô hình)
│   ├── model_loader.py      nạp kiến trúc + tiền xử lý NGUYÊN VĂN từ ut_phoi.py (ast)
│   ├── dicom_loader.py      đọc DICOM / IDC, chọn series CT, kiểm tra
│   ├── preprocessing.py     lungmask (ô 4) + TF_SEG_VAL (ô 7) qua TF_LINH (ô 14)
│   ├── inference.py         quét toàn khối như quet_ca() ô 14 + đưa kết quả về lưới DICOM
│   ├── coordinate_transform.py  một hệ tọa độ LPS cho ảnh, mặt nạ, tâm, khung bao
│   ├── progression.py       lớp tích hợp nhánh tien_trien()
│   ├── reports.py, storage.py, schemas.py, requirements.txt
│   └── tests/test_khong_can_gpu.py
├── models/
│   ├── ut_phoi.py           mã nguồn của bạn (không sửa)
│   ├── dn_day_du.pt         ← BẠN CHÉP VÀO (không có trong gói)
│   └── cau_hinh_danh_gia.json  ← sinh bằng colab/o21_xuat_cau_hinh_danh_gia.py
├── colab/
│   ├── o21_xuat_cau_hinh_danh_gia.py   Platt + ngưỡng chọn trên VAL + kiểm tra thứ tự trục
│   └── o22_doi_chieu_voi_o14.py        đối chiếu kết quả website với quet_ca() gốc
└── frontend/                React + TypeScript + Vite
    ├── src/viewers/mpr.ts   bộ dựng MPR trên volume voxel
    ├── src/viewers/Viewport.tsx, src/pages/ViewerPage.tsx, src/panels/*, src/components/*
    └── tests/mpr.test.ts    kiểm thử nhãn bám vị trí khi xoay
```

---

## Giai đoạn 1 — Phân tích `ut_phoi.py`

**Kiến trúc** (ô 8): `MangDaNhiem3D(kenh_goc=32, sau=4)`. Bộ mã hoá dùng chung gồm 4 tầng `KhoiConv3D` (32→64→128→256 kênh, GroupNorm + SiLU + kết nối tắt, max-pool 2) và tầng đáy 512 kênh. Ở đáy có `ChuY3D`, một lớp self-attention 8 đầu với mã hoá vị trí sin/cos tính theo **milimét thật**. Vì vậy mạng phải nhận đúng bước lưới: `SP_GD1 = (0.7, 0.7, 2.0)` cho ảnh toàn khối và `SP_NOT = (1, 1, 1)` cho khối nốt 64³.

**Ba nhánh đầu ra:**
- `phan_doan` (bộ giải mã U-Net, `dau_pd`): logit mặt nạ nốt.
- `phan_loai` (`dau_pl`): logit ác tính. Gộp có trọng số bằng hình cầu bán kính 8 mm (`CAU_GOP`).
- `tien_trien` (`DauTienTrien`): cross-attention T1↔T0, điều biến FiLM theo Δt. Đầu ra là log(V1/V0).

**Checkpoint:** ô 0 nạp `dn_day_du.pt` bằng `load_state_dict` (state_dict EMA). Backend làm đúng như vậy với `strict=True`, nên checkpoint sai kiến trúc thì dừng ngay. Backend cũng tính sha256 để truy vết.

**Tiền xử lý** (ô 3, 4, 7, 14): DICOM → SimpleITK/GDCM ra HU, tách thùy bằng lungmask `LTRCLobes` + `R231`, rồi qua `TF_SEG_VAL` gồm: RAS → 0.7×0.7×2.0 mm → cắt quanh phổi (lề 8) → đệm 128×128×64 bằng −1000 HU → ép int16 → chuẩn hoá −1000..400 về 0..1.

**Suy luận toàn khối** (ô 14 `quet_ca`):
1. `sliding_window_inference` với khối 128×128×64, batch 4, overlap 0.25.
2. Sigmoid, ngưỡng 0.5.
3. Lọc trong mặt nạ phổi nới 6 mm.
4. Tách thành phần liên thông, bỏ thành phần < 20 voxel.
5. Với mỗi nốt còn lại, `khoi_1mm()` cắt khối 64³ đẳng hướng rồi đưa qua nhánh phân loại.
6. Hiệu chuẩn Platt khớp trên tập val.

**Chuyển tọa độ:** `ut_phoi.py` **không có** bước đưa kết quả về ảnh DICOM gốc, vì ô 14/16 chỉ in tọa độ voxel trên lưới làm việc. Website bổ sung bước này:
- Lấy affine thật của MONAI sau `TF_SEG_VAL`, rồi đưa mặt nạ về lưới DICOM bằng SimpleITK (lân cận gần nhất).
- Trước khi hiển thị, **tự kiểm tra**: ánh xạ ngược chính ảnh làm việc về lưới gốc và so với CT gốc. Nếu tương quan < 0,9, hệ thống dừng và không hiện nhãn.

**Đầu ra thực tế cho mỗi nốt:** tâm, số voxel, thể tích, đường kính tương đương, HU trung bình/nhỏ nhất/lớn nhất, xác suất thô, xác suất đã hiệu chuẩn, điểm phân đoạn.

**Phần còn thiếu, website tự bổ sung:**
- Ánh xạ về DICOM (như trên).
- Thùy chứa nốt.
- Hàm suy luận tiến triển cho ca mới.
- Đăng ký ảnh và ghép nốt giữa các lần chụp.
- Hệ số Platt và ngưỡng ở dạng file. Trong notebook chúng chỉ tồn tại trong phiên Colab, nên phải xuất bằng `colab/o21_xuat_cau_hinh_danh_gia.py`.

**Cách website dùng mã nguồn:** website không chép lại kiến trúc. `model_loader.py` đọc `ut_phoi.py` bằng `ast` và chỉ thực thi đúng các định nghĩa cần thiết, ở bản cuối cùng trong file, giữ nguyên số dòng. Thiếu tên nào thì dừng và báo lỗi. Tôi đã kiểm tra việc trích xuất này chạy được trên file của bạn: 25 định nghĩa, từ `CFG` ở dòng 109 đến `khoi_1mm` ở dòng 2485.

---

## ⚠ Cần biết trước khi tin kết quả

1. **Dò tự động còn yếu.** Ô 15/16 của chính notebook đo trần độ nhạy của nhánh dò tự động chỉ **15–24%**, và ô 16 đã chuyển sang dùng vị trí từ chú giải vì lý do này. Website vẫn quét tự động như bạn yêu cầu và làm đúng quy trình ô 14, nhưng nhiều khả năng sẽ **bỏ sót phần lớn nốt** và có dương tính giả. Cảnh báo này hiển thị ngay trên giao diện.

2. **Checkpoint có thể không phải mô hình đã báo cáo.** Ô 18 ghi `dn_day_du.pt` đã bị lần thử "hướng C" ghi đè: AUC val 0,9239, khác 0,9256 đã báo cáo. Website cho kết quả của **checkpoint đang có trên đĩa**. Script xuất cấu hình in ra AUC val thật của checkpoint đó, và giao diện hiển thị con số này.

3. **Lệch thứ tự trục khối phân loại.**
   - Lúc huấn luyện, khối nốt GD2/LUNA25 có thứ tự trục (z, y, x).
   - Ô 14 lại cắt `khoi_1mm()` từ ảnh (X, Y, Z) RAS mà không hoán vị.
   - Phép lật trục đã có trong tăng cường dữ liệu, nhưng hoán vị z↔x thì không.

   Mặc định website giữ đúng ô 14 (`THU_TU_TRUC_KHOI=o14`). Script Colab đo AUC val ở cả hai thứ tự. Nếu thứ tự (x, y, z) kém rõ rệt, hãy chạy backend với `THU_TU_TRUC_KHOI=zyx`.

4. **Mặt nạ phổi dùng để lọc ứng viên** là `mat_na_phoi()` (ngưỡng HU), không phải lungmask. Lý do: `DeleteItemsd` trong `TF_SEG_VAL` xoá khoá `lung`, nên ô 14 thực tế luôn rơi vào nhánh này. Website giữ nguyên hành vi đó; lungmask chỉ dùng để cắt vùng và xác định thùy.

5. **Ngưỡng phân loại:** website không tự đặt ngưỡng. Nếu chưa có `cau_hinh_danh_gia.json` khớp sha256 với checkpoint, giao diện ghi "chưa thiết lập ngưỡng" và hiện xác suất thô.
   - Khi có file này, ngưỡng mặc định là **độ nhạy 90% trên val**, là điểm hoạt động ô 13 báo cáo.
   - Muốn đổi sang ngưỡng Youden: `NGUONG_CHINH=youden`.

6. **HU.** HU trong không gian mô hình bị cắt ở [−1000, 400]. Vì vậy bảng hiện HU đo trên CT gốc; giá trị trong không gian mô hình xem ở tooltip.

7. **Series UID bạn cung cấp có dạng dẫn xuất** (gốc `1.2.276.0.7230010.3…`, notebook đặt tên `SERIES_UID_PHAI_SINH`). Nếu series đó không phải CT, hệ thống chọn series CT nhiều lát nhất của study, giống `chon_series_ct()` ở ô 3, và ghi rõ lựa chọn này trên giao diện.

8. **Tiến triển.**
   - Chỉ chạy khi có ≥ 2 lần chụp đã phân tích, cùng PatientID, khác ngày.
   - Ghép nốt dùng đăng ký cứng và ngưỡng ≤ 10 mm. Đây là quy ước của website, chỉnh bằng `NGUONG_GHEP_NOT_MM`.
   - Xu hướng "tăng" dùng `NGUONG_TANG` (+25%) của notebook. Mốc "giảm" ở −20% là quy ước hiển thị.

---

## Cài đặt và chạy

**Bước 1 — trong Colab, sau ô 0:**
1. Chạy nội dung `colab/o21_xuat_cau_hinh_danh_gia.py`.
2. Tải `ket_qua/cau_hinh_danh_gia.json` về `models/`.
3. Chép `checkpoints/dn_day_du.pt` từ Drive vào `models/`.

**Bước 2 — backend** (máy có GPU, Python ≥ 3.10):
```bash
cd lung-cancer-ai
pip install -r backend/requirements.txt
python -m backend.tests.test_khong_can_gpu          # kiểm thử nhanh, không cần GPU
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Ghi chú:
- Lần chạy đầu, lungmask tải trọng số và idc-index tải chỉ mục IDC, nên cần Internet.
- Mở `http://localhost:8000/api/system` để xem mô hình đã nạp chưa và các định nghĩa đã trích từ `ut_phoi.py`.
- Biến môi trường tuỳ chọn: `CHECKPOINT`, `UT_PHOI_PY`, `CAU_HINH_DANH_GIA`, `THU_TU_TRUC_KHOI`, `NGUONG_CHINH`, `NGUONG_GHEP_NOT_MM`, `DU_LIEU`.

**Bước 3 — frontend** (Node ≥ 18):
```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (tự chuyển /api, /ws sang cổng 8000)
npm test           # kiểm thử MPR
npm run build      # tạo frontend/dist; backend tự phục vụ ở cổng 8000 nếu có thư mục này
```

## API

| Endpoint | Việc |
|---|---|
| `POST /api/studies/load` | `{study_uid, series_uid, tu_dong_phan_tich}`: tải series từ IDC, kiểm tra, dựng volume, rồi tự chạy AI |
| `POST /api/studies/upload` | multipart `files[]` (cả thư mục hoặc .zip): như trên với DICOM từ máy |
| `GET /api/studies` | các ca trên máy chủ |
| `GET /api/studies/{id}/metadata` | bệnh nhân, hình học (origin, spacing, direction), kết quả kiểm tra |
| `GET /api/studies/{id}/volume` | HU int16 nhị phân, thứ tự (k, j, i), gzip |
| `POST /api/ai/analyze` | chạy mô hình, trả `job_id` |
| `GET /api/ai/results/{id}` | danh sách nốt, tổng quan, kiểm tra đồng bộ, tiến triển nếu có |
| `GET /api/ai/results/{id}/labelmap` | volume nhãn uint16, **cùng lưới** với `/volume` (giá trị k = Nodule k) |
| `POST /api/ai/progression` | `{study_ids}` (≥ 2): đăng ký, ghép nốt, chạy `tien_trien()` |
| `GET /api/ai/nodules/{study_id}-N03` | chi tiết một nốt |
| `POST /api/reports/export` | `{study_id, dinh_dang: dicom\|html\|json}`: `dicom` = .zip CT gốc + DICOM SEG |
| `GET /api/jobs/{id}`, `WS /ws/jobs/{id}` | tiến độ công việc |

## Kết quả chạy mô hình trên ca NLST 100002 (06/12/2026)

`dn_day_du.pt` (sha256 7e1a7deb…, 26.414.275 tham số) khớp đúng 105 tensor của `MangDaNhiem3D`. Lần chạy này dùng `backend/chay_numpy.py`, chạy trên CPU và không cần PyTorch.

- **Quét toàn khối như ô 14:** 45 cửa sổ trên lưới 458×311×160. Xác suất phân đoạn cao nhất chỉ đạt **0,020**, trong khi ngưỡng là 0,5, nên ra **0 ứng viên, 0 nốt**.
- **Kiểm chứng bằng nốt nhân tạo** (`tools/kiem_not_gia.py`, chèn vào bản sao ảnh):
  - Chế độ khối 64³ 1 mm, như ô 16: Dice 0,60 với nốt Ø8 mm, 0,71 với nốt Ø12 mm. Như vậy forward pass đúng.
  - Chế độ quét 0,7×0,7×2 mm, như ô 14: không phát hiện được (p 0,012 và 0,055). Điều này khớp Dice GD1 trung vị 0,0 và CPM 0,071 mà notebook đã ghi.
- **Lỗi đã sửa trong ô 14:** `mat_na_phoi()` trả về mặt nạ rỗng khi hai phổi nối khí quản chạm mép trên vùng cắt, nên mọi ứng viên bị loại. `backend/inference.py` nay lọc bằng mặt nạ lungmask thật.

## Chạy trên máy (Windows) — dùng như bình thường, không cần PyTorch

Bản này chạy cả hai chức năng ngay trên máy, mô hình chạy bằng numpy trên CPU:
- **Bệnh nhân tập test:** dữ liệu đóng gói sẵn trong `du_lieu/`.
- **Bệnh nhân mới:** kéo thả thư mục DICOM rồi bấm **Phân tích**. Mô hình dò nốt, phân loại ác/lành và lọc mạch máu.
  Nếu có từ 2 lần chụp trở lên, mô hình còn dự đoán thể tích nốt.

Cách chạy:
1. Bấm đúp `CHAY_WEB.bat`. Lần đầu, file này tạo `.venv` và cài `numpy` + `scipy`, nên cần Internet.
2. Trình duyệt tự mở `http://127.0.0.1:8765`. Giữ cửa sổ đen mở trong lúc dùng trang; đóng cửa sổ là tắt web.

Cấu hình:
- **Mô hình:** đặt `dn_day_du.pt` vào `models/` hoặc vào thư mục cha. Cũng có thể chỉ đường dẫn bằng biến `CHECKPOINT`.
- **Máy chủ** (`may_chu.py`): chỉ dùng thư viện chuẩn của Python. Mỗi bước chạy các công cụ trong `tools/`, theo đúng chuỗi đã dùng để tạo kết quả tập test:
  `dicom_sang_ca` → `chay_ca` → `chay_hai_tang` → `loc_on_dinh` → `tien_trien_ca` → `ket_qua_moi` → `dong_goi_csdl`.
- **Kết quả:** lưu ở `du_lieu/ca` (lần chụp) và `du_lieu/csdl` (ảnh + kết quả cho trang). Nhật ký ở `du_lieu/nhat_ky.txt`.
- **Giới hạn đọc DICOM:** chỉ đọc DICOM không nén, hướng ảnh trục chuẩn, khoảng lát đều. Đây là dạng của NLST/IDC.

## Trang dùng thử (chạy ngay trong trình duyệt)

`frontend/src/pages/TrialPage.tsx`, đóng gói thành một file HTML bằng `npm run build:trial` (ra `frontend/dist-trial/index.html`).

- Chọn hoặc kéo thả thư mục bệnh nhân, ví dụ `D:\Tham_khao_DA\nlst`. File được đọc ngay trên máy, không tải lên đâu cả.
- Trang lập chỉ mục mọi lần chụp, series CT, SEG, SR, rồi dựng volume từ toàn bộ lát CT gốc và chạy các bước kiểm tra như backend.
- Trang chồng mọi DICOM SEG của cùng lần chụp, gồm:
  - SEG giải phẫu TotalSegmentator có sẵn trong IDC;
  - SEG kết quả AI do backend xuất ra: trang nhận ra các nhãn `Nodule NN | …` và hiện bảng nốt.
- Trang **không chạy mô hình** vì cần PyTorch + GPU ở backend, và không hiện số liệu AI nào khi chưa có kết quả thật.
- Chỉ đọc DICOM không nén (Explicit/Implicit VR Little Endian), là dạng của dữ liệu NLST trên IDC. Series nén thì dùng backend.
- SEG có thể lưu theo hướng khác CT; SEG của dcmqi/IDC lật dọc. Mỗi pixel SEG được ánh xạ sang voxel CT bằng hướng và bước pixel riêng của SEG. Nếu lưới không trùng, trang từ chối đặt nhãn.

Đã chạy trên ca NLST 100002, CT 129 lát, 0,703 × 0,703 × 2,5 mm:
- HU khớp tuyệt đối với bộ đọc Python.
- 2683/2683 khung SEG đặt đúng lát.
- Các thùy trái nằm ở +x (bên trái bệnh nhân).
- Kiểm thử tự động: `DICOM_DIR=… npm run test:dicom`.

## Ảnh đầu vào chính là ảnh đầu ra — không sinh ảnh

- **Hiển thị:**
  - Viewer chỉ dùng các lát DICOM người dùng đưa vào. HU được lưu nguyên: int16 nếu khớp tuyệt đối, float32 nếu RescaleSlope không nguyên. Mục kiểm tra "Volume hiển thị = HU của DICOM gốc" xác nhận điều này.
  - Chế độ mặc định **Pixel gốc**: mỗi pixel trên màn hình là giá trị của đúng một voxel gốc, không nội suy, không tạo giá trị mới (có kiểm thử trong `tests/mpr.test.ts`).
  - Mỗi khung ghi rõ đang hiện "Lát gốc" (axial, đúng một lát của series), "Ghép từ lát gốc" (coronal/sagittal) hay "Tái tạo xiên" (khi đã xoay).
  - "Nội suy mượt" chỉ bật khi người dùng chọn.
- **Đầu ra cùng định dạng với đầu vào:** nút **Lưu kết quả (DICOM)** (`POST /api/reports/export`, `dinh_dang: "dicom"`) trả về một gói .zip gồm:
  - `CT/`: các file DICOM gốc, chép nguyên byte, không sửa pixel, không vẽ chữ lên ảnh.
  - `SEG/ai_nodules_seg.dcm`: một đối tượng DICOM Segmentation (highdicom). Mỗi nốt là một segment, tham chiếu SOPInstanceUID của từng lát gốc, nhãn kiểu `Nodule 01 | ac tinh | p=0.783 | RLL | 6.3mm`.
  - `ket_qua.json`: toàn bộ số liệu của mô hình.

  Mở `CT/` + `SEG/` trong OHIF (giống IDC viewer), 3D Slicer hoặc PACS hỗ trợ SEG để xem ảnh gốc kèm mặt nạ và nhãn. Mặt nạ trong SEG lấy nguyên từ volume nhãn mà website hiển thị.

## Tại sao nhãn không lệch khi xoay

Ảnh CT và volume nhãn nằm trên **cùng một lưới voxel DICOM**. Mỗi pixel màn hình được đổi sang tọa độ bệnh nhân LPS (mm) theo mặt phẳng đã xoay, rồi sang chỉ số voxel bằng cùng ma trận `A⁻¹`. CT (nội suy tam tuyến) và nhãn (lân cận gần nhất) được lấy mẫu **tại cùng chỉ số đó**.

Khung bao, viền và ID được tính lại từ ảnh nhãn của chính mặt cắt đang xem. Vì vậy:
- Nốt chỉ xuất hiện ở mặt cắt thực sự cắt qua nó.
- Không có khung bao giả ở các lát không chứa nốt.
- ID và nhãn lành/ác lấy theo giá trị voxel, nên không thể đổi.

Phép đo cũng lưu bằng tọa độ thế giới.

## Đã kiểm thử ở đây và còn phải kiểm thử trên máy của bạn

**Đã chạy ở môi trường này** (không có GPU/PyTorch/MONAI):
- Toán tọa độ khứ hồi qua chuỗi affine kiểu MONAI, với 3 kiểu ma trận hướng.
- Kiểm tra DICOM: thiếu lát, trùng lát, lệch hướng, sai UID.
- Trích xuất và thực thi các định nghĩa từ `ut_phoi.py` (torch/MONAI được thay bằng stub). `mat_na_phoi()` chạy thật trên dữ liệu tổng hợp.
- `tests/mpr.test.ts`: 42 trường hợp xoay × mặt phẳng × nốt. Tâm khung bao ánh xạ ngược về đúng tâm nốt; cuộn qua nốt thì không còn khung bao.
- Chạy giao diện trên Chromium với một phantom hình học (chỉ để kiểm thử hiển thị, không có trong gói):
  - xoay X/Z, chọn nốt từ danh sách và bấm trực tiếp trên ảnh;
  - hai nốt trên cùng một lát;
  - đo khoảng cách;
  - không có lỗi console.

**Chưa chạy được ở đây** vì cần GPU, checkpoint và mạng: phần suy luận thật, lungmask, tải IDC, đăng ký ảnh, ghi DICOM SEG bằng highdicom. Phần ghép từng file CT gốc với lát tương ứng trong volume thì đã có kiểm thử. Trên máy của bạn, hãy:
1. Mở ca IDC tham khảo. Tab "Mô hình & kiểm tra" phải toàn dấu ✓, gồm cả "Ảnh lưới làm việc trùng ảnh DICOM gốc".
2. Chạy `colab/o22_doi_chieu_voi_o14.py` để so từng nốt với `quet_ca()` gốc: số nốt, tâm, số voxel, xác suất thô.
3. Kiểm tra hiệu suất với ca nhiều lát. Volume truyền nhị phân có gzip. Khung đang được kéo dùng lấy mẫu lân cận gần nhất cho mượt, các khung khác và lúc dừng dùng tam tuyến.

## Khác với đề xuất công nghệ

- **Không dùng Cornerstone3D/OHIF.** Viewer là bộ MPR riêng (`mpr.ts`, khoảng 250 dòng), lấy mẫu CT và nhãn qua cùng một phép biến đổi. Bộ này kiểm thử được tự động, đúng tiêu chí đồng bộ nhãn mà dự án ưu tiên nhất.
- **CSS thường thay Tailwind, biểu đồ SVG tự vẽ thay Recharts/Plotly.** Lý do: môi trường xây dựng không cài được thư viện mới, và tôi muốn mọi thứ trong gói đều đã được chạy thử. Có thể thêm Tailwind/Recharts sau mà không ảnh hưởng logic.

## Kết quả trên bệnh nhân NLST 100012 (2 lần chụp: 02/01/1999 và 02/01/2000)

Chạy bằng `tools/chay_ca.py -` → `tools/chay_hai_tang.py` (mỗi lần chụp) → `tools/tien_trien_ca.py` → `tools/nhung_ca.py`.
Series dùng: B30f của từng lần chụp (162 và 157 lát). Backend dùng cùng cách dò khi `CHE_DO_DO=hai_tang` (mặc định).

| | T0 (1999) | T1 (2000) |
|---|---|---|
| Điểm đề xuất (Hessian) | 80 | 80 |
| Nốt mô hình khoanh được (sau gộp trùng) | 17 | 17 |
| Ác tính / lành tính (ngưỡng 0,0933) | 17 / 0 | 17 / 0 |
| Xác suất ác tính thô | 0,32–0,72 | 0,32–0,76 |

- Ghép T0↔T1 (căn trọng tâm phổi, ≤ 15 mm): 12 cặp, khoảng cách 2–8 mm.
- **Đối chiếu khối u NLSTSeg (T1, thùy trên phải, 5 841 mm³):** nốt T1 N03 trùng khớp, Dice 0,63, tâm lệch 1,8 mm, p = 0,705.
  Ở T0, nốt N02 là cùng tổn thương (2 910 mm³). Đo được 2 910 → 3 446 mm³ (+18%). Mô hình ước +34%/năm;
  thể tích dự đoán vào 01/01/2001 là 4 613 mm³ (Ø ≈ 20,7 mm).
- Giới hạn: nhánh phân loại cho xác suất 0,32–0,76 với mọi nốt, nên tất cả đều vượt ngưỡng độ nhạy 90%.
  Nhánh tiến triển ước +21% đến +42% cho mọi cặp, kể cả những cặp đo thấy nốt nhỏ lại. Nhiều nốt gần rốn phổi có thể là mạch máu.

### Loại mạch máu / phế quản / rốn phổi (`backend/on_dinh.py`, `backend/ung_vien.nhanh_toa_ra`, `tools/loc_on_dinh.py`)

Trên ca thật, nhánh phân đoạn của `dn_day_du.pt` khoanh cả mạch máu: 17 + 17 vùng ở BN 100012, 15 vùng ở BN 100002.
Chỉ 1 vùng mỗi lần chụp của 100012 là nốt thật (khối u NLSTSeg). Vì không huấn luyện lại, website thêm ba điều kiện.
Một vùng chỉ được giữ khi đạt cả ba:

1. **≥ 80% nằm trong nhu mô phổi.** Loại rốn phổi và trung thất.
2. **Ổn định khi dịch khối.** Cắt lại khối 64³ quanh tâm vùng, dịch ±5 mm theo từng trục (6 lần), cho mô hình khoanh lại.
   Độ trùng (IoU) trung bình với mặt nạ gốc phải ≥ 0,48. Nốt thật là vật thể riêng nên được khoanh lại; với đoạn mạch máu, vùng khoanh trôi theo khối.
3. **Xung quanh gần như toàn khí.** Trong lớp vỏ 3–7 mm quanh vùng, mô đặc (HU > −500) chiếm ≤ 10%.
   Điều kiện này loại chỗ mạch máu chia nhánh, vốn "đứng yên" khi dịch khối.

Kết quả kiểm định:

| Dữ liệu | Kết quả |
|---|---|
| Khối u thật (NLSTSeg), BN 100012, 1999 và 2000 | giữ cả hai (IoU 0,55 / 0,53; vỏ đặc 0,029 / 0,038) |
| 47 vùng mạch máu/phế quản/rốn phổi trên 3 lần chụp thật | loại 47/47 |
| 32 nốt nhân tạo chèn vào CT thật (4 lượt, 2 bệnh nhân) | tìm thấy 20/32 |
| · nốt riêng biệt ≥ 8 mm (đặc, kính mờ, bán đặc) | 15/16 (1 nốt kính mờ không được đề xuất) |
| · nốt đặc 6 mm | 2/4 |
| · nốt dính mạch máu 6–10 mm | 3/8 |
| · nốt sát màng phổi 8 mm | 0/4 (mô hình chỉ khoanh được 2/4) |

Website ưu tiên **không báo nhầm mạch máu**. Cái giá là có thể bỏ sót nốt nhỏ, nốt dính mạch máu hoặc nốt sát màng phổi.
Các ngưỡng (0,48 và 10%) được đặt sau khi xem dữ liệu trên. Cần kiểm lại trên nhiều ca có nhãn hơn trước khi coi là cố định.
Kiểm định chạy bằng `tools/kiem_dinh_loc.py <ca> <hạt>`; quy trình một ca là `chay_ca.py -` → `chay_hai_tang.py` → `loc_on_dinh.py` → `tien_trien_ca.py` → `nhung_ca.py`.
Backend (`CHE_DO_DO=hai_tang`, mặc định) áp đúng ba điều kiện này sau bước dò hai tầng.

## Tinh chỉnh trên Colab

Mở `colab/Tinh_chinh_mau_am.ipynb` (gộp ô 19–21) và chạy từ trên xuống.

## Các ô Colab mới (thư mục `colab/`)

- **`o19_doi_chieu_website.py` (ô 19)**: chạy sau ô 18. Lấy 17 khối 64³ mà website cắt ở BN 100012 (file `doi_chieu_numpy.npz`), cho PyTorch trên GPU tính lại rồi so với bản numpy: xác suất ác tính, số voxel phân đoạn và log(V1/V0) của khối u. Nếu khớp, website chạy đúng mô hình.
- **`o20_tinh_chinh_mau_am.py` (ô 20)**: chạy sau ô 19 (cần ô 14 đã chạy). Các bước:
  1. Khai thác mẫu âm khó (vùng cách nhãn > 15 mm mà `dn_day_du.pt` vẫn khoanh) từ chính các ca GD1 train/val.
  2. Tinh chỉnh nhánh phân đoạn để trả mặt nạ rỗng trên các mẫu này, giữ nguyên ba mất mát của ô 9. Nhánh phân loại không học "mạch máu = lành".
  3. Lưu ra `dn_mau_am.pt` (không ghi đè `dn_day_du.pt`), chỉ khi AUC val tụt ≤ 0,01 và Dice nốt val tụt ≤ 0,02.
  4. Chấm cả hệ dò hai tầng trên 20 ca GD1 test, so độ nhạy và dương tính giả mỗi ca giữa cũ và mới.

  Muốn dùng trên website: đặt `CK_DANH_GIA = CK_MOI`, chạy `o21_xuat_cau_hinh_danh_gia.py` (ô 21, chỉ dùng val), rồi chép `dn_mau_am.pt` + `cau_hinh_danh_gia.json` vào `models/` và đặt `CHECKPOINT=models/dn_mau_am.pt`.

## Trang dùng thử: hai chức năng (12/2026)
1. **Bệnh nhân tập test (CSDL)** — bảng `benh_nhan` trong cơ sở dữ liệu của trang + ảnh CT gốc lưu dạng PNG 16-bit không mất dữ liệu
   (HU + 32768, `tools/png16.py` ↔ `frontend/src/dicom/png16.ts`) + tệp kết quả mô hình chạy sẵn. Bấm là mở, không cần chọn thư mục.
   Bệnh nhân GD1 có thêm khung "Nhãn tập test": nốt bác sĩ khoanh (agree), nhãn ác/lành từ `mau_nhanh_a.parquet`, mô hình tìm thấy hay bỏ sót.
2. **Bệnh nhân mới** — chọn/kéo thả thư mục DICOM như trước; trang không chạy được mô hình nên ghi "chưa phân tích" cho tới khi backend chạy.

Quy trình thêm một bệnh nhân GD1: `colab/chia_ct_cho_web.py` (Colab, chia CT thành phần ≤ 9 MiB lên Drive) → ghép lại →
`bash tools/gd1_mot_ca.sh <pid>` (nii_sang_ca → chay_ca '-' → chay_hai_tang → loc_on_dinh → gd1_ket_qua → dong_goi_csdl) →
tải ảnh/kết quả lên kho tệp của trang → `tools/ban_ghi_csdl.py` lập bản ghi `benh_nhan/<pid>`.

### Bệnh nhân tập test trong CSDL (so sánh mô hình với thực tế)
Tập test = `ket_qua/du_doan_test_hieu_chuan.csv` của ô 10 (1.148 nốt, 353 bệnh nhân, AUC 0,912). Trong 314 bệnh nhân LUNA25 của tập test,
chỉ 15 người có CT đầy đủ trên Drive (`processed/gd1`) — 10 có nốt ác, 5 chỉ có nốt lành; thêm 5 người chỉ có nốt lành, hiện bằng khối 64³ của cache
(`luna25_iso64.npy`, đúng khối ô 10 đã chấm). Mỗi nốt trên trang có: nhãn thật, p của ô 10, kết luận theo ngưỡng 0,0933, Đúng/Sai (TP/FN/FP/TN),
và (với CT đầy đủ) trang quét toàn phổi có tìm ra nốt đó không.
- `colab/lay_tap_test_cho_web.py` → Drive `web_bn/` (CT cắt ≤ 9 MB + sha256, khối 64³).
- `idx` trong du_doan_test (luna25) = chỉ số dòng `luna25_iso64.parquet` + 1229 (kiểm 918/918 dòng khớp pid và nhãn).
- Mặt nạ phổi GD1 không chứa voxel của nốt (nốt là lỗ) → `nii_sang_ca.py` lấp lỗ trên từng lát trục trước khi lọc "≥ 80% trong nhu mô".
- `tools/tap_test_ket_qua.py` (ct | khoi) → `ket_qua.json` có `tap_test`; `tools/lap_ban_ghi_test.py` → bản ghi `benh_nhan/<pid>`.
- Lưu ý: chạy lại bộ phân loại bằng numpy trên khối 64³ của cache KHÔNG ra đúng p của ô 10 (vd 0,62 so với 0,24) — cách cắt/chuẩn hoá của ô 10
  khác cách trang cắt khối; trang hiển thị p của ô 10 nguyên văn cho phần "so với thực tế".
