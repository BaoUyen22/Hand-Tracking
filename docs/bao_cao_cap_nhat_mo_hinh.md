# BÁO CÁO KỸ THUẬT CẬP NHẬT MÔ HÌNH HAND-TRACKING

**Chủ đề:** Phân tích chuẩn ASL, mở rộng nhận diện cả hai tay (`mirror_x`), chống nhận nhầm số `0` trên ký hiệu lạ (OOD), bổ sung chức năng nhận diện từ ảnh tĩnh và cải thiện thuật toán cho nhóm chữ cái khó (`G, H, K, U`).

| Thông tin | Chi tiết |
| --- | --- |
| **Dự án** | Hand-Tracking — Nhận diện 34 ký hiệu bàn tay tĩnh (`0–9` và `A–Y`, loại trừ `J, Z`) |
| **Hợp đồng đặc trưng** | 63 chiều (`hand63_aspect_wrist09_v1`), 1 bàn tay, `float32` — **giữ nguyên 100%** |
| **Tập dữ liệu chia theo người** | Train: `P1–P6` (`19.953`) \| Validation: `P7–P8` (`6.735`) \| Test: `P9–P10` (`6.651`) |
| **Lộ trình phiên bản mô hình** | `v2` (1 tay, 196D) → `v3` (2 tay `mirror_x`, 196D) → `v4` (+ OOD Gate & Outlier Exposure) → `v5` (227D + nhánh tắt tách `R/U` + tăng cường động học + Distance-Filtered OE + trọng số lớp khó) |
| **Trạng thái kiểm chứng gần nhất** | **`v5` PASS trên CPU** (`static_mlp_v5_handgeom227_both_hands_ood`, SHA-256 `2b5ba25c...4d4dc`, `716.923` bytes): Test 2 tay TB `90.86%`, Chế độ Chữ `96.39% / 97.59%`, OOD từ chối `99.55%` (lọt `'0'` = `0.0%`), CPU median `0.1411 ms` |
| **Ngày cập nhật báo cáo** | 05/12/2026 (chuyển từ `bao_cao_cap_nhat_mo_hinh.docx` sang Markdown và bổ sung toàn bộ thay đổi `[MỚI]`, `[nhận diện]`, `[cải thiện]`) |

---

## 1. Phát hiện vấn đề khi kiểm thử theo chuẩn ASL

Trong quá trình kiểm thử phần mềm theo chuẩn ngôn ngữ ký hiệu Mỹ (ASL), việc phân tích dữ liệu `data/processed/X_train.npy`, mô hình cũ `static_gesture_mlp.onnx` (`v2`) và mã nguồn ứng dụng (`03_app.py`, `api.py`, `index.html`) đã chỉ ra 4 điểm cốt lõi:

- **Mất đối xứng tay trái/phải trong dữ liệu:** Chuẩn ASL không quy định chữ nào bắt buộc tay trái hay tay phải — người dùng dùng tay thuận (trái hoặc phải, đối xứng gương). Tuy nhiên, toàn bộ 10 người (`P1–P10`) trong tập ASL-HG Raw chỉ có 1 chiều tay duy nhất trong hệ tọa độ ảnh (~98% mẫu có `cross < 0`: ngón cái/trỏ bên phải `+x`, ngón út bên trái `-x`, lòng bàn tay hướng camera).
- **Mô hình `v2` không nhận được tay còn lại:** Khi chạy kiểm chứng mô hình `v2` cũ trên tập Test lật gương (`x -> -x`, mô phỏng đổi sang tay còn lại), độ chính xác rớt từ **92.54%** xuống chỉ còn **7.26%** (hầu hết các lớp về 0%).
- **Lệch hành vi giữa Desktop và Web:** Bản Web (`api.py` + `index.html`) chỉ lật gương phần hiển thị bằng CSS và gửi ảnh chưa lật về MediaPipe (khớp tay phải), trong khi bản Desktop (`03_app.py`) gọi `cv2.flip(frame, 1)` trước khi chạy MediaPipe (làm tay phải bị lật ngược so với tập train, khiến người dùng tay phải trên Desktop bị nhận sai gần hết).
- **Quy ước hướng lòng bàn tay:** Hướng lòng bàn tay là thành phần mang ngữ nghĩa trong ASL. Thử nghiệm quay úp mu bàn tay (xoay 180° quanh trục Y) khiến mô hình tụt xuống **9.58%**; do đó hệ thống chỉ cần chuẩn hóa đối xứng tay trái/phải, không làm bất biến úp/ngửa.

---

## 2. Giải pháp hỗ trợ 2 tay bằng lật gương (`mirror_x` — v3, `# [MỚI]`)

Nhóm đã lựa chọn **Hướng 2**: bổ sung tăng cường lật gương ngang (`x -> -x`) ngay trong quá trình huấn luyện mô hình MLP thay vì dựa vào bộ phân loại `multi_handedness` của MediaPipe ở phía webcam. Lý do: không phụ thuộc sai số đoán trái/phải của MediaPipe ở các chữ nhìn nghiêng (`C, O, 0, P, Q`), giữ nguyên hợp đồng `63D -> 34 lớp` và không phải sửa bất kỳ dòng code nào ở tầng ứng dụng (Desktop/Web).

**Cơ sở toán học (không cần chạy lại MediaPipe trên 36.000 ảnh gốc):**  
Theo công thức chuẩn hóa trong `src/features.py`, khi lật ngang ảnh gốc thì $x_{\text{img}} \to 1 - x_{\text{img}}$, còn $y_{\text{img}}$ và độ sâu $z$ không đổi. Sau khi dịch gốc về cổ tay $L_0$:

$$(1 - x_i) - (1 - x_0) = -(x_i - x_0)$$

Còn thước đo tỷ lệ $s = \|L_{9,xy} - L_{0,xy}\|_2$ hoàn toàn bất biến vì $(-dx)^2 + dy^2 = dx^2 + dy^2$. Do đó, nhân tọa độ $x$ của vector 63D với `-1` là **tương đương đại số chính xác** với lật ngang ảnh gốc trước MediaPipe.

### 2.1. Danh sách các tệp đã thay đổi ở đợt v3 (`# [MỚI]`)

| File | Nội dung thay đổi | Mục đích |
| --- | --- | --- |
| `02_train.py` | Thêm hàm `mirror_x_features()`; nâng cấp `augment_train(..., mirror_x=True)` ghép 50% gốc + 50% lật gương trên tập Train; thêm cờ CLI `--no-mirror-x`. | Dạy mô hình học cân bằng cả tay trái và tay phải trên Train (`P1–P6`), không rò rỉ dữ liệu sang Val/Test. |
| `02_train.py` | Tạo `X_val_mirrored` và `X_test_mirrored` trong bộ nhớ; dùng Val đối xứng (gốc + lật gương) cho `EarlyStopping` / `ReduceLROnPlateau`; xuất thêm báo cáo & kiểm chứng ONNX cho cả 2 chiều. | Đảm bảo chọn checkpoint tốt đều cho cả hai tay và đo định lượng rõ ràng trước/sau trên cùng tập Test. |
| `scripts/package_onnx_bundle.py` | Thêm `mirror_x_features()` và tùy chọn `--model-version`; chạy suy luận ONNX trên cả chiều gốc & chiều lật gương; tự động kiểm chứng cờ `mirror_x_verified` và xuất thêm trường `*_mirrored` vào metadata/báo cáo. | Kiểm chứng độc lập file ONNX trên CPU local, tự xác nhận hỗ trợ 2 tay và tránh gắn nhầm nhãn cho file ONNX cũ. |
| `models/` & `results/` | Cập nhật `static_gesture_mlp.onnx` mới (train trên Google Colab), `model_metadata.json`, `evaluation_summary.json`, `error_gallery.json`, `confusion_matrix_34.png`. | Phát hành mô hình `v3` hỗ trợ cả 2 tay cho ứng dụng Desktop và Web. |
| Giữ nguyên (0 dòng sửa ở v3) | `data/processed/*`, `manifests/*`, `src/features.py`, `src/model.py`, `03_app.py`, `api.py`, `index.html`, `frontend/index.html`. | Bảo toàn 100% hợp đồng `63D -> 34 lớp` và hạn chế tối đa thay đổi ở tầng ứng dụng. |

### 2.2. Xử lý môi trường huấn luyện trên Google Colab

- **Quy trình tách train & kiểm chứng:** Trên máy Windows local, Windows Smart App Control chặn DLL `_tf_stack` của TensorFlow nên bước chạy `02_train.py` được thực hiện trên Google Colab, sau đó tải `models/static_gesture_mlp.onnx` về máy và chạy `scripts/package_onnx_bundle.py` bằng `.venv311` (chỉ cần `numpy` + `onnxruntime` + `matplotlib`).
- **Khắc phục lỗi thư viện trên Colab (Python 3.13 + NumPy 2.x):**
  - Nâng `ml_dtypes>=0.5.0` và giữ `numpy>=2.0,<2.5` để tránh lỗi `AttributeError: module 'ml_dtypes' has no attribute 'float4_e2m1fn'`, đồng thời cài `tf2onnx` từ GitHub với cờ `--no-deps`.
  - Bổ sung lớp vá tương thích `np.cast` ở đầu `02_train.py` (`# [MỚI]`) để `tf2onnx` chạy ổn định trên NumPy 2.x.

---

## 3. Kết quả thực nghiệm — So sánh tiến hóa mô hình (`RF → v2 → v3 → v5`)

Toàn bộ số liệu dưới đây được đo trực tiếp bằng ONNX Runtime trên CPU trên cùng bộ chia cố định theo Participant (Validation: `P7–P8` gồm `6.735` mẫu; Test: `P9–P10` gồm `6.651` mẫu trích xuất / `6.680` ảnh gốc):

| Chỉ số đánh giá | Random Forest (baseline) | MLP `v2` (1 tay, 196D) | MLP `v3` (2 tay, 196D) | MLP `v5` (2 tay, 227D + OOD) |
| --- | --- | --- | --- | --- |
| Validation gốc (34 nhãn / Macro-F1) | 69.92% / 67.19% | 86.82% / 86.13% | 89.93% / 88.83% | **90.62% / 89.53%** |
| Validation lật gương (tay còn lại) | Không hỗ trợ | 5.26% / 3.79% | 87.65% / 86.63% | **90.32% / 89.84%** |
| Test gốc (34 nhãn / Macro-F1) | 80.21% / 78.24% | 92.54% / 92.05% | 91.20% / 90.18% | **90.63% / 90.38%** |
| Test gốc — Chế độ Số (`0–9`) | — | 99.75% | 99.49% | **94.21%** |
| Test gốc — Chế độ Chữ (`A–Y`) | — | 95.60% | 94.49% | **96.39% (+1.90%)** |
| Test lật gương (34 nhãn / Macro-F1) | Không hỗ trợ | 7.26% / 7.58% | 90.02% / 89.23% | **91.10% / 90.91%** |
| Test lật gương — Chế độ Số / Chữ | — | 6.96% / 14.67% | 99.14% / 95.41% | **95.17% / 97.59% (+2.18%)** |
| Test trung bình cả 2 tay (34 nhãn) | — | 49.90% | 90.61% | **90.86% (+40.96% so với v2)** |
| Từ chối ký hiệu lạ OOD (`< 0.75`, TB 5 nhóm) | — | — | 24.4% (lọt `'0'` tới 25.7%) | **99.55% (lọt `'0'`: 0.0%)** |
| Độ trễ suy luận CPU (1 khung hình) | 0.023 ms (batch) | median 0.0696 ms | median 0.0506 ms | **median 0.1411 ms (p95: 0.3111 ms)** |

**Nhận xét tổng quan:**
- Ở `v3`, bài toán 2 tay và lệch gương giữa Desktop (`03_app.py`) với Web (`api.py`) đã được giải quyết triệt để (Test lật gương tăng từ `7.26%` lên `90.02%`, lỗi đổi tay nhảy nhầm `'0'` giảm từ `52.4%` xuống `2.9%`).
- Ở `v5`, mô hình không chỉ nâng tỷ lệ từ chối ký hiệu lạ lên **`99.55%`** với **`0.0%` lọt số `'0'`** mà còn đẩy độ chính xác **Chế độ Chữ (`A–Y`)** lên **`96.39%` (gốc) / `97.59%` (lật gương)** và **Test trung bình 2 tay** đạt **`90.86%`** (chi tiết ở Mục 6).

---

## 4. Chẩn đoán & xử lý lỗi ký hiệu lạ nhảy nhầm sang số `0` (OOD — v4, `# [MỚI]`)

Sau khi nâng cấp lên bản `v3`, phần lớn trường hợp nhảy ra số `0` do ngược tay đã biến mất, nhưng khi người dùng làm ký hiệu lạ, dáng tay biến dạng hoặc chưa vào đúng tư thế, mô hình vẫn thỉnh thoảng xuất ra số `0` với độ tin cậy cao (`>= 0.75`). Kiểm tra trực tiếp trên `v3` chỉ rõ 2 nguyên nhân gốc rễ:

- **Lớp `0` có độ phân tán bất thường (catch-all attractor):** Trong `X_train`, lớp `0` có độ phân tán nội lớp lớn nhất trong 34 lớp: khoảng cách trung bình đến tâm lớp là `2.690` ở 63D (max `7.128`) và `3.127` ở không gian 196D — rộng gấp 2 đến 5 lần so với các lớp gọn như `I, F, 5, B, K` (`0.55–0.96`). Các điểm nằm ngoài cụm của 33 lớp còn lại dễ bị ranh giới quyết định của MLP hút vào lớp `0`.
- **Kiến trúc Closed-set Softmax + ReLU bị tự tin ảo (overconfidence):** Tầng cuối `Dense(34, activation='softmax')` huấn luyện bằng `sparse_categorical_crossentropy` không có khái niệm "ngoài 34 lớp" (Out-of-Distribution). Mạng ReLU chia không gian bằng siêu phẳng hở ra vô cực nên vẫn trả xác suất rất cao cho dữ liệu hoàn toàn lạ.

### 4.1. Số liệu đo kiểm thử OOD trực tiếp trên mô hình `v3`

| Nhóm đầu vào lạ (OOD) kiểm thử trên `v3` | Tỷ lệ vượt ngưỡng `conf >= 0.75` | Tỷ lệ bị đoán thành `'0'` | Lớp bị đoán nhiều nhất |
| --- | --- | --- | --- |
| Bàn tay úp ngược (`z -> -z`) | 76.5% | 4.0% (vượt 0.75: 2.8%) | `V` (20.4%), `X` (10.9%) |
| Bàn tay xoay ngược 180° | 90.2% | 16.5% (vượt 0.75: 15.4%) | `H` (60.9%), `0` (16.5%) |
| Tư thế chuyển tiếp giữa 2 ký hiệu | 65.3% | 8.2% (vượt 0.75: 6.0%) | `6` (9.3%), `Q` (9.2%), `0` (8.2%) |
| Dáng tay biến dạng lạ (`jitter std=0.35`) | 71.7% | 17.7% (vượt 0.75: 14.4%) | **`0` đứng #1 (17.7%)** |
| Nhiễu ngẫu nhiên (`noise std=0.5`) | 74.2% | 30.4% (vượt 0.75: 25.7%) | **`0` đứng #1 (30.4%)** |

### 4.2. Giải pháp Cách 2 + Cách 3 đã triển khai ở `v4` (`# [MỚI]`)

Để vừa chặn OOD vừa **giữ nguyên hợp đồng 34 nhãn**, hai lớp bảo vệ đã được bổ sung trực tiếp vào mô hình và quy trình huấn luyện:

- **Cách 2 — Cổng OOD theo khoảng cách prototype (`PrototypeOODGateLayer` trong `src/model.py`):**
  - Nhúng tầng `PrototypeOODGateLayer` ở cuối đồ thị Keras/ONNX (chỉ dùng phép toán tương thích ONNX opset 13).
  - Tính khoảng cách Euclidean nhỏ nhất $d_{\min}$ từ vector hình học tới các tâm cụm k-means của 34 lớp (học từ Train, hiệu chuẩn ngưỡng $\tau$ từ Validation).
  - Tính trọng số $w_{\text{id}} = \sigma((\tau - d_{\min}) / T)$ và trộn mượt xác suất:
    $$p_{\text{final}} = w_{\text{id}} \cdot p + (1 - w_{\text{id}}) \cdot \frac{1}{34}$$
  - Phép trộn bảo toàn 100% thứ tự `argmax` và tổng xác suất = 1, nhưng tự hạ mạnh độ tin cậy xuống `< 0.75` khi gặp tay biến dạng / nhiễu ở xa phân bố thật.
- **Cách 3 — Outlier Exposure + Label Smoothing (`02_train.py` & `scripts/package_onnx_bundle.py`):**
  - Chuyển sang `categorical_crossentropy` với `label_smoothing = 0.05` trên nhãn thật.
  - Bổ sung hàm `generate_ood_train_samples()` sinh 4 nhóm mẫu OOD tổng hợp (úp mu bàn tay, xoay ngược, chuyển tiếp giữa 2 ký hiệu, biến dạng nhiễu) gán nhãn mục tiêu phân phối đều $1/34$.
  - Thêm bộ kiểm thử `evaluate_ood_suite()` vào cả `02_train.py` và `scripts/package_onnx_bundle.py` để đo tỷ lệ từ chối OOD và tỷ lệ lọt số `'0'` trên 5 nhóm OOD.

---

## 5. Bổ sung chức năng nhận diện ký hiệu từ ảnh tĩnh (`03_app.py`, `# [nhận diện]`)

Ứng dụng Desktop `03_app.py` đã được mở rộng thêm chế độ nhận diện trực tiếp **1 hình ảnh ký hiệu ngôn ngữ → xuất ra 1 ký tự** ngay trên giao diện hiện có, tái sử dụng cùng mô hình ONNX `static_gesture_mlp.onnx` và không ảnh hưởng luồng webcam.

### 5.1. Các thành phần mới được thêm (`# [nhận diện]`)

- **Phát hiện bàn tay riêng cho ảnh tĩnh:** Khởi tạo `static_hands` (`static_image_mode=True`) độc lập với luồng tracking webcam để nhận diện ổn định hơn trên ảnh rời.
- **Đọc ảnh an toàn đường dẫn Unicode & hộp thoại chọn file:**
  - `read_image_unicode(image_path)`: đọc bằng `np.fromfile` + `cv2.imdecode` để mở được ảnh nằm trong thư mục có dấu tiếng Việt trên Windows.
  - `choose_image_file()`: mở hộp thoại `tkinter.filedialog` hỗ trợ `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
  - `recognize_image_file(image_path, mode)`: trích xuất 63D qua `landmarks_to_features()`, suy luận ONNX, vẽ khung xương + bounding box, lưu `raw_probs` để hỗ trợ đổi nóng chế độ `1/2/3` (`ALL / SỐ / CHỮ`) mà không cần đọc lại ảnh.
- **Tích hợp ghép câu và tự động quay về camera:**
  - Thêm 2 nút giao diện & phím tắt: **`O / MO ANH`** và **`C / CAMERA`** (vẫn cho phép dùng nhận diện ảnh ngay cả khi máy không có webcam).
  - Sau khi nhận diện ảnh thành công, ký tự nhận được sẽ **tự động xuất lên thanh `CAU DA GHEP`**, hiển thị đếm ngược rồi **tự động tắt ảnh và quay lại chế độ camera** (kèm `cooldown_counter` tránh gõ dính ký tự ngay khi vừa về camera; thiết kế ban đầu `3.0s`, hiện cấu hình biến `IMAGE_DISPLAY_SECONDS = 1.0` tại `03_app.py` để chuyển cảnh nhanh hơn và có thể chỉnh lại dễ dàng).

### 5.2. Khắc phục lỗi tự tắt ứng dụng ngay sau khi nhận diện ảnh trên Windows

- **Nguyên nhân gốc rễ:** Sau khi nhận diện ảnh xong, vòng lặp hiển thị lại ảnh tĩnh chạy nhanh hơn độ phân giải đồng hồ `time.time()` trên Windows (`0.4–6.5 ms`), làm `curr_time - prev_time == 0.0` và gây lỗi `ZeroDivisionError` tại biểu thức tính FPS `1 / (curr_time - prev_time)`.
- **Cách khắc phục (`03_app.py`):**
  1. Thay `time.time()` bằng `time.perf_counter()` có độ phân giải micro-giây và đơn điệu tăng.
  2. Chặn chia cho 0 bằng điều kiện `dt > 1e-6` trước khi tính `fps`.
  3. Dùng `cv2.waitKey(30)` khi đang ở chế độ ảnh tĩnh để giảm tải CPU và giữ khung hình mượt.

---

## 6. Cải thiện thuật toán cho nhóm chữ cái khó `G, H, K, U` và bảo vệ số `0` (`v5`, `# [cải thiện]`)

### 6.1. Chẩn đoán thực nghiệm trên mô hình `v4` (`615.602` bytes)

Khi người dùng thử nghiệm thực tế trên `v4`, các chữ **`G, H, K, U`** rất khó nhận diện (riêng **`K`** gần như không nhận diện được, độ tin cậy chỉ 10–20%). Kiểm tra trực tiếp trên `models/static_gesture_mlp.onnx` (`v4`) và `data/processed/` phát hiện **2 nguyên nhân chính**:

1. **Tác dụng phụ từ Outlier Exposure chưa lọc khoảng cách ở `v4` (nguyên nhân làm tụt mạnh độ tin cậy):**
   - Cổng OOD `PrototypeOODGateLayer` **không** phải nguyên nhân (`w_id` vẫn đạt `0.966–1.000` trên `G, H, K, U`).
   - Thủ phạm là bộ sinh OOD ở `v4` gán nhãn đều `1/34` lên các mẫu bị **va chạm trực tiếp** với lớp thật:
     - Nhóm `ood_rot` xoay góc `110°..250°` đã xoay chữ `H` (`-63.5°`) và `G` (`-58.1°`) đè thẳng sang bản lật gương `+63.5°` / `+58°` của chính chúng → dìm `raw_MLP_conf` trên `P10` xuống `0.163` (`H`, `>=0.75: 0.0%`) và `0.054` (`G`, `>=0.75: 0.5%`).
     - Nhóm `ood_back` (`z -> -z`), `midpoint_transitions` và tỷ lệ `ood_ratio = 0.30` quá cao (~48.000 mẫu OOD so với ~4.800 mẫu/lớp) bị đè lên các lớp có độ sâu $z$ nông/dương như `K` (`mean_z = -0.158`, `P10 raw_MLP_conf = 0.331`), `U` (`P9 raw_MLP_conf = 0.534`) và số `0` (`P9 mean_z = +0.410`, `mean_conf = 0.104`).
2. **Khoảng cách tư thế giữa tập dữ liệu và webcam thật + thiếu đặc trưng có dấu ở `196D`:**
   - **`G` và `H`:** Trong `X_train`, cổ tay–gốc ngón giữa nghiêng `-61.3°` (`G`) và `-63.9°` (`H`), trong khi Test (`-76°..-78°`) và người dùng thật ngoài webcam chỉ ngang ở `-80°..-95°`.
   - **`K`:** Trong `X_train`, ngón giữa dựng gần thẳng đứng (`y12 = -2.06`), còn ngoài webcam kiểu ASL thật ngón giữa hơi chúc về trước (`dy12 = +0.1..+0.35`, `dz12 = -0.25..0`).
   - **`U` vs `R`:** Không gian `196D` cũ dùng khoảng cách không dấu (`pdist`) nên dễ nhầm `U` sang `R` khi vị trí ngón cái thay đổi nhẹ (trên Validation `P8`, `U` bị đoán thành `R` tới 97%). Hơn nữa, khi làm chữ `R` ngoài webcam (và ở một nửa người dùng `Val/Test`), MediaPipe thường kéo 2 đầu ngón chạm sát (`sg_tip ≈ +0.03`) thay vì chéo sâu (`-0.14`) như đa số Train, đồng thời vài chiều đặc trưng trỏ–giữa dễ bị pha loãng khi ghép chung với ~220 chiều còn lại.

### 6.2. 4 cải thiện thuật toán đã triển khai (`# [cải thiện]` — chỉ sửa 2 tệp)

Toàn bộ giải pháp được thiết kế để **hạn chế sửa code tối đa** (chỉ chỉnh `src/model.py` và `02_train.py`, giữ nguyên `63D -> 34 probs` và 0 dòng sửa ở `03_app.py`, `api.py`, `src/features.py`, `scripts/package_onnx_bundle.py`):

1. **Nâng cấp tầng hình học `HandGeometryLayer` từ `196D -> 227D` và thêm nhánh tắt `FingerRelationSliceLayer`** (`src/model.py` và đồng bộ NumPy trong `02_train.py`):
   - **+15 góc gập khớp ngón tay (`joint_cos`):** `cos` góc giữa 2 đốt xương liền kề (`JOINT_PREV`, `JOINT_NEXT`) đo chính xác mức độ thẳng/gập của từng ngón.
   - **+7 đặc trưng có dấu bất biến tay trái/phải (`FINE_FEATURE_INDICES = 211..217`):** dùng hệ số dấu $s_{\text{hand}} = \tanh(10 \cdot (x_{r,5} - x_{r,17}))$ để tạo `sg_pip`, `sg_dip`, `sg_tip`, **`sg_slope = sg_tip - sg_pip`** (độ hội tụ từ khớp giữa lên đầu ngón: `U ≈ -0.03` song song so với `R ≈ -0.18` hội tụ/chéo kể cả khi chỉ chạm sát đầu ngón), `cross_idx_mid` (`U ≈ +0.05` so với `R ≈ +0.21..+0.35`), và cặp khóa chữ `K` là `d_thumb_pip`, `h_thumb_pip` (`K = 0.083` so với `U = 0.456`, `V = 0.491`).
   - **Nhánh tắt chuyên biệt trong `build_mlp_static()`:** trích riêng 7 đặc trưng trên qua `FingerRelationSliceLayer -> BatchNormalization -> Dense(16, relu)` rồi ghép trực tiếp (`Concatenate`) với tầng bottleneck `64D` ngay trước `Dense(34, softmax)`, tránh bị 220 chiều còn lại và Dropout/L2 làm pha loãng tín hiệu tách `U` vs `R`.
   - **+9 đặc trưng hướng toàn cục chưa xoay & pháp tuyến 3D lòng bàn tay:** vector hướng đơn vị chưa xoay của ngón trỏ (`g_idx`), ngón giữa (`g_mid`), ngón cái (`g_thm`) và pháp tuyến lòng bàn tay 3D (`palm_n = cross(L5, L17)`), tách dứt khoát `G, H` (chỉ ngang) khỏi `U, K, 1` (chỉ dọc) và `P` (ngón giữa chúc xuống).
2. **Tăng cường động học theo lớp (`augment_train(..., classes=classes)` — chỉ trên Train):**
   - **`G, H`:** nghiêng cổ tay thích ứng theo chiều bàn tay gốc/lật gương (`-10°..+30°` theo `gh_sign`) để phủ trọn góc chỉ ngang `-90°` / `+90°` ngoài webcam thật.
   - **`K`:** trên 70% bản sao tăng cường, mô phỏng tư thế ASL ngón giữa (`L10–L12`) hơi chúc ra trước về phía camera (`dy12 ∈ [0, 0.35]`, `dz12 ∈ [-0.25, 0]`) kèm dịch nhẹ ngón cái (`L3–L4`) quanh khớp PIP.
   - **`U` khép sát song song (`75%` bản sao tăng cường của `U`):** thu hẹp khe hở giữa ngón trỏ (`L6–L8`) và ngón giữa (`L10–L12`) **đều dọc cả 3 đốt** từ `15%` đến `58%` (giữ nguyên `sg_slope ≈ -0.026` song song tuyệt đối) kèm mô phỏng góc nhìn nghiêng nhẹ (`x * 0.76..1.06` trên 50% bản sao), khắc phục việc người dùng khép 2 ngón sát nhau ngoài webcam bị rớt độ tin cậy hoặc hút về `R`.
   - **`R` bắt chéo nhẹ (`55%` bản sao tăng cường của `R`):** nới nhẹ các mẫu `R` bắt chéo sâu về phía chạm sát/chéo nhẹ đầu ngón (giữ trần đầu ngón `p90 ≈ +0.045`, `sg_slope ≈ -0.199`, `cross ≈ +0.322`) để khớp hành vi MediaPipe webcam mà không lấn sang vùng song song của `U`.
   - **`U, R` bất biến các ngón phụ:** xoay cổ tay rộng hơn (`±18°`) và dịch nhẹ chuỗi ngón cái (`L1–L4`) cùng ngón áp út/út đang nắm (`L13–L20`) độc lập để mô hình chỉ quyết định theo 2 ngón trỏ–giữa.
3. **Outlier Exposure có lọc khoảng cách an toàn (`Distance-Filtered OE`):**
   - Học cụm prototype `227D` trên tập Train đã tăng cường (tách đều 2 phía tay trái/phải, phủ đủ `G/H` ngang, `K` kiểu ASL và `R` bắt chéo nhẹ), tính bán kính an toàn `d_safe` **thuần trên Train** và ngưỡng `tau` **thuần trên Validation** (không rò rỉ dữ liệu Test).
   - Thu hẹp nhóm xoay OOD về góc lộn ngược hẳn **`150°..210°`** (không bao giờ xoay `G/H` đè lên nhau), lọc sâu hơn nhóm úp tay (`|n_z| >= 0.8` và `mean_z <= -0.22`), nâng ngưỡng khoảng cách trộn cặp lên `>= 2.4`, hạ tỷ lệ `--ood-ratio` mặc định từ `0.30 -> 0.15`.
   - Áp bộ lọc bắt buộc: **loại bỏ 100% mẫu OOD tổng hợp có $d_{\min} < d_{\text{safe}}$** trước khi ghép vào tập huấn luyện.
4. **Trọng số tập trung lớp khó (`HARD_CLASS_WEIGHTS`) & báo cáo chẩn đoán (`evaluate_focus_classes`):**
   - Truyền `sample_weight` vào `base_model.fit()`: tăng trọng số cho `U` (`2.2`), `H, K` (`1.8`), `R` (`1.7`), `G` (`1.6`), `M` (`1.5`), `P, X` (`1.4`), đồng thời giảm nhẹ trọng số mẫu OOD về `0.6`.
   - Tự động in và lưu bảng chẩn đoán chi tiết (`accuracy`, `mean_conf`, `pass_rate >= 0.75`) cho nhóm trọng tâm `G, H, K, U, R, 0` trên cả Test gốc và Test lật gương sau khi train.

### 6.3. Kết quả kiểm chứng thực tế mô hình `v5` ONNX trên CPU (`716.923` bytes)

Toàn bộ số liệu dưới đây được đo trực tiếp từ file `models/static_gesture_mlp.onnx` (`v5`, SHA-256 `2b5ba25cc48af7c55f5d24aaa00142d5c750d78941bae766e71015c53cd4d4dc`) qua `scripts/package_onnx_bundle.py` và bộ stress-test trên CPU `.venv311`:

- **Kiến trúc nhúng trong đồ thị ONNX:** `dense_1: [227, 256]`, `finger_relation_dense: [7, 16]`, `probs: [80, 34]`, `ood_gate: [227, 272]` (272 cụm prototype `227D`).
- **Hiệu năng tổng quát (2 tay):**
  - Validation gốc / lật gương (34 nhãn): **`90.62%` / `90.32%`** (Chế độ Chữ `93.71% / 93.94%`, Số `95.34% / 95.29%`).
  - Test gốc / lật gương (34 nhãn): **`90.63%` / `91.10%`**, trung bình 2 tay **`90.86%`**.
  - **Test Chế độ Chữ (`A–Y`):** gốc **`96.39%`**, lật gương **`97.59%`** (tăng `+1.90%` đến `+2.18%` so với `v3`).
  - **Tốc độ CPU (1 khung hình):** median **`0.1411 ms`** (`p95 = 0.3111 ms`).
- **Kiểm thử từ chối ký hiệu lạ (OOD, ngưỡng `0.75`) — So sánh `v3` vs `v5`:**
  - `v3` (không có OOD Gate / OE): chỉ từ chối trung bình `24.4%`, lọt số `'0'` lên tới `14.4%–25.7%`.
  - **`v5` (227D + OOD Gate + Distance-Filtered OE):** từ chối trung bình **`99.55%`**, tỷ lệ lọt số `'0'` (`>= 0.75`) = **`0.0%` trên cả 5 nhóm**:

| Nhóm đầu vào lạ (OOD) | `v3` — Từ chối (`<0.75`) / Lọt `'0'` | `v5` — Từ chối (`<0.75`) / Lọt `'0'` | `v5` Mean Conf |
| --- | --- | --- | --- |
| Bàn tay úp ngược (`back_of_hand`) | 23.5% / 2.8% | **100.0% / 0.0%** | `0.123` |
| Bàn tay xoay ngược 180° (`rotated_180`) | 9.8% / 15.4% | **100.0% / 0.0%** | `0.065` |
| Chuyển tiếp giữa 2 ký hiệu (`midpoint_transitions`) | 34.7% / 6.0% | **97.8% / 0.0%** | `0.181` |
| Dáng tay biến dạng (`jitter_035`) | 28.3% / 14.4% | **100.0% / 0.0%** | `0.030` |
| Nhiễu ngẫu nhiên (`noise_050`) | 25.8% / 25.7% | **100.0% / 0.0%** | `0.029` |

- **Kiểm chứng tính nhất quán suy luận trên `.venv311` (`Python 3.11.9`, `onnxruntime 1.31.1`):** `batch1_vs_batchN_max_diff = 0.0`, `mirror_x_verified = True`, `ood_rejection_verified = True`, tương thích 100% với `03_app.py` và `api.py`.

| Kịch bản kiểm thử nhóm `G, H, K, U, R` (trên ONNX thật) | Bản `v4` cũ (`196D`) | Bản `v5` mới (`227D`) | Trạng thái |
| --- | --- | --- | --- |
| Chữ **`K`** (Test gốc / lật gương — vượt ngưỡng `>= 0.75`) | 50.3% / 50.3% (`conf 0.59`) | **`100.0%` / `100.0%`** (`conf 0.894`) | PASS |
| Chữ **`K`** nghiêng ngón giữa kiểu ASL ngoài webcam | ~10–30% | **`100.0%`** (`>=0.75: 100.0%`, `conf 0.894`) | PASS |
| Chữ **`U`** (Test gốc / lật gương — vượt ngưỡng `>= 0.75`) | 49.5% / 71.2% (`conf 0.72`) | **`100.0%` / `100.0%`** (`conf 0.965`) | PASS |
| Stress-test chữ **`U`** khép sát song song `25% / 45% / 65%` | 47.0% / 17.2% / 0.0% | **`100.0%` / `100.0%` / `100.0%`** (`pU = 0.942–0.966`) | PASS |
| Stress-test chữ **`U`** nghiêng `x*0.80` / áp út cao / cái cao | 0.0% / 0.0% / 0.0% | **`100.0%` / `100.0%` / `100.0%`** (`pU = 0.948–0.980`) | PASS |
| Chữ **`R`** (Test gốc / lật gương — `acc` / `>= 0.75`) | 100.0% / 100.0% (`>=0.75`: 60.0% / 8.7%) | **`99.5%` / `100.0%`** (`>=0.75`: **`66.2%` / `92.8%`**) | PASS |
| Chữ **`H`** (Test gốc / lật gương — `acc` / `>= 0.75`) | 79.2% / 100.0% (`>=0.75`: 0.0% / 4.6%) | **`100.0%` / `97.5%`** (`>=0.75`: **`32.0%` / `61.4%`**) | Cải thiện mạnh |
| Chữ **`H`** xoay ngang `-94°` ngoài webcam | ~0% | **`acc 100.0%`** (`mean_conf 0.600`) | Cải thiện mạnh |

*(Ghi chú: Test `G` ở bản `v5` còn 1 phần mẫu trên P10 nhầm sang `0` với `conf` thấp `0.439`, nhưng trên chế độ Chữ `A–Y` độ chính xác toàn cục đạt tới `96.39%–97.59%`.)*

### 6.4. Quy trình tái lập huấn luyện trên Colab & đóng gói phát hành `v5` (đã hoàn tất)

1. **Kéo mã nguồn trên Google Colab** (nhánh `feat/upgrade_mlp`, commit `1f18662c`):
   ```bash
   git clone -b feat/upgrade_mlp https://github.com/BaoUyen22/Hand-Tracking.git /content/Hand-Tracking
   cd /content/Hand-Tracking && git fetch origin feat/upgrade_mlp && git reset --hard origin/feat/upgrade_mlp
   ```
2. **Cài gói xuất ONNX tương thích Colab Python `3.13.18`** *(lưu ý kỹ thuật: không khóa `onnx<1.18` vì bản 1.17 chưa có wheel biên dịch sẵn cho Python 3.13 gây lỗi `Failed building wheel for onnx`; dùng bản `onnx` mới nhất có sẵn wheel vẫn xuất chuẩn `opset=13` chạy hoàn toàn bình thường trên Python `3.11.9` cục bộ)*:
   ```bash
   pip install -q onnx onnxruntime flatbuffers
   pip install -q --no-deps git+https://github.com/onnx/tensorflow-onnx
   ```
3. **Huấn luyện và xuất ONNX trên Colab:**
   ```bash
   python 02_train.py
   ```
4. **Đưa file về máy cục bộ & đóng gói kiểm chứng** *(chép file tải về thành đúng tên `models/static_gesture_mlp.onnx` — lưu ý đổi tên nếu trình duyệt tự thêm hậu tố `(1)`)*:
   ```powershell
   .\.venv311\Scripts\python.exe scripts/package_onnx_bundle.py --model-version static_mlp_v5_handgeom227_both_hands_ood
   ```
   Các tệp phát hành đã được cập nhật đồng bộ: `models/static_gesture_mlp.onnx`, `models/classes.json`, `models/model_metadata.json`, `results/evaluation_summary.json`, `results/error_gallery.json`, `results/confusion_matrix_34.png`.

---

## 7. Tổng hợp nhãn ghi chú trong mã nguồn

| Nhãn ghi chú | Tệp áp dụng | Nội dung chính |
| --- | --- | --- |
| `# [MỚI]` | `src/model.py`, `02_train.py`, `scripts/package_onnx_bundle.py` | Hỗ trợ 2 tay (`mirror_x`), vá tương thích `np.cast` cho Colab NumPy 2.x, cổng OOD `PrototypeOODGateLayer` (Cách 2), Outlier Exposure + Label Smoothing (Cách 3), bộ kiểm thử `evaluate_ood_suite`. |
| `# [nhận diện]` | `03_app.py` | Chế độ nhận diện 1 ảnh tĩnh (`static_hands`, đọc ảnh Unicode, hộp thoại chọn file, nút `O / MO ANH` & `C / CAMERA`, tự động ghép ký tự vào câu và tự quay về camera, sửa lỗi `ZeroDivisionError` với `time.perf_counter()`). |
| `# [cải thiện]` | `src/model.py`, `02_train.py` | Nâng cấp đặc trưng `196D -> 227D` + nhánh tắt `FingerRelationSliceLayer` tách `R/U`, tăng cường động học cho `G, H, K, U, R`, `Distance-Filtered OE` lọc theo `d_safe`, trọng số lớp khó `HARD_CLASS_WEIGHTS`, bảng chẩn đoán nhóm `G, H, K, U, R, 0`. |

---

## 8. Tóm tắt ý chính để đối đáp với giảng viên

1. **Vì sao không trích xuất lại ảnh Raw khi hỗ trợ 2 tay?** Nhân tọa độ $x$ với `-1` trên vector 63D tương đương đại số chính xác với lật ngang ảnh gốc trước MediaPipe, tiết kiệm toàn bộ chi phí trích xuất lại 36.000 ảnh mà không gây sai số.
2. **Có gây data leakage không?** Không. Tập dữ liệu đã khóa chia cố định theo Participant (`P1–P6` / `P7–P8` / `P9–P10`). Phép lật gương, tăng cường động học, cụm prototype, bán kính lọc `d_safe` và mẫu OOD tổng hợp đều chỉ tính từ Train (`P1–P6`); ngưỡng $\tau$ hiệu chuẩn thuần trên Validation (`P7–P8`); Test (`P9–P10`) hoàn toàn tách biệt.
3. **Vì sao chọn lật gương lúc train thay vì dùng `multi_handedness` ở webcam?** Vì `multi_handedness` là bộ phân loại phụ dễ đoán nhầm trái/phải ở ký hiệu nghiêng (`C, O, 0, P, Q`). Dạy mô hình bất biến gương ngay khi train giúp giữ nguyên hợp đồng `63D -> 34 lớp` và thống nhất hành vi giữa Desktop với Web.
4. **Chứng minh hiệu quả bản `v3` thế nào?** Test gốc đạt `91.20%` (Số `99.49%`, Chữ `94.49%`), còn Test lật gương tăng từ `7.26%` lên `90.02%`, kéo trung bình 2 tay từ `49.90%` lên `90.61%` và Validation gốc tăng từ `86.82%` lên `89.93%`.
5. **Vì sao ký hiệu lạ hay nhảy ra số `0` và cách xử lý gốc rễ?** Do lớp `0` có phương sai nội lớp lớn gấp 2–5 lần các lớp khác kết hợp tính chất tự tin ảo của Softmax đóng. Hướng xử lý là kết hợp Outlier Exposure (mục tiêu phân phối đều $1/34$) và cổng khoảng cách prototype nhúng thẳng trong ONNX mà không cần phá hợp đồng 34 nhãn.
6. **Vì sao ở `v4` các chữ `G, H, K, U` bị tụt độ tin cậy và vì sao chọn cải thiện thuật toán thay vì thu thêm dữ liệu ngay?** Chẩn đoán thực nghiệm chỉ ra thủ phạm chính là mẫu OOD tổng hợp chưa lọc khoảng cách (`ood_rot` xoay `G/H` đè sang bản lật gương; `ood_back` đè lên `K` và `0`) kết hợp thiếu đặc trưng hình học có dấu và độ lệch góc nghiêng của `G/H/K` ngoài webcam. Giải quyết bằng nâng cấp đặc trưng **`227D`** + nhánh tắt `FingerRelationSliceLayer` + tăng cường động học + `Distance-Filtered OE` (`d_min >= d_safe`) + trọng số lớp khó đã đẩy `K` và `U` lên `100.0%` (`>= 0.75`) trên Test và nâng Chế độ Chữ lên `96.39%–97.59%` mà chỉ sửa đúng 2 file huấn luyện.
7. **Làm sao phân biệt dứt điểm chữ `U` và chữ `R` khi cùng dựng 2 ngón trỏ–giữa?** Hai chữ tách biệt tuyệt đối bởi 3 đặc trưng bất biến 2 tay: `sg_tip` (độ lệch ngang có dấu ở đầu ngón), `sg_slope = sg_tip - sg_pip` (độ hội tụ dọc thân ngón: `U ≈ -0.03` song song vs `R ≈ -0.19` hội tụ/chéo) và `cross_idx_mid` (góc cắt 2 vector ngón). Nhánh tắt `FingerRelationSliceLayer (7D -> BN -> Dense 16)` đưa thẳng tín hiệu này vào tầng phân loại cuối mà không bị 220 chiều khác làm loãng, kết hợp tăng cường `U` khép sát song song (`15%–58%`) và `R` bắt chéo nhẹ giúp `U` đạt `100.0%` trên mọi bài stress-test khép sát (`pU = 0.942–0.980`).
8. **Tính năng nhận diện ảnh tĩnh có đảm bảo đồng nhất mô hình không?** Có. `03_app.py` dùng chung đúng tệp `models/static_gesture_mlp.onnx` và hàm chuẩn hóa `src/features.py` (`63D`), tách riêng `static_image_mode=True` cho ảnh rời và dùng `time.perf_counter()` để loại bỏ hoàn toàn lỗi chia cho 0 trên Windows.
9. **Train trên Google Colab (Python 3.13) rồi mang về máy chạy Python 3.11 (`.venv311`) có tương thích hoàn toàn không?** Có. Mô hình được xuất theo chuẩn nhị phân **ONNX opset 13** (độc lập phiên bản Python), đã kiểm chứng trực tiếp bằng `onnxruntime 1.31.1` trên `.venv311` (`Python 3.11.9`) với `batch1_vs_batchN_max_diff = 0.0`, độ trễ `0.1411 ms/frame` và tỷ lệ từ chối OOD `99.55%`.
