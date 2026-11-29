# C25 · Tổ hợp lõi C24 với phiên 03 (SpeciesNet + adapter MCA)

**Ngày 29/11/2026.** Thí nghiệm này làm theo mục 4 của [file bàn giao](../../../docs/handoffs/2026-11-29/BENCHMARK_VA_BAN_GIAO_CLAUDE_CODE.md). Tập test vẫn đóng.

**Kết luận: C25 chưa vượt phiên 03.** Trên 600 ảnh validation, C25 đúng **582/600**, bằng 03. Macro-F1 của C25 là **96,9957%**, thấp hơn mốc 03 (96,9966%) khoảng 0,001 điểm phần trăm. Cross-entropy (CE) tốt hơn một chút: **0,14419** so với 0,14663. So với 03, C25 sửa đúng 1 ảnh và làm sai thêm 1 ảnh. Khoảng bootstrap 95% của chênh Macro-F1 là **[−0,48; +0,48] điểm %**, tức là có chứa 0. Vì vậy chỉ ghi nhận mức chênh quan sát được, gần như bằng 0. So với C24, C25 tăng rõ: sửa đúng 25 ảnh, sai thêm 3 ảnh, Macro-F1 tăng 3,73 điểm % với khoảng 95% [+2,17; +5,92]. Tuy nhiên, gần như toàn bộ mức tăng này đến từ 03, không đến từ C24.

## 1. Thiết kế đã khóa trước khi chấm validation

- **Công thức.** Với mỗi vùng, `p = (1 − w) · lõi C24 (gộp chuỗi) + w · 03 (MCA có chuỗi)`. Điểm ảnh là trung bình các vùng. CE được tính trên từng vùng rồi lấy trung bình trong ảnh. Mỗi nhánh dùng ngữ cảnh đúng một lần. Lõi C24 dùng quy tắc gộp chuỗi cố định của C24: 50% điểm vùng hiện tại, 50% trung bình các ảnh khác cùng `(location, seq_id)`. Nhánh 03 dùng attention trên các vùng trong cùng chuỗi.
- **Vì sao dùng lõi C24 thay vì C24 đầy đủ.** C24 gồm 75% lõi và 25% C23. C23 dựa trên head C16, mà epoch của C16 đã được chọn bằng validation monitor (`outputs/c16/fit/C16_43/fit.json`, `stop_reason=validation_score_decline`). Vì vậy không thể tạo điểm ngoài fold sạch cho ảnh train của nhánh này. Lõi C24 gồm kernel DINOv2 + BioCLIP 2.5, DINOv2 tuyến tính, DINOv3-S tuyến tính và BioCLIP 2.5 tuyến tính. Mọi nhánh của lõi đều có điểm ngoài fold camera. Trọng số gộp log của lõi được học lại riêng trong từng fold ngoài, chỉ từ 4 fold còn lại. Bản bỏ C23 này cũng là bản C24 tốt hơn trên validation: 561 so với 560 ảnh đúng.
- **Điểm ngoài fold của 03.** Dùng 5 fold camera cố định (`fold` trong `rows.json`, trùng hoàn toàn với fold của C22/C24). Với mỗi fold ngoài k, chọn epoch trên fold giữ lại bên trong h = (k+1) mod 5 theo đúng quy tắc của 03: Macro-F1 trên holdout, patience 3, tối đa 10 epoch, seed 43, lr 2e-6. Sau đó khởi tạo lại adapter, học trên mọi fold khác k với số epoch đã chọn, rồi chấm fold k. Không vùng nào và không nhãn nào của fold k tham gia vào việc học hoặc chọn epoch cho điểm của chính nó. Epoch được chọn ở các fold 0–4 lần lượt là 10, 9, 4, 1, 2 ([log](mca_oof.json)).
- **Chọn w.** Lưới w = 0; 0,05; …; 1. Chọn w có Macro-F1 cao nhất trên 4.721 ảnh train ngoài fold. Nếu bằng nhau, chọn w có CE thấp hơn. Kiểm tra hai đầu mút: w = 0 tái lập đúng lõi C24, w = 1 tái lập đúng 03, kiểm tra trên cả train và validation. **Kết quả khóa: w = 0,75.** File [locked_config.json](locked_config.json) có SHA-256 `63e499ce…f574a` và được commit ở `836c43e` trước khi chạy bước `evaluate`.

| Train, ngoài fold camera (4.721 ảnh) | Đúng | Accuracy | Macro-F1 | CE |
|---|---:|---:|---:|---:|
| Lõi C24 (trọng số gộp học lồng theo fold) | 4.340 | 91,93% | 92,00% | 0,2726 |
| 03 lồng fold | 4.528 | 95,91% | 95,90% | 0,1211 |
| **C25, w = 0,75** | **4.543** | **96,23%** | **96,23%** | 0,1358 |

## 2. Validation, 600 ảnh và 680 vùng chuẩn

| Mô hình, cùng các vùng ảnh | Đúng / 600 | Accuracy | Macro-F1 | CE ↓ | 175 ảnh có chuỗi: đúng |
|---|---:|---:|---:|---:|---:|
| C24 (gộp chuỗi, có C23) | 560 | 93,33% | 93,2658% | 0,24992 | 169 |
| Lõi C24 (gộp chuỗi) | 561 | 93,50% | 93,4359% | 0,24493 | 171 |
| 03 (MCA có chuỗi), chạy lại trên RTX 4060 | 582 | 97,00% | **96,9966%** | 0,14663 | **172** |
| **C25 = 0,25 · lõi C24 + 0,75 · 03** | **582** | 97,00% | 96,9957% | **0,14419** | 171 |
| *Từng vùng độc lập:* lõi C24 | 555 | 92,50% | 92,4412% | 0,25278 | 165 |
| *Từng vùng độc lập:* 03 | 582 | 97,00% | 96,9966% | 0,14666 | 172 |
| *Từng vùng độc lập:* C25 | 582 | 97,00% | 96,9957% | 0,14567 | 171 |
| *Độ nhạy, không có điểm ngoài fold cho C23:* C24 đầy đủ + 03, cùng w | 582 | 97,00% | 96,9957% | 0,14289 | 171 |

- Bản chạy lại 03 trên RTX 4060 cho Macro-F1 trùng chính xác với Colab (0,9699662996756747) và 600/600 nhãn trùng khớp. CE của bản chạy lại là 0,146625, còn Colab là 0,146635. Khác biệt này do sai số số học của GPU.
- **Hiệu ứng ngữ cảnh.** Ở C25, cách xét chuỗi và cách chấm từng vùng độc lập cho cùng toàn bộ nhãn top-1. Ngữ cảnh chỉ giảm CE: 0,14419 so với 0,14567, chênh −0,0015 với khoảng 95% [−0,0040; +0,0001]. Trên nhóm 175 ảnh có chuỗi, C25 đúng 171, còn 03 đúng 172.

**Ảnh thay đổi so với 03.** C25 chỉ khác 03 ở hai ảnh, và hai thay đổi này triệt tiêu nhau.

| Ảnh | Địa điểm | Nhãn | 03 | C25 |
|---|---|---|---|---|
| `c8714403-8c29-11eb-bf66-000d3a74c7de` | loc_0042 | cầy vòi hương | gà lôi trắng ✗ | cầy vòi hương ✓ (điểm top-1 0,28) |
| `ca87fdee-8c29-11eb-b962-000d3a74c7de` | loc_0402 | cầy vòi mốc | cầy vòi mốc ✓ | cầy vòi hương ✗ |

**Lỗi của 03.** 03 sai 18 ảnh. Lõi C24 nhận đúng 4 ảnh trong số đó, nhưng C25 chỉ cứu được 1 ảnh và đồng thời làm sai thêm 1 ảnh. Trên các ảnh này, nhánh C24 thường kém tự tin hơn, còn nhánh 03 tự tin hơn. Khi C24 đúng, điểm của nó không đủ lớn để vượt 03 với w = 0,75. Đường cong w trên validation, vẽ sau khi khóa và chỉ dùng để mô tả, cho thấy **không giá trị w nào trong lưới vượt Macro-F1 của 03**. Các giá trị w từ 0,9 trở lên chỉ hòa 03. Như vậy, tín hiệu bổ sung của C24 khi trộn tuyến tính là quá nhỏ trên validation này.

**Từng loài, số ảnh đúng trên 75**

| Loài | C24 | Lõi C24 | 03 | C25 |
|---|---:|---:|---:|---:|
| large_antlered_muntjac (mang lớn) | 63 | 64 | 72 | 72 |
| annamite_striped_rabbit | 72 | 73 | 75 | 75 |
| sambar (nai) | 63 | 63 | 71 | 71 |
| chinese_serow | 73 | 73 | 74 | 74 |
| common_palm_civet (cầy vòi hương) | 75 | 75 | 74 | **75** |
| masked_palm_civet (cầy vòi mốc) | 67 | 67 | **69** | 68 |
| silver_pheasant | 74 | 74 | 75 | 75 |
| eurasian_wild_pig | 73 | 72 | 72 | 72 |

**Bootstrap ghép cặp theo 102 địa điểm** (4.000 lần lấy mẫu, seed 43, giá trị là C25 trừ đối chứng)

| So sánh | Sửa đúng | Sai thêm | ΔMacro-F1, KTC 95% (điểm %) | ΔCE, KTC 95% |
|---|---:|---:|---:|---:|
| C25 so với 03 | 1 | 1 | [−0,48; +0,48] | [−0,037; +0,020] |
| C25 so với C24 | 25 | 3 | [+2,17; +5,92] | [−0,137; −0,075] |
| C25 so với lõi C24 | 24 | 3 | [+2,02; +5,86] | [−0,131; −0,071] |
| 03 so với C24 (đối chiếu) | 26 | 4 | [+2,07; +6,07] | [−0,151; −0,049] |
| C25 so với 02, chỉ có nhãn theo ảnh | 12 | 6 | — | — |

## 3. Chênh train–validation của checkpoint triển khai

Để đo khoảng cách này, chạy checkpoint cuối ở chế độ eval trên cả hai tập, cùng tiền xử lý, cùng quy tắc gộp chuỗi và cùng cách tính CE. Đây là điểm trong mẫu trên train, khác với điểm ngoài fold ở mục 1.

| Mô hình | Train: đúng / 4.721 | Train: Acc / F1 / CE | Chênh Acc (điểm %) | Chênh F1 (điểm %) | Chênh CE | Đạt ≤1 điểm % / ≤0,10 |
|---|---:|---|---:|---:|---:|:--:|
| Lõi C24 | 4.720 | 99,98% / 99,98% / 0,020 | 6,48 | 6,55 | 0,225 | không |
| 03 (`mca_adapter.pt`) | 4.552 | 96,42% / 96,42% / 0,116 | −0,58 | −0,58 | 0,031 | **đạt** |
| **C25** | 4.629 | 98,05% / 98,06% / 0,069 | **1,05** | **1,07** | 0,075 | **không, vượt ngưỡng rất ít** |

![Chênh train–validation](train_val_gap.png)

Phần ghi nhớ của C25 đến từ lõi C24, vốn gần như thuộc lòng tập train. Phiên 03 đứng một mình thì đạt đích phụ về độ chênh.

![Đường cong w](w_curve.png)

![Log chọn epoch của 03 theo fold lồng](mca_fold_histories.png)

## 4. Chi phí triển khai (RTX 4060 Laptop, một ảnh, một box, khởi động lạnh)

| Mô hình | Bộ mã hóa ảnh | Thời gian một ảnh, gồm nạp mô hình |
|---|---|---:|
| C24 (`predict_c24.py`) | 5: BioCLIP 2, backbone C05, DINOv2-L/14, BioCLIP 2.5 Huge (2 view), DINOv3-S/16 | ≈ 50 giây |
| **C25 (`predict_c25.py`)** | 4: DINOv2-L/14, BioCLIP 2.5 Huge, DINOv3-S/16, SpeciesNet EfficientNetV2-M | ≈ 41 giây (encoder 21,7 giây: DINOv2 9,9 / BioCLIP 2.5 7,2 / DINOv3 0,9 / SpeciesNet + MCA 2,9) |
| 03 | 1: SpeciesNet và khối MCA | ≈ 2,9 giây cho phần mô hình. Khi đã nạp sẵn: 26,7 ms/vùng cho SpeciesNet, 0,4 ms/vùng cho MCA |

Với độ chính xác bằng nhau, 03 chỉ cần 1 bộ mã hóa, còn C25 cần 4 bộ. Phần mô hình của C25 mất khoảng 21,7 giây, so với khoảng 2,9 giây của 03, cả hai đều tính cả thời gian nạp mô hình. **Nếu chỉ triển khai một mô hình, 03 vẫn là lựa chọn hợp lý hơn.** C25 chỉ giảm CE khoảng 0,0024 và chưa có ý nghĩa thống kê.

## 5. Thành phần của mô hình C25

Danh sách đầy đủ kèm SHA-256 nằm trong [manifest.json](manifest.json).

- **Kế thừa từ Google, giữ cố định.** Encoder EfficientNetV2-M của SpeciesNet v4.0.3a `always_crop`, cùng lát 8 lớp SWG của lớp phân loại cuối. Checkpoint có SHA `d0996320…0ade`, taxonomy có SHA `e0c41415…547e`.
- **Do nhóm học trên SWG.** Khối Multi-Crop Attention của phiên 03, `mca_adapter.pt` với SHA `ea35ca2e…a82e`, đã học trên 4.721 ảnh, epoch 1. Phương pháp theo Dussert và cộng sự (2026). Phần còn lại gồm các head của lõi C24 (kernel, ba head tuyến tính), trọng số gộp log của C24 và trọng số trộn w = 0,75.
- **Encoder bên thứ ba, giữ cố định, do lõi C24 dùng.** DINOv2-L/14 và DINOv3-S/16 của Meta, BioCLIP 2.5 Huge của Imageomics.
- Mô hình được lưu riêng ở `outputs/c25/model/`, gồm `locked_config.json`, `manifest.json`, bản sao `mca_adapter.pt`, `metrics.json`, điểm từng vùng và dự đoán từng ảnh. Các checkpoint lồng fold nằm ở `outputs/c25/mca_oof/fold{k}_refit_last.pt`, SHA-256 lần lượt là: fold 0 `f383e7b9…149b`, fold 1 `c057cf31…a037`, fold 2 `ba1553bd…449f0468`, fold 3 `d4cad64c…3494`, fold 4 `705f0203…640`. Điểm ngoài fold của 03 nằm trong `mca_scores.npz`, SHA `caea100b…5c2c`.

## 6. File đầu ra trong thư mục này

[metrics.json](metrics.json) gồm mọi số liệu, so sánh, gap và đường cong w. [validation_scores.npz](validation_scores.npz) chứa điểm từng vùng và từng ảnh của mọi biến thể. [validation_predictions.csv](validation_predictions.csv) chứa dự đoán từng ảnh. [train_scores.npz](train_scores.npz) chứa điểm ngoài fold và điểm triển khai trên train. [mca_oof_scores.npz](mca_oof_scores.npz) chứa điểm 03 lồng fold, có chuỗi và từng vùng. [mca_oof.json](mca_oof.json) chứa log chọn epoch và các bước kiểm tra tái lập. [locked_config.json](locked_config.json) là cấu hình đã khóa.

## 7. Lệnh chạy và tiếp tục

Chạy từ thư mục gốc dự án `D:\VLU\261\ML\CameraTrapML` bằng môi trường Python 3.12 + CUDA của nhóm.

```powershell
$env:PYTHONPATH = "$PWD\scripts;$PWD\outputs\speciesnet_colab_deps"
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c25_mca_oof.py --root .
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c25_fusion.py select --root .
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c25_fusion.py evaluate --root .
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c25_figures.py --root . --dest reports/colab/C25
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/predict_c25.py --root . --image data/images/swg_pilot_v2/public/lao/loc_0016/2017/10/image_01427.jpg --box 1939 1466 2488 1902
```

- `c25_mca_oof.py` tự giải nén ZIP Colab vào `outputs/c25/kit` và kiểm tra SHA của ZIP, `rows.json` và từng crop. Sau đó nó trích đặc trưng SpeciesNet (khoảng 11 phút trên RTX 4060) và học 5 × 2 giai đoạn adapter (khoảng 5 phút). **Tiếp tục sau khi bị ngắt:** chạy lại đúng lệnh trên. Các shard đặc trưng đã xong và `fold{k}_{select,refit}_last.pt` sẽ được dùng lại. Nếu cấu hình khác với checkpoint, runner dừng lại.
- `select` chỉ đọc train. `evaluate` từ chối chạy nếu chưa có file khóa, và kiểm tra lại SHA của điểm 03. Cả hai bước chỉ chạy trên CPU và mất khoảng một phút.
- CLI `predict_c25.py` cho MCA xem các box trong cùng ảnh. Quy tắc chuỗi của C24 cần các ảnh khác cùng chuỗi, nên chỉ được áp dụng khi chấm theo lô. CLI tái tạo pipeline lõi của `predict_c24.py`, nhưng chưa được đối chiếu từng số với điểm chấm lô trên một vùng validation.

## 8. Giới hạn và việc nên làm tiếp

- Validation đã được xem qua nhiều vòng phát triển. Thí nghiệm này chỉ chấm validation đúng một lần sau khi khóa w.
- Các siêu tham số vô hướng của nhánh lõi C24 đã được chọn từ điểm ngoài fold gộp trong các vòng trước. Đó là penalty kernel, C của probe và nhiệt độ. Thí nghiệm này không chọn lại chúng theo kiểu lồng. Riêng trọng số gộp 4 nhánh đã được học lại theo kiểu lồng: 4.340 ảnh đúng ngoài fold, so với 4.339 khi dùng trọng số toàn cục.
- `mca_adapter.pt` triển khai dùng epoch 1, chọn trên fold 0 như phiên 03 gốc. Trong khi đó, điểm ngoài fold dùng epoch được chọn riêng cho từng fold, từ 1 đến 10. Như vậy, w được chọn trên một quy trình gần với adapter triển khai, chứ không phải chính adapter đó.
- 02 chưa được đưa vào tổ hợp. Muốn có điểm ngoài fold cho 02, cần tinh chỉnh `block7` và `top_conv` của SpeciesNet 5 lần, mỗi lần có bước chọn epoch. Mỗi lần chạy gồm tối đa 10 epoch chọn và 5 epoch học lại, trên ảnh 480 × 480 và có tính gradient qua backbone, nên cần GPU nặng hơn nhiều so với 03. Log hiện có không ghi thời gian chạy, nên chưa ước lượng được. Có thể dùng cùng khung lồng fold trong `c25_mca_oof.py` để chuẩn bị runner cho Colab.
- Kết quả cho thấy cộng tuyến tính lõi C24 vào 03 không mang thêm thông tin trên validation. Hướng có khả năng tăng thật cần một nguồn tín hiệu khác với SpeciesNet và DINOv2/BioCLIP. Ví dụ: khung hình lân cận cho cả hai nhánh, hoặc một cổng quyết định riêng cho cặp cầy vòi hương/cầy vòi mốc và cặp mang lớn/nai, học trên điểm ngoài fold. Mọi thử nghiệm như vậy phải được khóa trên train trước khi chấm.
