# C26 · Phiên 03 đọc thêm vùng ở khung hình lân cận

**Ngày 29/11/2026.** C26 nối tiếp [C25](../C25/KET_QUA.md). Tập test vẫn đóng.

**Kết luận.** Trên 600 ảnh validation, C26 đúng **583/600**. Macro-F1 đạt **97,1632%**, cao hơn mốc 03 là 96,9966%, tức **+0,17 điểm phần trăm**. Như vậy C26 vượt 03 theo cả hai tiêu chí đã đặt trước: Macro-F1 cao hơn 0,9699662996756747, và đúng ít nhất 583 ảnh. CE là **0,14682**, gần như bằng 03 (0,14663, chênh +0,0002). So với 03, C26 sửa đúng 1 ảnh và không làm sai thêm ảnh nào. Ảnh được sửa là một ảnh **mang lớn trước đây bị nhận thành nai**, đúng một kiểu lỗi đã nêu trong file bàn giao.

Mức tăng này chỉ là **một ảnh**. Khoảng bootstrap 95% của chênh Macro-F1 là [0,00; +0,58] điểm %, có chứa 0. Trong 36,5% số lần lấy mẫu lại, chênh lệch bằng 0. Vì vậy chỉ ghi nhận mức tăng quan sát được trên validation, chưa đủ để kết luận C26 tốt hơn 03 trên camera mới.

## 1. Thiết kế, khóa trên train trước khi chấm

- **Đầu vào mới.** C24 đã chuẩn bị sẵn khung hình lân cận (`outputs/c24/context`). Với mỗi vùng chuẩn, lấy khung gần nhất cùng camera và cùng chuỗi, cách tối đa 10 giây. Box của khung chính được chiếu sang khung lân cận và nới rộng 25%. Quy trình không đọc nhãn loài và không đọc box của khung lân cận. Kết quả có 4.279/5.211 vùng train và 587/680 vùng validation có vùng lân cận, phủ 520/600 ảnh validation. Khung lân cận không bao giờ là một ảnh được chấm. Các tệp đã khớp SHA trong `reports/colab/C24/context_audit.json`.
- **Mô hình.** Giữ nguyên SpeciesNet v4.0.3a của Google, cố định, và khối Multi-Crop Attention của 03. Điểm khác duy nhất: đặc trưng SpeciesNet của vùng lân cận được thêm vào nhóm `(location, seq_id)` như **token ngữ cảnh**. Token này chỉ làm key và value trong attention, không được dự đoán và không vào loss. Khi bỏ token lân cận, mã C26 tái lập **chính xác từng số** log huấn luyện 03 ở C25: training objective, Macro-F1, accuracy và CE trên holdout đều trùng ở epoch 1–2. Vì vậy mọi khác biệt chỉ đến từ khung lân cận.
- **Điểm ngoài fold camera.** Khung lồng fold giống C25. Epoch được chọn trên fold giữ lại bên trong (k+1) mod 5, rồi học lại trên mọi fold khác k và chấm fold k. Epoch chọn ở các fold 0–4 lần lượt là 3, 2, 6, 1, 3.
- **Quy tắc chấp nhận, khóa trước.** Chỉ dùng C26 nếu Macro-F1 ngoài fold trên train cao hơn 03 lồng fold của C25. Mô hình triển khai theo đúng giao thức 03: chọn epoch trên fold 0 của train (học trên fold 1–4), rồi học lại trên 4.721 ảnh. File [locked_config.json](locked_config.json) được commit ở `b329e31` trước khi chấm validation.

| Train, ngoài fold camera (4.721 ảnh) | Đúng | Accuracy | Macro-F1 | CE |
|---|---:|---:|---:|---:|
| 03 lồng fold (C25) | 4.528 | 95,91% | 95,90% | 0,1211 |
| **C26** | **4.533** | **96,02%** | **96,00%** | **0,1209** |
| C26, chỉ khung lân cận, không gộp chuỗi | 4.533 | 96,02% | 96,00% | 0,1219 |

Mức tăng trên train cũng nhỏ, chỉ 5 ảnh. C26 vẫn đạt quy tắc nên được chấp nhận. Mô hình triển khai chọn **epoch 1**, giống 03.

## 2. Validation, 600 ảnh

| Mô hình | Đúng / 600 | Accuracy | Macro-F1 | CE ↓ | 175 ảnh có chuỗi | 520 ảnh có khung lân cận |
|---|---:|---:|---:|---:|---:|---:|
| 03 (MCA có chuỗi) | 582 | 97,00% | 96,9966% | **0,14663** | 172 | 507 |
| **C26 (chuỗi + khung lân cận)** | **583** | **97,17%** | **97,1632%** | 0,14682 | 172 | **508** |
| C26, chỉ khung lân cận | 583 | 97,17% | 97,1632% | 0,14704 | 172 | 508 |
| C26, chỉ chuỗi, không token lân cận | 582 | 97,00% | 96,9966% | 0,14684 | 172 | 507 |
| C26, không ngữ cảnh | 582 | 97,00% | 96,9966% | 0,14707 | 172 | 507 |

- Ảnh được sửa là `cc07cf66-8c29-11eb-8179-000d3a74c7de`, nhãn mang lớn. 03 nhận thành nai, C26 nhận đúng. Ảnh này không có ảnh khác cùng chuỗi trong manifest, nên chính khung lân cận đã sửa lỗi.
- **Từng loài.** Mang lớn tăng từ 72 lên 73/75. Bảy loài còn lại không đổi: thỏ vằn 75, nai 71, sơn dương 74, cầy vòi hương 74, cầy vòi mốc 69, gà lôi trắng 75, lợn rừng 72.
- **Bootstrap ghép cặp theo 102 địa điểm** (4.000 lần, seed 43), C26 so với 03: ΔAccuracy nằm trong [0,00; +0,52] điểm %, ΔMacro-F1 trong [0,00; +0,58] điểm %, ΔCE trong [−0,0008; +0,0015].

## 3. Chênh train–validation của checkpoint triển khai

Chạy ở chế độ eval, cùng tiền xử lý và cùng quy tắc như trên validation.

| Mô hình | Train: đúng / 4.721 | Train Acc / F1 / CE | Chênh Acc | Chênh F1 | Chênh CE | Đạt ≤1 điểm % / ≤0,10 |
|---|---:|---|---:|---:|---:|:--:|
| 03 | 4.552 | 96,42% / 96,42% / 0,116 | −0,58 | −0,58 | 0,031 | đạt |
| **C26** | 4.549 | 96,36% / 96,35% / 0,116 | **−0,81** | **−0,81** | **0,031** | **đạt** |

![Log chọn epoch](c26_epoch_histories.png)

## 4. Chi phí và điều kiện triển khai

- C26 chỉ dùng **1 bộ mã hóa** (SpeciesNet) và khối MCA, giống 03. Mỗi vùng có khung lân cận phải mã hóa thêm một crop. Khi mô hình đã nạp sẵn trên RTX 4060, SpeciesNet mất khoảng 26,7 ms cho mỗi crop, nên chi phí khoảng 1,9 lần so với 03 nếu mọi vùng đều có khung lân cận. Khối MCA mất khoảng 0,4 ms cho mỗi vùng.
- Khi triển khai cần khung hình liền kề cùng camera trong vòng 10 giây. Nếu không có khung lân cận, C26 chỉ dùng chuỗi, với trọng số của chính C26. Trên validation, biến thể này cho cùng nhãn top-1 với 03.
- So với C25 (4 bộ mã hóa, 582 ảnh), C26 rẻ hơn nhiều và đúng nhiều hơn 1 ảnh.

## 5. Thành phần, file và lệnh chạy

- **Kế thừa từ Google, cố định.** Encoder EfficientNetV2-M và lát 8 lớp của lớp phân loại SpeciesNet v4.0.3a. SHA như ở C25.
- **Nhóm học trên SWG.** Khối MCA mới `outputs/c26/model/c26_adapter.pt`, SHA-256 `25f54e3b…d33b`. Kiến trúc giống 03, epoch 1, học với token khung lân cận. Dữ liệu khung lân cận do nhóm chuẩn bị ở C24.
- File trong thư mục này: [metrics.json](metrics.json), [scores.npz](scores.npz) (điểm từng vùng trên train và validation, mọi biến thể; SHA `dfa17f78…d65c`), [oof_scores.npz](oof_scores.npz) (điểm ngoài fold; SHA `5388c4df…cb65`), [validation_predictions.csv](validation_predictions.csv), [oof.json](oof.json) và [deploy.json](deploy.json) (log chọn epoch).

Chạy từ thư mục gốc dự án. Bước `oof` mất khoảng 10 phút để trích crop lân cận và khoảng 5 phút để huấn luyện. Đặc trưng vùng chuẩn được dùng lại từ C25. Chạy lại cùng lệnh để tiếp tục từ các file `*_last.pt`.

```powershell
$env:PYTHONPATH = "$PWD\scripts;$PWD\outputs\speciesnet_colab_deps"
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py oof --root .
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py lock --root .
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py deploy --root .
```

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py evaluate --root .
```

## 6. Nên hiểu kết quả thế nào

- C26 là mô hình đầu tiên vượt 03 trên validation theo tiêu chí đã định, với chi phí chỉ hơn 03 một chút. Tuy nhiên, mức tăng là 1 ảnh trên validation và 5 ảnh trên train ngoài fold. Cả hai nằm trong mức dao động thống kê.
- Nếu nhóm quyết định chấm test, nên chọn **trước** một mô hình chính (03 hoặc C26), ghi lại quyết định đó rồi mới mở test một lần. Chấm cả hai và chọn mô hình thắng sẽ làm mất ý nghĩa của test.
- Chưa có CLI một ảnh cho C26, vì CLI cần nhận thêm đường dẫn khung lân cận. Có thể bổ sung theo mẫu `predict_c25.py` cùng tùy chọn `--peer` của `predict_c24.py`.
