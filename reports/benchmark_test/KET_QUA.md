# Benchmark trên tập test 8 loài SWG: chấm một lần

**Ngày 30/11/2026.** Sáu mô hình của bảng benchmark được chấm **một lần** trên tập test đóng `comparison_v1`. Tập test gồm 600 ảnh, 680 vùng chuẩn, 98 địa điểm, mỗi loài 75 ảnh. Tập này không trùng địa điểm, chuỗi, ảnh hay vùng nào với train và validation. Giao thức chấm được khóa và đẩy lên GitHub ở commit `9ac11c7` trước khi bất kỳ mô hình nào chạy trên ảnh test ([PROTOCOL.json](PROTOCOL.json)). Từ đây không đổi mô hình, trọng số hay ngưỡng nào dựa trên kết quả này.

## Kết quả

| Mô hình | Đúng / 600 | Accuracy | Macro-F1 | CE ↓ | 199 ảnh có chuỗi | 502 ảnh có khung lân cận |
|---|---:|---:|---:|---:|---:|---:|
| 01 · SpeciesNet gốc, 8 lớp, gộp chuỗi | 569 | 94,83% | 94,87% | 0,1916 | 195 | 474 |
| 02 · SpeciesNet tinh chỉnh, gộp chuỗi | 568 | 94,67% | 94,70% | 0,2642 | **199** | 475 |
| 03 · SpeciesNet + MCA | 579 | 96,50% | 96,50% | **0,1203** | 196 | 482 |
| C24 · mô hình nhóm, gộp chuỗi | 563 | 93,83% | 93,85% | 0,2284 | **199** | 468 |
| **C25 · 0,25 lõi C24 + 0,75 · 03** | **581** | **96,83%** | **96,83%** | 0,1296 | 196 | **484** |
| C26 · 03 + token khung lân cận | 579 | 96,50% | 96,50% | 0,1205 | 196 | 482 |

**Đối chiếu với validation.** Trên validation, các mô hình đúng lần lượt: 01 là 562, 02 là 576, 03 là 582, C24 là 560, C25 là 582, C26 là 583.

| So sánh (trước − sau) | Sửa đúng | Sai thêm | ΔMacro-F1, KTC 95% (điểm %) | ΔCE, KTC 95% |
|---|---:|---:|---:|---:|
| C26 so với 03 | 0 | 0 | [0,00; 0,00] | [−0,001; +0,001] |
| C25 so với 03 | 2 | 0 | [−0,03; +0,88] | [−0,005; +0,020] |
| C24 so với 03 | 7 | 23 | [−5,18; −0,82] | [+0,064; +0,151] |
| 03 so với 02 | 18 | 7 | [+0,38; +4,26] | [−0,216; −0,089] |
| 02 so với 01 | 14 | 15 | [−2,88; +1,77] | [−0,009; +0,162] |
| C26 so với C24 | 23 | 7 | [+0,82; +5,18] | [−0,150; −0,064] |
| C24 so với 01 | 13 | 19 | [−3,44; +0,92] | [−0,025; +0,091] |

Khoảng tin cậy dùng bootstrap ghép cặp theo 98 địa điểm test, 4.000 lần, seed 43. Các so sánh được ghi trước trong giao thức và chưa hiệu chỉnh cho việc so sánh nhiều lần.

## Đọc kết quả

- **Kết luận chắc chắn nhất là 03 tốt hơn C24 và 02.** Với C24, 03 sửa 23 ảnh và chỉ sai thêm 7. Với 02, 03 sửa 18 và sai thêm 7. Cả hai khoảng tin cậy đều nằm hoàn toàn trên 0. Cả hai kết luận này lặp lại đúng như trên validation.
- **C26 không mang lại lợi ích trên test.** C26 và 03 cho cùng nhãn trên cả 600 ảnh test. Ảnh mang lớn mà C26 sửa được trên validation nhiều khả năng là may mắn: mức tăng 1 ảnh đó nằm trong mức dao động thống kê, đúng như báo cáo C26 đã cảnh báo.
- **C25 đứng đầu test.** C25 đúng 581 so với 579 của 03, sửa 2 ảnh, không sai thêm ảnh nào: một ảnh nai và một ảnh sơn dương, cả hai đều được C24 nhận đúng. Tuy nhiên, khoảng tin cậy của ΔMacro-F1 là [−0,03; +0,88] điểm %, vẫn chạm 0. Trên validation, C25 lại hòa 03. Vì vậy chỉ nên ghi nhận là mức tăng quan sát được, chưa phải bằng chứng chắc chắn. CE của C25 cũng kém 03 một chút (0,130 so với 0,120).
- **02 không hơn 01 trên test** (568 so với 569), dù trên validation 02 hơn 01 tới 14 ảnh. Tinh chỉnh backbone có vẻ đã khớp quá mức với các camera của validation. Trong khi đó, giữ backbone cố định và chỉ học khối MCA (03) cho kết quả ổn định trên cả hai tập.
- **C24 là mô hình yếu nhất trên test**, xếp sau cả SpeciesNet gốc 6 ảnh (khoảng tin cậy còn chạm 0). Mô hình nhiều encoder do nhóm tự thiết kế chưa vượt được mô hình chuyên cho ảnh bẫy camera.
- **Macro-F1 98% còn xa.** Mô hình tốt nhất trên test đạt 96,83%, tương đương 19 ảnh sai.

## Độ tin cậy của phép chấm

- **Tái lập trên validation từ pixel.** Trước khi mở test, toàn bộ pipeline được chạy lại từ ảnh gốc trên validation. Sáu mô hình tái lập đúng số ảnh đúng: 562, 576, 582, 560, 582, 583 ([validation_replay.json](validation_replay.json)). Có 1 ảnh của C24 đổi nhãn giữa hai nhãn đều sai, do điểm gần như hòa (0,3146 so với 0,3147) và nhiễu fp16; chênh xác suất vùng tối đa là 0,003. Vùng cắt ra trùng từng pixel với kit validation (680/680).
- **Khung lân cận cho test.** Dùng đúng quy tắc của C23/C24: khung gần nhất cùng chuỗi trong vòng 10 giây, không phải ảnh được chấm, không đọc nhãn, box chiếu lại và nới rộng 25%. Có 502/600 ảnh có khung lân cận. 431 khung được tải từ kho công khai LILA và đều qua kiểm tra MD5.
- **Tập test đã bị lộ một phần.** Tập này từng được mở ở tuần 4 để chấm B2 (ResNet18), và lỗi khi đó đã được phân tích. Tập này không được dùng để xây dựng hay chọn bất kỳ mô hình nào ở đây. Sau lần chấm này, test **không còn độc lập** cho các thử nghiệm mới.
- Các số đo áp dụng cho bài phân loại khi đã biết vùng con vật (box chuẩn), chưa phải đánh giá đầu–cuối có detector.

## File và lệnh chạy

[test_metrics.json](test_metrics.json) (số liệu, từng loài, ma trận nhầm lẫn, bootstrap) · [test_predictions.csv](test_predictions.csv) (dự đoán từng ảnh của 6 mô hình) · [test_scores.npz](test_scores.npz) (điểm từng vùng) · [PROTOCOL.json](PROTOCOL.json) · [validation_replay.json](validation_replay.json).

Bước `score` từ chối chạy lại khi đã có kết quả. Các lệnh dưới đây ghi lại cách đã chạy, chạy từ thư mục gốc dự án:

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py prepare --split val --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py features --split val --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py check --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py prepare --split test --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py lock --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py features --split test --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/benchmark_test.py score --root .
```
