# C22 · Vì sao C21 kém đi và ảnh train bổ sung có giúp không?

Ở C21, nhánh giờ chụp và box chọn epoch 3. Accuracy nội bộ khi giữ riêng camera cho nhánh mới là 93,68%, trong khi accuracy validation là 89,50%. Trên cùng 600 ảnh, nhánh này sửa đúng 8 ảnh của C16 và làm sai thêm 12 ảnh. Các fold của C21 chỉ huấn luyện lại phần hiệu chỉnh. Điểm C16 đầu vào cho các fold đã được tính bằng các chuyên gia từng học từ tập train. Điểm nội bộ đó vì vậy không đo được khả năng tổng quát hóa của toàn bộ mô hình đến camera mới.

Đã tải 384 ảnh có box công bố trong SWG, lấy một ảnh cho mỗi chuỗi ở địa điểm train. Giữ 319 ảnh (167 mang lớn và 152 nai) ở 154 địa điểm. Bộ lọc loại 65 ảnh trùng hoặc gần trùng toàn khung và 0 crop trùng hoặc gần trùng. Nhãn là nhãn nguồn của SWG, không phải xác nhận của chuyên gia cho từng crop. Tập cũ và validation giữ nguyên.

## Kết quả trên cùng 600 ảnh validation

| Bộ phân loại | Suy luận | Đúng / 600 | Accuracy | Macro-F1 | CE | Gap acc / F1 (điểm %) / CE, trên 4.402 ảnh train cũ | Gap acc / F1 (điểm %) / CE, trên toàn bộ train mở rộng | Epoch đạt đủ, cũ / mở rộng |
|---|---|---:|---:|---:|---:|---|---|---:|
| C16 | Từng ảnh | 541 | 90,17% | 90,06% | 0,3369 | 2,50 / 2,66 / 0,0851 | 1,95 / 2,15 / 0,0747 | — |
| C16 | Có chuỗi | 547 | 91,17% | 91,04% | 0,3252 | 2,06 / 2,25 / 0,0811 | 1,48 / 1,73 / 0,0702 | — |
| C13 | Từng ảnh | 537 | 89,50% | 89,37% | 0,3915 | 1,71 / 1,90 / 0,0872 | 1,01 / 1,26 / 0,0723 | — |
| C13 | Có chuỗi | 542 | 90,33% | 90,24% | 0,3810 | 1,67 / 1,87 / 0,0857 | 0,92 / 1,21 / 0,0701 | — |
| C22 chỉ học cặp loài từ ảnh cũ | Từng ảnh | 544 | 90,67% | 90,60% | 0,3292 | 2,47 / 2,56 / 0,0889 | 2,05 / 2,08 / 0,0795 | 0/40 · 0/40 |
| C22 chỉ học cặp loài từ ảnh cũ | Có chuỗi | 549 | 91,50% | 91,40% | 0,3175 | 2,18 / 2,31 / 0,0848 | 1,72 / 1,81 / 0,0749 | 0/40 · 0/40 |
| C22 học từ ảnh cũ + mới | Từng ảnh | 543 | 90,50% | 90,41% | 0,3302 | 2,59 / 2,70 / 0,0884 | 2,36 / 2,38 / 0,0814 | 0/40 · 0/40 |
| C22 học từ ảnh cũ + mới | Có chuỗi | 548 | 91,33% | 91,22% | 0,3185 | 2,31 / 2,45 / 0,0843 | 2,04 / 2,11 / 0,0768 | 0/40 · 0/40 |
| C22 chỉ học cặp loài từ ảnh mới | Từng ảnh | 539 | 89,83% | 89,68% | 0,3412 | 2,37 / 2,61 / 0,0852 | 2,27 / 2,49 / 0,0811 | 0/40 · 0/40 |
| C22 chỉ học cặp loài từ ảnh mới | Có chuỗi | 545 | 90,83% | 90,67% | 0,3295 | 1,99 / 2,24 / 0,0813 | 1,84 / 2,11 / 0,0766 | 0/40 · 0/40 |
| C13 + cùng bộ học từ ảnh cũ và mới | Từng ảnh | 537 | 89,50% | 89,36% | 0,3829 | 2,16 / 2,33 / 0,0914 | 1,86 / 1,92 / 0,0822 | 0/40 · 0/40 |
| C13 + cùng bộ học từ ảnh cũ và mới | Có chuỗi | 539 | 89,83% | 89,69% | 0,3729 | 2,58 / 2,79 / 0,0900 | 2,22 / 2,36 / 0,0803 | 0/40 · 0/40 |

## Ảnh đổi nhãn dự đoán

| Cấu hình | Suy luận | Mốc sai → đúng | Mốc đúng → sai | Mang lớn → nai | Nai → mang lớn | Khoảng 95% Δ accuracy so với mốc (điểm %) |
|---|---|---:|---:|---:|---:|---|
| C13 | Từng ảnh | — | — | 6 | 3 | — |
| C13 | Có chuỗi | — | — | 6 | 1 | — |
| C16 | Từng ảnh | — | — | 11 | 3 | — |
| C16 | Có chuỗi | — | — | 11 | 2 | — |
| C22 chỉ học cặp loài từ ảnh cũ | Từng ảnh | 4 | 1 | 8 | 2 | [-0,18, 1,25] |
| C22 chỉ học cặp loài từ ảnh cũ | Có chuỗi | 3 | 1 | 8 | 2 | [-0,31, 0,97] |
| C22 học từ ảnh cũ + mới | Từng ảnh | 3 | 1 | 9 | 2 | [-0,31, 0,99] |
| C22 học từ ảnh cũ + mới | Có chuỗi | 2 | 1 | 9 | 2 | [-0,36, 0,69] |
| C22 chỉ học cặp loài từ ảnh mới | Từng ảnh | 2 | 4 | 12 | 3 | [-0,77, 0,00] |
| C22 chỉ học cặp loài từ ảnh mới | Có chuỗi | 2 | 4 | 12 | 2 | [-0,77, 0,00] |
| C13 + cùng bộ học từ ảnh cũ và mới | Từng ảnh | 5 | 5 | 7 | 2 | [-1,28, 1,32] |
| C13 + cùng bộ học từ ảnh cũ và mới | Có chuỗi | 3 | 6 | 8 | 2 | [-1,89, 0,82] |

Khoảng 95% lấy từ 4.000 lần bootstrap ghép cặp theo địa điểm. Mỗi cấu hình được so với mô hình gốc C16 hoặc C13 tương ứng, dùng cùng chế độ suy luận.

## C16 tổng quát hóa kém nhất ở loài nào?

Validation có 75 ảnh mỗi loài. Khi tính lại train với mỗi loài chiếm đúng 1/8 như validation, accuracy train là 92,97%; chênh lệch với validation khi đó là 2,81 điểm phần trăm. Đây là phép chẩn đoán riêng. Các số nghiệm thu ở bảng chính vẫn dùng đủ ảnh với trọng số theo ảnh.

| Loài | Train đúng / tổng | Val đúng / tổng | Recall train | Recall val | Train − val (điểm %) |
|---|---:|---:|---:|---:|---:|
| large_antlered_muntjac | 561/623 | 54/75 | 90,05% | 72,00% | 18,05 |
| annamite_striped_rabbit | 354/360 | 69/75 | 98,33% | 92,00% | 6,33 |
| sambar | 549/625 | 62/75 | 87,84% | 82,67% | 5,17 |
| masked_palm_civet | 483/537 | 66/75 | 89,94% | 88,00% | 1,94 |
| silver_pheasant | 552/570 | 73/75 | 96,84% | 97,33% | -0,49 |
| eurasian_wild_pig | 576/607 | 72/75 | 94,89% | 96,00% | -1,11 |
| chinese_serow | 475/514 | 72/75 | 92,41% | 96,00% | -3,59 |
| common_palm_civet | 529/566 | 73/75 | 93,46% | 97,33% | -3,87 |

Trước khi thêm dữ liệu, C16 gốc phân loại đúng 148/167 ảnh mang lớn và 122/152 ảnh nai trên các chuỗi bổ sung. Đây là phép đo tám lớp trên hai loài được lấy mẫu có chủ đích ở địa điểm train.

## Giao thức

- Mô hình chính là bộ phân biệt huấn luyện trên dữ liệu cũ và mới. Bộ đối chứng dùng cùng đặc trưng DINOv2 và BioCLIP, cùng cách huấn luyện nhưng chỉ có dữ liệu cũ. Thử thêm bộ chỉ học từ chuỗi mới. Mỗi bộ có năm bộ phân loại nhị phân. Toàn bộ tham số của từng bộ phân loại, kể cả tâm đặc trưng, được học riêng bằng bốn fold địa điểm. Chọn epoch bằng cross-entropy nhị phân cân bằng hai loài trên fold còn lại, trước khi chấm validation. Chọn epoch theo tiêu chí này cho từng lần chạy.
- Giữ nguyên C16 cho các crop có loài đứng đầu ngoài cặp mang lớn–nai. Với crop có một trong hai loài dẫn đầu, giữ nguyên tổng điểm của cặp; bộ phân biệt từ ảnh quyết định 65% tỉ lệ phân bổ giữa hai loài. Các điểm của sáu loài còn lại giữ nguyên. Với chế độ chuỗi, gộp thêm ảnh cùng chuỗi bằng quy tắc đã dùng cho C16.
- Tám lớp, 4402 ảnh train cũ, 4721 ảnh sau bổ sung, 600 ảnh validation. Các hàng đối chứng cũng được chấm trên danh sách mở rộng để so sánh. Đối chứng ảnh cũ không học từ ảnh mới. Cột tập cũ cho phép kiểm tra việc thay đổi thành phần tập train có tự làm nhỏ gap hay không.
- Ngưỡng từng epoch là chênh tuyệt đối accuracy ≤ 1 điểm phần trăm, macro-F1 ≤ 1 điểm phần trăm và CE ≤ 0,10. CE tính theo crop với trọng số đều theo ảnh; accuracy và macro-F1 tính theo ảnh. Chọn cặp loài dựa trên các lỗi đã biết ở validation nên đây là kết quả phát triển. Test giữ khóa; các phép đo dùng vùng con vật có sẵn.

![Đường học khi bổ sung ảnh mang lớn và nai](train_validation.png)

[Lịch sử đủ 40 epoch](metrics.json) · [Kiểm tra checkpoint và sai số](audit.json)

## Tái lập từ thư mục dự án

Môi trường của C14 dùng PyTorch, timm, OpenCLIP và gói ijson ghi trong requirements của dự án. Chạy lần lượt các lệnh dưới đây. Khâu tải kiểm tra lại tệp đã có và bộ trích đặc trưng tiếp tục từ các lô đã xác minh.

```powershell
$py = '.\outputs\c14_20261122\env\Scripts\python.exe'
& $py -X utf8 scripts/c22_training_images.py
& $py -X utf8 scripts/c22_features.py
& $py -X utf8 scripts/c22_deer.py
& $py -X utf8 scripts/report_c22.py
```
