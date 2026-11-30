# Kiểm tra khoảng cách train và validation của C21

Cùng 4.402 ảnh train và 600 ảnh validation tại 102 địa điểm validation. Tính accuracy và macro-F1 trên ảnh. Tính CE theo crop với trọng số bằng nhau cho từng ảnh. Điều kiện tại một epoch là |accuracy train − val| ≤ 1 điểm phần trăm, |macro-F1 train − val| ≤ 1 điểm phần trăm và |CE train − val| ≤ 0,10. Kiểm tra toàn bộ 40 lần cập nhật và checkpoint được chọn. Epoch 0 là khởi tạo, được ghi riêng. Mốc chất lượng tham khảo là C16 seed 43 với 541/600 ảnh đúng và macro-F1 90,06%.

| Cấu hình | Epoch chọn | Đúng / 600 | CE val | Acc val | F1 val | Chênh CE | Chênh acc (điểm %) | Chênh F1 (điểm %) | Đạt cả ba / 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C16 gốc · từng ảnh | gốc | 541 | 0,3369 | 90,17% | 90,06% | 0,0851 | 2,50 | 2,66 | — |
| C13 gốc · thêm ảnh cùng chuỗi | gốc | 542 | 0,3810 | 90,33% | 90,24% | 0,0857 | 1,67 | 1,87 | — |
| C16 gốc · thêm ảnh cùng chuỗi | gốc | 547 | 0,3252 | 91,17% | 91,04% | 0,0811 | 2,06 | 2,25 | — |
| C13 + giờ và box | 1 | 529 | 0,3850 | 88,17% | 87,99% | 0,0863 | 3,61 | 3,84 | 0/40 |
| C13 + giờ, box và chuỗi | 1 | 538 | 0,3759 | 89,67% | 89,54% | 0,0856 | 2,79 | 3,00 | 0/40 |
| C16 + giờ và box | 3 | 537 | 0,3130 | 89,50% | 89,39% | 0,0878 | 4,53 | 4,65 | 0/40 |
| C16 + giờ, box và chuỗi | 3 | 542 | 0,3022 | 90,33% | 90,23% | 0,0840 | 4,06 | 4,20 | 0/40 |
| C13/C16 theo độ tin cậy, từng ảnh | 6 | 539 | 0,3374 | 89,83% | 89,76% | 0,0834 | 3,01 | 3,13 | 0/40 |
| C13/C16 theo độ tin cậy, có chuỗi | 6 | 543 | 0,3212 | 90,50% | 90,39% | 0,0801 | 2,91 | 3,08 | 0/40 |

**Chưa có cấu hình C21 đạt cả ba ngưỡng trong toàn bộ 40 epoch.**

| Cấu hình | Epoch đạt CE | Epoch đạt acc | Epoch đạt F1 | Đạt cả ba trong 5 epoch cuối |
|---|---:|---:|---:|---:|
| C13 + giờ và box | 40/40 | 0/40 | 0/40 | 0/5 |
| C13 + giờ, box và chuỗi | 40/40 | 0/40 | 0/40 | 0/5 |
| C16 + giờ và box | 40/40 | 0/40 | 0/40 | 0/5 |
| C16 + giờ, box và chuỗi | 40/40 | 0/40 | 0/40 | 0/5 |
| C13/C16 theo độ tin cậy, từng ảnh | 40/40 | 0/40 | 0/40 | 0/5 |
| C13/C16 theo độ tin cậy, có chuỗi | 40/40 | 0/40 | 0/40 | 0/5 |

![Đường học thực đo và khoảng chênh cho phép](train_validation.png)

## Cách đo và phạm vi áp dụng

- Thử nghiệm giờ và box dùng giờ chụp theo đồng hồ lưu trong SWG, tỉ lệ khung bao và diện tích tương đối. Từng biến thể dùng năm fold theo địa điểm trong train để chọn hệ số phạt và checkpoint. Các phép đo dùng box sẵn trong dữ liệu; độ chính xác toàn luồng với detector trên ảnh mới cần được đánh giá riêng.
- Có 964/4.402 ảnh train và 175/600 ảnh validation có ảnh khác cùng chuỗi trong tập đang chấm. Ở đối chứng, ảnh hiện tại góp một nửa và các ảnh còn lại góp một nửa. Ảnh đứng riêng dùng dự đoán của chính nó.
- Sau khi quan sát đối chứng, thử học cách kết hợp C13/C16 theo chênh lệch giữa hai điểm loài cao nhất và bằng chứng từ các ảnh khác cùng chuỗi. Các crop của ảnh hiện tại đều được loại khỏi phần bằng chứng của ảnh khác. Dùng dự đoán C16 từ các chuyên gia giữ riêng địa điểm đó để huấn luyện hệ số. C13 là checkpoint kế thừa. Khi đo train và validation, cả hai tập dùng cùng toàn bộ chuyên gia.
- Huấn luyện 40 lần cập nhật thực. Các nhánh C21 chọn checkpoint bên trong train. Validation đã được dùng để phát triển các đời mô hình trước và gợi ý thử nghiệm chuỗi. Tập test giữ khóa. Kết quả các cấu hình này chỉ mô tả validation phát triển.

[Đo theo epoch của nhánh giờ và box](result.json) · [Đo theo epoch của nhánh ảnh cùng chuỗi](burst.json) · [Kiểm tra từng ngưỡng](kiem_tra.json)
