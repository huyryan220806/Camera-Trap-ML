# Kiểm tra chênh lệch train và validation

Một epoch đạt khi chênh cross-entropy ≤ 0,10 và hai chênh lệch accuracy, macro-F1 đều ≤ 1 điểm phần trăm. Các giá trị là độ chênh tuyệt đối của hai tập tại cùng epoch. Dùng seed 43 làm kết quả chính. Từng ảnh là chế độ chính, ghép ảnh cùng chuỗi là một thử nghiệm có thêm ngữ cảnh.

| Phương án | Seed | Epoch | CE val | Acc val | F1 val | Chênh CE / acc / F1 | Đạt từng ngưỡng trên 40 epoch¹ | Đạt cả ba |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C19 từng ảnh | 43 | 40 | 0,3333 | 89,00% | 88,81% | 0,0855 / 3,03 / 3,13 | 40 / 0 / 0 | 0/40 |
| C19 từng ảnh | 44 | 38 | 0,3325 | 89,17% | 88,98% | 0,0853 / 2,66 / 2,77 | 40 / 0 / 0 | 0/40 |
| C19 từng ảnh | 45 | 39 | 0,3338 | 89,50% | 89,39% | 0,0900 / 2,46 / 2,55 | 40 / 0 / 0 | 0/40 |
| C19 có ảnh cùng chuỗi | 43 | 40 | 0,3235 | 89,50% | 89,30% | 0,0840 / 3,19 / 3,35 | 40 / 0 / 0 | 0/40 |
| C19 có ảnh cùng chuỗi | 44 | 38 | 0,3222 | 90,33% | 90,14% | 0,0837 / 2,17 / 2,35 | 40 / 0 / 0 | 0/40 |
| C19 có ảnh cùng chuỗi | 45 | 39 | 0,3237 | 90,33% | 90,23% | 0,0880 / 2,19 / 2,32 | 40 / 0 / 0 | 0/40 |
| Tên khoa học, ưu tiên điểm | 43 | 40 | 0,3862 | 89,33% | 89,21% | 0,1208 / 1,97 / 2,17 | 0 / 0 / 0 | 0/40 |
| Tên khoa học, ưu tiên điểm | 44 | 40 | 0,3862 | 89,33% | 89,21% | 0,1208 / 1,97 / 2,17 | 0 / 0 / 0 | 0/40 |
| Tên khoa học, ưu tiên điểm | 45 | 40 | 0,3862 | 89,33% | 89,21% | 0,1208 / 1,97 / 2,17 | 0 / 0 / 0 | 0/40 |
| Tên khoa học, ưu tiên chênh lệch | 43 | 1 | 0,3981 | 88,50% | 88,34% | 0,0856 / 1,87 / 2,12 | 11 / 0 / 0 | 0/40 |
| Tên khoa học, ưu tiên chênh lệch | 44 | 40 | 0,3846 | 89,00% | 88,90% | 0,1142 / 2,03 / 2,23 | 0 / 0 / 0 | 0/40 |
| Tên khoa học, ưu tiên chênh lệch | 45 | 40 | 0,4331 | 87,00% | 86,82% | 0,0918 / 2,32 / 2,64 | 40 / 0 / 0 | 0/40 |

¹ Số epoch đạt theo thứ tự CE, accuracy, macro-F1. Mẫu số là 40 lần cập nhật. CSV còn có epoch 0, là thời điểm khởi tạo.

![Train, validation và các ngưỡng](train_validation_C19.png)

## Checkpoint C19 từng ảnh, seed 43

| Tập | Số ảnh | CE | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Train | 4402 | 0,2477 | 92,03% | 91,95% |
| Validation | 600 | 0,3333 | 89,00% | 88,81% |

Chênh CE cao nhất qua 40 epoch là 0,0857. Trong năm epoch cuối đạt đồng thời 0/5. So với C16, số ảnh sửa đúng là 5, số ảnh nhận sai thêm là 12.

Trên cùng 600 ảnh, C16 seed 43 đạt CE 0,3369, accuracy 90,17% và macro-F1 90,06%. C16 dùng 4.322 ảnh train. C16+ và C19 dùng cùng 4.402 ảnh train. Với C19, có 175 ảnh validation thuộc chuỗi có ít nhất hai ảnh và 425 ảnh còn lại đứng riêng. Ảnh cùng chuỗi chỉ được gộp trong phạm vi một tập, dùng chung mô hình và công thức cho train lẫn validation.

Các kết quả được đo trên bộ validation đã dùng nhiều vòng. [Lịch sử từng epoch](tung_epoch.csv) · [Thử 17 tỷ trọng và mức đánh đổi](DANH_DOI.md) · [Thiết kế thí nghiệm](PROTOCOL.md) · [Đối chiếu C16, C16+ và C18](../C18/KET_QUA.md)
