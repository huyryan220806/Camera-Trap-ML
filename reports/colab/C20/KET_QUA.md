# C16 và nhánh bổ sung từ ảnh

Đánh giá trên 4.402 ảnh train và 600 ảnh validation tại 102 địa điểm validation. Cả hai tập dùng cùng cách tính điểm. Accuracy và macro-F1 tính theo ảnh. Cross-entropy (CE) tính theo crop rồi lấy trung bình với trọng số đều cho từng ảnh.

| Cấu hình | Đúng / 600 | CE val | Accuracy val | Macro-F1 val | Chênh CE | Chênh acc (điểm %) | Chênh F1 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| C16 seed 43 | 541 | 0,3369 | 90,17% | 90,06% | 0,0851 | 2,50 | 2,66 |
| C16 trung bình ba seed | 540 | 0,3485 | 90,00% | 89,87% | 0,0782 | 2,64 | 2,82 |
| C20 từng ảnh | 540 | 0,3517 | 90,00% | 89,91% | 0,0902 | 2,75 | 2,89 |
| C20 có chuỗi | 540 | 0,3457 | 90,00% | 89,91% | 0,0884 | 2,75 | 2,89 |

## Ba cách kết hợp

- C16 seed 43 có hệ số 12,48% cho nhánh BioCLIP so khớp ảnh với tên loài. Đây là một hệ số nội bộ của phép kết hợp. C19 từng thử trộn thêm 90% điểm ảnh–tên loài bên ngoài C16 và chỉ đúng 422/600 ảnh. [Bảng C19](../C19/DANH_DOI.md)
- C16 ba seed lấy trung bình điểm từng crop từ ba checkpoint có sẵn (43, 44, 45), mỗi checkpoint góp 1/3. Đây là một lần suy luận tổ hợp.
- C20 giữ nguyên 90% điểm C16 seed 43. Trên ảnh đơn, 10% còn lại do bộ phân loại học từ đặc trưng hình ảnh SigLIP cung cấp. Khi có chuỗi, biến thể thứ hai chia đều 10% cho SigLIP và điểm C16 trung bình của các ảnh khác cùng chuỗi, cùng camera. 175/600 ảnh validation có ngữ cảnh này.

Nhánh SigLIP gồm năm bộ phân loại tuyến tính huấn luyện 40 epoch, mỗi bộ giữ riêng một fold địa điểm trong train. Chọn epoch 40 bằng CE nhỏ nhất của các dự đoán SigLIP ngoài fold. Khi chấm train và validation, dùng cùng năm bộ phân loại. Trong các vòng trước, nhóm đã sử dụng validation để chọn checkpoint C16. Các kết quả ở đây là điểm validation phát triển. Tập test vẫn khóa.

## Thay đổi trên từng ảnh

| So với C16 seed 43 | Sửa đúng | Sai thêm | Khoảng 95% cho thay đổi accuracy (điểm %) |
|---|---:|---:|---:|
| C16 ba seed | 0 | 1 | [-0,53, 0,00] |
| C20 từng ảnh | 1 | 2 | [-0,78, 0,36] |
| C20 có chuỗi | 1 | 2 | [-0,78, 0,36] |

Khoảng 95% tính bằng bootstrap ghép cặp 4.000 lần theo địa điểm.

## Ảnh còn nhầm của C16 seed 43

| Loài thật | Nhận nhầm thành | Ảnh | Địa điểm |
|---|---|---:|---:|
| large_antlered_muntjac | sambar | 11 | 7 |
| masked_palm_civet | common_palm_civet | 8 | 6 |

Ở mức accuracy train 92,66%, cần ít nhất 550/600 ảnh validation đúng để chênh lệch ≤ 1 điểm phần trăm, tức thêm ròng 9 ảnh. Macro-F1 còn phụ thuộc vào loài nào được sửa đúng. Lượt thử kế tiếp nên rà crop và nhãn ở các cặp trên trong train, ưu tiên ảnh từ địa điểm train khác nhau và giữ nguyên các tập đã chia.

## Khoảng cách train và validation

Ngưỡng tuyệt đối cho CE là 0,10. Accuracy và macro-F1 có cùng ngưỡng 1 điểm phần trăm. C20 từng ảnh đạt cả ba ngưỡng ở 0/40 epoch, C20 có chuỗi đạt 0/40 epoch. C16 ba seed chỉ có một điểm đánh giá tại tổ hợp checkpoint.

![Train và validation theo epoch của nhánh SigLIP; chấm tròn là checkpoint đã chọn](train_validation.png)

[Số đo từng epoch](result.json) · [Số đo tổ hợp C16](ensemble.json)

Chạy lại từ thư mục dự án bằng môi trường Python đã dùng cho C16, lần lượt chạy `python scripts/c20_visual_residual.py` và `python scripts/report_c20.py`.
