# Đối chứng các mô hình nền tảng trên tám loài SWG

Mỗi hàng dùng cùng 600 ảnh validation, 680 vùng đánh dấu và 102 địa điểm. Cả hai chế độ chấm mỗi ảnh một lần. 175 ảnh có ít nhất một ảnh khác cùng chuỗi để gộp. Cột CI biểu thị khoảng bootstrap 95% cho chênh lệch macro-F1 của C23 trừ đối chứng trong chế độ chuỗi, tính bằng điểm phần trăm.

| Mô hình | Đúng từng ảnh | Acc % | F1 % | Đúng có chuỗi | Acc % | F1 % | CE có chuỗi | CI chênh F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BioCLIP 2 zero-shot | 383 | 63,83 | 64,60 | 392 | 65,33 | 65,89 | 1,1003 | 20,92 đến 31,37 |
| DINOv2-L/14 | 543 | 90,50 | 90,45 | 550 | 91,67 | 91,61 | 0,2798 | -1,57 đến 1,68 |
| BioCLIP 2 | 478 | 79,67 | 79,73 | 494 | 82,33 | 82,27 | 0,5496 | 6,25 đến 13,37 |
| SigLIP 2 B/16 | 422 | 70,33 | 70,45 | 433 | 72,17 | 72,24 | 0,7882 | 16,11 đến 24,06 |
| DINOv2 + BioCLIP 2 | 538 | 89,67 | 89,61 | 546 | 91,00 | 90,92 | 0,2916 | -1,01 đến 2,46 |
| C23 | 544 | 90,67 | 90,62 | 550 | 91,67 | 91,60 | 0,3056 | — |

## Kết quả ở hai loài trọng tâm của nhánh C23

| Mô hình có chuỗi | Mang lớn đúng / 75 | Nai đúng / 75 | Sáu loài khác đúng / 450 |
|---|---:|---:|---:|
| C23 | 58 | 63 | 429 |
| BioCLIP 2 zero-shot | 54 | 34 | 304 |
| DINOv2-L/14 | 60 | 64 | 426 |
| BioCLIP 2 | 49 | 56 | 389 |
| SigLIP 2 B/16 | 43 | 47 | 343 |
| DINOv2 + BioCLIP 2 | 58 | 63 | 425 |

## Cách thực hiện

Ba bộ mã hóa DINOv2-L/14, BioCLIP 2 và SigLIP 2 B/16 đều đóng băng trọng số. Mỗi bộ dùng một đầu hồi quy logistic tám lớp học trên cùng 4.721 ảnh train. Đối chứng thứ tư nối đặc trưng đã chuẩn hóa của DINOv2 và BioCLIP 2 rồi học cùng loại đầu phân loại. Chọn hệ số C trong {1, 10, 100} theo macro-F1 từng ảnh trên dự đoán ngoài fold của năm nhóm camera train. Khi hòa, chọn C nhỏ hơn. Sau đó học lại trên toàn bộ train. Mỗi ảnh có tổng trọng số huấn luyện bằng một.

BioCLIP 2 zero-shot dùng tên và từ đồng nghĩa của tám loài trong hai mẫu câu tiếng Anh đã lưu, cùng hệ số logit của checkpoint. Cấu hình này dùng 0 nhãn ảnh SWG để học đầu phân loại. Các bộ mã hóa dùng tiền xử lý theo cấu hình đã lưu. BioCLIP 2 có thêm vùng ngữ cảnh quanh box, DINOv2 kết hợp CLS và đặc trưng patch, SigLIP 2 lấy trung bình đặc trưng crop và bản lật ngang. Cùng cách tính điểm theo ảnh và quy tắc gộp chuỗi áp dụng cho mọi hàng. Kết quả phản ánh cấu hình cụ thể và tập validation đã dùng nhiều vòng phát triển.

Khoảng 95% lấy từ 4.000 lần lấy mẫu lại 102 địa điểm, giữ cặp dự đoán trên từng ảnh. Các khoảng theo từng cặp chưa hiệu chỉnh cho nhiều phép so sánh. Điểm số thuộc bài toán phân loại khi đã có vùng chuẩn. Tập test của C23 vẫn đóng.

## Đóng góp của nhóm

Khi chấm từng ảnh, C16 nhận sai 34 ảnh mang lớn hoặc nai. Trong 20 ảnh, mọi vùng cắt đều xếp loài khác đứng đầu, khiến C22 bỏ qua cả ảnh. Nhóm bổ sung bộ ước lượng tổng điểm của nhóm mang lớn–nai trước khi chia điểm giữa hai loài. Trên cùng 4.721 ảnh train và cùng cách gộp chuỗi, C23 sửa đúng ba ảnh thuộc cặp loài, làm sai thêm một ảnh thuộc loài khác so với C22. Mức tăng ròng hai ảnh có khoảng bootstrap 95% cho chênh accuracy từ −0,37 đến +1,23 điểm phần trăm. Đây là bằng chứng phát triển trên SWG.

Mao và cộng sự dùng chính SWG để nghiên cứu phát hiện động vật. Số đo cho nhiệm vụ tìm và nhận diện đối tượng trong toàn ảnh có giao thức khác với phân loại trên vùng chuẩn của nhóm. [Mao và cộng sự, 2024](https://doi.org/10.3390/ani14081152)

Việc đánh giá chuyển địa điểm và tận dụng ảnh trong một chuỗi đã có tiền lệ. Đóng góp ở đây là thiết kế nhánh sửa lỗi cho cặp loài cụ thể và định lượng cả lợi ích lẫn lỗi phát sinh ở nhóm loài khác. [Beery và cộng sự](https://arxiv.org/abs/1807.04975) · [Dussert và cộng sự](https://doi.org/10.1111/2041-210X.70260)

Các mô hình tham chiếu và dữ liệu thực nghiệm. [DINOv2](https://arxiv.org/abs/2304.07193) · [BioCLIP 2](https://arxiv.org/abs/2505.23883) · [SigLIP 2](https://arxiv.org/abs/2502.14786) · [Số liệu và khoảng bootstrap](benchmark_verified.json) · [Kết quả các mốc C16–C23](KET_QUA.md)
