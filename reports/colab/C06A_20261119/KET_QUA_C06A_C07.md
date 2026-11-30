# Kết quả C06A, C07P và C07TTA trên ảnh bẫy camera Trường Sơn

**19/11/2026.** Phương án có kết quả validation cao nhất là giữ trọng số C05A và lấy trung bình bốn lần dự đoán trên mỗi crop (C07TTA). Cấu hình này nhận đúng 527/600 ảnh, tăng 13 ảnh so với C06A người dùng gửi và 7 ảnh so với C05A một lượt. Mốc 88% tương ứng 528/600 ảnh.

| Phương án | Đúng / 600 | Accuracy | Macro-F1 | Cross-entropy ↓ |
|---|---:|---:|---:|---:|
| C06A, học một block cuối, epoch 17 | 514 | 85,67% | 85,59% | 0,43540 |
| C05A, học hai block cuối, epoch 12 | 520 | 86,67% | 86,57% | 0,42068 |
| C07P, học lại head CLS trên backbone C05A | 522 | 87,00% | 86,90% | 0,48068 |
| **C07TTA, C05A suy luận bốn lượt** | **527** | **87,83%** | **87,81%** | **0,40475** |

Validation dùng 600 ảnh thuộc 102 địa điểm, đủ tám lớp với 75 ảnh mỗi lớp. Mỗi phương án dùng cùng 680 crop từ box gán nhãn. Accuracy và macro-F1 tính theo ảnh sau khi gộp điểm của các crop. Loss là cross-entropy theo crop, mỗi ảnh có tổng trọng số bằng nhau.

## Kết quả huấn luyện

Audit ZIP C06A khớp SHA-256. Tính lại chỉ số từ logits cho kết quả khớp checkpoint tốt nhất. C06A đạt accuracy train 90,70% và validation 85,67%. Chênh lệch train–validation giảm xuống 5,03 điểm phần trăm, nhưng validation đúng ít hơn C05A sáu ảnh. Kết quả trên split này ủng hộ việc giữ backbone C05A.

C07P đóng băng backbone C05A và fit head bằng L-BFGS trên train. Thí nghiệm so đặc trưng CLS với CLS ghép trung bình patch, một cách biểu diễn được mô tả trong [model card DINOv3](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md). Sau pilot, nhóm so sáu cấu hình cuối trên cùng validation, với ba mức L2 là 0,01, 0,1 và 1. Cả sáu đạt tiêu chí dừng của bộ tối ưu. CLS với L2 bằng 0,1 cho macro-F1 cao nhất. So với C05A, head này sửa đúng 10 ảnh, làm sai thêm 8 ảnh. Loss tăng từ 0,42068 lên 0,48068. Biểu đồ trong gói bàn giao ghi các vòng lặp tối ưu thực tế của head này.

## Kết quả suy luận bốn lượt

Với mỗi crop, C07TTA chạy ảnh gốc và ảnh lật ngang ở hai kích thước 256 và 384 px. Bốn vector điểm softmax có trọng số bằng nhau. Khi một ảnh có nhiều crop cùng loài, quy trình tiếp tục lấy trung bình các vector theo ảnh.

| Đối chứng dùng cùng trọng số C05A | Ảnh đúng | Macro-F1 | Loss | Thời gian trên 680 crop |
|---|---:|---:|---:|---:|
| 256 px, ảnh gốc | 520 | 86,57% | 0,42068 | 25,52 giây |
| 256 px, ảnh gốc và lật | 520 | 86,58% | 0,40856 | 52,09 giây |
| 384 px, ảnh gốc | 518 | 86,38% | 0,44541 | 30,73 giây |
| Cả bốn lượt | 527 | 87,81% | 0,40475 | 112,84 giây |

Đo trên RTX 4060 Laptop 8 GB, FP32, batch 16. Thời gian gồm đọc và kiểm hash crop, biến đổi ảnh và suy luận từng lượt. Chi phí bốn lượt bằng khoảng 4,42 lần cấu hình gốc trong lần đo này. Độ trễ khi chạy detector và giao diện cần được đo riêng.

Bốn lượt sửa 14 ảnh trước đó sai và làm sai thêm 7 ảnh. Recall mang lớn tăng từ 54/75 lên 60/75. Ba lớp thỏ vằn, nai và common palm civet giảm một ảnh đúng mỗi lớp. [Biểu đồ số ảnh đúng theo loài](so_anh_dung_theo_loai.png)

Chênh accuracy so với C05A là +1,17 điểm phần trăm. Khi lấy mẫu lại theo cặp trên 102 địa điểm (20.000 lần, seed 43), khoảng percentile 95% của chênh lệch là −0,16 đến +2,53 điểm phần trăm. Khoảng này có chứa 0 và chưa tính tác động của việc thử nhiều phương án trên cùng validation. Có thể báo cáo mức tăng đã quan sát, còn hiệu quả ở địa điểm mới cần dữ liệu độc lập. Test lịch sử không tham gia lượt kiểm tra này.

## Tái lập và sử dụng

- **C07TTA.** Một tiến trình mới đã nạp checkpoint, đọc lại cả 680 crop cho mỗi lượt, tái tạo bốn bộ logits trên cùng máy với sai lệch tối đa bằng 0. Khi so baseline local với kết quả C05A từ Colab, toàn bộ 600 nhãn dự đoán khớp. Sai lệch logit tối đa giữa hai môi trường là 0,000335, vượt ngưỡng chặt 0,0001.
- **C07P.** Sau khi nạp lại checkpoint vào tiến trình mới với batch trích đặc trưng là 32, sai lệch logit tối đa là 5,33 × 10⁻¹⁵. Bộ kiểm tra gradient, trọng số theo ảnh, cache và tính độc lập của nhãn validation có sáu test đạt.
- **Notebook.** Hai notebook đã được kiểm phần mã nhúng, cài source, lấy checkpoint từ ZIP C05A và xuất ZIP có SHA trên máy cá nhân. Ô thử ảnh riêng của C07TTA cho đúng thứ tự top 3 trên một ảnh có hai crop. Các kết quả C07 trong báo cáo được đo trên máy cá nhân. Notebook có thể dùng để tái lập trên Colab.

Để dùng ngay, mở [hướng dẫn C07TTA](../../../docs/RUN_C07TTA_20261119.md). Để xem lại loss, accuracy và macro-F1 của lượt học head, mở [hướng dẫn C07P](../../../docs/TRAIN_COLAB_C07P_20261119.md).
