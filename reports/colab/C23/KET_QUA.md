# C23 · Kiểm tra các ảnh mà bộ phân biệt mang lớn–nai bỏ qua

Trong 34 ảnh mang lớn hoặc nai mà C16 đoán sai khi xét từng ảnh, có 20 ảnh mà tất cả các crop đều có loài khác đứng đầu. Với các ảnh đó, C22 trả nguyên điểm C16. C23 thêm bộ phân loại nhị phân để ước lượng tổng điểm của nhóm mang lớn–nai trực tiếp từ hình ảnh. Nó kết hợp điểm nhóm với C16 theo trung bình log-odds, trọng số bằng nhau. Bộ phân biệt hai loài của C22 đã được khóa ở epoch 31, quyết định 65% cách chia điểm trong nhóm. Sáu loài khác giữ tỉ lệ điểm tương đối của C16.

| Mô hình | Chế độ | Đúng / 600 | Accuracy val | Macro-F1 val | CE val | Gap acc / F1 / CE (train cũ) | Gap acc / F1 / CE (train mở rộng) |
|---|---|---:|---:|---:|---:|---|---|
| C16 | Từng ảnh | 541 | 90,17% | 90,06% | 0,3369 | 2,50 / 2,66 / 0,0851 | 1,95 / 2,15 / 0,0747 |
| C22 · train cũ | Từng ảnh | 544 | 90,67% | 90,60% | 0,3292 | 2,47 / 2,56 / 0,0889 | 2,05 / 2,08 / 0,0795 |
| C22 · train mở rộng | Từng ảnh | 543 | 90,50% | 90,41% | 0,3302 | 2,59 / 2,70 / 0,0884 | 2,36 / 2,38 / 0,0814 |
| C23 · train mở rộng | Từng ảnh | 544 | 90,67% | 90,62% | 0,3184 | 2,63 / 2,68 / 0,0772 | 2,53 / 2,47 / 0,0752 |
| C16 | Có chuỗi | 547 | 91,17% | 91,04% | 0,3252 | 2,06 / 2,25 / 0,0811 | 1,48 / 1,73 / 0,0702 |
| C22 · train cũ | Có chuỗi | 549 | 91,50% | 91,40% | 0,3175 | 2,18 / 2,31 / 0,0848 | 1,72 / 1,81 / 0,0749 |
| C22 · train mở rộng | Có chuỗi | 548 | 91,33% | 91,22% | 0,3185 | 2,31 / 2,45 / 0,0843 | 2,04 / 2,11 / 0,0768 |
| C23 · train mở rộng | Có chuỗi | 550 | 91,67% | 91,60% | 0,3056 | 2,11 / 2,19 / 0,0723 | 1,98 / 1,98 / 0,0698 |

Gap là chênh lệch tuyệt đối. Accuracy và macro-F1 dùng điểm phần trăm. CE dùng đơn vị cross-entropy. Đối chiếu riêng 4.402 ảnh train ban đầu và 4.721 ảnh sau bổ sung để thấy ảnh hưởng của thành phần tập train.

## C23 sửa được những ảnh nào?

| So với C22 mở rộng | Sửa đúng / sai thêm trong hai loài | Sửa đúng / sai thêm ở sáu loài khác | Đúng trong 20 ảnh C22 từng bỏ qua¹ | Khoảng 95% Δ accuracy (điểm %) |
|---|---:|---:|---:|---|
| Từng ảnh | 3 / 0 | 0 / 2 | 2/20 | [-0,64, 1,11] |
| Có chuỗi | 3 / 0 | 0 / 1 | 2/20 | [-0,37, 1,23] |

¹ Xác định trước theo C16 chạy từng ảnh và quy tắc C22. Khi có ảnh cùng chuỗi, kết quả trên nhóm 20 ảnh có thể thay đổi do cả bước gộp chuỗi. Bootstrap ghép cặp 4.000 lần theo địa điểm.

## Nghiệm thu theo epoch

| Chế độ | Tập dùng để tính gap | Epoch đạt CE / acc / F1 | Đạt đồng thời cả ba | Năm epoch cuối |
|---|---|---:|---:|---:|
| Từng ảnh | Train cũ | 40 / 0 / 0 | 0/40 | 0/5 |
| Từng ảnh | Train mở rộng | 40 / 0 / 0 | 0/40 | 0/5 |
| Có chuỗi | Train cũ | 40 / 0 / 0 | 0/40 | 0/5 |
| Có chuỗi | Train mở rộng | 40 / 0 / 0 | 0/40 | 0/5 |

![Đường học C23](train_validation.png)

Mỗi ô hiển thị đủ 40 epoch, với trục Y tuyến tính bao quanh cả hai đường. Hai vạch chính liền nhau cách 0,02 đơn vị cross-entropy hoặc 0,5 điểm phần trăm. Mỗi ô có giới hạn riêng. Tại epoch 31, khi gộp chuỗi, khoảng cách train–validation là 0,0698 cho loss và 1,98 điểm phần trăm cho cả accuracy lẫn macro-F1.

Bộ phân loại nhóm học 40 epoch từ đặc trưng ảnh DINOv2 và BioCLIP. Chọn epoch 31 theo CE ngoài fold, tính trung bình đều cho tám loài. Tất cả ảnh ở cùng địa điểm nằm trong cùng fold. Dùng cùng cách suy luận cho train và validation. Ảnh đứng riêng được xử lý bằng chính nó. Khi có chuỗi, 175/600 ảnh validation có thêm khung hình để tổng hợp. Giả thuyết mở rộng nhánh được đặt sau khi xem lỗi trên validation phát triển. Tập test vẫn đóng.

[20 ảnh cần xem lại](anh_can_xem.png) · [Số liệu từng epoch](metrics.json) · [Đối chiếu C22](../C22/KET_QUA.md)

## Các khung hình có thể cung cấp thêm bằng chứng

Khi xem các crop còn sai, có trường hợp ảnh hồng ngoại cháy sáng, ảnh tối và con vật chỉ lộ một phần thân. Đã lập danh sách khung SWG công khai ở cùng camera, cùng chuỗi và cách thời điểm ảnh gốc tối đa 10 giây, mỗi ảnh gốc chọn khung gần nhất ngoài toàn bộ danh sách ảnh đã chấm. Dùng cùng quy tắc cho toàn bộ train và validation, chỉ đọc thời gian và mã ảnh.

Trong train có 3862/4721 ảnh đủ điều kiện, trong validation có 520/600. Riêng nhóm 20 ảnh C22 bỏ qua, C23 còn sai 18 ảnh khi chấm từng ảnh; 15 ảnh trong đó có khung lân cận phù hợp. Đây là kiểm kê metadata. Điểm C23 ở trên chỉ dùng các ảnh đã có trong tập chấm. Khả năng nhìn thấy con vật trong các khung mới và tác động lên accuracy cần đo bằng suy luận thực tế.
