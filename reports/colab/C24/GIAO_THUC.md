# C24 · Thí nghiệm trên tám loài SWG

Ngày 27/11/2026, trước khi chấm C24. Mục tiêu chính là macro-F1 theo ảnh ở chế độ có chuỗi. Báo thêm accuracy, cross-entropy, độ chênh train–validation, kết quả từng ảnh, số ảnh đúng của mang lớn và nai. Đối chứng mạnh nhất trước thí nghiệm đạt 550/600 ảnh đúng. Tập test để dành đến khi khóa phương pháp.

1. Giữ nguyên 4.721 ảnh train, 600 ảnh validation, nhãn tám lớp, vùng chuẩn, nhóm camera và quy tắc gộp chuỗi của C23. Đo BioCLIP 2.5 Huge và DINOv3 riêng bằng phân loại tuyến tính. Dùng đúng năm fold theo địa điểm của C22.
2. Huấn luyện bộ phân loại tám lớp dùng độ tương đồng phi tuyến giữa các crop train. Thử đặc trưng DINOv2 riêng và kết hợp BioCLIP 2. Khi có BioCLIP 2.5, bổ sung tín hiệu đó. Chọn cấu hình và nhiệt độ từ dự đoán ngoài fold trên train. Ghi cấu hình trước khi chấm validation. C24 kết hợp các bộ phân loại theo dự đoán ngoài fold rồi bổ sung 25% điểm C23 đã khóa. Công bố cả phiên bản bỏ nhánh C23.
3. Thực hiện đối chứng dùng thêm một khung hình lân cận trong vòng 10 giây. Khung bổ sung dùng cùng camera và chuỗi, không đọc tên loài. Ghi rõ đầu vào của từng đối chứng. Kết luận so sánh chính dùng chế độ có cùng lượng thông tin.
4. Lưu trọng số, thứ tự crop, dự đoán và khoảng bootstrap ghép cặp theo địa điểm. Công bố cả trường hợp chưa vượt đối chứng. Một kết quả trên validation phát triển cần kiểm tra lại trên test sau khi khóa mô hình.

## Thử nghiệm bổ sung sau khi chấm bản đầu

Bản đầu đúng 556/600 ảnh có gộp chuỗi nhưng đạt 4.720/4.721 trên train. Bản chính dùng BioCLIP 2.5 vẫn theo giao thức trên. Thử thêm một cấu hình độc lập để giảm mức ghi nhớ. Chia mỗi fold train thành 1, 2, 4 hoặc 8 nhóm địa điểm, học một bộ phân loại trong mỗi nhóm rồi lấy trung bình. Với một ảnh train, tính cả dự đoán triển khai dùng toàn bộ bộ phân loại và dự đoán ngoài fold loại toàn bộ camera của ảnh. Chọn số nhóm và hệ số chính quy trên train theo macro-F1 ngoài fold, ưu tiên cấu hình đạt ngưỡng chênh 1 điểm phần trăm cho accuracy và macro-F1, 0,10 cho CE. Đánh giá ngoài fold phục vụ lựa chọn. Khi báo cáo khoảng cách thực, mọi ảnh train và validation đều dùng toàn bộ bộ phân loại. Thử nghiệm bổ sung dùng đặc trưng DINOv2 và BioCLIP 2 với tỉ lệ 3/1 như nhánh đã chọn trên các camera train, giữ 25% điểm C23. Ghi kết quả dù thấp hơn bản chính.
