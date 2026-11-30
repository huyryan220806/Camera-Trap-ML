# Dừng sớm bộ phân loại C13

Đối chứng là C13 seed 43, bước 9. Chạy lại head với L2 bằng 0,30 trên đúng các đặc trưng, phép gộp và địa điểm của C13. Thử hai cách học đã định trước.

1. C13-ES dùng trọng số ảnh như C13. Sau mỗi lần L-BFGS cập nhật, tính macro-F1 theo ảnh của head mới trên năm nhóm địa điểm ngoài fold trong train. Mỗi ảnh được chấm bởi head đã bỏ địa điểm đó khi học. Backbone đã được huấn luyện từ trước. Cách theo dõi riêng head mới giúp thấy phần mô hình thực sự đang học.
2. C13-ES-Site dùng cùng quy tắc dừng. Ở từng fold, giảm trọng số của các địa điểm lặp nhiều ảnh cùng loài theo nghịch đảo căn bậc hai của số ảnh loài đó ở địa điểm. Giữ nguyên tổng trọng số của từng loài trong fold. Hiệu chỉnh nhiệt độ và đánh giá vẫn cho mỗi ảnh gốc tổng trọng số bằng nhau.

Chốt patience 5, mức cải thiện tối thiểu 0,001 trên thang macro-F1 từ 0 đến 1. Cập nhật được chấp nhận đầu tiên là mốc ban đầu. Khi hết patience, vòng tối ưu dừng thật và khôi phục trọng số ở lần cải thiện đủ lớn gần nhất. Chạy seed 43, 44 và 45. Seed 43 là lượt báo cáo chính. Đọc nhãn validation để đo các mô hình sau khi đã chọn bước. Giữ riêng tập test.

Đối chiếu accuracy, macro-F1 và cross-entropy trên train và validation tại checkpoint và lúc dừng. Báo cáo cả hai phương án. Ưu tiên bản thu hẹp cả hai khoảng cách phân loại và giữ được điểm validation của C13. Nếu có đánh đổi, ghi rõ. Hình biểu diễn các bước đã chạy thực tế, phân biệt bước khôi phục và bước dừng.

Sau hai phép thử trên, khoảng cách phân loại chưa thu hẹp. Bổ sung một phép thử thăm dò C13-ES-7D với cùng quy tắc dừng. Tại từng fold, dùng các ảnh train trong fold để tính tám tâm đặc trưng theo loài. Chiếu đầu vào của head lên bảy hướng phân biệt các tâm, rồi học bộ phân loại tuyến tính trong không gian nhỏ này. Giữ cách cân trọng số theo ảnh của C13-ES. Chốt cấu hình trước khi đánh giá biến thể này và dừng thử cấu hình trong vòng này.
