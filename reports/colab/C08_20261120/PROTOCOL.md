# C08 · Khoảng cách train và validation

Thiết lập ngày 20/11/2026 trước khi tính kết quả C08. Đối chứng chính là C07TTA, dùng checkpoint C05A ở bốn góc nhìn cố định. C05A một lượt là mốc lịch sử. Đo cùng cách trên 4.246 ảnh train và 600 ảnh validation, với cùng cách gộp crop theo ảnh. Dùng toàn bộ các ảnh và box trong manifest đã khóa.

- Giữ nguyên backbone C05A. Fit một head tuyến tính trên CLS từ ảnh 256 px bằng CE có trọng số đều theo ảnh và L2 = 0,3. Đây là mức trung gian giữa hai cấu hình CLS đã chạy (0,1 và 1).
- Chia train thành năm fold theo địa điểm, seed 43. Mỗi lần fit lại scaler và head bằng bốn fold. Dùng logits của fold còn lại để ước lượng một nhiệt độ dương cho head theo CE trên train ngoài fold. Trong bước này backbone vẫn là C05A đã học từ train đầy đủ. Các dự đoán ngoài fold chỉ độc lập với việc fit head tương ứng.
- Khi suy luận, lấy trung bình điểm của bốn view cho mỗi head. Cấu hình chính dùng trung bình 50/50 điểm head cũ và head mới. Báo cáo cả head mới đứng riêng để thấy tác dụng của việc gộp. Các trọng số này cố định trước khi xem số liệu validation mới.
- Công bố riêng accuracy, macro-F1 và CE của từng tập, ba khoảng cách tuyệt đối, thay đổi validation và số ảnh đúng. Mục tiêu đầy đủ là thu hẹp cả ba khoảng cách, giảm CE validation và duy trì hoặc tăng accuracy và macro-F1 validation so với C07TTA.
- Biểu đồ dùng các lần cập nhật thật của head, có cùng chế độ đánh giá trên cả hai tập. Không thay đổi tiêu chí dừng theo validation. Test không tham gia phép thử.

**Bổ sung sau lượt đầu, trước khi fit C08V.** Head một view đạt 528/600 nhưng CE validation 0,42384. Kiểm tra thêm đúng một yếu tố là cho head học từ cả bốn view, mỗi view nhận 1/4 trọng số của crop. Vẫn dùng L2 = 0,3, năm fold theo địa điểm, cùng cách ước lượng nhiệt độ và cùng hai phương án suy luận. Báo cáo cả hai lượt. So sánh này mang tính thăm dò vì quyết định chạy C08V có dựa trên kết quả validation của lượt trước.
