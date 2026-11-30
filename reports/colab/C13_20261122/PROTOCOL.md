# Kiểm tra khoảng cách train và validation của C12B

Đối chứng là C12B seed 43, checkpoint bước 10. Bước 29 là điểm kết thúc của lượt học. Hình đã công bố hiển thị toàn bộ 29 bước.

Phép thử C13 thay một thông số khi học head, tăng hệ số L2 từ 0,03 lên 0,30. Giữ nguyên backbone, tám lượt suy luận, dữ liệu, box, tiền xử lý, trọng số khi phối hợp các bộ phân loại và cách tính điểm theo ảnh. Dùng lại ba seed 43, 44, 45 để chia địa điểm trong train. Báo cáo chính dùng seed 43.

Giữ quy tắc chọn checkpoint của C12B theo một sai số chuẩn của loss ngoài fold trong train. Ghi cả bước loss ngoài fold thấp nhất để thấy ảnh hưởng của lựa chọn bước. Thuật toán hoàn tất theo điều kiện dừng cũ. Ghi lại toàn bộ lịch sử, điểm val, chênh lệch train–val ở checkpoint và cuối lượt chạy. Nhãn validation chỉ dùng khi đối chiếu sau khi cố định trọng số.

Để thay C12B, cả accuracy và macro-F1 validation phải ít nhất bằng C12B bước 10, hai khoảng cách tương ứng phải nhỏ hơn và validation loss không tăng. Báo cáo cả trường hợp chỉ đạt một phần tiêu chí. Không thử thêm hệ số dựa trên kết quả validation của phép thử này. Tập test tiếp tục được giữ riêng.
