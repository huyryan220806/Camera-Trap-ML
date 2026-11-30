# C19 · Nhận dạng loài qua nhiều camera

So sánh trên toàn bộ 4.402 ảnh train và 600 ảnh validation của C16+. Chênh CE cho phép là 0,10. Chênh accuracy và macro-F1 tối đa 1 điểm phần trăm. Đếm từ epoch 1 tới hết epoch 40, kiểm riêng epoch 0 và năm epoch cuối. Seed chính là 43, hai lượt kiểm tra là 44 và 45.

Mỗi bộ phân loại con học từ 8 hoặc 16 camera được chọn ngẫu nhiên cho **mỗi loài**, lấy một ảnh và một crop đại diện ở mỗi camera đó. Dùng hồi quy ridge trên đặc trưng chuẩn hóa từ DINOv2, DINOv3, BioCLIP và SigLIP. Mỗi thành viên chỉ thấy camera thuộc hai trong năm fold train. Dùng điểm dự đoán từ các thành viên ngoài fold để chọn số camera và học trọng số ghép với điểm C13 và BioCLIP. Thành phần C13 và DINOv3 kế thừa giai đoạn huấn luyện trước. Đối với tất cả ảnh train và validation, chấm bằng toàn bộ thành viên, đúng một cách suy luận. Ràng buộc trọng số và regularization của bộ ghép dùng chung cho tất cả các lớp.

Kết quả chính là nhận dạng **từng ảnh**. Bên cạnh đó, kiểm tra một chế độ có thêm ảnh khác trong cùng chuỗi bẫy. Gộp điểm từ các ảnh trong chuỗi với trọng số cố định 0,5, mỗi ảnh đóng góp như nhau. Chỉ đọc mã chuỗi và camera để ghép ảnh đã có trong từng tập. Ảnh đơn giữ nguyên dự đoán. Hai chế độ có bảng riêng vì đầu vào khác nhau.

Chọn kích thước mẫu và epoch trước khi đo validation. Tiêu chí trên train gồm CE và macro-F1 dự đoán ngoài fold, cộng phần chênh vượt ngưỡng giữa train đầy đủ và dự đoán ngoài fold. Kiểm tra hiệu năng tuyệt đối so với C16 trên đúng 600 ảnh, ghi rõ trường hợp điểm train giảm. Validation đã được sử dụng trong các vòng phát triển trước.

## Điểm phân loại từ tên khoa học

Thử thêm BioCLIP 2 với tên khoa học, tên tiếng Anh và họ của cả tám loài. Kết hợp điểm này với điểm phân loại C13 cho từng ảnh. Các nhóm tên và tỷ trọng ứng viên được xác định trước khi chấm biến thể này trên validation. Chọn tỷ trọng bằng năm fold phân theo camera bên trong train, chỉ dùng dự đoán trên train để học nhiệt độ. Điểm C13 kế thừa checkpoint đã học trên train. Đối chiếu hai cách chọn được xác định trước: ưu tiên hiệu năng trên các fold, hoặc ưu tiên số lần thỏa các khoảng cách trên các fold rồi xét hiệu năng. Giữ cùng 40 epoch và đo cả giá trị tuyệt đối so với C16. [Mô hình BioCLIP 2](https://huggingface.co/imageomics/bioclip-2)

## Khảo sát mức đánh đổi trên validation

Sau các lượt trên, khảo sát C16 seed 43 kết hợp với nhánh tên loài BioCLIP gốc. Xét đầy đủ tỷ trọng 0%, 10%, …, 100% bằng trung bình số học của điểm hai mô hình. C16 đã học từ 4.322 ảnh và từng chọn checkpoint trên validation; vẫn đo toàn bộ 4.402 ảnh train như ở C19. Tất cả tỷ trọng dùng cùng 40 cập nhật nhiệt độ và sai lệch lớp, fit trên train. Ghi cả mốc trước cập nhật. Chọn epoch theo CE theo năm fold train cho mỗi tỷ trọng. Trên validation phát triển, nếu có nhiều tỷ trọng đạt cả ba ngưỡng ở mọi epoch, báo phương án có macro-F1 validation cao nhất tại checkpoint đã chọn, sau đó ưu tiên CE thấp hơn nếu hòa. Hiển thị toàn bộ 11 tỷ trọng và mức chênh so với C16. Đây là chọn tỷ trọng trên chính validation, không phải một xác nhận độc lập.

Lượt 90% đạt 38/40 lần cập nhật trên lưới ban đầu. Khảo sát độ nhạy quanh mốc đó với sáu tỷ trọng bổ sung 82,5%, 85%, 87,5%, 92,5%, 95% và 97,5%. Công bố đủ 17 dòng. Đợt tinh chỉnh này dùng kết quả của chính validation để xác định khoảng thử. Vì thế phương án đạt giới hạn, nếu có, chỉ là minh họa đánh đổi trên bộ dữ liệu hiện tại.
