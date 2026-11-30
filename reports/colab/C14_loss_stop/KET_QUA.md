# C14 sau khi sửa early stopping

4.246 ảnh train và 600 ảnh validation. Accuracy và macro-F1 tính theo ảnh. Cross-entropy (CE) tính theo crop rồi lấy trung bình theo ảnh. Validation chính thức dùng để chọn checkpoint. Test vẫn khóa.

| Mô hình / seed | Chọn / dừng | CE val | Đúng | Acc val | Macro-F1 val | Chênh CE | Chênh acc / F1 tại checkpoint (điểm %) | Chênh acc / F1 lớn nhất 5 epoch cuối (điểm %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C13-ES / 43 | 14 / 19 | 0,3915 | 537/600 | 89,50% | 89,37% | 0,0845 | 1,62 / 1,77 | 1,74 / 1,89 |
| C14B cũ / 43 | 37 / 45 | 0,3839 | 536/600 | 89,33% | 89,24% | 0,1142 | 1,65 / 1,81 | 1,79 / 1,97 |
| C14_Detail / 43 | 0 / 5 | 0,3915 | 537/600 | 89,50% | 89,37% | 0,0845 | 1,62 / 1,77 | 2,26 / 2,45 |
| C14_Detail / 44 | 0 / 5 | 0,3915 | 537/600 | 89,50% | 89,37% | 0,0845 | 1,62 / 1,77 | 2,29 / 2,47 |
| C14_Detail / 45 | 0 / 5 | 0,3915 | 537/600 | 89,50% | 89,37% | 0,0845 | 1,62 / 1,77 | 2,29 / 2,47 |
| C14B_ValStop / 43 | 15 / 15 | 0,3742 | 534/600 | 89,00% | 88,95% | 0,0905 | 1,86 / 1,97 | 1,86 / 1,97 |
| C14B_ValStop / 44 | 13 / 13 | 0,3756 | 534/600 | 89,00% | 88,92% | 0,0868 | 1,79 / 1,94 | 1,79 / 1,94 |
| C14B_ValStop / 45 | 13 / 13 | 0,3756 | 534/600 | 89,00% | 88,92% | 0,0866 | 1,79 / 1,93 | 1,86 / 1,98 |

Các khoảng cách là trị tuyệt đối. Một ảnh validation tương ứng 0,167 điểm phần trăm accuracy. Hai cột cuối tách riêng checkpoint được khôi phục và toàn bộ năm epoch cuối thực sự đã chạy.

### C14_Detail

Khôi phục epoch 0, dừng tại 5. Tại epoch dừng, validation có CE 0,3845, accuracy 89,17% và macro-F1 89,03%. So với đỉnh từng chỉ số đã quan sát, accuracy và macro-F1 ở epoch dừng thấp hơn 0,33 và 0,34 điểm phần trăm.

So với C13, sửa đúng 0 ảnh và sai thêm 0 ảnh. 60 ảnh có CE cao nhất chiếm 58,5% tổng loss validation. Checkpoint chưa đạt toàn bộ tiêu chí đã đăng ký.

Các cặp loài nhầm nhiều nhất (loài thật → dự đoán): masked_palm_civet → common_palm_civet (8 ảnh), large_antlered_muntjac → sambar (6 ảnh), large_antlered_muntjac → eurasian_wild_pig (5 ảnh).

![Loss, accuracy, macro-F1 và khoảng cách theo epoch](C14_Detail.png)

### C14B_ValStop

Khôi phục epoch 15, dừng tại 15. Tại epoch dừng, validation có CE 0,3742, accuracy 89,00% và macro-F1 88,95%. So với đỉnh từng chỉ số đã quan sát, accuracy và macro-F1 ở epoch dừng thấp hơn 0,17 và 0,15 điểm phần trăm.

So với C13, sửa đúng 5 ảnh và sai thêm 8 ảnh. 60 ảnh có CE cao nhất chiếm 66,0% tổng loss validation. Checkpoint chưa đạt toàn bộ tiêu chí đã đăng ký.

Các cặp loài nhầm nhiều nhất (loài thật → dự đoán): masked_palm_civet → common_palm_civet (9 ảnh), large_antlered_muntjac → sambar (6 ảnh), sambar → eurasian_wild_pig (6 ảnh).

![Loss, accuracy, macro-F1 và khoảng cách theo epoch](C14B_ValStop.png)

## Quyết định

Giữ C13-ES làm mốc nhận dạng. Cả loss và hai điểm phân loại đều phải đạt tiêu chí thì mới thay mô hình.

Các seed dùng lại cùng 600 ảnh, thuộc 102 địa điểm. Kết quả phản ánh quá trình phát triển và chọn checkpoint trên validation. Khi khóa xong mô hình, tập test theo địa điểm mới cho phép đánh giá độc lập.

## Sàng lọc thêm trên các địa điểm train

Thử dùng đặc trưng DINO 448 px để đối chiếu từng crop với nhiều camera khác có cùng loài. Khi giữ lại từng nhóm địa điểm trong train cho nhánh mới, C13 đúng 3869/4246 ảnh, sau kết hợp đúng 3869/4246. Macro-F1 chuyển từ 91,15% sang 91,15%, CE từ 0,3070 sang 0,3070. Dừng nhánh này theo quy tắc trước thử nghiệm, trước khi chấm validation chính thức.

C13 đã từng học trên train. Phép sàng lọc chỉ cung cấp bằng chứng nội bộ về phần tín hiệu mà nhánh mới bổ sung.
