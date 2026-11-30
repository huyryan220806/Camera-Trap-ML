# C14 trên ảnh bẫy camera Trường Sơn

**Quyết định ngày 22/11/2026.** Giữ C13-ES làm mốc cho nhận dạng loài. Sáu cấu hình C14 được chạy trên ba seed chia địa điểm. Trong 18 lượt, chưa có lượt nào đồng thời giữ điểm phân loại của C13, giảm validation loss và đạt chênh accuracy lẫn macro-F1 tối đa 1 điểm phần trăm ở checkpoint và trong từng epoch của năm epoch cuối. Seed 43 được ấn định làm lượt chính.

| Mô hình | Chọn / dừng | Loss val | Accuracy val | Macro-F1 val | Đúng / 600 | Chênh accuracy lớn nhất ở 5 mốc cuối | Chênh macro-F1 lớn nhất ở 5 mốc cuối |
|---|---:|---:|---:|---:|---:|---:|---:|
| C13-ES | bước 14 / 19 | 0,3915 | 89,50% | 89,37% | 537 | 1,74 điểm % | 1,89 điểm % |
| C14B | epoch 37 / 45 | 0,3839 | 89,33% | 89,24% | 536 | 1,79 điểm % | 1,97 điểm % |
| C14F | epoch 15 / 23 | 0,3784 | 88,67% | 88,50% | 532 | 2,55 điểm % | 2,78 điểm % |

C14B kết hợp điểm của DINOv3, điểm đối sánh với tên loài của BioCLIP 2 và đặc trưng ảnh của BioCLIP 2. Tại checkpoint, accuracy train/val là 90,98% / 89,33%, macro-F1 là 91,04% / 89,24%. So với C13, B sửa đúng ba ảnh và sai thêm bốn ảnh. C14B đạt loss val 0,3740 ở epoch 17 rồi tăng nhẹ. Ngay ở epoch đó, hai khoảng cách phân loại vẫn là 1,89 và 2,02 điểm phần trăm. Quy tắc early stopping chọn epoch 37 dựa trên các địa điểm giữ lại trong train.

C14F dùng vùng ảnh rộng, đặc trưng trong box và phân loại theo nhóm hình thái. F giảm loss 3,34% so với C13-ES nhưng sai thêm năm ảnh ròng. Loss checkpoint của F thấp hơn C12B bước 10 (0,3835), vẫn cao hơn C12B bước 24 (0,3758). Bootstrap ghép cặp 4.000 lần theo 102 địa điểm cho chênh loss F trừ C13 khoảng 95% từ −0,0361 đến +0,0086. Mức giảm quan sát được trên bộ validation này còn bất định khi chuyển sang địa điểm mới.

## Phép đo

Train gồm 4.246 ảnh và validation gồm 600 ảnh từ 102 địa điểm khác, 75 ảnh cho mỗi loài. Hai tập tách theo ID ảnh, chuỗi, địa điểm, hash tệp nguồn và hash pixel. Mỗi ảnh gốc có tổng trọng số bằng nhau. Loss là cross-entropy theo crop, đã cân trọng số theo ảnh. Accuracy và macro-F1 được tính sau khi gộp crop cùng ảnh. Đối chiếu cùng bộ suy luận khi chấm train và validation. Các hình hiển thị toàn bộ epoch thực tế, gồm cả khoảng chờ early stopping. Các số đo đánh giá trên box có sẵn. Tập test vẫn khóa.

Mỗi epoch C14 là một lượt cập nhật bộ kết hợp trên toàn bộ phần train của từng fold. Chỉ số dừng gồm loss và macro-F1 của toàn bộ công thức dự đoán ở địa điểm train giữ lại. DINOv3 kế thừa một số trọng số đã học trên train. A–C là thử nghiệm định trước, D–F là các phân tích bổ sung sau khi đã nhìn kết quả vòng trước trên cùng validation. Ba seed thay đổi cách chia fold, dùng chung các backbone. Nguồn ảnh tiền huấn luyện bên ngoài chưa được so khớp từng ảnh với SWG. [Thiết kế thí nghiệm và tiêu chí](PROTOCOL.md) · [Bảng kết quả 18 lượt và từng epoch cuối](BANG_KET_QUA.md) · [Nguồn BioCLIP 2](https://huggingface.co/imageomics/bioclip-2)

![Các đường học C14B và ngưỡng chênh lệch](C14B.png)

## Phần dữ liệu cần xử lý tiếp

Mang lớn (19 ảnh sai), cầy vòi mốc (15) và nai sambar (13) chiếm 47 trong 63 lỗi validation của C13. C14B vẫn sai đúng từng ấy ảnh ở ba loài này. Đây là nơi nên tập trung công sức để có thêm ảnh đúng trên máy ảnh mới.

1. Đã chọn 48 ảnh train mà C13 đoán sai, tối đa sáu ảnh mỗi loài, ưu tiên ảnh ở các chuỗi và địa điểm khác nhau. Mỗi dòng lưu nhãn nguồn, loài dự đoán, đường dẫn và box. Người duyệt có thể ghi dấu hiệu nhận dạng có nhìn rõ trong box hay cần chuyên gia xác nhận. [Danh sách ảnh train cần xem](anh_train_can_xem.jsonl)
2. Đã chọn 142 ứng viên từ 142 chuỗi train khác, gồm 40 ảnh mang lớn, 40 ảnh nai sambar, 40 ảnh lợn rừng và 22 ảnh cầy vòi hương. Danh sách lọc theo split và loại các chuỗi đã dùng hoặc đã chọn ở vòng trước. Danh sách này mới được lọc theo metadata. Cần xác minh ảnh, box và trùng lặp trước khi dùng cho một bản train mới. Đặc biệt, cầy vòi mốc vẫn cần tìm thêm nguồn chuỗi độc lập. [Danh sách chuỗi train ứng viên](ung_vien_chuoi_train_moi.jsonl)
3. Trong lần mở rộng tiếp theo, chốt trước bộ dữ liệu train mới và so sánh lại cùng C13 trên cùng địa điểm. Nếu accuracy train giữ ở mức 91,12% của C13-ES, validation cần đạt ít nhất 541/600 ảnh đúng để chênh accuracy không quá 1 điểm phần trăm. Macro-F1 phải được kiểm tra riêng theo từng loài.

## Mở trên Colab

Giữ kit gốc, gói C12, ảnh ngữ cảnh C12 và ZIP C05A ở vị trí cũ trên Drive. Thêm `CameraTrapML_C14.zip` cùng `.zip.sha256` vào `MyDrive/CameraTrapML_Colab/`. Notebook mặc định mở C14B để đối chiếu với C13. A–C tải trọng số BioCLIP 2 có kiểm SHA-256, khoảng 1,71 GB một lần. Khi chạy D–F, dùng thêm `CameraTrapML_C14_wide.zip` (1,41 GB) và tệp SHA-256 cạnh gói mô hình. Có thể thử ảnh gốc với box riêng, chạy replay validation, hoặc bật `TRAIN_AGAIN=True` để học lại. Các số liệu trong báo cáo đo trên RTX 4060 Laptop của máy dự án.
