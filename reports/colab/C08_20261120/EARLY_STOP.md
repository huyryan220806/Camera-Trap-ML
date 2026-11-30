# C08 dùng head mới và dừng sớm

Lần chạy ngày 20/11/2026 chọn head ở **bước 12** và kết thúc ở **bước 17**. Bước là một lần cập nhật được L-BFGS chấp nhận. Tại mỗi bước, cả hai tập đều được đánh giá bằng bốn lượt suy luận cho mỗi crop. Macro-F1 trên tám lớp được tính theo ảnh gốc sau khi gộp các crop. Cross-entropy được tính theo crop và cho mỗi ảnh gốc cùng tổng trọng số.

## Kết quả

| Mốc | Tập | Accuracy | Macro-F1 | Cross-entropy |
|---|---|---:|---:|---:|
| Checkpoint khôi phục, bước 12 | Train (4.246 ảnh) | 90,53% | 90,53% | 0,2970 |
| Checkpoint khôi phục, bước 12 | Validation (600 ảnh) | 88,50% | 88,52% | 0,4234 |
| Thực tế dừng, bước 17 | Validation | 87,83% | 87,88% | 0,4234 |
| C08 gốc, bước 57 | Validation | 88,00% | 88,05% | 0,4238 |

Quy tắc chọn checkpoint dùng macro-F1 validation cao nhất từ bước 1, giữ bước đầu tiên khi bằng điểm. Sau năm lần cập nhật liên tiếp không vượt mốc đó, vòng tối ưu dừng và khôi phục trọng số đã lưu. Bước 0 là khởi tạo. Hàm mục tiêu và gradient chỉ dùng train. Backbone C05A được giữ cố định. Head học trên một view với L2 bằng 0,3 và dùng lại nhiệt độ 0,392091 từ năm fold theo địa điểm của train. Tập validation đã tham gia chọn checkpoint. Tập test chưa được đánh giá trong lần chạy này.

Nạp lại trọng số và chạy trực tiếp trên 680 crop của 600 ảnh validation tái lập đúng toàn bộ nhãn dự đoán và các chỉ số. Có 531 ảnh đúng, tăng 3 ảnh so với head ở bước 57. Chênh lệch điểm dự đoán theo ảnh giữa hai cách chạy tối đa 1,17 × 10⁻¹⁵. Validation loss gần như giữ nguyên giữa hai cấu hình.

## Dùng trên Colab

1. Mở `CameraTrapML_Colab_C08_EarlyStop.ipynb`, chọn GPU và kết nối Drive.
2. Notebook sử dụng kit và tệp SHA-256 ở `MyDrive/CameraTrapML_Colab/`, cùng ZIP C05A `COLAB_C05A_photo_seed43_result_20261119T081815.zip` trong thư mục con `results/`.
3. Chạy lần lượt các ô để học lại head. Biểu đồ, checkpoint đã khôi phục và lịch sử từng bước được ghi vào `MyDrive/CameraTrapML_Colab/runs/C08_earlystop_v1/patience_5/`.
4. Để dùng ngay trọng số đã huấn luyện, chép **nội dung** thư mục `fit/` trong ZIP bàn giao vào thư mục kết quả ở bước 3. Chạy các ô chuẩn bị đến hết bước nạp mã nguồn và trọng số, sau đó chạy ô thử crop riêng. Chọn phương thức `C08_head`.

Trong gói bàn giao, `fit/head_history.json` chứa toàn bộ bước 0–17, `fit/head.npz` chứa trọng số bước 12 và `fit/replay.json` ghi kết quả đối chiếu trực tiếp trên ảnh.
