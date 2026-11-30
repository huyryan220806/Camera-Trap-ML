# C08 · Giảm khoảng cách train–validation

Trên 4.246 ảnh train và 600 ảnh validation, mức gần nhau nhất trong lượt thử này là **90,84% / 88,00% accuracy** và **90,84% / 88,05% macro-F1**. Cấu hình này học lại bộ phân loại cuối (head) và giữ backbone C05A. Loss train / validation là **0,29521 / 0,42384**. Khoảng cách loss thu hẹp, nhưng bản thân validation loss cao hơn C07TTA.

Nếu ưu tiên giảm cả giá trị validation loss, cấu hình phối hợp hai head học với bốn bản ảnh đạt **0,40452**, so với **0,40475** ở C07TTA. Accuracy validation giữ ở 527/600 và macro-F1 giảm 0,06 điểm phần trăm. Các số liệu đều đo trên crop từ box đã gán nhãn. Chưa có cấu hình đồng thời vượt mọi tiêu chí đã chốt so với C07TTA.

## So sánh trên cùng ảnh

Mỗi cặp dưới đây theo thứ tự **train / validation**. Mô hình chạy ở chế độ đánh giá cho cả hai tập. Accuracy và macro-F1 tính theo ảnh sau khi gộp crop, CE tính theo crop với tổng trọng số bằng nhau cho mỗi ảnh.

| Cấu hình | Accuracy (%) | Macro-F1 (%) | Cross-entropy | Ảnh val đúng |
|---|---:|---:|---:|---:|
| C05A gốc, suy luận một lượt | 93,26 / 86,67 | 93,34 / 86,57 | 0,23970 / 0,42068 | 520 |
| C07TTA gốc, suy luận bốn lượt | 92,96 / 87,83 | 93,01 / 87,81 | 0,24671 / 0,40475 | 527 |
| Head học một bản ảnh, dùng riêng | **90,84 / 88,00** | **90,84 / 88,05** | **0,29521 / 0,42384** | **528** |
| Head học một bản ảnh, gộp với C05A | 91,97 / 87,83 | 91,99 / 87,77 | 0,26160 / 0,40542 | 527 |
| Head học bốn bản ảnh, dùng riêng | 90,77 / 87,83 | 90,76 / 87,79 | 0,29268 / 0,42227 | 527 |
| Head học bốn bản ảnh, gộp với C05A | **92,20 / 87,83** | **92,22 / 87,75** | **0,26018 / 0,40452** | **527** |

So với C07TTA, head học một bản ảnh và dùng riêng giảm chênh accuracy từ **5,12 xuống 2,84** điểm, chênh macro-F1 từ **5,20 xuống 2,79** điểm và chênh CE từ **0,15803 xuống 0,12863**. Nó sửa 13 ảnh và làm sai thêm 12 ảnh. Mức tăng validation ròng là một ảnh. Phần lớn mức thu hẹp đến từ train accuracy giảm.

Với head học bốn bản ảnh và gộp, ba khoảng cách lần lượt là **4,37 điểm**, **4,47 điểm** và **0,14434**. Cấu hình này sửa 5 ảnh và làm sai thêm 5 ảnh. Chênh loss nhỏ hơn chủ yếu vì train loss tăng khoảng 0,01347. Validation loss chỉ giảm khoảng 0,00023.

## Cách huấn luyện và đọc biểu đồ

Lớp phân loại tuyến tính dùng đặc trưng CLS, L2 bằng 0,3 và optimizer L-BFGS. Scaler fit trên train. Để chọn một hệ số nhiệt độ, các head phụ dự đoán lần lượt trên những địa điểm được giữ ra trong năm fold của train. Backbone C05A đã được fine-tune trên train đầy đủ nên đây là kiểm tra ngoài fold của **head**. Mô hình cuối dùng toàn bộ train để fit head. Việc fit và tiêu chí dừng không dùng điểm validation. [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) · [Chia fold theo nhóm địa điểm](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

Lượt đầu học trên ảnh 256 px gốc. Lượt bổ sung học trên 256 và 384 px, mỗi cỡ gồm ảnh gốc và ảnh lật. Mỗi crop giữ nguyên tổng trọng số sau khi nhân bản. Khi đánh giá, mọi cấu hình C08 dùng bốn lượt giống nhau. Phương án gộp lấy trung bình 50/50 điểm của head mới và head C05A. Phương án dùng riêng chỉ lấy điểm của head mới.

Các biểu đồ lấy từ toàn bộ bước cập nhật thực tế của head cuối. Trục ngang là **vòng lặp L-BFGS**. Head mới bắt đầu bằng trọng số 0. Khi đánh giá cấu hình gộp ở bước 0, head C05A đã được huấn luyện từ trước, nên đường accuracy bắt đầu ở mức cao. Hệ số nhiệt độ cố định suốt biểu đồ và được ước lượng từ các fold train trước khi fit head cuối.

## Giới hạn của kết luận

Validation gồm 102 địa điểm và đã được dùng để xem xét nhiều thí nghiệm. Khi lấy mẫu lại theo cặp trên các địa điểm, khoảng percentile 95% của chênh accuracy giữa cấu hình đạt 88,00% và C07TTA là **−1,41 đến +1,91 điểm phần trăm**. Với cấu hình cho loss thấp nhất, khoảng tương ứng của chênh CE là **−0,0123 đến +0,0106**. Các khoảng này chỉ mô tả độ dao động trên tập hiện có và chưa hiệu chỉnh cho việc lựa chọn cấu hình. Vì vậy có thể báo cáo 528/600 quan sát được, nhưng chưa thể khẳng định sẽ nhận dạng tốt hơn ở địa điểm mới. Test không tham gia những phép thử này.

## Sử dụng trên Colab

1. Mở `CameraTrapML_Colab_C08_Gap.ipynb` trong gói bàn giao. Dùng kit ảnh và ZIP kết quả C05A đã lưu trên Drive.
2. Mặc định là `TRAINING_VIEWS = 4` và `METHOD = 'C08'`, ưu tiên validation loss. Để dùng cấu hình đạt 528/600, chọn `TRAINING_VIEWS = 1` và `METHOD = 'C08_head'` ở ô chuẩn bị.
3. Để dự đoán ngay, chép thư mục `fit_one` hoặc `fit_four` đã giải nén vào `MyDrive/CameraTrapML_Colab/runs/C08_gap_v1/`. Chạy các ô chuẩn bị rồi nhập đường dẫn crop ở ô cuối. Cần cả `head.npz`, `fit.json` và trọng số C05A.
4. Để tự huấn luyện lại trên Colab, dùng một thư mục run mới cho phiên Colab và chạy toàn bộ các ô. Bước trích đặc trưng lưu theo 256 crop. Các file `history.json`, `head_history.json`, biểu đồ, bảng số liệu và `replay.json` sẽ nằm dưới thư mục run trên Drive.
