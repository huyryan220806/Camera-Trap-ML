# C10 giảm loss và thu hẹp chênh lệch giữa train và validation

Ngày 21/11/2026, C10 nhận đúng **534/600 ảnh validation** thuộc tám loài. C08 bước 12 nhận đúng 531 ảnh. Cả hai mô hình dùng cùng backbone DINOv3 của C05A. C10 thêm hai lượt dự đoán ở 320 px trên mỗi crop: thu ảnh đúng tỷ lệ khung hình, đệm phần còn lại và thử cả ảnh gốc lẫn ảnh lật ngang. Bốn lượt ở 256 và 384 px của C08 vẫn được dùng. Chi phí suy luận tăng từ bốn lên sáu lượt backbone trên mỗi crop.

## Hai checkpoint có thể dùng

| Phương án | Accuracy train / val | Macro-F1 train / val | Loss train / val | Chênh accuracy | Chênh macro-F1 |
|---|---:|---:|---:|---:|---:|
| C08 bước 12, bốn lượt ảnh | 90,53% / 88,50% | 90,53% / 88,52% | 0,2970 / 0,4234 | 2,03 đpt | 2,01 đpt |
| C10 bước 9, sáu lượt ảnh | 90,58% / 89,00% | 90,54% / 88,90% | 0,2967 / 0,4221 | 1,58 đpt | 1,64 đpt |
| C10 bước 12, sáu lượt ảnh | 90,79% / 89,00% | 90,81% / 88,90% | 0,2910 / 0,4129 | 1,79 đpt | 1,91 đpt |

**C10 bước 9** là checkpoint chính của thí nghiệm. Vòng tối ưu theo dõi macro-F1 validation từ bước 1, chọn bước 9 và dừng ở bước 14 sau năm lần cập nhật không vượt mốc tốt nhất. So với C08, bước 9 sửa đúng 8 ảnh và nhận sai thêm 5 ảnh.

**C10 bước 12** là phép đối chiếu bổ sung sau khi xem lịch sử. Dùng đúng trọng số head bước 12 đã lưu trong C08 và chỉ thay cách suy luận, kể cả việc phối hợp điểm head gốc C05A ở hai lượt ảnh mới. Kết quả khớp bước 12 trong lịch sử C10. Bước này sửa đúng 7 ảnh và nhận sai thêm 4 ảnh so với C08. Mức giảm loss là 0,01051, khoảng 2,48% so với C08. Macro-F1 validation ở bước 9 và 12 lần lượt là 88,9035% và 88,9001%. Khi viết báo cáo, ghi rõ bước 12 là phép đối chiếu giữ cố định trọng số. Notebook chọn bước 12 làm mặc định cho mục tiêu giảm loss của lần bàn giao này.

## Những phương án đã thử

| Phương án | Đúng / 600 | Accuracy val | Macro-F1 val | Loss val |
|---|---:|---:|---:|---:|
| C09A, thêm head LDA và head C05A gốc | 529 | 88,17% | 88,15% | 0,4020 |
| C09B, thêm đặc trưng R0 | 530 | 88,33% | 88,28% | 0,4086 |
| C09C, cân bằng chuỗi và địa điểm khi học head chính | 524 | 87,33% | 87,23% | 0,4128 |
| C10-R, hiệu chỉnh điểm trong giới hạn giữ nhãn C08 | 531 | 88,50% | 88,52% | 0,4219 |

C09A cho loss thấp nhất nhưng mất hai ảnh đúng và khoảng cách accuracy tăng lên 3,12 điểm phần trăm. Ở C08, 60 ảnh có loss cao nhất đóng góp 65,5% tổng loss validation. Loss trung bình trên đúng 60 ảnh này giảm từ 2,7732 xuống 2,6606 với C10 bước 12. Nhóm ảnh khó được chọn theo loss C08 nên con số này chỉ dùng để phân tích lỗi.

## Phạm vi của kết quả

Train có 4.246 ảnh gốc và 4.729 crop. Validation có 600 ảnh gốc và 680 crop tại 102 địa điểm. Kit kiểm tra sự tách biệt theo ảnh, chuỗi, địa điểm và hash ảnh nguồn. Accuracy và macro-F1 được tính trên nhãn dự đoán sau khi gộp crop về ảnh gốc. Cross-entropy tính theo crop và mỗi ảnh gốc đóng góp cùng tổng trọng số. Phép đo dùng box đã gán nhãn.

Hai tiến trình riêng đã nạp lần lượt checkpoint C10 bước 9 và bước 12, đọc đủ 680 crop từ ảnh rồi tái lập toàn bộ nhãn theo ảnh và các chỉ số. Sai lệch điểm tối đa theo crop so với kết quả từ cache là 5,56 × 10⁻¹⁷ trên cùng máy. Trong gói, hai kết quả này nằm ở `models/C10/replay.json` và `models/C10_step12/replay.json`. Các lượt chạy dùng GPU của máy cá nhân.

Bootstrap theo cặp trên địa điểm, 4.000 lần, cho khoảng 95% của chênh accuracy giữa C10 bước 12 và C08 từ **−0,46 đến +1,55 điểm phần trăm**. Khoảng của chênh loss là **−0,02094 đến −0,00011**. Đây là khoảng mô tả trên tập validation đã dùng cho nhiều lần thử, chưa hiệu chỉnh cho việc chọn mô hình. Tập test chưa được dùng trong vòng này.

## Chạy trên Colab

1. Đặt `CameraTrapML_C09_C10.zip` và `CameraTrapML_C09_C10.zip.sha256` vào `MyDrive/CameraTrapML_Colab/`, cạnh ZIP kit dữ liệu và file SHA của kit.
2. Đặt `COLAB_C05A_photo_seed43_result_20261119T081815.zip` ở thư mục con `results/`. Gói mới chứa các head và mã nguồn. Ảnh và backbone được nạp từ hai ZIP đã dùng trước đây.
3. Mở `CameraTrapML_C09_C10.ipynb` bằng Colab, chọn GPU rồi chạy từ trên xuống. Ô nạp mô hình đặt `METHOD = 'C10_step12'`. Dùng `'C10'` để nạp checkpoint bước 9.
4. Ô đối chiếu chạy lại 600 ảnh validation từ pixel. Với ảnh riêng, điền đường dẫn crop vào `CROPS`. Để train lại, bật `TRAIN_AGAIN = True` ở ô cuối. Cache lưu trên Drive theo cấu hình máy.

Trong ZIP, hình của từng mô hình ở `models/<tên>/training_history.png`. `history.json` chứa cả bước khởi tạo, `comparison.json` và `paired.json` trong `results/` chứa số liệu đối chiếu. Quy tắc và thứ tự các lần thử ở `PROTOCOL.md`.
