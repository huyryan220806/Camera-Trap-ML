# Vì sao accuracy và macro-F1 của C12B tách ra?

Trên 4.246 ảnh train và 600 ảnh validation, C12B vẫn học thêm đặc điểm giúp phân loại chính xác ảnh train ở cuối lượt chạy. Từ bước cập nhật L-BFGS thứ 10 đến bước 29, accuracy train tăng từ 91,05% lên 92,51%, còn validation có cùng số ảnh đúng ở hai đầu mốc (536/600) và dao động nhẹ giữa hai mốc. Macro-F1 train tăng từ 91,11% lên 92,56%, macro-F1 validation đổi từ 89,20% lên 89,21%. Đây là dấu hiệu bộ phân loại bắt đầu quá khớp theo hai chỉ số quyết định nhãn. Trong cùng giai đoạn, cross-entropy validation vẫn giảm nhẹ. Loss còn phụ thuộc điểm mô hình gán cho loài đúng, kể cả khi thứ tự loài đứng đầu giữ nguyên.

## Thử nghiệm có đối chứng

C13 tăng L2 của bộ phân loại tuyến tính từ 0,03 lên 0,30. Hệ số lớn hơn phạt trọng số lớn mạnh hơn. Giữ nguyên backbone DINOv3, box và vùng ảnh bao quanh, cách chia địa điểm và cách chọn bước bằng loss trên các địa điểm giữ lại trong train. Mỗi seed chạy xong việc chọn trọng số trước khi tính chỉ số validation của C13. Cả hai mô hình đều đã dùng một số thành phần học từ train trước bước 1. Đường cong mô tả các cập nhật của head bổ sung.

| Seed 43 | C12B bước 10 | C13 bước 9 | C12B cuối lượt (29) | C13 cuối lượt (35) |
|---|---:|---:|---:|---:|
| Accuracy train | 91,05% | 91,10% | 92,51% | 91,24% |
| Accuracy validation | 89,33% | 89,50% | 89,33% | 89,50% |
| Chênh accuracy, điểm phần trăm | 1,72 | 1,60 | 3,18 | 1,74 |
| Macro-F1 train | 91,11% | 91,13% | 92,56% | 91,26% |
| Macro-F1 validation | 89,20% | 89,37% | 89,21% | 89,37% |
| Chênh macro-F1, điểm phần trăm | 1,91 | 1,76 | 3,35 | 1,89 |
| Loss train | 0,2853 | 0,3161 | 0,2562 | 0,3031 |
| Loss validation | 0,3835 | 0,3962 | 0,3762 | 0,3899 |

Ở seed 43, từ bước 8 tới 35, C13 giữ accuracy validation 89,50% và macro-F1 validation 89,37%. Ba seed chia địa điểm đều chọn bước 9 và dự đoán cùng loài cho cả 600 ảnh. So với C12B bước 10, có hai ảnh đổi nhãn dự đoán. Một ảnh chuyển từ sai sang đúng và một ảnh chuyển từ một loài sai sang loài sai khác. Các seed dùng chung backbone và tập validation.

Trong train, bước có loss ngoài fold thấp nhất là 30, 30 và 31 ở các seed 43, 44 và 45. Tại các mốc này, cả ba seed vẫn đạt 89,50% accuracy và 89,37% macro-F1 validation. Ở seed 43, validation loss bước 30 là 0,3899. Bảng dùng quy tắc một sai số chuẩn đã chốt để chọn bước 9.

**Quyết định.** C13 đạt mục tiêu ổn định accuracy và macro-F1 tốt hơn trong lượt học này. Nó tăng một ảnh đúng nhưng cho validation loss cao hơn C12B. Vì tiêu chí thay mô hình yêu cầu cả ba chỉ số, C12B vẫn là checkpoint chính của vòng trước, còn C13 là phương án cho mục tiêu ổn định. Việc hai đường đạt hai mức ổn định khác nhau là bình thường khi train và validation đến từ các địa điểm khác nhau. Chưa đo hiệu quả trên tập test. Toàn bộ biểu đồ lấy từ lịch sử đã ghi, hai hàng dùng chung thang đo trong mỗi cột.

![Đường học C12B và C13](c12_c13_curves.png)

## Thử checkpoint C13 trong notebook C12

Đặt `CameraTrapML_C13_head.zip` và `CameraTrapML_C13_head.zip.sha256` cạnh `CameraTrapML_C12.zip` trên Drive. Mở notebook C12 và chạy các ô chuẩn bị đến hết ô định nghĩa `load_context` và `infer`. Chạy ô dưới để nạp C13 seed 43 và kiểm trực tiếp trên ảnh validation. Gói ảnh ngữ cảnh và các trọng số C05A là các tệp đã dùng ở C12.

```python
archive = DRIVE_HOME / "CameraTrapML_C13_head.zip"
assert file_sha(archive) == archive.with_suffix(".zip.sha256").read_text().split()[0]
MODEL = SRC / "models" / "C13_43"
MODEL.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(archive) as z:
    for name in ("head.npz", "fit.json", "history.json", "validation.json"):
        (MODEL / name).write_bytes(z.read("C13_43/" + name))
load_context()
infer("--replay", "--context", CTX)
```
