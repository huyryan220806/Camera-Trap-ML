# Tiến độ chỉnh báo cáo ngày 16 tháng 11 năm 2026

Yêu cầu: báo cáo tiếng Việt đúng 6 trang, thân bài 2 cột theo mẫu IEEE, đồng bộ nội dung khoa học với slide rút gọn; mốc kết quả đến R6 ngày 13/11/2026, trước R7. Giữ nguyên thông tin nhóm và giảng viên người dùng đã điền trong bản Word ngày 13/11.

Đã hoàn thành nội dung nghiên cứu liên quan, bài toán, mục tiêu chính/phụ, RQ1–RQ3, định nghĩa và khoảng trống. Đã thêm sơ đồ kiến trúc DINOv3, flowchart nghiên cứu và flowchart ứng dụng; giữ các biểu đồ loss, accuracy/macro-F1 validation, confusion matrix và các bảng số liệu thật.

Theo link thầy gửi https://roboflow.com/blog/train-dinov3, Hình 1 đã tách thành hai phần: cơ chế teacher–student trong tiền huấn luyện của Meta và mạng ViT-S/16 + head tám lớp mà nhóm sử dụng. Nội dung kỹ thuật đối chiếu bài báo gốc https://arxiv.org/abs/2508.10104 và implementation được pin. Không trình bày tiền huấn luyện/Gram anchoring là công việc nhóm đã chạy.

## Trạng thái kiểm tra

- Bản nguồn người dùng đã được render và kiểm đủ 6 trang.
- Bản cập nhật v1 render đủ 6 trang; đã phát hiện và sửa số thứ tự caption flowchart.
- Bản v3 đã render tại `outputs/report_20261116/render-v3`, kiểm đủ sáu ảnh trang: 6 trang A4, thân 2 cột, 7 hình, 4 bảng, 2 công thức Word chỉnh sửa được. Không có hình/bảng tràn cột hoặc caption tách hình.
- Builder kiểm nguyên vẹn khối tác giả/giảng viên, styles, numbering và các phần không thuộc nội dung chỉnh sửa.
- Đã đối chiếu log thật R6: 18 epoch, chọn epoch 13, accuracy 86,50%, macro-F1 86,41867348%, đúng 519/600 ảnh.
- Hoàn tất. File bàn giao: `CameraTrapML_BaoCao_6Trang_IEEE_CapNhat.docx` trong thư mục này. SHA-256: `12ccb2b34d1900b359cb118d27a8a09e4214da6946b9010404b8d4aaddd94f75`.
- Bản thử v1–v3 đã chuyển vào `outputs/report_20261116/revisions`; bản người dùng ngày 13/11 giữ nguyên.

## Tiếp tục nếu phiên làm việc ngắt

1. Bản bàn giao đã hoàn thành; không chạy lại nếu người dùng chưa yêu cầu sửa thêm.
2. Khi sửa thêm, dùng file cuối làm đầu vào nếu người dùng đã chỉnh thủ công. Không chạy builder đè lên thông tin mới.
3. Nếu cần sinh lại, xem `outputs/report_20261116/prepare_content.py`, `make_diagrams.py`, `build_report.py`; tạo revision mới rồi render lại đủ trang.
4. Chạy kiểm tra cấu trúc/log bằng `verify_report.py`, kiểm caption Hình 1–7, bảng I–IV và bảo toàn 6 trang. Biên bản QA cuối: `outputs/report_20261116/qa_final.json`.

Python dùng runtime Codex đã cài. Matplotlib nằm tại `outputs/report_20261113/tools/python-libs` (đặt PYTHONPATH). Render bằng skill documents với LibreOffice headless ở `outputs/report_20261113/tools/LibreOffice/program`; không mở Word UI. Lệnh/receipt và hợp đồng mẫu ở `outputs/report_20261116`.
