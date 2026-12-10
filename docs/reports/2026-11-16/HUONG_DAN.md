# Báo cáo IEEE đã cập nhật

Dùng `CameraTrapML_BaoCao_6Trang_IEEE_CapNhat.docx`. Đã kiểm bằng bản render: đúng 6 trang A4, thân bài hai cột. Thông tin nhóm và giảng viên được giữ nguyên từ bản Word bạn đã điền; trước khi nộp, rà lại tên, MSSV và email trong khối tác giả.

Nội dung theo mốc ngày 13/11/2026, đến R6, trước R7. Ba phần đầu đã bổ sung công trình liên quan, bài toán, mục tiêu chính/phụ, câu hỏi nghiên cứu, định nghĩa, khoảng trống và phương pháp. Phần kết quả vẫn dùng log và dự đoán có sẵn.

## Hình kiến trúc DINOv3

Hình 1 ở trang 2 gồm hai phần:

- Phần (a) tóm lược cơ chế tiền huấn luyện của Meta: student, teacher EMA, các mục tiêu tự giám sát và Gram anchoring trong bước refinement.
- Phần (b) là mạng nhóm sử dụng: crop RGB 256 × 256, ViT-S/16, CLS 384 chiều, đầu tuyến tính tám lớp. R0 học head; các run fine-tuning mở thêm hai block cuối và final norm.

Khi trình bày, có thể nói: “Nhóm kế thừa trọng số DINOv3 đã được Meta tiền huấn luyện, sau đó thích nghi cho tám lớp SWG. Nhóm không tự huấn luyện lại hệ teacher–student hoặc Gram anchoring.”

Bài thầy gửi: https://roboflow.com/blog/train-dinov3. Sơ đồ đã vẽ lại và đối chiếu nguồn nghiên cứu gốc https://arxiv.org/abs/2508.10104 cùng implementation Meta được pin ở tài liệu [9]. Trong báo cáo, trích nguồn gốc [5], [9] và cấu hình dự án [6].

## Các hình và bảng còn lại

Hình 2 là flowchart nghiên cứu; Hình 3 là ảnh SWG có box chuẩn; Hình 4 là flowchart ứng dụng. Hình 5–6 là loss và accuracy/macro-F1 validation thật của R6, Hình 7 là ma trận nhầm lẫn. Bốn bảng trình bày phân bố dữ liệu, tám lớp, so sánh mô hình và tốc độ demo. Không thêm đường train accuracy/macro-F1 vì log cũ không lưu các chỉ số đó.

Nguồn nội dung có thể xem ở `noi_dung_bao_cao_6_trang.md`. File Word là bản dùng để chỉnh và nộp; công thức (1), (2) là công thức Word, không phải ảnh. Ảnh kiểm bố cục và PDF nằm trong `outputs/report_20261116/render-v3`, chỉ dùng để QA. Không cần mở hoặc sửa các bản thử trong `outputs/report_20261116/revisions`.

Không thêm kết quả R7 vào bản này nếu chưa chủ động đổi mốc báo cáo. Điểm R6 là trên validation với box chuẩn, chưa phải test độc lập hoặc accuracy toàn website.
