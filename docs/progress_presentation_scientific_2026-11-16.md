# Làm lại slide khoa học đầy đủ — 16/11/2026

## Yêu cầu và phạm vi

Làm lại toàn bộ PowerPoint theo phản hồi giảng viên: nghiên cứu liên quan ngay phần đầu, motivation/problem statement, mục tiêu chính/phụ, câu hỏi nghiên cứu, định nghĩa cơ sở lý thuyết, khoảng trống, phương pháp đầy đủ, flowchart và sơ đồ DINOv3. Báo cáo toàn bài, không chỉ giai đoạn 1.

**Khóa nội dung trước R7/đợt sửa overfitting:** dùng snapshot dự án bda4eaa ngày 13/11, kết quả đến R6. Không đưa run R7 ngày 14/11 hoặc phân công train lại ngày 15/11 vào kết quả. Không sửa/chạy code train. Tạo file mới, giữ deck cũ. Thông tin nhóm/GV để người dùng điền như đã yêu cầu.

## Điều chỉnh mới nhất của người dùng

Người dùng yêu cầu rút gọn: **ba chương đầu trong 10 slide**, nhưng vẫn giữ các chương sau và cũng rút gọn. Bản đích đã đổi thành **15 slide toàn bài**: 1–10 tổng quan/lý thuyết/phương pháp (kể cả bìa), 11–13 kết quả/thảo luận, 14 kết luận, 15 tài liệu. Không giao bản nháp 33 slide làm bản chính.

## Tiến độ

- Đã đọc báo cáo 6 trang, log/config/validation R6, report demo TV4 và kiến trúc vendor DINOv3 pin 6876159.
- Đã tra nguồn chính: SWG/LILA, Norouzzadeh 2018 PNAS, Beery 2018 ECCV, Beery 2019 pipeline, ResNet, ViT, DINOv3, tài liệu MegaDetector. Chỉ dùng công trình công bố trước mốc nội dung.
- Dự kiến deck 33 slide với năm chương + tài liệu tham khảo, Notes/lời nói và nội dung khoa học đầy đủ bằng Markdown. PowerPoint có bảng/biểu đồ/sơ đồ chỉnh sửa được, ảnh SWG và giao diện thật.
- Bộ số liệu: validation 600 ảnh GT; R6 accuracy 86,50%, macro-F1 86,4187%, best epoch13/18. Test B2 73% thuộc tập khác, không trộn vào biểu đồ validation. R6 train mở rộng, không gọi phép so với R0 là ablation thuần.
- Đã dựng và đọc hình toàn bộ 15 slide bằng Presentations/Artifact Session; sửa biểu đồ đường để giữ đủ 18 nhãn epoch. Đầu ra chính ở `docs/presentations/2026-11-16/bao_cao_rut_gon_15_slide/`.
- Live artifact: `artifact_F3xGEtQmhscSeALQICOUJ4n7StptZg06`. Builder cuối `outputs/presentation_scientific_20261116/build/build_compact.mjs`; trạng thái lưu `compact15.proto.json`.
- **Hoàn tất:** `docs/presentations/2026-11-16/bao_cao_rut_gon_15_slide/CameraTrapML_BaoCaoKhoaHoc_15_slide_TruocR7_v3.pptx` (2.765.940 byte).
- Đã xuất, nhập lại và xem đủ 15 slide final; 15 Notes, 4 biểu đồ native cùng 4 workbook nhúng, 2 ảnh SWG đã nhúng, 8 bảng native và sơ đồ chỉnh sửa được. Kiểm cấu trúc/geometry đạt. Cảnh báo heuristic duy nhất là hai dòng in đậm ở slide 14; đã xem hình, không tràn hoặc đè chữ.
- Receipt cuối: `outputs/presentation_scientific_20261116/build/compact15.validation-v3.json`. SHA-256: `91b9d9c99eae01d0f82309c85a1b3d8aa6a80601565c6451bb1aa57c3e51d607`.
- File đi kèm cùng thư mục: `Loi_thuyet_trinh_15_slide.md`, `HUONG_DAN.md`, `So_lieu_bieu_do.json`. Không mở giao diện PowerPoint/Word; chưa kiểm native UI; không train hoặc push.

## Khi tiếp tục sau gián đoạn

Không tạo lại bản đã hoàn tất. Dùng file v3 làm bản chính. Bản nháp 33 slide lưu ở `full33.private-draft.proto.json`; bản final 15 slide có proto `compact15.proto.json`. Proto không tự mang cache byte ảnh: `finalize_compact.mjs` đã gắn lại đúng hai ảnh nguồn trước export để ảnh đi theo PPTX. Nếu sửa, giữ đủ nhãn epoch 1–18 trong chart; không dùng category rỗng. Chưa push khi không được yêu cầu.
