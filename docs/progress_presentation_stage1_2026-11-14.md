# Tiến độ làm lại PowerPoint giai đoạn 1

Yêu cầu mới ngày 14/11/2026: tạm gác chuyện train/mô hình, làm lại PowerPoint phù hợp ba chương đầu báo cáo, bổ sung biểu đồ. Không chạy train hoặc sửa code mô hình trong tác vụ này.

- Nội dung mới: 14 slide chính và 2 phụ lục. Phần chính gồm bài toán, lý thuyết, quy mô nguồn, chia tập theo địa điểm, phân bố lớp, kiểm chất lượng, phương pháp, protocol, giao diện, tiến độ và tài liệu tham khảo.
- Năm biểu đồ PowerPoint có dữ liệu nhúng: chia tập, phân bố train theo lớp, lý do cách ly ảnh, loss R6 cũ, accuracy/macro-F1 R6 cũ. Hai đường học là phụ lục lịch sử đang rà soát, không gọi là kết quả mới hay kết luận đã khóa mô hình.
- Đọc báo cáo 6 trang, summary comparison_v1/expansion, receipt TV2, train_log R6. Kiểm lại nguồn chính thức SWG, DINOv3, ResNet, Beery và MegaDetector. Dùng ảnh train SWG và ảnh QA giao diện đã có, không mở Word/PowerPoint trên màn hình.
- Builder: `outputs/presentation_stage1_20261114/build/build_stage1.mjs`, dùng Node/Python bundled từ `load_workspace_dependencies`. Không chỉnh bản slide cũ ngày 13/11.
- **Đã hoàn tất**: `docs/presentations/2026-11-14/CameraTrapML_GiaiDoan1_14-11-2026_v3.pptx`, `Loi_trinh_bay_GiaiDoan1.md` và `HUONG_DAN.md`.
- Đã export/finalize/render đủ 16 trang, kiểm nội dung từng slide, sửa mô tả ảnh chói sáng và tỷ lệ crop ảnh giao diện. Chữ, 6 bảng, 5 biểu đồ và sơ đồ là đối tượng native. Năm biểu đồ có workbook dữ liệu nhúng.
- Package/layout/chart validation PASS, 0 findings. Script `outputs/presentation_stage1_20261114/build/verify_final.py` đối chiếu toàn bộ chuỗi số của 5 biểu đồ với summary/log gốc, kiểm 16 notes và hash file final. Receipt `stage1.v3.validation.json`, tổng hợp `FINAL_QA.json` cùng thư mục build.
- Bản v2 chưa bàn giao đã chuyển về `outputs/presentation_stage1_20261114/build/stage1.v2.reviewed.pptx`; thư mục đầu ra chỉ giữ PPTX v3 và hai MD. Bản cũ ngày 13/11 nguyên vẹn. Không mở Word/PowerPoint trên giao diện, không chạy train, chưa commit/push.

Nếu hết quota: tác vụ đã hoàn thành. Đọc yêu cầu mới trước khi dựng lại. Finalizer không ghi đè output/receipt; nếu cần sửa, dùng tham số `v4` và cập nhật đường dẫn script QA tương ứng. Xem PNG ở `outputs/presentation_stage1_20261114/previews/`. Không khởi động hoặc tiếp tục R7 trong tác vụ slide này.
