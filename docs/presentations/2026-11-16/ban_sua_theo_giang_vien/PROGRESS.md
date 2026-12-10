# Tiến độ làm lại PowerPoint ngày 16 tháng 11 năm 2026

Yêu cầu mới: tạo PowerPoint theo outline và góp ý giảng viên; người dùng sẽ chỉnh lại. Đổi cách đặt vấn đề: ResNet18 là mô hình thử ban đầu, kết quả dẫn đến việc chọn DINOv3. Trọng tâm nghiên cứu là ứng dụng, tinh chỉnh và đánh giá DINOv3 cho tám lớp SWG. Không đặt so sánh ResNet18 với DINOv3 thành mục tiêu hoặc câu hỏi nghiên cứu chính.

Giữ 15 slide tổng cộng, 10 slide đầu gồm bìa và ba chương đầu. Kết quả chỉ đến R6/snapshot 13/11/2026. Không train hoặc thay mô hình. Không mở PowerPoint/Word trên màn hình.

Đã đọc deck nguồn, outline, số liệu, báo cáo Word và hướng dẫn Presentations. Phiên Artifact Session không kết nối được native host; chuyển sang API JavaScript Artifact Tool với runtime Codex để xuất PPTX theo workflow file.

Đã lấy logo nguyên bản từ website chính thức VLU. Tên/MSSV và giảng viên giữ theo bản Word người dùng đã điền. Hai TV có cùng tên Huỳnh Hữu Phúc nhưng khác MSSV trong file nguồn; không tự suy đoán sửa.

Đã kiểm datetime tập pilot: 18/07/2015–20/08/2020. Slide phạm vi dùng thời gian thực tế theo manifest, không dùng tên trang LILA “2018–2020” làm giới hạn ngày chụp của tập con.

Builder: `outputs/presentation_revision_20261116/build/build_revision.mjs`. Đã hoàn thành 15 slide, Notes, bảng và biểu đồ native, hai flowchart và kiến trúc DINOv3 chỉnh sửa được.

## Đã hoàn thành

1. Xuất candidate v3, sửa nhãn nút dừng ở flowchart và tách ghi chú số ảnh khỏi chú giải biểu đồ.
2. Finalize bằng helper: đủ 15 slide, 15 Notes, font Arial, 5 bảng native, 3 biểu đồ native và 3 workbook nhúng; kiểm cấu trúc và hình học đều pass, không có finding.
3. Nhập lại PPTX cuối và render toàn bộ. Đã xem riêng từng slide. Sau sửa cuối, 14 ảnh render giống hệt bản đã xem; slide 10 đã xem lại và nhãn kết thúc nằm gọn trong hình elip.
4. Đã có `HUONG_DAN.md`, `Loi_thuyet_trinh.md` và `So_lieu_bieu_do.json`. Hướng dẫn chỉ rõ bản Word cũ còn mục tiêu/câu hỏi trước đây. Không sửa Word trong nhiệm vụ này.
5. Bản bàn giao: **CameraTrapML_BaoCao_DINOv3_TheoGopY_GiangVien_v2.pptx**.

Receipt: `outputs/presentation_revision_20261116/build/final.validation-v2.json` và `qa-final.json`. Ảnh kiểm tra: `outputs/presentation_revision_20261116/previews_final_v2`.

SHA-256 bản bàn giao: `6c46d0fa9e36263042fc7fbeaa20602d2fbbf7f3ef00b15147d26028a8409436`.

Không còn bước sửa slide nào đang chạy. Chưa push GitHub, không train mô hình và không mở PowerPoint/Word. Người dùng có thể mở bản v2 để chỉnh trực tiếp.

Runtime: `C:/Users/loval/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe`. Đã chạy artifact mark đúng một lần cho nhiệm vụ này. Không chạy lại mark khi tiếp tục.
