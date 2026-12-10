# Bộ báo cáo và slide CameraTrapML

Mốc số liệu: 13/11/2026, sau khi tích hợp tuần 6 vào main (`bda4eaa`). Tài liệu bằng tiếng Việt; thông tin cá nhân và giảng viên để nhóm tự điền.

## Dùng file nào?

| Buổi báo cáo | Word | PowerPoint |
| --- | --- | --- |
| 14/11, giai đoạn 1 | [Ba phần đầu, 3 trang](CameraTrapML_GiaiDoan1_BaPhanDau_IEEE.docx) | [11 slide](../../presentations/2026-11-13/slides/CameraTrapML_GiaiDoan1_14-11-2026.pptx) |
| 16/11, kết thúc | [Bản đầy đủ mới, 6 trang](CameraTrapML_BaoCaoDayDu_6Trang_IEEE.docx) | [17 slide](../../presentations/2026-11-13/slides/CameraTrapML_BaoCaoKetThuc_16-11-2026.pptx) |

Số trang đã gồm tài liệu tham khảo. Bản đầy đủ mới có đúng 6 trang theo mẫu IEEE hai cột, thêm bốn biểu đồ từ số liệu đã ghi: train/validation loss, accuracy và macro-F1 validation theo epoch, so sánh mô hình, precision/recall/F1 từng lớp. Nhật ký R6 không lưu train accuracy. Bản 5 trang cũ được giữ riêng để đối chiếu; nên dùng bản có `6Trang` trong tên khi nộp kết thúc.

Bản đầy đủ có I. Giới thiệu, II. Cơ sở lý thuyết và nghiên cứu liên quan, III. Phương pháp, IV. Thực nghiệm và thảo luận, V. Kết luận. Bản giai đoạn một giữ I–III và tài liệu tham khảo. Bộ slide hiện vẫn là bản đã bàn giao trước khi thêm các đường học vào Word; số liệu kết quả chính không thay đổi.

## Trước khi nộp

1. Điền tên, MSSV, đơn vị và email của bốn thành viên, tên giảng viên ở phần đầu Word. Thay ô thông tin nhóm và giảng viên ở slide bìa. Xóa các dấu ngoặc giữ chỗ sau khi điền.
2. Đọc lại theo cách diễn đạt của nhóm. Các số liệu, điều kiện đánh giá và giới hạn cần giữ đúng ý nghĩa.
3. Kiểm tra Print Preview sau khi điền thông tin. Tên dài, thêm nội dung hoặc khác phiên bản Word có thể làm đổi ngắt trang. Giữ A4, thân bài hai cột và giới hạn 6 trang. Không thêm bìa riêng vào bài IEEE nếu thầy không yêu cầu.
4. Lưu bản chỉnh sửa bằng tên mới để giữ lại bản gốc. Khi nộp PDF, xuất từ bản Word đã điền thông tin và xem lại tất cả các trang.

Hai bản được tạo và kiểm tra bằng công cụ chạy nền, không mở Word trên màn hình. File mẫu cũ ở Downloads không còn tại đường dẫn được cung cấp, nên đã dùng lại mẫu IEEE A4 từ [IEEE Burkina Faso](https://ieee-bf.org/wp-content/uploads/2024/06/conference-template-a4.docx). Kiểu chữ, khổ giấy và hệ cột dựa trên mẫu này; không khẳng định đây là cùng một file byte với bản Downloads cũ.

## Tập thuyết trình và chỉnh slide

- [Lời nói gợi ý cho giai đoạn một](../../presentations/2026-11-13/02_loi_thuyet_trinh_giai_doan_1.md).
- [Lời nói gợi ý cho báo cáo kết thúc](../../presentations/2026-11-13/03_loi_thuyet_trinh_ket_thuc.md).
- Mỗi slide cũng có lời nói và nguồn trong Notes. Có thể mở phần Notes dưới slide hoặc dùng Presenter View khi thuyết trình.
- Chữ, bảng, sơ đồ và biểu đồ là các đối tượng chỉnh sửa được. Chọn biểu đồ rồi dùng Edit Data để sửa dữ liệu; bảng dữ liệu biểu đồ được nhúng trong PPTX. Số trong biểu đồ được làm tròn để hiển thị, báo cáo gốc của dự án giữ số đầy đủ.
- Ảnh minh họa là ảnh SWG và ảnh giao diện QA của nhóm. Ảnh giao diện ghi ngày 11/11, trước mốc merge cuối; chú thích đã nêu rõ thời điểm.

Gợi ý thời lượng: khoảng 8–10 phút cho giai đoạn một; 12–15 phút cho bản kết thúc, chưa tính hỏi đáp. Nếu thầy cho ít thời gian hơn, trình bày ngắn phần cơ sở lý thuyết và dành thời gian cho dữ liệu, phép so sánh, kết quả và giới hạn. Có thể giữ slide chi tiết làm phần trả lời câu hỏi.

## Các ý cần nói chính xác

- R6 đạt **accuracy 86,50%, macro-F1 86,42% trên 600 ảnh validation**, dùng vùng GT chuẩn và gộp kết quả ở cấp ảnh.
- So với R0 DINOv3 LP, R6 đúng thêm 12 ảnh, tăng 2,00 điểm phần trăm accuracy. Train đã tăng từ 2.800 lên 4.246 ảnh, nên không quy toàn bộ mức tăng cho riêng kiến trúc hoặc riêng dữ liệu.
- R6 mới có một seed trên train mở rộng hoàn thành. Ba seed R2/R3/R4 thuộc train gốc; không gộp R6 vào trung bình này. R5 thất bại, không có điểm cuối được nghiệm thu.
- DINOv3 chưa có kết quả Test độc lập. Kết quả Test 73,00% accuracy là của B2, thuộc tập khác; không lấy hai số này trừ trực tiếp để kết luận mức cải thiện Test.
- DINOv3 là mô hình nền tảng hiện đại. Đồ án chưa có bằng chứng đạt SOTA trên SWG và chưa đạt mục tiêu accuracy 88%.
- Điểm classifier chưa hiệu chỉnh. Điểm thấp đưa vào bước cần kiểm tra; không suy ra loài lạ. Detector bỏ sót vẫn cần được ghi nhận và chưa nằm trong accuracy phân loại GT.
- Benchmark tốc độ ghi cấu hình CPU và cỡ lô cụ thể. Tổng 144 request xuất phát từ 24 ảnh, không phải 144 ảnh độc lập. 551 kiểm thử phần mềm không phải 551 ảnh đánh giá mô hình.

## Nguồn nội dung và tiến độ

[Nội dung Markdown mới của bản 6 trang](noi_dung_bao_cao_6_trang.md) là bản thuận tiện để rà câu chữ. [PROGRESS.md](PROGRESS.md) lưu trạng thái, đường dẫn builder và các bước tiếp tục nếu phiên làm việc bị gián đoạn. Word và Markdown không đồng bộ tự động sau khi người dùng sửa bằng tay.
