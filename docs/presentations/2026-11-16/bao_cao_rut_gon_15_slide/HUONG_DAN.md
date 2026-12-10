# Báo cáo khoa học rút gọn — 15 slide

Mở `CameraTrapML_BaoCaoKhoaHoc_15_slide_TruocR7_v3.pptx`. Đây là bản theo yêu cầu mới nhất: **ba chương đầu nằm trong slide 1–10 (tính cả bìa); các chương sau cũng được rút gọn**. Bộ này thay bản nháp dài 33 slide.

| Phần | Slide | Nội dung |
|---|---|---|
| Bìa và Chương I | 1–3 | Công trình liên quan, động lực, bài toán, mục tiêu và câu hỏi nghiên cứu |
| Chương II | 4–5 | Định nghĩa, khoảng trống áp dụng, sơ đồ DINOv3 |
| Chương III | 6–10 | Dữ liệu, flowchart, huấn luyện, đánh giá và ứng dụng |
| Chương IV | 11–13 | So sánh, loss/accuracy/macro-F1, lỗi và tốc độ demo |
| Chương V | 14 | Kết luận theo câu hỏi, giới hạn, hướng phát triển |
| Tài liệu tham khảo | 15 | Nguồn khoa học và bằng chứng dự án |

Nếu thầy chỉ yêu cầu ba chương đầu, dừng ở slide 10. Toàn bài khoảng 15–18 phút; phần đầu khoảng 10–12 phút. Các con số này là thời lượng gợi ý để tập nói, không phải yêu cầu mới của giảng viên.

## Đối chiếu nhận xét giảng viên

| Nhận xét | Phần đã chỉnh |
|---|---|
| Ai đã làm đề tài này? | Slide 2 giới thiệu Norouzzadeh, Beery và giới hạn khi áp dụng kết quả sang SWG; slide 5 giải thích DINOv3 |
| Tổng quan, motivation, problem statement, bằng chứng | Slide 2 có quy mô SWG, ảnh thật và bài toán tám lớp ở địa điểm mới |
| Mục tiêu chính/phụ và câu hỏi gần với nhu cầu người dùng | Slide 3 nối từng mục tiêu với câu hỏi và phép kiểm chứng |
| Chương II phải định nghĩa, chỉ rõ gap | Slide 4 định nghĩa tác vụ, backbone, cách học và khoảng trống áp dụng |
| Flowchart chuẩn | Slide 7 và 10 dùng hình bắt đầu/kết thúc, dữ liệu vào, xử lý, quyết định và mũi tên có nhãn |
| Method hoàn chỉnh | Slide 6–10 nối điều kiện dữ liệu, split, cấu hình, loss, gộp crop, chọn checkpoint và ứng dụng |
| Kiến trúc DINOv3, ứng dụng và đánh giá | Slide 5 có luồng tensor; slide 8–10 nêu cách thích nghi, đánh giá và duyệt |

## Trước khi trình bày

- Điền tên/MSSV và giảng viên ở bìa. Đề tài đầy đủ nằm trong lời mở đầu ở Notes.
- Đọc `Loi_thuyet_trinh_15_slide.md`; lời nói và tài liệu đầy đủ cũng nằm trong Notes của PowerPoint.
- Bảng, biểu đồ và sơ đồ là đối tượng có thể chỉnh sửa. Biểu đồ có workbook dữ liệu nhúng; `So_lieu_bieu_do.json` lưu số liệu đối chiếu.
- Nội dung khóa tại snapshot **13/11/2026, đến R6, trước R7 và đợt sửa overfitting**. Không có kết quả train lại sau mốc này.
- 86,50% accuracy và 86,42% macro-F1 là **validation classifier dùng GT box**, không phải Test mới hoặc accuracy toàn website. R6 dùng train mở rộng và mới có một seed hoàn tất.
- Hai đường loss đo khác điều kiện; không kết luận nguyên nhân overfitting chỉ từ khoảng cách. Log R6 không có train accuracy/macro-F1 nên không dựng thêm đường đó.
- MDv5a đã dùng SWG khi huấn luyện. Điểm top 3 chưa được hiệu chỉnh; không phát hiện box không đồng nghĩa ảnh trống.

## Phân chia nói gợi ý

TV1: slide 1–3 và 6–7. TV2: slide 4, 9 và phần kiểm định. TV3: slide 5, 8, 11–12. TV4: slide 10, 13–15. Có thể điều chỉnh theo thành viên thực tế trình bày.
