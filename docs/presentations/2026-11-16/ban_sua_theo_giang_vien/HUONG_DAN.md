# Bản PowerPoint theo góp ý giảng viên

Mở `CameraTrapML_BaoCao_DINOv3_TheoGopY_GiangVien_v2.pptx` để chỉnh sửa và trình bày.

## Phạm vi và bố cục

- Slide 1–4: trang bìa, bối cảnh, mục tiêu, câu hỏi và phạm vi nghiên cứu.
- Slide 5–7: khái niệm, công trình liên quan, phần cần kiểm chứng và kiến trúc DINOv3.
- Slide 8–10: dữ liệu, quy trình, thiết kế thí nghiệm và ứng dụng.
- Slide 11–14: kết quả, đồ thị huấn luyện, nhầm lẫn, tốc độ, kết luận và giới hạn.
- Slide 15: tài liệu tham khảo.

Mười slide đầu gồm bìa và ba chương đầu. Toàn bài có 15 slide. Số liệu dừng ở R6/snapshot 13/11/2026, trước lần train lại R7.

## Cách trình bày hướng nghiên cứu

Trọng tâm là ứng dụng, tinh chỉnh và đánh giá DINOv3 cho tám lớp động vật SWG. ResNet18 chỉ là mô hình nhóm đã thử ở giai đoạn đầu; kết quả thực nghiệm dẫn nhóm đến lựa chọn DINOv3. Không đặt so sánh hai kiến trúc thành mục tiêu hoặc câu hỏi nghiên cứu chính.

Cách nói gợi ý: “Ban đầu nhóm thử ResNet18. Sau khi thử DINOv3 trên cùng tập validation, nhóm thu được kết quả tốt hơn nên chọn DINOv3 làm hướng phát triển. Phần nghiên cứu tiếp theo tập trung vào cách sử dụng và tinh chỉnh DINOv3 cho dữ liệu SWG.”

Điểm R6 là accuracy 86,50% và macro-F1 86,42% trên validation, dùng khung bao chuẩn. Đây chưa phải điểm test độc lập hoặc accuracy toàn luồng có detector. R6 dùng 4.246 ảnh train; các lượt R0–R4 dùng 2.800 ảnh, nên cần nêu điều kiện này khi đọc biểu đồ.

## Chỉnh sửa trong PowerPoint

- Chữ, bảng, biểu đồ và sơ đồ đều có thể sửa. Với biểu đồ, chọn biểu đồ rồi dùng **Chart Design → Edit Data** để chỉnh dữ liệu trong workbook nhúng.
- Lời nói và nguồn đầy đủ nằm trong **Notes** từng slide. Bản văn bản riêng là `Loi_thuyet_trinh.md`.
- Có thể kéo các hộp trong sơ đồ. Kiểm tra lại đầu mũi tên sau khi di chuyển các đoạn nối thủ công.
- Logo lấy từ website chính thức VLU. Hai ảnh minh họa là ảnh SWG có khung bao chuẩn, không phải ảnh suy luận của ứng dụng.
- Kiểm tra lại tên/MSSV ở trang bìa: bản Word nguồn ghi hai thành viên cùng tên **Huỳnh Hữu Phúc**, MSSV **2474802010314** và **2474802010313**. Bản slide giữ nguyên thông tin này.
- Phạm vi thời gian chụp pilot là **07/2015–08/2020** theo metadata của 4.000 ảnh; khác ngày tổng hợp kết quả và thời gian nhóm thực hiện đồ án.

## Đồng bộ với báo cáo

Nhiệm vụ này cập nhật PowerPoint. File Word sáu trang và outline cũ vẫn giữ cách diễn đạt trước đây. Khi sửa báo cáo, dùng mục tiêu và câu hỏi tại slide 3–4 cùng lời thuyết trình tương ứng để đồng bộ theo hướng DINOv3.

Bản kiểm tra được xuất và nhập lại bằng Artifact Tool; không mở ứng dụng PowerPoint/Word trên máy trong quá trình làm.
