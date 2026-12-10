# Chỉnh sửa slide CameraTrapML

Mở [CameraTrapML_TienDo_27-10-2026_MucTieu88_v3.pptx](CameraTrapML_TienDo_27-10-2026_MucTieu88_v3.pptx)
bằng PowerPoint. Đây là bản đã sửa slide 11–12 về DINOv3 và mục tiêu accuracy
≥88%; file không có hậu tố `MucTieu88_v3` là bản thiết kế ban đầu.

- Bản thiết kế gồm 12 slide, khổ 16:9, tông xanh rừng và nền kem. Font Arial.
- Chữ, sơ đồ xử lý và 4 bảng đều sửa trực tiếp được.
- Ba biểu đồ ở slide 4, 6, 7 là biểu đồ gốc của PowerPoint, có bảng dữ liệu nhúng. Bấm phải vào biểu đồ → **Edit Data** để xem/sửa dữ liệu. Dữ liệu phần trăm lưu dạng 0–1, ví dụ 0,7455 hiển thị 74,55%.
- Mở **Notes** phía dưới slide để xem lời thuyết trình và nguồn số liệu. Dự kiến nói khoảng 10–12 phút, gồm demo ngắn.
- Ảnh camera trap và screenshot là ảnh nhúng, có thể đổi kích thước hoặc thay bằng **Change Picture**. Box trong ảnh mẫu không phải đối tượng chỉnh sửa riêng.
- Bạn có thể thêm tên thành viên/mã lớp ở trang bìa, đổi màu hoặc rút gọn lời trên slide theo cách nói của nhóm.

## Nội dung lời nói đã cập nhật ngày 26/10

[Outline](../01_outline_slide_tien_do.md) và [lời trình bày](../02_noi_dung_trinh_bay.md)
đã cập nhật kế hoạch thử model mới và việc TV4 trở lại làm giao diện. Bản PPTX
`MucTieu88_v3` mới thay slide 11–12; các slide 1–10 vẫn giữ thiết kế/nội dung gốc.
Khi chỉnh lại theo ý nhóm, đồng bộ thêm:

- **Slide 3:** tuần 5 thử DINOv3 và cải thiện UI; tuần 6 kiểm chứng và bàn giao.
- **Slide 9:** TV4 đã trở lại tiếp nhận ứng dụng; ghi đúng việc TV1 đã hỗ trợ trước đó.
- **Slide 10:** UI mới, DINOv3 và lô/CSV là phần kế hoạch; chưa trình bày như đã hoàn thành.
- **Slide 11:** TV4 ưu tiên làm đẹp UI trên B2, sau đó nối model đạt kiểm định; lô/CSV tùy thời gian.

Nếu chưa sửa kịp các dòng này trên slide, nói bổ sung theo file lời trình bày.
Lượt cập nhật Markdown này không thay đổi file PowerPoint.

## Các số liệu cần giữ nhất quán

| Nội dung | Giá trị |
| --- | --- |
| Tiến độ | Đầu ra chính của 4/6 tuần, không phải phép đo 67% tổng công sức |
| Dữ liệu thực nghiệm | 4.000 ảnh gốc, 8 lớp; train 2.800 / validation 600 / test 600 |
| B1 validation macro-F1 | 56,25% |
| B2 validation macro-F1 | 74,55% |
| B2 Test macro-F1 | 72,63% |
| B2 Test accuracy | 73,00%, tương đương 438/600 ảnh đúng |
| Test B2 | Dùng GT boxes, khác luồng demo dùng MegaDetector |
| B3 | Còn sai khác tái lập, ngoài Test và demo |
| Benchmark demo | Warm mean 5,55 giây/ảnh; lần đầu nạp 18,08 giây; CPU, batch 1 |
| Hướng tuần 5 | DINOv3 ViT-S/16, DINOv2 dự phòng; chưa có kết quả của nhóm |
| Mục tiêu mới | Accuracy top-1 ≥88% cấp ảnh, 8 lớp, GT boxes; là mục tiêu, không phải kết quả/SOTA |
| So sánh cải tiến | Cùng dữ liệu/cách đo; nếu chưa có test mới phù hợp chỉ báo validation và giữ Test B2 cũ |

Biểu đồ làm tròn để trình bày; nguồn đầy đủ nằm trong Notes. Không đổi số liệu chỉ để biểu đồ đẹp hơn. Lưu ý MegaDetector đã dùng SWG khi huấn luyện và điểm softmax chưa phải xác suất được hiệu chỉnh.

Tài liệu lời nói chi tiết: [02_noi_dung_trinh_bay.md](../02_noi_dung_trinh_bay.md).
