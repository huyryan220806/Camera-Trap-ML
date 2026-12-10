# Rà soát TV2 tuần 4 - 23/10/2026

**Kết luận: ĐẠT kiểm tra kỹ thuật trong phạm vi bàn giao W4-02. Không phát hiện lỗi chặn nghiệm thu ở phiên bản đã kiểm tra.**

Nhánh: `feat/baseline`, commit `5fe9083367a78de8bf3ed652a6b58eb26a171e47`.
Đây là kết quả rà soát kỹ thuật, không phải chữ ký thay người dùng hoặc quyết định merge của nhóm. Chưa push/merge trong lượt này.

## Bằng chứng đã kiểm tra độc lập

| Hạng mục | Kết quả |
|---|---|
| Toàn bộ kiểm thử TV2 | 347/347 PASS, 68,363 giây |
| Khóa mô hình, quy trình và bằng chứng | 19 file giữ nguyên byte từ commit khóa trước Test |
| Hồ sơ kết quả Test | SHA-256 của 13 file khớp manifest kết quả |
| Dữ liệu Test | 600 ảnh, 680 GT crops, 495 chuỗi, 98 địa điểm, 75 ảnh/lớp |
| Ảnh Test trên máy người dùng | 600/600 khớp SHA-256 trong dữ liệu đã khóa |
| Chia tập | Không giao nhau ID, đường dẫn, chuỗi, địa điểm hoặc SHA file giữa train/val/test |
| Dự đoán Test | Đúng 1 dự đoán/ảnh; CSV khớp journal, nhãn thật, số crop và argmax |
| Chỉ số và ma trận nhầm lẫn | Tính lại độc lập từ dự đoán đã lưu, khớp số công bố |
| Hình ma trận nhầm lẫn | Đã xem trực tiếp; đủ 8 nhãn, đúng trục thật/dự đoán, tỷ lệ chuẩn hóa theo hàng |
| B2 positive control | Nạp an toàn, chạy mới trên 600 ảnh validation / 680 crop, PASS |

Nguồn: [audit Test](tv2_existing_test_audit.json), [log kiểm thử](tv2_tests.txt), [kiểm định B2](b2_verification.json).

## Kết quả Test đã xác minh

| Chỉ số | Giá trị |
|---|---:|
| Macro-F1 | 0.7263366903 |
| Macro-Precision | 0.7302792835 |
| Macro-Recall | 0.7300000000 |
| Accuracy | 0.7300000000 |
| Đúng / tổng | 438 / 600 |
| Sai | 162 |

Không chạy lại suy luận trên Test để tạo các số trên. Kiểm tra này đọc các dự đoán sẵn có, tự tính lại chỉ số và kiểm tra dữ liệu nguồn. Không đổi nhãn, loại ảnh hay điều chỉnh ngưỡng.

## Khóa trước khi chạy Test

- Commit khóa: `2a750c30c43d3b895577cf53d76f2d507321ec18`.
- Khóa tạo: `2026-10-23T06:48:53.792415+00:00`.
- Commit khóa: `2026-10-23T13:49:30+07:00`.
- Biên nhận kiểm tra trước suy luận: `2026-10-23T06:49:52.055159+00:00`.
- Bắt đầu / hoàn tất Test: `06:52:10.160808` / `06:54:23.871877` UTC cùng ngày.
- Lock SHA: `dbc7ea6e60175502607561eb2ba2107ebd965fa274b7542f123347c4737fcec7`.
- Protocol SHA: `0c0b184d79167575cc18ca5bc3dfd7047d9d9799c43daa3bdf6e44d531a91b19`.

Thứ tự trên phù hợp với lịch sử Git và hồ sơ đã lưu. Bản ghi nhóm chọn B2 có trước khóa; B3 vẫn mang trạng thái FAIL/UNRESOLVED, không bị đổi thành PASS để mở Test. Audit không thể chứng minh không từng tồn tại một lần chạy ngoài hồ sơ đã bàn giao.

## Phân biệt với B3 và demo

B2 validation chạy mới cho macro-F1 `0.7454765175212033`, accuracy `0.7466666666666667`, khớp ma trận nhầm lẫn và danh sách lỗi đã công bố. Native model và adapter TV4 có chênh lệch logits tối đa bằng 0 trên toàn bộ 680 crop. Đã kiểm tra SHA của 2.800 ảnh train và 600 ảnh validation. CPU Python 3.12.10 / PyTorch 2.8.0+cpu, 4 threads.

B3 không tái lập chính xác báo cáo gốc. TV2 đã ghi rõ và loại B3 khỏi Test theo hồ sơ quyết định nhóm. Đây là giới hạn của bàn giao TV3, không phải lý do phủ nhận kết quả B2 đã kiểm định.

Kết quả 73% accuracy là phân loại 8 lớp bằng **box ground truth**, không phải độ chính xác toàn bộ ứng dụng MegaDetector + classifier. Không so trực tiếp Test B2 với Validation B3 để chọn mô hình. Giữ cảnh báo về ảnh cùng chuỗi/địa điểm, lớp chỉ 75 ảnh Test, một cặp trùng RGB nội bộ Test và điểm softmax chưa hiệu chỉnh.

## Bàn giao tiếp

TV2 không cần train/chạy Test lại. Có thể trình nhóm nghiệm thu kỹ thuật W4-02 với các bằng chứng trên. Giữ nguyên lock, protocol, dự đoán Test và bằng chứng B3 FAIL; thêm biên nhận review mới nếu nhóm chấp thuận, không sửa lịch sử thành đã được duyệt từ trước.

Khi tích hợp vào main phải chạy lại bộ kiểm thử trên bản tích hợp, không chỉ dựa vào kiểm thử riêng từng nhánh. Lượt này chưa kiểm thử một merge W4 mới và không thay đổi main.
