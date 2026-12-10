# TV2 kiểm tra gấp đường học và phép đánh giá R6

**Đã thay đổi người phụ trách:** ngày 13/11, chủ dự án quyết định TV1 trực tiếp thực hiện, không bàn giao TV2/TV3. File này giữ làm checklist tham khảo; kế hoạch hiện hành là [TV1 R7–R9](../../plans/TV1_R7_R9_TRAIN_PLAN.md). Không hiểu các yêu cầu bàn giao dưới đây là phân công còn hiệu lực.

Ngày bàn giao: 13/11/2026. Ưu tiên hoàn thành kiểm tra trước buổi báo cáo 14/11. Người phối hợp: TV3. Đây là yêu cầu rà soát bổ sung sau tuần 6; chưa có lỗi huấn luyện nào được xác nhận chỉ từ hai biểu đồ.

## 1. Vấn đề cần kết luận đúng

Train loss tiếp tục giảm, validation loss giảm rồi gần như đi ngang. Accuracy và macro-F1 validation dao động trong khoảng hẹp ở cuối lượt chạy. Không yêu cầu hai đường loss phải chạm nhau; không kết luận “không hội tụ” hoặc “overfit nặng” chỉ từ khoảng cách này. Cần phân biệt bão hòa validation, chênh lệch dữ liệu giữa địa điểm, khớp quá mức và lỗi triển khai.

| Mốc R6 | Train loss trong epoch | Validation loss cuối epoch | Accuracy validation | Macro-F1 validation |
| --- | ---: | ---: | ---: | ---: |
| Epoch 1 | 0,430585 | 0,483298 | 84,3333% | 84,3085% |
| Epoch 13, checkpoint được chọn | 0,235910 | 0,421107 | 86,5000% | 86,4187% |
| Epoch 18, cuối lượt chạy | 0,222018 | 0,422491 | 86,3333% | 86,2369% |

R6 đã khởi tạo từ checkpoint R0, không học từ đầu. Train loss được tính khi trọng số đang cập nhật và có augmentation; validation loss tính cuối epoch trong chế độ đánh giá. Hai đại lượng chưa được đo cùng điều kiện. Nhật ký cũ không lưu train accuracy. Không tạo thêm số liệu lịch sử nếu không có checkpoint tương ứng.

## 2. Làm trước, dự kiến 60–120 phút

1. Đối chiếu 18 dòng epoch với config, checkpoint tốt nhất và `validation.json`. Xác nhận epoch 13 được chọn theo macro-F1, epoch 11 cùng accuracy nhưng macro-F1 thấp hơn, sau đó dừng vì 5 epoch không cải thiện. Kiểm tra hình dùng giá trị gốc và trục accuracy chỉ phóng khoảng 83–88%.
2. Rà loss: trung bình CE theo crop trong từng ảnh, rồi theo ảnh cha; mẫu cuối batch dùng mẫu số thật. Metric tính trên 600 ảnh/680 GT crop, không cộng crop như các ảnh độc lập. Kiểm tra class map, thứ tự mẫu và quy tắc gộp trung bình vector điểm.
3. Rà evaluation: `model.eval()` và chế độ không tính gradient; không augmentation ngẫu nhiên trên validation; không đổi preprocessing RGB, resize uint8 256, chuẩn hóa, crop hoặc EXIF. `inference_mode()` tự nó không thay cho `eval()`; xem tài liệu PyTorch ở cuối file.
4. Yêu cầu TV3 tạo một lần đánh giá checkpoint R6 epoch 13 trên **toàn bộ train 4.246 ảnh và validation 600 ảnh**, cùng chế độ eval, không augmentation. TV2 kiểm tra lại đầu ra. Ghi rõ đây là số đo mới tại một checkpoint, không phải train accuracy lịch sử theo 18 epoch. Nếu chỉ đủ thời gian chạy tập con train, phải khóa danh sách và ghi số lượng; không trình bày nó như toàn bộ train.
5. Dùng các dự đoán hiện có rà lớp mang lớn, cầy vòi hương, cầy vòi mốc và thỏ vằn; báo support, precision, recall, F1 và lỗi ghép cặp. Giữ nhãn gốc. Chưa cần chạy thêm bootstrap hoặc mở Test trong lượt rà gấp.

## 3. Quyết định sau kiểm tra

| Phát hiện | Cách xử lý |
| --- | --- |
| Lỗi metric, crop, eval hoặc nạp checkpoint | Gửi TV3 lỗi tái hiện tối thiểu và bằng chứng; sửa rồi đánh giá lại đúng các checkpoint bị ảnh hưởng. Giữ kết quả cũ và đánh dấu phần cần đính chính. |
| Pipeline đúng, validation bão hòa | Ghi kết luận theo bằng chứng; có thể giữ R6. Khoảng cách loss không tự chứng minh mô hình hỏng. |
| TV3 có ứng viên mới | Replay trong process mới; so cùng 600 ảnh, cùng đơn vị metric và điều kiện dữ liệu. Không thay mốc báo cáo chỉ vì đường vẽ đẹp hơn. |
| Chưa đủ thời gian hoặc ứng viên không tốt hơn | Giữ R6 đã kiểm định cho buổi báo cáo, ghi rõ kết quả rà soát và giới hạn. |

Tiêu chí cân nhắc ứng viên mới: macro-F1 validation cao hơn **0,8641867348386344**, accuracy không thấp hơn **0,865**, artifact đầy đủ và replay đạt. Đây là quy tắc chọn ứng viên cho đợt này, không phải bằng chứng cải thiện có ý nghĩa thống kê. Nếu chỉ hơn 1–2 ảnh, mô tả mức tăng nhỏ trên validation đã tái sử dụng. Báo riêng mọi lớp bị giảm; không bỏ qua lớp khó để chọn mô hình.

## 4. Bàn giao lại

- `reports/tv2/post_w6_curve_audit/REPORT.md`: checklist, phát hiện, đường dẫn bằng chứng, kết luận `KEEP_R6`, `FIX_REQUIRED` hoặc `CANDIDATE_ACCEPTED` và lý do.
- `checkpoint_eval_comparison.csv`: checkpoint/seed, split, số ảnh/crop, CE, accuracy, macro-F1, precision/recall, thời điểm và chế độ đo. Cột nào chưa đo ghi NA.
- Nếu có ứng viên: `replay_receipt.json`, bảng per-class, ma trận nhầm lẫn và so sánh đúng/sai từng ảnh với R6. Ghi SHA-256 checkpoint, manifest, config, source và runtime thực tế.
- Một đoạn 5–8 câu để TV1 đưa vào báo cáo; nói đúng mức bằng chứng, không tuyên bố đạt 88% hoặc SOTA nếu chưa đo được.

Không cần sửa mô hình nếu không có lỗi hoặc bằng chứng ứng viên tốt hơn. Không thay nhãn/split, không dùng Test chọn cấu hình, không ghi đè kết quả R6 hoặc lịch sử R5 thất bại. Dùng branch cố định của TV2, commit riêng cho đợt rà này và gửi lại commit hash cho TV1.

## 5. Nguồn phải đọc

Các đường dẫn sau tương đối từ thư mục gốc repo:

- `reports/tv3/w6/results/R6_attempt01/train_log.json`
- `reports/tv3/w6/results/R6_attempt01/validation.json`
- `configs/w6/tv3/R6.3h.frozen.json`
- `src/training/dino_w6_r6.py`, `src/training/dino_probe.py`
- `reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md`
- `reports/tv1_w6/REPORT.md`
- `docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md`

Tài liệu đối chiếu: [PyTorch inference_mode và eval](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html), [scikit-learn về đánh giá và rủi ro tái sử dụng dữ liệu](https://scikit-learn.org/stable/modules/cross_validation.html). Repo đang pin runtime cũ; dùng tài liệu để kiểm tra nguyên tắc, không nâng phiên bản thư viện trong đợt sửa gấp.
