# TV2 — tiếp nhận kiểm định R7 và quyết định thí nghiệm

**Ngày 15/11/2026. Chủ phần kiểm định: TV2; phối hợp trực tiếp TV3.** TV1 đã chuyển toàn bộ việc vận hành mô hình cho hai thành viên. Nhánh làm việc: `feat/baseline`. Đọc [bàn giao chung](README_BAN_GIAO_TV2_TV3.md) trước khi bắt đầu.

## Hiện trạng phải giữ đúng khi báo cáo

- R7_attempt01 dừng do `BudgetExceeded` sau 3 giờ, đã hoàn tất 11 epoch; best epoch 11. Không gọi đây là lỗi hội tụ hoặc CUDA khi chưa có bằng chứng.
- Train eval accuracy 93,31%, macro-F1 93,38%; validation accuracy 86,50%, macro-F1 86,3925%. Gap accuracy 6,81 điểm phần trăm. Validation loss từ 0,483317 xuống 0,424060. Các số này là kết quả đã lưu, chưa replay độc lập R7.
- R6: validation accuracy 86,50%, macro-F1 86,4187%. R7 hiện chưa vượt R6; chênh lệch rất nhỏ không chứng minh hai mô hình tương đương về thống kê.
- R7 hiện dropout `p=0`, drop path 0, linear head không dropout. Không thể “giảm p” thêm. TV2 xác nhận với thầy mô hình/lớp nào và ý nghĩa tham số: drop probability hay keep probability; lưu nguyên câu trả lời và quyết định thí nghiệm.

## A. Kiểm nhận — làm trước khi yêu cầu TV3 train thêm

1. Kiểm SHA ZIP và từng tệp theo `PACKAGE_CONTENTS.json`. Kiểm best R7 SHA:

   ```text
   8fcb6da373290a0a2da17ca8057bb7ad45792ddedb5ecc66760722d340c5de28
   ```

2. Đọc `reports/post_w6/handoff_2026-11-15/R7_STATUS_AUDIT.json`, `DROPOUT_AUDIT.json`, `outputs/post_w6/usage.json`, binding/config/log của R7. Phân biệt bằng chứng lịch sử với kiểm định do TV2 chạy mới.
3. Đối chiếu 4.246 ảnh/4.729 crop train, 600 ảnh/680 crop validation, 8 lớp và class map. Dữ liệu `train_expansion_w6_v1` đã có receipt phê duyệt TV2. Không sửa split/nhãn, loại ảnh dự đoán sai hoặc mở Test để tìm cấu hình.
4. Kiểm checkpoint/binding/source hiện có. Code R7 chưa push; nhận overlay trong ZIP, không chỉ pull GitHub rồi kết luận thiếu checkpoint/code.

## B. Replay và kiểm tra nghi ngờ overfitting

Phối hợp TV3 tạo entrypoint replay có ghi đầy đủ runtime máy nhận. CLI cũ yêu cầu binding giống tuyệt đối; khác GPU/OS/Git HEAD có thể bị từ chối. Không sửa binding cũ để qua gate. Tên evaluator mới phải là TV2, không giữ nhãn `TV1 fresh process` rồi gọi đó là review độc lập.

Chạy process mới nạp **best epoch 11**, đánh giá train và validation cùng `eval`, không augmentation, không optimizer update. Ghi checkpoint SHA, preprocessing, image/crop support, class map, code hash, runtime và dự đoán từng ảnh. Cùng runtime dùng tiêu chí replay đã khóa; khác runtime phải công bố sai lệch logits/nhãn/metrics thực tế và lý do chấp nhận, không hứa bitwise identical.

Đầu ra phân tích:

- Bảng train/validation loss, accuracy, macro-F1; per-class precision/recall/F1/support và confusion matrix cho validation.
- Hình loss, accuracy, macro-F1 từ log epoch thật. `train_loss_online` có augmentation và cập nhật tham số; so gap chính bằng `train_eval_loss` với `validation_loss`.
- Mẫu sai/đúng có ID: nhầm lớp, ảnh đêm, che khuất, crop chưa tốt, khác địa điểm; mỗi ví dụ có giải thích giới hạn, không sửa nhãn để cải thiện điểm.
- Nếu có checkpoint R6 đúng SHA, replay cùng cách đo để so R6/R7. Nếu chỉ có `validation.json` R6, có thể đối chiếu dự đoán theo ID nhưng ghi rõ là **phân tích dự đoán đã lưu**, không phải replay checkpoint R6.
- Khi đối chiếu R6/R7, kiểm cùng 600 ID và nhãn, báo số ảnh sửa đúng / làm sai thêm. Nếu ước lượng độ bất định, ưu tiên nhóm theo địa điểm/chuỗi và nêu giới hạn số nhóm; không coi ảnh liên tiếp là quan sát độc lập.

Kết luận theo bằng chứng: có gap tổng quát hóa, validation plateau/tăng/giảm thế nào, có lỗi code hay chưa, lớp nào hạn chế. Không yêu cầu train loss và val loss phải trùng nhau; không gọi plateau là mất hội tụ.

## C. Chốt thử nghiệm với TV3

Lập một `EXPERIMENT_DECISION.md` trước run mới: câu hỏi, mô hình gốc, đúng một thay đổi chính, seed, dữ liệu, điểm chọn checkpoint (macro-F1 validation), thời gian, điều kiện dừng và tiêu chí nghiệm thu. Khi nhiều thay đổi là bắt buộc, ghi rõ kết quả không tách được tác động riêng của dropout.

- Nhánh ưu tiên: kiểm checkpoint hiện có; nếu cần tiếp tục R7, dùng continuation có parent checkpoint và ledger cũ được bảo toàn.
- Chỉ chạy ablation dropout sau khi biết chính xác tham số thầy yêu cầu. `p=0` hiện tại không hỗ trợ một phép giảm. Nếu thống nhất **thêm** dropout, gọi đúng là thêm regularization và có cấu hình/run mới.
- Cấu hình mới nên khởi tạo cùng R0 khi mục tiêu là so sánh công bằng một thay đổi. Tiếp tục từ R7 là thí nghiệm khác, phải ghi nguồn khởi tạo.
- Chốt số lượt và thời hạn với TV3; không đổi seed vô hạn để tìm điểm 88%. Giữ Test ngoài vòng chọn mô hình.

## Bàn giao và tiêu chí hoàn thành

Lưu ở `reports/post_w6/tv2/`: `INTAKE_REVIEW.md`, `R7_REPLAY.json`, `R7_GENERALIZATION_REVIEW.md`, bảng per-class/confusion, `EXPERIMENT_DECISION.md` và `FINAL_RECOMMENDATION.md`.

- [ ] Kiểm nhận đủ code/ảnh/checkpoint, xác minh hash và support.
- [ ] Ghi rõ ý thầy về dropout và giá trị thực tế của đúng mô hình.
- [ ] Replay R7 độc lập hoặc báo chính xác bước còn thiếu; không cấp PASS giả.
- [ ] Chỉ rõ ứng viên nào đạt/chưa đạt, từ validation hay Test, artifact nào được dùng cho báo cáo/demo.
- [ ] Review PR TV3; commit báo cáo lên nhánh TV2, không đưa `.pt` và ảnh vào Git thường.

Nếu chưa có ứng viên được kiểm định kịp ngày báo cáo, ghi R7 đang kiểm định và giữ mô hình đã được nghiệm thu. TV1 nhận kết luận, không cần trực tiếp cài môi trường hay chạy lại thay TV2/TV3.
