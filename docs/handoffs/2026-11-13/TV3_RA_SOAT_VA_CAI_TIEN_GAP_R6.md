# TV3 rà soát huấn luyện và cải tiến R6 có giới hạn

**Đã thay đổi người phụ trách:** ngày 13/11, chủ dự án quyết định TV1 trực tiếp thực hiện, không bàn giao TV2/TV3. File này giữ làm checklist tham khảo; kế hoạch hiện hành là [TV1 R7–R9](../../plans/TV1_R7_R9_TRAIN_PLAN.md). Tên POSTW6_WD03 ở dưới đã được thay bằng kế hoạch R7; chưa có lượt train mới nào.

Ngày bàn giao: 13/11/2026. Phối hợp kiểm định: TV2. Ưu tiên có kết luận và gói bằng chứng trước buổi báo cáo 14/11. Giữ checkpoint R6 đã nghiệm thu để demo và báo cáo trong khi kiểm tra.

## 1. Chẩn đoán ban đầu

Hai hình đang vẽ đúng nhật ký R6: train loss giảm 0,4306 xuống 0,2220; validation loss giảm 0,4833 xuống khoảng 0,4225, thấp nhất 0,4211 ở epoch 13. Macro-F1 tốt nhất 86,4187%, accuracy 86,50%; epoch cuối đạt 86,2369% và 86,3333%.

Đây chưa phải bằng chứng mô hình không hội tụ. Validation đang bão hòa, còn chênh lệch train/validation cần đo lại cùng điều kiện. Mục tiêu là kiểm tra triển khai và khả năng tổng quát hóa; không ép hai đường loss gặp nhau hoặc train dài hơn chỉ để đường đẹp.

## 2. P0: kiểm tra trước khi huấn luyện mới

1. Cùng TV2 rà loss theo ảnh cha, class map, crop, metric cấp ảnh, chọn checkpoint và early stopping. Đối chiếu `R6.3h.frozen.json` với code thực tế. Giữ dữ liệu, nhãn và preprocessing đã khóa.
2. Rà đúng chế độ train/eval của từng module: chỉ hai block cuối, final norm và head được học; phần còn lại theo recipe đã khóa. Validation phải ở eval và không tính gradient. Không chỉ thêm `inference_mode()` rồi coi như đã bật eval.
3. Nạp R6 epoch 13 trong process mới và đánh giá train/validation cùng chế độ eval, tắt augmentation. Lưu `train_eval_loss`, `train_eval_accuracy`, `train_eval_macro_f1` và các chỉ số validation. Metric ở cấp ảnh; loss là mean-parent-mean-crop CE. Đây là đánh giá bổ sung tại checkpoint tốt nhất, không phải đo lại toàn bộ lịch sử.
4. Nếu phát hiện lỗi thật, sửa lỗi và gửi cách tái hiện cho TV2. Nếu lỗi làm thay đổi kết quả, ghi đính chính rõ ràng, không âm thầm thay số cũ. Không chạy thí nghiệm siêu tham số để che lỗi triển khai.

## 3. P1: bổ sung logging cho các lượt mới

Giữ nguyên `train_loss_online` đang đo trong lúc cập nhật trọng số. Với lượt mới, bổ sung đánh giá cuối epoch trên train không augmentation nếu đủ thời gian; lưu riêng với tên `train_eval_*`. Không sửa log lịch sử R6.

Schema gợi ý:

```text
run_id, epoch, seed, train_loss_online,
train_eval_loss, train_eval_accuracy, train_eval_macro_f1,
val_loss, val_accuracy, val_macro_f1,
lr_backbone, lr_head, train_images, val_images,
epoch_seconds, gpu_hours_total, best_epoch, stop_reason
```

Lưu thêm dataset/config/source/runtime hash và checkpoint hash trong metadata của run. Ghi rõ train_eval dùng toàn bộ train hay một tập con khóa sẵn. Việc đo bổ sung không được làm đổi trạng thái RNG hoặc chế độ module ở epoch kế tiếp; khôi phục đúng recipe train sau eval, kiểm tra bằng smoke run. Không thêm augmentation vào validation để giảm chênh lệch loss.

## 4. P2: một ứng viên thử có kiểm soát nếu P0 không phát hiện lỗi

Đây là **giả thuyết cần kiểm chứng**, không phải cấu hình đã được chứng minh tốt hơn: tăng weight decay để thử giảm mức khớp train. Không đổi cùng lúc LR, augmentation, số block và cách lấy mẫu.

| Thành phần | R6 đã nghiệm thu | Ứng viên đề xuất |
| --- | --- | --- |
| Run ID | R6_attempt01 | POSTW6_WD03_seed43_attempt01 |
| Khởi tạo | Toàn bộ checkpoint R0 | Cùng checkpoint R0, cùng SHA-256 |
| Dữ liệu | Train 4.246; val 600 | Giữ nguyên |
| Seed | 43 | 43 |
| Tham số học | Hai block cuối, final norm, head | Giữ nguyên |
| Optimizer | AdamW | Giữ nguyên |
| LR backbone / head | 1e-5 / 1e-4 | Giữ nguyên |
| Weight decay | 0,01 | **0,03** |
| Bias/norm không decay | Có | Giữ nguyên |
| Epoch / patience | 20 / 5 | Giữ nguyên |
| Scheduler | Warmup 2 epoch, cosine | Giữ nguyên |
| Batch ảnh / microbatch crop | 16 / 8 | Giữ nguyên |
| Augmentation | Horizontal flip 0,5 | Giữ nguyên |
| Chọn checkpoint | Macro-F1 ảnh validation, hòa lấy sớm | Giữ nguyên |

Giới hạn đề xuất: **một lượt mới, tối đa 3 giờ GPU**, dừng khi hết hạn chốt báo cáo hoặc đạt early stopping. Đây là đợt bổ sung sau W6; lịch sử **6/6 lượt W6** và ngân sách cũ vẫn giữ nguyên. Ghi ngân sách thực tế của đợt mới vào ledger riêng trước khi chạy, không tính nó vào R6 cũ. Không mở thêm nhiều thử nghiệm nối tiếp nếu lượt này không tốt hơn. Nếu không đủ thời gian chạy và để TV2 kiểm định, bỏ P2, bàn giao kết quả P0/P1 và giữ R6.

Chạy một smoke ngắn trên train trước lượt chính để kiểm finite loss, logging, lưu/nạp và resume; smoke không dùng để chọn siêu tham số. Không tiếp tục R5 FAILED dưới tên cũ. Không fine-tune từ R6 rồi trình bày như chỉ thay weight decay so với khởi tạo R0.

## 5. Điều kiện bàn giao và lựa chọn

TV2 kiểm tra độc lập trước khi đổi mô hình trong báo cáo/demo. Quy tắc cho đợt này: ứng viên có macro-F1 > **0,8641867348386344**, accuracy >= **0,865**, đúng cùng 600 ảnh validation và đủ artifact. Báo mọi thay đổi theo lớp và số ảnh R6 đúng/ứng viên sai, R6 sai/ứng viên đúng. Nếu hơn rất ít, mô tả là tăng nhỏ trên validation, chưa chứng minh cải thiện ổn định. Không coi 88% là điều kiện để chỉnh nhãn hoặc chia lại dữ liệu.

Nếu không tốt hơn, kết quả hợp lệ là **KEEP_R6** cùng bảng giải thích. Không cần phá mốc đã kiểm định trước ngày báo cáo. Nếu có lỗi kỹ thuật đã được sửa, TV2 cần đánh giá tính so sánh của các số cũ trước khi kết luận tăng điểm.

Gói trả về gồm:

- `reports/tv3/post_w6_curve_audit/REPORT.md`: lỗi đã tìm thấy hoặc không tìm thấy, chẩn đoán theo bằng chứng, thay đổi và kết luận.
- Config của run mới, log epoch gốc và CSV metric; các hình loss, accuracy, macro-F1 có nhãn tập và chế độ đo rõ ràng.
- Checkpoint tốt nhất, SHA-256, class map, source commit, dependency/runtime, preprocessing và lệnh nạp/chạy đánh giá thực tế đã thử. Trọng số lớn gửi đường dẫn hoặc Drive; không commit vào Git.
- `validation.json`, dự đoán cấp ảnh và per-class, confusion matrix, bảng so R6. Nếu không chạy P2, ghi rõ các artifact này thuộc đánh giá lại R6.
- `PROGRESS.md`: lệnh đang chạy, run_id, epoch hoàn tất, resume checkpoint/command, thời gian GPU đã dùng, bước kế tiếp. Chỉ resume khi config/data/source khớp; không âm thầm đổi điều kiện khi tiếp tục.

Dùng branch cố định của TV3, commit riêng đợt sửa và gửi commit hash, link trọng số cùng báo cáo cho TV1/TV2. Không ghi đè config FROZEN, log/checkpoint R6, kết quả R5, nhãn hoặc split. Không mở Test để chọn ứng viên.

## 6. Nguồn và phối hợp

Đường dẫn tương đối từ gốc repo:

- `configs/w6/tv3/R6.3h.frozen.json`
- `reports/tv3/w6/results/R6_attempt01/train_log.json`
- `reports/tv3/w6/results/R6_attempt01/validation.json`
- `src/training/dino_w6_r6.py`, `src/training/dino_probe.py`
- `reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md`
- [Bàn giao TV2 cùng đợt](TV2_KIEM_TRA_GAP_DUONG_HOC_R6.md).

Tham khảo nguyên tắc: [PyTorch phân biệt eval và inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html), [scikit-learn về lựa chọn mô hình và đánh giá](https://scikit-learn.org/stable/modules/cross_validation.html). Không nâng runtime đã pin chỉ để khớp phiên bản tài liệu mới.
