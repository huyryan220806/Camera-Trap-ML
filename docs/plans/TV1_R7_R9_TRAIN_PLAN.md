# TV1 trực tiếp huấn luyện và đánh giá R7–R9

> **Lưu trữ — thay thế ngày 15/11/2026:** TV1 đã chuyển toàn bộ vận hành cho TV3 và kiểm định cho TV2. R7 đã chạy 11 epoch, dừng vì trần 3 giờ; các câu “chưa train” và phân công TV1 bên dưới là lịch sử ngày 13/11. Dùng [bàn giao mới](../handoffs/2026-11-15/README_BAN_GIAO_TV2_TV3.md). Không chạy tiếp theo kế hoạch cũ nếu chưa đọc giới hạn thời gian/binding trong bàn giao.

Cập nhật 13/11/2026 theo quyết định của chủ dự án: **TV1 trực tiếp phụ trách, không bàn giao TV2/TV3**. Hai tài liệu bàn giao trước đây chỉ còn là checklist tham khảo. R7 đã có CLI/config riêng; **chưa train R7 chính thức**. Hướng dẫn chạy: [TRAIN_R7_TV1.md](../TRAIN_R7_TV1.md). R8/R9 vẫn là kế hoạch.

## Mục tiêu và cách hiểu hai đường học

R6 có train loss giảm 0,4306 xuống 0,2220, validation loss giảm rồi gần như đi ngang quanh 0,42. Checkpoint epoch 13 đạt accuracy 86,50%, macro-F1 86,4187% trên validation. Có thể có khoảng cách tổng quát hóa, nhưng hai đường này chưa đủ chứng minh lỗi code hoặc mô hình không hội tụ: train loss đo trong lúc cập nhật tham số, có augmentation; validation đo cuối epoch ở eval. Không yêu cầu hai loss bằng nhau.

Mục tiêu là tìm một ứng viên tốt hơn **trong ngân sách thử nghiệm xác định**, không chạy vô hạn tới khi xuất hiện seed có điểm đẹp. Càng dùng cùng 600 ảnh validation để lựa chọn nhiều lần, điểm tốt nhất càng có nguy cơ lạc quan. Giữ R6 làm mốc báo cáo và demo cho đến khi ứng viên mới đủ bằng chứng.

## 1. Đo lại R6 trước

Nạp checkpoint epoch 13, đánh giá toàn bộ 4.246 ảnh train và 600 ảnh validation trong cùng chế độ eval, không augmentation. Ghi loss, accuracy, macro-F1, số ảnh/crop và per-class. Không mở Test.

Số đo này trả lời khoảng cách train–validation khi điều kiện suy luận tương đương. Nó không tái tạo train accuracy của các epoch cũ; muốn dựng đường đó phải có checkpoint của từng epoch. Nếu chỉ đo một tập con train, khóa danh sách và ghi rõ support.

## 2. Phần code đã triển khai cho R7

Qua rà mã nguồn hiện tại:

- `src/training/dino_w6_r6.py` giới hạn `run_id` tới R6, seed, số block và optimizer của recipe R2. Không chỉ sửa JSON sang R7 rồi dùng CLI cũ.
- `src/training/dino_w6_control.py` dùng registry W6, phê duyệt TV2/TV3 và trần sáu lượt. Không xóa lịch sử hoặc giả mạo phê duyệt để mở thêm lượt.
- `Classifier.train()` đã giữ phần đóng băng ở eval. `backward_parent_batch()` đã cân bằng loss theo ảnh cha. Đây là kết quả rà tĩnh, chưa thay thế kiểm thử hoặc replay trên máy TV1.

Đã tạo CLI/module **post_w6 riêng**, dùng lại hàm đã kiểm định khi phù hợp, đồng thời giữ source W5/W6 đã khóa. Chủ đợt mới là TV1; không cần luồng bàn giao cho người khác. Các kiểm tra dữ liệu, checkpoint, runtime và khả năng tái lập vẫn giữ.

Đầu ra code bắt buộc trước khi chạy chính thức:

1. Nhận run ID mới, config mới, ledger và output riêng; không ghi vào registry/checkpoint/log R6 cũ. Mỗi cấu hình có hash và bản lưu nguyên vẹn.
2. Giữ `train_loss_online`; bổ sung `train_eval_loss`, `train_eval_accuracy`, `train_eval_macro_f1` cuối epoch, cùng điều kiện với validation. Log LR thực tế, thời gian và support. Khôi phục RNG/mode sau bước đo để không làm đổi thí nghiệm ngoài dự kiến.
3. Resume lưu optimizer, scheduler, RNG, epoch, best epoch, patience và tổng thời gian đã dùng. Từ chối resume nếu dữ liệu/config/source/runtime không khớp. Lượt bị gián đoạn không trở thành một lượt tìm kiếm mới.
4. Có lệnh kiểm tra đầu vào, smoke chỉ dùng train, train, resume và evaluate. Chạy kiểm thử frozen/trainable, loss nhiều crop/batch cuối, checkpoint reload và resume trước khi cung cấp lệnh train cuối cùng.
5. Evaluate trong process mới, không cập nhật trọng số. Lưu dự đoán từng ảnh và vector điểm để đối chiếu. Vì cùng một người thực hiện, gọi đây là **kiểm tra tái lập trong process mới**, không ghi thành kiểm định độc lập bởi TV2.

Đã có `scripts/dino_post_w6.py`, `src/training/dino_post_w6.py`, `configs/post_w6/R7.json` và 9 kiểm thử CPU cho config, eval, resume, biểu đồ và thời gian. Smoke trên backbone thật bằng CPU đạt với 19 ảnh train/90 crop, gradient hợp lệ, trọng số đóng băng giữ nguyên, checkpoint reload khớp. Cần tạo môi trường CUDA và chạy smoke CUDA trước run chính thức. Không dùng `scripts/dino_w6.py` để chạy file kế hoạch R7. Chưa có checkpoint R7 chính thức hay điểm số mới; checkpoint R6 để audit hiện chưa thấy ở đường dẫn demo trên máy này.

## 3. Đợt đầu có giới hạn

Ngân sách khởi điểm đề xuất: tối đa **9 giờ tổng cho các phiên tính toán**, tính cả audit/smoke/replay, mỗi lượt train tối đa 3 giờ cộng dồn. CLI ghi wall time của phiên (gồm CPU smoke nếu có), không đo GPU utilization; bước preflight đọc/hash ảnh nằm ngoài thời gian này. Nếu phần chuẩn bị tiêu thụ ngân sách, giảm số lượt. Dừng sớm để còn thời gian kiểm tra và hoàn thiện báo cáo 14/11; không đổi mô hình sát giờ nếu chưa kiểm chứng xong.

| Lượt | Giả thuyết | Thay đổi so với mốc | Điều kiện chạy |
| --- | --- | --- | --- |
| R7, seed 43 | Regularization mạnh hơn có thể giảm khớp train | Từ recipe R6, chỉ tăng AdamW weight decay 0,01 thành 0,03 | Sau audit và smoke đạt |
| R8, seed 43 | Học ít tham số hơn có thể giúp tổng quát hóa | Từ recipe R6, chỉ mở **một** block cuối thay vì hai; giữ weight decay 0,01 | Nếu R7 không đạt quy tắc chọn, không có lỗi pipeline và còn ngân sách |
| R9, seed 42 | Kiểm tra độ nhạy seed của cấu hình được chọn | Lặp nguyên recipe R7 hoặc R8 đã chọn; chỉ đổi seed | Chỉ khi có ứng viên đạt quy tắc chọn và còn ngân sách |

Nếu R7 đạt quy tắc chọn, bỏ R8 và chuyển sang R9. Nếu R7/R8 đều không tốt hơn, dừng đợt và giữ R6. Không tự nối R10/R11 sau mỗi kết quả không như ý; đợt mới cần giả thuyết, dữ liệu chẩn đoán và ngân sách được ghi trước.

Các giá trị 0,03 và một block là **giả thuyết của đợt thử**, chưa được chứng minh tốt hơn trên SWG. Không đồng thời đổi LR, weight decay, augmentation, dữ liệu và pooling trong cùng lượt rồi kết luận một yếu tố tạo ra mức tăng.

Giữ cố định: khởi tạo từ toàn bộ checkpoint R0 (không tiếp tục từ R6), train 4.246 ảnh, validation 600 ảnh, class map, GT crop, RGB/resize uint8 256/ImageNet, FP32, batch 16 ảnh/microbatch 8 crop, LR backbone 1e-5/head 1e-4, warmup 2 + cosine, tối đa 20 epoch, patience 5, horizontal flip 0,5, loss theo ảnh cha, chọn macro-F1 ảnh và hòa lấy epoch sớm. Bias/norm tiếp tục không weight decay.

## 4. Quy tắc chọn đã định trước

- Một ứng viên cần macro-F1 validation > **0,8641867348386344** và accuracy >= **0,865**, cùng dữ liệu và cách tính, artifact đầy đủ, nạp lại/tái lập đạt.
- Báo per-class và số ảnh R6 đúng/ứng viên sai, R6 sai/ứng viên đúng. Một mức tăng 1–2 ảnh là nhỏ, chưa phải bằng chứng cải thiện ổn định.
- R9 là kiểm tra độ nhạy, không phải cơ hội chọn seed cao nhất làm headline. Công bố cả hai seed và trung bình/độ lệch chuẩn; nếu seed lặp không còn tốt hơn, chưa kết luận recipe ổn định. Hai seed vẫn là bằng chứng hạn chế.
- 88% là mục tiêu định hướng, không phải lý do sửa nhãn, bỏ ảnh khó hoặc chia lại validation. Loss train thấp nhất cũng không phải tiêu chí chọn model.
- Chỉ khóa ứng viên rồi mới lập phép đánh giá Test riêng; không dùng điểm Test để quyết định chạy tiếp R khác. Không gọi kết quả validation là kết quả Test hoặc SOTA.

## 5. Quy trình tự vận hành

1. Hoàn thiện code post_w6 và kiểm thử; xác nhận Python/GPU, đường dẫn R0, R6, vendor và dữ liệu trên máy TV1.
2. Audit R6 cùng điều kiện eval; nếu có lỗi thật, sửa và đánh giá lại trước thử siêu tham số.
3. Lưu config/ledger, smoke chỉ trên train, rồi chạy R7. Luôn lưu command thật và output vào tiến độ.
4. Sau R7, đọc log và replay checkpoint trước khi quyết định R8/R9 theo bảng trên.
5. Khi hết thời gian hoặc ngân sách, tổng hợp mọi lượt kể cả lỗi/không thắng, khóa kết quả và giữ báo cáo hiện tại nếu chưa đủ bằng chứng thay thế.

Mỗi run cần config, source/runtime/dataset/checkpoint hashes, best/last checkpoint, log epoch, dự đoán validation, per-class, confusion matrix, biểu đồ và stop reason. `PROGRESS.md` của run ghi epoch cuối hoàn tất, lệnh resume, thời gian đã dùng và bước còn lại để tiếp tục sau khi hết quota/mất phiên.

## Nguồn

- `configs/w6/tv3/R6.3h.frozen.json`
- `reports/tv3/w6/results/R6_attempt01/train_log.json`, `validation.json`
- `src/training/dino_w6_r6.py`, `src/training/dino_w6_control.py`, `src/training/dino_probe.py`
- [PyTorch về inference_mode và eval](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html).
- [scikit-learn về tách dữ liệu lựa chọn và đánh giá mô hình](https://scikit-learn.org/stable/modules/cross_validation.html).
