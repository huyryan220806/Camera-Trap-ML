# TV3 — tiếp nhận hoàn toàn code, checkpoint và huấn luyện

**Ngày 15/11/2026. Người vận hành: TV3; người kiểm định: TV2.** TV1 không tiếp tục tự train. Nhánh làm việc: `feat/crop-classifier`. Đọc [bàn giao chung](README_BAN_GIAO_TV2_TV3.md), nhận gói ZIP và hai gói ảnh nếu còn thiếu.

## 1. Khôi phục đúng trạng thái trước khi sửa

`outputs/post_w6/runs/R7_attempt01/` có `best_model.pt`, `last_model.pt`, `config.json`, `binding.json`, `source/`, `train_log.json`, `metrics.csv`, `validation.json`, `plots/` và `PROGRESS.md`. Giữ nguyên thư mục này như bằng chứng lịch sử.

- Dừng vì vượt trần 3 giờ; hoàn tất 11 epoch, best 11, bad_epochs 0. `last_model.pt` chứa state tiếp tục; `best_model.pt` dùng suy luận/kiểm định. Không đổi chỗ hai file.
- Best validation accuracy 86,50%, macro-F1 86,3925%; chưa có replay process mới. Chưa được đưa vào demo mặc định.
- `outputs/post_w6/usage.json` ghi 10.800,74 giây cho phiên train; giữ lịch sử cả phiên dừng. Không xóa ledger hay sửa số thời gian đã dùng.
- Khởi tạo R0: `outputs/tv4/w5/intake_20261102/DINOv3_LP_run01/best_model.pt` (đã trong gói). Không khởi tạo bằng R6 rồi vẫn gọi là cùng thí nghiệm R7.
- Hướng dẫn cũ và config ghi owner TV1 để giữ nguồn gốc. Phân công hiện tại là TV3 train, TV2 review; không sửa artifact cũ chỉ để đổi tên owner.

## 2. Hai giới hạn code cần xử lý

### Giới hạn thời gian

`configs/post_w6/R7.json` giới hạn 3 giờ. `src/training/dino_post_w6.py::load_config` cũng ép `max_gpu_hours <= 3`; ledger cộng dồn từng run. Vì thế **rerun `train --resume` hay chỉ tăng JSON không giải quyết được**. Đây là giới hạn bộ chạy, không liên quan trực tiếp dropout.

TV3 và TV2 chọn một hướng: chỉ kiểm định checkpoint 11 hiện có; hoặc tạo continuation với thời gian bổ sung được ghi rõ. Với continuation, lưu parent run ID, SHA last checkpoint, epoch khôi phục, ledger gốc, tổng chi phí, cấu hình và lý do sửa giới hạn. Khôi phục optimizer, scheduler, RNG, best/patience đúng state. Thay runtime/source phải được ghi là thay đổi điều kiện; không gọi là resume giống từng bit.

Không ghi đè R7_attempt01, sửa binding checkpoint, xóa ledger hoặc sửa các source W5/W6 đã đóng băng để vượt gate. Dùng entrypoint/module mới có phiên bản trong post-W6 và output mới. Nếu chỉ thay metadata/phần đóng gói cũng cần ghi khác biệt code hash.

### Chuyển sang máy thành viên

Binding hiện kiểm data, config, source hash, Git HEAD, runtime và GPU. CLI `evaluate` cũ cũng yêu cầu binding bằng tuyệt đối; máy khác có thể không chạy được dù checkpoint tốt.

**Ưu tiên triển khai replay trước train mới:** entrypoint nạp checkpoint gốc, kiểm hash/format/class map/preprocessing/dataset, ghi original binding và runtime thực tế riêng, xuất dự đoán theo image ID cùng sai lệch so với log. Không giả mạo original runtime. TV2 cần chạy entrypoint này trong process mới trên máy kiểm định.

## 3. Dropout: kiểm đúng trước khi sửa

Audit ngày 15/11: **36 Dropout đều p=0**, 12 block stochastic depth đều 0; head là `nn.Linear(384,8)`. Vì vậy R7 không có giá trị dropout dương để giảm. TV2 sẽ xác nhận thầy muốn sửa mô hình nào, tham số nào và giá trị nào; không tự thêm dropout rồi mô tả là giảm dropout.

Nếu thống nhất một công thức mới có dropout:

1. Thêm trường config rõ ràng như `head_dropout_p`, kiểm `0 <= p < 1`, lưu vào checkpoint/config/hash. In audit `named_modules()` của **model thật** trước train; không chỉ đổi JSON mà bỏ quên constructor.
2. Không chỉnh trực tiếp vendor DINOv3 đã khóa. Đặt lớp dropout trong module model mới nếu thiết kế là dropout head; bảo toàn preprocessing/class map/aggregation.
3. Chú ý `Classifier.train()` trong helper gốc: nó chủ động đưa backbone/module về eval rồi chỉ bật hai block cuối, norm, head. Một module Dropout thêm ngoài head có thể vẫn ở eval. Kiểm nó bật đúng khi train và tắt khi eval; phần đóng băng tiếp tục không đổi.
4. Khóa một giả thuyết với TV2. Nếu so tác động dropout từ R0, giữ seed, split, augmentation, optimizer, lịch LR và tiêu chí chọn checkpoint như mốc. Không đồng thời đổi WD/LR/số block rồi quy toàn bộ cải thiện cho dropout.
5. Run mới có ID, output, config và ledger riêng. CLI cũ chỉ chấp nhận R7_attempt01/owner TV1/seed 43/WD 0,03/hai block; đổi tên file thành R8 là chưa đủ.

## 4. Dữ liệu, kiểm thử và log bắt buộc

- Train **4.246 ảnh/4.729 crop**, validation **600 ảnh/680 crop**, 8 lớp. Dùng release và receipt được bàn giao; giữ split theo địa điểm/chuỗi, không đổi nhãn theo điểm mô hình. Không đọc Test trong vòng tìm cấu hình.
- Loss hiện cân bằng mỗi ảnh cha rồi mỗi crop; prediction ảnh là trung bình softmax các crop. Giữ cách tính này khi so với R6/R7, hoặc khai báo thay đổi protocol trước.
- Kiểm load checkpoint, mask tham số frozen/trainable, gradient hữu hạn, nhiều crop/batch cuối, dropout mode, checkpoint reload, resume optimizer/scheduler/RNG/best/patience và gián đoạn giữa epoch. Chạy test phù hợp trước smoke GPU chỉ dùng train, rồi mới run chính thức.
- Sau mỗi epoch đã hoàn tất, lưu `train_loss_online`, `train_eval_loss/accuracy/macro_f1`, `val_loss/accuracy/macro_f1`, LR, thời gian, support, epoch/best epoch. Đo train_eval và val ở cùng eval/no augmentation; bảo toàn RNG/mode khi quay lại train.
- Xuất **loss.png, accuracy.png, macro_f1.png** từ CSV/JSON thật; trục/tên tập rõ ràng, đường checkpoint được chọn. Không dựng lại train accuracy của R6 từ các con số giả; không dùng hình fixture làm kết quả.
- Giữ best và last riêng, lưu source snapshot/runtime/GPU/seed/config/hash. Với dừng thời gian, báo rõ completed epochs và bước tiếp tục thực sự khả dụng, không chỉ in chung chung “hãy resume”.

## 5. Trình tự ưu tiên để kịp báo cáo

1. Nhận và kiểm gói; chạy preflight trên máy mình, ghi cấu hình và lỗi thiếu ảnh nếu có.
2. Hoàn thiện replay portable; gửi checkpoint 11 và output cho TV2 kiểm định trước.
3. Thống nhất với TV2 có cần continuation hay một thí nghiệm dropout/regularization mới. Đo thời gian: máy cũ khoảng 16 phút/epoch; 20 epoch khoảng 5,4 giờ chỉ là ước tính. Đặt trần phù hợp thực tế và mốc dừng để còn kiểm định.
4. Chỉ chạy số lượt đã thống nhất; chọn checkpoint bằng macro-F1 validation, hòa lấy epoch sớm. Accuracy 88% là mục tiêu, không phải kết quả bảo đảm hay lý do thử vô hạn.
5. Gửi gói kết quả cho TV2. Sau khi TV2 đạt kiểm định, mới bàn giao TV4 checkpoint/adapter để tích hợp; không thay mô hình mặc định trong lúc kiểm định còn dở.

## 6. Gói đầu ra TV3 phải giao lại

Thư mục mỗi run gồm: `best_model.pt`, `last_model.pt`, SHA-256, config, source snapshot, original/current runtime, parent checkpoint nếu continuation, ledger, CSV/JSON theo epoch, ba biểu đồ, predictions validation, per-class/confusion, smoke/test evidence, replay command và `README.md` giải thích trạng thái đạt/chưa đạt.

Commit code/config/báo cáo nhẹ lên `feat/crop-classifier`, gửi PR cho TV2 review. Trọng số/ảnh gửi Drive hoặc kênh artifact, kèm link và hash; không push `.pt` vào Git thường. Không ép push, xóa branch cố định hoặc tự đổi model demo trước nghiệm thu.

**Hoàn thành khi:** TV2 có thể dùng hướng dẫn mới nạp đúng checkpoint, chạy lại đánh giá và xác minh số liệu; mọi lần thử/tiếp tục truy được dữ liệu, code và thời gian. Không coi “train chạy xong” là đủ nếu thiếu bằng chứng này.
