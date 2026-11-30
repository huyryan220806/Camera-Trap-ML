# C04S: kiểm toán dữ liệu, đánh giá overfitting và bản C05A — 19/11/2026

**Kết luận:** tăng head dropout lên0,3 chưa cải thiện khả năng phân loại trên validation trong lượt seed43 này. Không phát hiện giao nhau train/val/test ở những trường và phép kiểm đã thực hiện. Có bằng chứng về gap tổng quát, chất lượng ảnh khó và khác biệt thành phần ảnh gần đơn sắc. Đã bổ sung augmentation chỉ cho train và đo R0 ở epoch0; chưa full train C05A, chưa có bằng chứng nó tăng điểm.

Hai đường train/validation bằng nhau không phải tiêu chí bắt buộc. Mục tiêu là validation tốt, ổn định và đánh giá đúng thiết kế. Bản C04S là ví dụ ngay trong dự án: gap nhỏ hơn nhưng accuracy/F1 validation giảm.

## 1. Kết quả C04S so với đối chứng

| Best checkpoint | C01S | C04S dropout0,3 |
|---|---:|---:|
| Epoch | 13 | 15 |
| Train eval accuracy | 94,0415% | 92,6519% |
| Validation accuracy | 86,5000% | 86,1667% |
| Validation macro-F1 | 86,4116% | 86,0864% |
| Train eval CE | 0,225131 | 0,250526 |
| Validation CE | 0,420215 | 0,417804 |
| Gap accuracy | 7,5415 điểm % | 6,4852 điểm % |
| Số ảnh đúng | 519/600 | 517/600 |

C04S sửa đúng3 lỗi của C01S nhưng phát sinh5 lỗi mới; tổng10 dự đoán đổi. CE validation giảm nhẹ, nhưng tiêu chí chọn mô hình đã định là macro-F1; chưa có cơ sở thay C01S bằng C04S. Chênh2 ảnh trên một seed nhỏ, không phải kết luận thống kê rằng dropout0,3 luôn kém.

Loss validation không phân kỳ: từ0,482969 ở epoch1 xuống0,417804 ở best15, sau đó dao động quanh0,418. Train tiếp tục cải thiện đến accuracy92,7461% tại epoch20. Đây là lợi ích giảm dần trên validation trong khi tiếp tục fit train, không phải lỗi chỉ vì loss chưa về0.

ZIP SHA khớp sidecar; checkpoint, source, config, metric và replay đã kiểm tra. Receipt replay Colab PASS, logit delta0. Local audit tính lại metric từ logits và kiểm tensor, không phải forward lại checkpoint trên toàn bộ ảnh. `audit.json` lưu số liệu và SHA.

## 2. Kiểm tra rò rỉ

Đã đọc và hash lại đủ **5.409 crop train/validation**, kiểm mode RGB, kích thước, nhãn, parent/crop ID, trọng số và đối chiếu manifest nguồn. Không mở pixel Test.

| Phép kiểm | Train–val | Train–test | Val–test |
|---|---:|---:|---:|
| Image ID trùng | 0 | 0 | 0 |
| Sequence ID trùng | 0 | 0 | 0 |
| Location trùng | 0 | 0 | 0 |
| File name / crop ID trùng | 0 | 0 | 0 |
| SHA ảnh gốc / SHA RGB ảnh gốc trùng | 0 | 0 | 0 |

Các kiểm bổ sung:

- Hash PNG crop và RGB crop train–val: **0 giao nhau**.
- Quét gần trùng crop train–val bằng pHash64≤4 đồng thời dHash128≤6: **0 cặp ứng viên**.
- Đối chiếu near-duplicate ảnh gốc theo bộ feature lịch sử đã kiểm hash manifest: **0 cặp giữa các split** ở cùng ngưỡng. Đây là đối chiếu metadata/feature có sẵn, không đọc pixel Test mới.
- **R0:** 2.800 ảnh train cũ là tập con của4.246 ảnh train hiện tại, không giao val/test. Source R0 khớp SHA receipt. `train_head` lấy `train_x` và nhãn train cho backward; `val_x` chỉ chạy trong `inference_mode` để chọn checkpoint. Normalize dùng hằng số ImageNet, không fit thống kê trên val/test.
- Trainer hiện tại dùng `rows['train']` cho update; cả train-eval và validation đi qua `inference_mode`. Đã thêm test thay toàn bộ nhãn validation trên fixture, giữ số epoch/patience phù hợp: trọng số và optimizer cuối cùng không đổi. Nhãn validation vẫn có vai trò hợp lệ trong chọn best/early stopping, nên không nói mọi quyết định huấn luyện đều độc lập validation.

**Giới hạn:** không có toàn bộ shard feature R0 để kiểm lại độc lập từng tensor cache; không thể kiểm hết dữ liệu tiền huấn luyện của DINOv3; phép hash cảm nhận có thể bỏ sót ảnh gần trùng. Validation600 ảnh đã được dùng nhiều lần để chọn mô hình. Test lịch sử cũng đã được đánh giá trong tuần4 (xem `reports/tv2/TV2_W4_TEST_EVALUATION.md`), vì vậy không gọi đó là một benchmark cuối hoàn toàn chưa từng xem. Không dùng Test để chỉnh lượt C05A.

Do đó kết luận đúng là **chưa tìm thấy leakage trong phạm vi kiểm tra**, không phải chứng minh tuyệt đối không có leakage. Các nguyên tắc tách dữ liệu và chỉ fit trên train được mô tả trong [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html).

## 3. Dấu hiệu rõ hơn ở dữ liệu và pipeline

Pipeline C01S/C04S chỉ có augmentation flip ngang. Chỉ tăng dropout trước head không tạo thêm biến thiên ánh sáng/màu sắc cho ảnh đầu vào.

Kiểm tra mô tả theo mức độ gần đơn sắc của crop (trung bình chênh kênh RGB<2 trên thumbnail; **không phải nhãn ngày/đêm chuẩn**):

| Nhóm ảnh validation C04S | Số ảnh | Số sai | Tỷ lệ sai |
|---|---:|---:|---:|
| Tất cả crop gần đơn sắc | 323 | 63 | 19,50% |
| Có ít nhất một crop có màu | 277 | 20 | 7,22% |

Train có1.889/4.246 ảnh gần đơn sắc ở tất cả crop (**44,49%**); validation có323/600 (**53,83%**). Hai nhóm cũng khác lớp/địa điểm; không thể suy ra mất màu là nguyên nhân duy nhất. Đây là căn cứ để thử augmentation phù hợp, chưa phải chứng minh nó sẽ cải thiện.

Đã xem12 lỗi có score cao nhất. Có ảnh mờ/nhiễu, cháy sáng, bị cành che hoặc con vật chỉ còn một phần ở mép khung hình. Ba trường hợp được đối chiếu lại ảnh gốc, bounding box và byte RGB crop:

| ID đầu | Quan sát | Kiểm export |
|---|---|---|
| ccd27735 | Con vật nhỏ, nhiều nhiễu/khó nhận chi tiết | Crop khớp box và pixel gốc |
| c8233763 | Chỉ một dải con vật ở mép dưới ảnh | Crop khớp box và pixel gốc |
| cc07d08e | Ảnh gốc/crop cháy sáng mạnh | Crop khớp box và pixel gốc |

Không xác nhận lại loài chỉ bằng các ảnh mờ này; không sửa nhãn hay loại validation để nâng điểm. Một số trường hợp cần chuyên gia hoặc xem chuỗi ảnh gốc để xác nhận, nhưng mọi thay đổi dữ liệu sau này phải có phiên bản mới và báo cáo rõ.

Xem `validation_error_examples.png`, `source_crop_review.png`, `source_crop_review.json`. Crop chính xác không có nghĩa chứa đủ dấu hiệu nhận dạng loài. Augmentation không phục hồi được chi tiết đã mất do cháy sáng/cụt khung hình.

Khó khăn tổng quát sang địa điểm bẫy ảnh mới cũng được quan sát trong nghiên cứu [Recognition in Terra Incognita — ECCV2018](https://arxiv.org/abs/1807.04975). Đây là bối cảnh nghiên cứu phù hợp, không phải bằng chứng thay cho kiểm tra dự án này.

## 4. Đã triển khai gì trong C05A?

Notebook: `notebooks/CameraTrapML_Colab_C05A_AuditAugment.ipynb`.

1. **Train-only photometric augmentation:** brightness/contrast trong[0,8;1,2], saturation[0,9;1,1], hue0, xác suất grayscale0,1; vẫn flip ngang0,5. Thực hiện trên ảnh trước Normalize. Giữ toàn bộ box, không random crop/erase. [Torchvision ColorJitter](https://docs.pytorch.org/vision/main/generated/torchvision.transforms.v2.ColorJitter.html).
2. **Đo epoch0 trước update:** ghi train-eval và validation của R0 vào `initial_metrics.json`, sau đó mới train. Đánh giá giữ RNG/mode; epoch0 không được tính là một ứng viên đã fine-tune. Hình ba ô hiển thị điểm này từ log thật.
3. **Giữ đối chứng:** lấy cấu hình tốt hơn trong các lượt hiện có là C01S, dropout0, hai block, LRbackbone1e-5/head1e-4, weight_decay0,01, smoothing0, parentbatch16/microbatch8, seed43, FP32, 20epoch/warmup2/patience5. Thay đổi học chính là recipe augmentation. Không tăng đồng thời batch/LR/smoothing.
4. **Giữ checkpoint phục hồi từ trước epoch0:** nếu đứt lúc đang đo R0, có snapshotepoch0 để resume và đo lại. Partial epoch train cũng phục hồi như trước. Source/config/manifest đổi sẽ bị từ chối resume.
5. **Tách nguồn mới:** trainer `src/training/colab_dino_augment.py`; source C01S/C04S cũ giữ nguyên để tái lập. Không sửa kit/ZIP dữ liệu, nhãn, split hoặc checkpoint lịch sử.

Đã chuẩn bị C06A (cùng augmentation, chỉ học một block) làm tùy chọn sau khi đọc C05A; không tự động chạy. Không chạy thêm hàng loạt để tìm đường cong đẹp trên cùng validation.

## 5. Kiểm thử và giới hạn bằng chứng

**6 tests PASS**: preprocessing none/eval khớp bản cũ; augmentation có tác động và tái lập theo seed; tắt augmentation cho train trajectory giống C01S trên fixtureCPU dù thêmepoch0; nhãn validation không đổi optimizer updates; resume giữa/sau epoch; từ chối đổi recipe khi resume; khôi phục khi ngắt giữa audit epoch0. Một số test bao phủ nhiều tình huống.

Kiểm notebook10 ô code, hash trainer/plotter nhúng, config và command PASS. Đã chạy smoke DINOv3 thật trên CPU với2 ảnh/4crop: gradient, head update, frozen parameters và checkpoint reload PASS. Biểu đồ epoch0 kiểm bằng fixture tổng hợp có nhãn QA ONLY; **không dùng nó làm kết quả C05A**.

Trainer SHA: `dfc4e7d32e19c8bcfa97006fc933b562a7c9ba24f5fb415761a1071f1b245e05`. Receipt `C05A_QA.json`; log `augmentation_tests.log`.

Chưa full train C05A trên Colab. Không có cam kết hai đường sẽ gần nhau hoặc accuracy≥88%. Nếu train thấp hơn mà validation không tốt lên, không xem đó là thành công.

## 6. Chạy tiếp

1. Upload notebook C05A mới lên Colab; giữ ZIPảnh và SHA cũ ở Drive/CameraTrapML_Colab. Không cần upload lại3,60GB.
2. Chọn L4, giữ FP32. Mặc định `EXPERIMENT='C05A'`, `RESUME=False`.
3. Chạy check, smoke, train. Đầu run sẽ đo epoch0 nên chưa thấy epoch1 ngay; đây là bước có chủ đích.
4. Sau train: biểu đồ → Replay → Export. Gói kết quả có cả initial_metrics, log, checkpoint và hình.
5. Ngắt phiên: cùng notebook/config/runID, chạy lại ô chuẩn bị, đặt RESUME=True. Không resume C04S bằng notebook C05A.

So best C05A với C01S bằng macro-F1/accuracy/CE validation và recall từng lớp. Nếu cải thiện, xác nhận thêm seed trước kết luận. Nếu không cải thiện, ưu tiên kiểm chất lượng/dấu hiệu phân biệt loài và lượng dữ liệu độc lập trước khi tăng độ phức tạp mô hình. Giữ cả các lượt không cải thiện trong báo cáo.
