# C04S: kiểm tra rò rỉ và cải thiện tổng quát — 19/11/2026

HOÀN THÀNH KIỂM TOÁN VÀ BÀN GIAO CODE; CHƯA FULL TRAIN C05A. Người dùng gửi C04S dropout0,3, nghi overfitting/data leakage và yêu cầu tìm nguyên nhân, triển khai cải tiến. Không hứa làm hai đường trùng nhau; giữ số liệu thật và split khóa.

Đã audit ZIP, source, checkpoint, metric PASS: `reports/colab/C04S_20261119/audit.json`. C04S best15/20: train acc92,6519%, val86,1667%, macro-F1 val86,0864%, valCE0,417804. So C01S: gap giảm7,54→6,49điểm%, nhưng đúng517 thay519/600, F1 giảm0,32523điểm%. Dropout0,3 giảm fit train nhưng chưa cải thiện validation.

Intake: `outputs/review_colab_C04S_20261119/intake/COLAB_C04S_dropout03_seed43`. ZIP SHA791822e2a6b579df2190f69bc9ac89a64ab4ae2158c5a27955f345b13cd44999. Source trainer vẫn a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6.

Đã kiểm độc lập: 0 giao nhau image/sequence/location/path/source hash giữa train/val/test; hash lại và decode toàn bộ 5.409 crop train/val; 0 giao nhau PNG/RGB crop; 0 cặp gần trùng ở ngưỡng pHash64<=4 và dHash128<=6. Near-duplicate source ảnh gốc dùng feature lịch sử khớp manifest; Test chỉ đọc metadata, không đọc pixel. R0 train 2.800 ảnh là tập con train hiện tại, không giao val/test; source R0 khớp receipt, head SGD chỉ dùng train_x cho gradient. Shard cache R0 không có để kiểm toàn bộ; không thể xác minh hết pretraining DINOv3. Test lịch sử đã được dùng, có báo cáo reports/tv2/TV2_W4_TEST_EVALUATION.md.

Quan sát: train 1.889/4.246 ảnh gần đơn sắc, val 323/600. C04S sai 63/323 nhóm gần đơn sắc và 20/277 nhóm có màu; có khác thành phần lớp/địa điểm nên không kết luận nhân quả. Xem 12 lỗi score cao thấy mờ/nhiễu/cháy sáng/cụt con vật. Đã kiểm 3 ảnh gốc với crop, đúng byte RGB và box. Không đổi nhãn/split hoặc loại ảnh validation.

Đã triển khai trainer riêng `src/training/colab_dino_augment.py`: train-only ColorJitter brightness/contrast0,2, saturation0,1, grayscale p0,1; geometry/eval giữ nguyên. C05A dựa C01S, dropout0, hai block, các LR/batch/weight decay/seed giữ nguyên. Thêm epoch0 đo R0, snapshot được lưu trước phép đo nên resume được cả khi đứt lúc epoch0. Lưu initial_metrics trong snapshot và xuất log/biểu đồ. Source cũ a13... giữ nguyên.

Trainer mới SHA `dfc4e7d32e19c8bcfa97006fc933b562a7c9ba24f5fb415761a1071f1b245e05`. Notebook `notebooks/CameraTrapML_Colab_C05A_AuditAugment.ipynb`, 63.855 byte, SHA `2245c049dd342dc0c4843759dad2fdef59218d39e3e4465b4dd63ab8bb369da8`. Mặc định C05A/RESUME=False, runID `COLAB_C05A_photo_seed43`, kit Drive cũ. C06A một block có sẵn làm tùy chọn sau khi đọc C05A, không tự chạy.

6 tests mới PASS (10,990s): none/eval parity, training none parity với C01S, validation label không đổi optimizer updates khi cố định số epoch, resume giữa/sau epoch có augmentation, chặn đổi recipe khi resume, khôi phục audit epoch0 bị ngắt. Log `reports/colab/C04S_20261119/augmentation_tests.log`.

Notebook QA và smoke DINOv3 thật CPU 2 ảnh/4 crop PASS. Đã xem ảnh preview augmentation, ảnh lỗi, source/crop đối chiếu và chart epoch0 trên fixture có ghi QA ONLY. Chart fixture không phải kết quả C05A. Không chạy full C05A, không dùng GPU để full train và không mở Test mới. Không còn process QA/train nền.

Bàn giao chính: `reports/colab/C04S_20261119/REVIEW_VA_HUONG_SUA.md`, `data_audit.json`, `C05A_QA.json`, `source_crop_review.png`, `validation_error_examples.png`. Scripts: audit_colab_leakage.py, review_colab_crop_examples.py, build_colab_augment_trainer.py, build_colab_audit_augment_notebook.py, qa_colab_audit_augment.py. Generic review_colab_result.py đã hỗ trợ config augmentation.

Không commit/push GitHub. Bước sau: người dùng chạy C05A trên Colab L4, check/smoke/epoch0/train/plot/replay/export và gửi ZIP. So macro-F1/accuracy/CE với C01S, không coi gap nhỏ hơn là đủ. Chưa có bằng chứng mô hình mới tốt hơn; nếu không cải thiện cần đọc lỗi/dữ liệu trước lượt khác.
