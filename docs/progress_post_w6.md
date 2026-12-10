# Tiến độ R7 — đã chuyển vận hành cho TV2 và TV3

> **Cập nhật 18/11/2026:** người dùng chuyển sang tự vận hành một đợt train mới trên Colab Pro và yêu cầu bỏ qua kết quả TV3 đang giữ. Gói mới, ID COLAB_C01/C02/C03 và checkpoint/backup độc lập nằm trong [tiến độ Colab](progress_colab_20261118.md), hướng dẫn tại [TRAIN_COLAB_20261118.md](TRAIN_COLAB_20261118.md). Các trạng thái và ràng buộc R7 bên dưới là lịch sử, được giữ nguyên; không dùng lệnh cũ để tiếp tục đợt Colab.

## Trạng thái hiện tại — 15/11/2026

- Người dùng đã bàn giao hoàn toàn việc sửa code, kiểm định và huấn luyện: **TV3 vận hành; TV2 kiểm định**. TV1 không còn tự train. Tài liệu chính: [bàn giao 15/11](handoffs/2026-11-15/README_BAN_GIAO_TV2_TV3.md).
- R7_attempt01 đã chạy và dừng do trần thời gian 3 giờ, không phải còn chưa bắt đầu. Checkpoint last/best đều epoch 11; val accuracy 86,50%, macro-F1 86,3925%. Train eval accuracy 93,31%; khoảng cách 6,81 điểm phần trăm cần phân tích. Chưa có replay process mới của R7.
- Kiểm tra CPU kiến trúc: 36 Dropout p=0, 12 block drop path=0; head Linear không dropout. Không thể giảm p thêm; TV2 xác nhận ý thầy, TV3 sửa đúng cấu hình đã thống nhất.
- Đã viết ba Markdown bàn giao và tạo gói code/metadata/checkpoint/log; trạng thái kiểm tra cuối nằm trong PACKAGE_QA.json. Không sửa source/config/checkpoint/ledger của run, không chạy train mới, không mở Test để đánh giá. ZIP ở `outputs/handoffs/2026-11-15/`; xem `PACKAGE_QA.json` sau khi đóng gói hoàn tất.
- Nếu hết quota: kiểm README bàn giao và QA của ZIP trước khi làm tiếp; không tự train/resume hoặc push. CLI cũ hết trần và kiểm binding chặt; máy mới cần replay/continuation có provenance theo hướng dẫn TV3.

## Lịch sử ngày 13/11 — phân công và trạng thái dưới đây đã được thay thế

Cập nhật 13/11/2026. Người dùng yêu cầu hướng dẫn train và bổ sung biểu đồ loss, accuracy, macro-F1. Không bàn giao TV2/TV3, chưa yêu cầu push lần này.

## Cập nhật sau lỗi thiếu smoke GPU

- Người dùng chạy train sau preflight nhưng thiếu `outputs/post_w6/smoke/R7_smoke01/receipt.json`; lúc kiểm tra chỉ có hai smoke CPU cũ, chưa có thư mục run chính thức.
- Đã sửa CLI kiểm tra receipt thiếu/FAIL **trước** preflight ảnh để báo sớm. 10 kiểm thử mới PASS, log `outputs/post_w6/post_w6_tests_smoke_fix.txt`.
- Người dùng đã tạo `.venv-r7`: torch 2.6.0+cu124, CUDA True, RTX 4060 Laptop GPU. Đã chạy smoke CUDA **R7_smoke01 PASS**, 19 ảnh/90 crop, source hiện tại khớp binding. Receipt CPU02 bên dưới chỉ là lịch sử trước sửa lỗi này.
- QA mới: `outputs/post_w6/GPU_SMOKE_FIX_QA.json`. Chưa chạy train chính thức. Bước tiếp theo của người dùng: `.venv-r7/Scripts/python.exe scripts/dino_post_w6.py train --attempt R7_attempt01` (lần đầu, không cần tạo smoke01 lại).

## Hồ sơ triển khai trước đó

- Đã thêm module `src/training/dino_post_w6.py`, CLI `scripts/dino_post_w6.py`, config `configs/post_w6/R7.json` và requirements riêng. Source, registry, checkpoint W5/W6 giữ nguyên.
- Metadata preflight CPU PASS: 4.246 ảnh/4.729 crop train; 600 ảnh/680 crop validation. R0 và vendor đúng hash/commit. Không mở Test.
- Máy có RTX 4060 Laptop 8 GB; `.venv` đang là torch 2.8.0+cpu. Cần môi trường CUDA riêng `.venv-r7` trước train thật.
- Chưa có checkpoint R6 tại đường dẫn cấu hình demo; R0 có sẵn. Audit R6 cần cung cấp lại checkpoint; không được bịa kết quả audit.
- Đã hoàn tất hướng dẫn `docs/TRAIN_R7_TV1.md`: tạo `.venv-r7`, cài CUDA, preflight, smoke, train/resume, replay, biểu đồ và xử lý ngắt phiên. Không tự cài môi trường GPU hoặc chạy R7 chính thức.
- **9 kiểm thử mới PASS**, log `outputs/post_w6/post_w6_tests.txt`; **15 kiểm thử W6 PASS**, log `outputs/post_w6/w6_regression.txt`. Kiểm resume ngang epoch/giữa epoch giữ nguyên model, optimizer, scheduler, RNG, best/patience và metric; chỉ thời gian được phép khác.
- Smoke backbone DINOv3 thật trên CPU PASS: `outputs/post_w6/smoke/R7_cpu_smoke02/receipt.json`, 19 ảnh/90 crop, kiểm gradient, phần đóng băng và reload exact. Source hash hiện tại khớp receipt này. Smoke01 là bản trước bổ sung lưu best predictions/progress. Không dùng receipt CPU thay smoke CUDA.
- Ba PNG đã kiểm bố cục qua fixture tổng hợp tại `outputs/post_w6/qa_synthetic_charts/`; chúng **không phải kết quả R7**, không chèn vào báo cáo. Biểu đồ thật sinh từ lịch sử run sau mỗi epoch.
- **Kiểm toàn bộ 4.846 ảnh PASS**: `outputs/post_w6/check_cpu_pixels01.json`, `pixels_checked: true`, `test_opened: false`, đúng support train/validation. Lệnh đã kết thúc exit 0; không còn preflight đang chạy. Đã kiểm hash file, hash RGB và kích thước. Bản lệnh này bắt đầu trước khi thêm bộ đếm nên terminal im tới khi xong; CLI bàn giao in mỗi 250 ảnh. Receipt CPU này không thay cho preflight CUDA của run thật.
- Nếu hết quota: phần code/hướng dẫn của yêu cầu này đã hoàn tất. Đọc file này và `docs/TRAIN_R7_TV1.md`; người dùng tự cài môi trường CUDA, smoke rồi train. Không tự khởi chạy lại tác vụ đã xong. Khi người dùng gửi lỗi/kết quả, đọc `outputs/post_w6/usage.json`, `runs/R7_attempt01/PROGRESS.md`, log và checkpoint hiện có trước. Repo có nhiều untracked cũ, không stage tất cả. Tác vụ này chưa commit/push.

CLI lưu checkpoint đầy đủ cuối epoch, metrics CSV/JSON và ba PNG; epoch dở chạy lại từ checkpoint. Source/runtime/data phải khớp khi resume. Ledger thời gian ở `outputs/post_w6/usage.json` ghi cả lần bị gián đoạn.

`validation.json` của best checkpoint được lưu mỗi epoch để vẫn replay được nếu run dừng do hết ngân sách. Run chính thức duy nhất đang hỗ trợ: R7_attempt01, WD 0,03, seed 43, 2 block, khởi tạo R0. Chưa mở R8/R9. Checkpoint format mới chưa được gắn vào adapter demo; không thay model mặc định.
