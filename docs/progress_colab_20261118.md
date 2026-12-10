# Gói Colab do TV1 trực tiếp vận hành — 18/11/2026

> Cập nhật sau kết quả C01: đọc `docs/progress_colab_C01_review_20261118.md` và `reports/colab/C01_20261118/REVIEW_C01.md`. Đã sửa lỗi LR về 0 sớm, có notebook nhẹ `CameraTrapML_Colab_C01_Followup.ipynb` cho run C01S/C03S/C02S. ZIP/kit cũ dưới đây giữ nguyên để tái lập C01; source trong repo hiện đã là bản sửa, không dùng để resume C01 cũ.

Yêu cầu: gói đủ để upload Drive, mở notebook Colab Pro, chỉnh tham số, train, xem loss/accuracy/macro-F1, lưu và tiếp tục khi ngắt phiên. Người dùng xác nhận bỏ qua kết quả train mới của TV3, tự vận hành toàn bộ.

Không xóa hoặc sửa run/checkpoint/ledger cũ. Đợt mới dùng ID COLAB_C01...; giữ 4.246 ảnh train / 4.729 crop và 600 ảnh validation / 680 crop, không dùng Test. Khởi tạo backbone + head từ R0 đã kiểm hash. Gói ảnh dùng PNG crop RGB nguyên kích thước theo box khóa, không resize trước, giữ phép resize/flip khi train.

Đã fetch origin chỉ để đọc. Nhánh TV3 7e0e975 có code R7 linear probe (khác R7 fine-tuning local), replay R7 TV1 và R8 head dropout 0,1; chưa có kết quả train R7/R8 mới trên GitHub. Người dùng không muốn chờ các kết quả đó. Không merge/push.

Lộ trình đang thực hiện:
1. Viết trainer Colab riêng, manifest portable, notebook và cấu hình C01/C02/C03.
2. Đóng gói lossless crops + checkpoint R0 + mã vendor DINOv3 đã pin, license, hướng dẫn.
3. Kiểm split/hash/counts, test loss theo ảnh nhiều crop, resume sau ngắt, config binding, checkpoint/Drive snapshot, CPU smoke thật. Không chạy full training.
4. Kiểm notebook, ZIP, biểu đồ, ghi QA và bàn giao đường dẫn cụ thể.

Trạng thái: **HOÀN THÀNH — ZIP đã kiểm định, sẵn sàng bàn giao.** Đọc file này khi tiếp tục sau hết quota.

Đã hoàn thành:
- Trainer `src/training/colab_dino.py`, ba config `configs/colab/C01.json`–`C03.json`, notebook 19 ô và hướng dẫn `docs/TRAIN_COLAB_20261118.md`.
- Đã xác minh đủ 4.846 ảnh gốc theo SHA/RGB; xuất và kiểm PNG lossless 5.409 crop, khoảng 3,52 GB. Train/val/test chỉ kiểm giao nhau metadata, không đọc pixel hoặc đánh giá Test.
- 8 unit tests PASS: loss cân bằng ảnh/crop, metric cấp ảnh, resume exact ngang/giữa epoch, reject config/runtime thay đổi, backup hỏng fallback, giữ RNG/mode eval, khôi phục file best sau gián đoạn.
- Preflight toàn bộ crop PASS, 32 phép đối chiếu tensor giữa ảnh gốc và PNG (có/không flip) PASS; smoke DINOv3 thật CPU 2 ảnh/4 crop PASS. Không full train, không chạy trên Colab thật.
- Kiểm syntax 9 ô code notebook PASS. Ba biểu đồ render từ log R7 lịch sử chỉ để QA bố cục, không phải kết quả Colab mới.
- QA: `outputs/handoffs/2026-11-18/IMPLEMENTATION_QA.json`, `colab_tests.log`, `local_qa/`.

Gói bàn giao: `outputs/handoffs/2026-11-18/CameraTrapML_Colab_2026-11-18.zip`, **3.602.046.960 byte (~3,60 GB)**, 5.600 file. CRC ZIP và SHA-256 tất cả payload PASS trong `PACKAGE_QA.json`.

SHA-256 ZIP: `fcde9deb8c0304978c567b015dca9088e3f6d380f4a113fb73ce68cc32d6921b`. File sidecar `.zip.sha256` cạnh ZIP. Notebook: `notebooks/CameraTrapML_Colab_Train.ipynb` và bản giống hệt ở staging/ZIP.

Bước tiếp theo do người dùng chạy: upload ZIP + sidecar vào My Drive/CameraTrapML_Colab, mở notebook trên Colab, chọn L4/T4, chạy C01. Chưa upload Drive, chưa full train, chưa merge/push GitHub. Không còn tác vụ build/QA chạy nền.

Không cần xuất ảnh hoặc đóng ZIP lại. Nếu phải tái tạo: `.venv-r7/Scripts/python.exe scripts/package_colab_dino.py` dùng staging đã có; `--prepare-data` có thể tiếp tục export nếu thiếu crop. Script không ghi đè ZIP đã khác nội dung. Mỗi lần sửa trainer phải kiểm source SHA và phần kiểm thử liên quan trước khi phát hành phiên bản mới.
