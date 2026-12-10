# C08 · Tiến độ ngày 20/11/2026

Đã fit xong hai head trên máy cá nhân. `fit_one/C08_head` đạt 528/600, chênh accuracy 2,84 điểm và chênh F1 2,79 điểm. `fit_four/C08` đạt 527/600 và CE val 0,40452. Đọc kết quả và các đánh đổi trong `reports/colab/C08_20261120/KET_QUA.md`. Quy trình ở `PROTOCOL.md` cùng thư mục. Đầu vào là kit 18/11 và checkpoint C05A epoch 12.

Lệnh trích đặc trưng, fit và kiểm tra bên dưới chạy từ thư mục gốc repo. Nếu gián đoạn, gọi lại cùng lệnh và giữ nguyên thư mục kết quả. Mỗi 256 crop được lưu kèm mã SHA. Nếu fit đã ghi xong thì chỉ cần tính lại phần đánh giá hoặc replay.

```powershell
.venv-r7/Scripts/python.exe -X utf8 scripts/c08_views.py --kit outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit --checkpoint outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43/best_model.pt --out outputs/c08_20261120/features
.venv-r7/Scripts/python.exe -X utf8 scripts/c08_gap.py --kit outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit --cache outputs/c08_20261120/features --out outputs/c08_20261120/fit_four --training-views 4
.venv-r7/Scripts/python.exe -X utf8 scripts/plot_c08_gap.py --out outputs/c08_20261120/fit_four --method C08
.venv-r7/Scripts/python.exe -X utf8 scripts/c08_infer.py --kit outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit --checkpoint outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43/best_model.pt --out outputs/c08_20261120/fit_four --replay
```

Để tái lập lượt một bản ảnh, thay `fit_four` bằng `fit_one`, `--training-views 4` bằng `--training-views 1` và chọn biểu đồ `--method C08_head`. Cả hai lượt dùng chung cache. File `notebook_qa.json` ở `outputs/c08_20261120/` lưu kết quả thử cài mã nhúng, nạp trọng số và dự đoán top 3 một crop thật trên máy cá nhân.

**Đã hoàn tất.** Replay độc lập từ ảnh của cả hai bộ trọng số đều PASS trên 600 ảnh. Gói bàn giao đã kiểm SHA từng tệp ở `outputs/handoffs/2026-11-20/CameraTrapML_C08_gap.zip`. Mặc định notebook dùng mô hình phối hợp bốn bản ảnh. Cấu hình đạt 528/600 nằm trong cùng gói, thư mục `fit_one`, tùy chọn `C08_head`. Thử nghiệm và kiểm tra thực hiện local, chưa chạy Colab từ xa hoặc thay model mặc định của demo.
