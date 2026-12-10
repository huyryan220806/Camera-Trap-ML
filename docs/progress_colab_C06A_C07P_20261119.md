# Tiến độ C06A, C07P và C07TTA ngày 19/11/2026

**Hoàn tất kiểm tra, tái lập trên máy cá nhân và tạo notebook bàn giao.** Điểm tiếp tục cho lần sau là gói `outputs/handoffs/2026-11-19/CameraTrapML_C07_ban_giao.zip` và hướng dẫn `docs/RUN_C07TTA_20261119.md`. Bản kết quả chi tiết ở `reports/colab/C06A_20261119/KET_QUA_C06A_C07.md`.

| Phương án | Đúng / 600 | Val accuracy | Val macro-F1 | Val CE |
|---|---:|---:|---:|---:|
| C06A, epoch 17 | 514 | 85,67% | 85,59% | 0,43540 |
| C05A, epoch 12 | 520 | 86,67% | 86,57% | 0,42068 |
| C07P, head CLS với L2 = 0,1 trên C05A | 522 | 87,00% | 86,90% | 0,48068 |
| C07TTA, C05A với hai kích thước và phép lật | 527 | 87,83% | 87,81% | 0,40475 |

## Nguồn kiểm chứng

- Audit ZIP C06A ở `reports/colab/C06A_20261119/audit.json`.
- Lần chạy C07TTA hoàn chỉnh ở `outputs/colab_multiview_20261119/C07TTA_verified/`. Replay bốn lượt đạt, max logit delta bằng 0 trên cùng máy. So với Colab, baseline có 600/600 nhãn dự đoán khớp và max logit delta 0,000335.
- Lần chạy C07P hoàn chỉnh ở `outputs/colab_pool_probe_20261119/C07P_C05A_v3/`. Có sáu ứng viên, checkpoint đã chọn, biểu đồ loss/accuracy/macro-F1 và replay đạt. Các thư mục R0, R0_final, R0_converged và C05A_final lưu các thí nghiệm trước đó.
- Kiểm tra notebook và log sáu test ở `reports/colab/C06A_20261119/`. Phép kiểm ô dự đoán ảnh riêng dùng hai crop của một ảnh và đối chiếu đủ ba điểm dự đoán với đầu ra validation.
- Notebook C07TTA dùng kit ảnh cũ và ZIP kết quả C05A. Notebook C07P dùng cùng đầu vào, phục vụ tái lập lượt học lại head. Trong gói bàn giao, thư mục `results/` có ZIP C05A đúng SHA để khôi phục trên Drive khi cần.

## Nếu chạy tiếp

Để dùng C07TTA với ảnh riêng, mở notebook, thực hiện các ô nạp kit và checkpoint rồi chạy ô cuối với đường dẫn crop. Để tái lập đủ 600 ảnh trên Colab, chạy lần lượt cả notebook. Mỗi lượt dự đoán hoàn tất được lưu với hash. Nếu ngắt giữa một lượt, cùng cấu hình sẽ chạy lại lượt dở. C07P lưu từng shard feature và từng head đã hoàn thành.

Chỉ cần đối chiếu một ZIP Colab mới khi người dùng gửi. Số liệu hiện tại lấy từ validation trên crop có sẵn box. Nếu đánh giá toàn bộ demo, cần đo thêm detector, luồng duyệt và độ trễ trên thiết bị demo. Không có lượt train hoặc replay local nào còn chờ. Chưa commit hoặc push.
