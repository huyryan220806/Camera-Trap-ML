# C07P — thử bộ phân loại với CLS + mean patch của DINOv3

## Mục đích

C06A đạt 85,67% accuracy / 85,59% macro-F1 validation, thấp hơn C05A 86,67% / 86,57%. Giảm từ hai block xuống một block chưa giúp tổng quát hóa. Không tiếp tục tăng epoch cho C06A.

C07P kiểm tra một hướng khác: đóng băng backbone C05A (mặc định) hoặc R0, trích đặc trưng một lần, học lại bộ phân loại tuyến tính với regularization L2. Có đối chứng CLS và CLS + mean patch theo cách biểu diễn được nêu trong [model card DINOv3](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md). Pilot dùng L2 rất nhỏ đã fit train quá mạnh; bản bàn giao dùng grid mạnh hơn và giữ log pilot để kiểm chứng.

Đây là thí nghiệm có kiểm soát, không phải khẳng định code CLS-only trước đây sai hoặc DINOv3 chắc chắn đạt 88%. Sáu ứng viên dùng chung dữ liệu, chuẩn hóa, objective và thuật toán tối ưu; khác loại đặc trưng và mức L2 đã định trước. Đối chiếu với C05A là so hai quy trình huấn luyện, không được quy mọi chênh lệch cho riêng mean patch.

## Chạy trên Colab

1. Upload notebook `notebooks/CameraTrapML_Colab_C07P_PooledProbe.ipynb` lên Colab.
2. Chọn Python 3, GPU L4 hoặc T4. Giữ nguyên cặp torch/torchvision của Colab.
3. Dùng lại `MyDrive/CameraTrapML_Colab/CameraTrapML_Colab_2026-11-18.zip` và file `.zip.sha256`. Không cần upload lại 3,6 GB ảnh. Giữ ZIP kết quả C05A tại `MyDrive/CameraTrapML_Colab/results/COLAB_C05A_photo_seed43_result_20261119T081815.zip`; notebook tự lấy đúng checkpoint và kiểm SHA. ZIP này khoảng 83 MB, không phải gói ảnh. Nếu chọn `BACKBONE='R0'`, không cần ZIP C05A.
4. Chạy các cell theo thứ tự: mount/kiểm kit → cài source → trích feature và fit sáu head → xem số liệu → replay → xuất ZIP.
5. Giữ cấu hình mặc định trong lần đầu; gửi ZIP kết quả và `.zip.sha256` được in ở cell cuối.

Run mặc định: `MyDrive/CameraTrapML_Colab/runs/COLAB_C07P_C05A_pool_probe_v2`.

GPU dùng trong giai đoạn trích đặc trưng và replay ảnh. Khi fit head, chương trình dùng CPU và cache; GPU ít hoạt động ở bước này là chủ đích, không phải mất kết nối hoặc không học.

## Thông số đã khóa

| Thành phần | Giá trị |
|---|---|
| Backbone | C05A DINOv3 ViT-S/16 (tùy chọn R0), đóng băng toàn bộ trong lượt này |
| Ảnh | 4.246 train / 600 validation, cùng split đã khóa |
| Crop | 4.729 train / 680 validation; resize/normalize cũ |
| Feature | CLS 384 hoặc CLS + mean patch 768 chiều |
| Chuẩn hóa feature | Mean/std fit trên train; tổng trọng số mỗi ảnh bằng 1 |
| Augmentation | Không dùng trong phép thử cache này |
| Dropout | Không dùng; head tuyến tính |
| Regularization | L2 lambda: 0,01; 0,1; 1; không phạt bias |
| Objective | CE bình quân theo ảnh + lambda/2 × tổng bình phương trọng số |
| Optimizer | L-BFGS-B, tối đa 1.000 iteration, thường dừng sớm khi objective/gradient đạt ngưỡng |
| Dừng trong một fit | Chỉ theo objective/gradient train; không early-stop bằng validation |
| Chọn ứng viên | Macro-F1 validation cao nhất trong các final fit đã hội tụ |
| Test | Không đọc, không dùng để chọn |

Lambda L2 của C07P không có cùng ý nghĩa/số học với `weight_decay` AdamW trong C05A/C06A. Không chép trực tiếp các giá trị giữa hai thuật toán.

## Đọc biểu đồ đúng

Biểu đồ có loss, accuracy và macro-F1 của train/validation, từ log thật, không làm mượt. Trục ngang là **iteration L-BFGS, không phải epoch**. Head bắt đầu bằng trọng số 0, nên iteration 0 không phải R0/C05A đã có head huấn luyện. Checkpoint gốc được đánh giá riêng trong `baseline.json`.

Hai đường không bắt buộc gặp nhau. Đánh giá bằng metric validation, lỗi từng lớp và khả năng tái lập. Train CE được vẽ cùng cách tính với validation CE; objective có L2 lưu riêng trong history. Không đổi định nghĩa loss để làm khoảng cách đẹp hơn.

Mỗi candidate xuất final fit; không chọn một điểm tốt nhất tình cờ trên đường validation. `optimizer.success=False` được ghi rõ và candidate đó không được chọn. Nếu không có candidate hội tụ, chương trình dừng thay vì xuất một checkpoint được gọi nhầm là đã hội tụ.

## Tiếp tục sau gián đoạn

Chạy lại đúng notebook, cùng tên run và thư viện/runtime:

- Mỗi shard 256 crop có receipt SHA; shard hoàn tất được tái sử dụng.
- Mỗi head hoàn tất có receipt hash cho weights, log và metric; không fit lại head đã xong.
- Shard/head đang dở sẽ chạy lại. Không tuyên bố khôi phục chính xác trạng thái nội bộ L-BFGS giữa một head.
- Nếu binding/source/runtime khác, chương trình dừng. Dùng tên run mới để tránh trộn kết quả; không xóa/sửa receipt để vượt kiểm tra.

Không dùng `RESUME=True` của notebook C05A cho C07P. C07P tự phát hiện các phần hoàn tất.

## Checkpoint và suy luận

Checkpoint có format riêng `CAMERATRAP_DINO_POOL_PROBE_V1`, chứa backbone, scaler, head, class map và binding. **Không nạp vào adapter C05A/C06A cũ.** Loader `Probe` nằm trong source đi kèm; script `scripts/replay_colab_pool_probe.py` nạp lại checkpoint và suy luận từ ảnh để kiểm tra.

Gói kết quả chứa source, sáu candidate, checkpoint, biểu đồ và receipt replay. Cache feature giữ trên Drive, không đóng gói lại. Chỉ coi checkpoint đã kiểm định khi replay PASS; kết quả vẫn là validation, không phải một test độc lập mới.

## Chạy lại trên máy này

```powershell
.venv-r7/Scripts/python.exe -X utf8 -m src.training.colab_dino_pool_probe --kit-root outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit --out outputs/colab_pool_probe_20261119/C07P_C05A_v3 --device cuda --batch 32 --maxiter 1000 --backbone-checkpoint outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43/best_model.pt
.venv-r7/Scripts/python.exe -X utf8 scripts/replay_colab_pool_probe.py --kit-root outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit --run outputs/colab_pool_probe_20261119/C07P_C05A_v3 --device cuda
```

Không sửa config hoặc code trong lúc một run đang chạy. Xem kết quả thực tế và trạng thái mới nhất ở `docs/progress_colab_C06A_C07P_20261119.md`.
