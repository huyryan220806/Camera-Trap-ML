# Kiểm tra C01 và lượt thử tiếp theo — 18/11/2026

**Kết luận:** C01 đã tiến đến vùng ổn định. Có khoảng cách train–validation đáng quan tâm và dấu hiệu học thêm vào train trong khi validation chững lại; chưa có bằng chứng loss phân kỳ hay lỗi gradient. Không nên kết luận mô hình hỏng chỉ vì hai đường loss không gặp nhau.

Nguồn: `COLAB_C01_seed43_result_20261118T162540.zip` do người dùng gửi. Chỉ dùng train/validation. Không đánh giá Test trong lần kiểm tra này.

## 1. Số liệu thực tế

| Chỉ số | Epoch 1 | Best epoch 15 | Epoch 20 |
|---|---:|---:|---:|
| Train eval CE | 0,40985 | 0,22251 | 0,21938 |
| Validation CE | 0,48228 | 0,42211 | 0,42226 |
| Train accuracy | 87,99% | 94,09% | 94,28% |
| Validation accuracy | 84,00% | **86,50%** | 86,50% |
| Validation macro-F1 | 83,96% | **86,40%** | 86,40% |

- Best checkpoint: epoch **15**, đúng **519/600 ảnh**, sai **81 ảnh**. Macro-F1 chính xác: 0,8639925462.
- Khoảng cách accuracy ở best checkpoint: **7,59 điểm phần trăm**. Train/validation đều đo ở chế độ eval, không augmentation.
- Validation CE thấp nhất ở epoch **13**: 0,42058. Best theo macro-F1 ở epoch 15 là đúng tiêu chí đã định; CE và F1 không nhất thiết chọn cùng epoch. Khi F1 bằng nhau, code giữ checkpoint xuất hiện trước.
- Từ khoảng epoch 9, validation CE gần như đi ngang. Epoch 15–20 có cùng accuracy và macro-F1. Train CE tiếp tục giảm nhưng lợi ích validation rất nhỏ.
- Địa điểm train/validation tách biệt, vì vậy chênh lệch bối cảnh cũng có thể góp phần vào gap. Một lần chạy chưa đủ để quy toàn bộ gap cho overfitting hoặc một siêu tham số.
- Để đạt 88% accuracy trên đúng tập này cần đúng 528/600 ảnh: hơn C01 **9 ảnh**. Đây là mục tiêu thử nghiệm, chưa phải kết quả hay bảo đảm.

## 2. Đã kiểm tra gì?

- CRC ZIP; SHA-256 checkpoint; nguồn trainer trong ZIP khớp trainer của kit đã phát hành.
- Config, class map, dataset hash, R0 hash khớp bộ dữ liệu/khởi tạo đã khóa.
- Checkpoint nạp bằng `torch.load(weights_only=True)`; tensor hữu hạn, đúng tên/shape. Đối chiếu R0 cho thấy chỉ tensor thuộc hai block cuối, norm cuối và head thay đổi; phần đóng băng giữ nguyên.
- Tính lại confusion matrix, accuracy, macro-F1, CE và dự đoán cấp ảnh từ 680 crop logits: khớp kết quả lưu. Đúng 600 ảnh và crop ID theo manifest.
- Receipt replay trên Colab: **PASS**, độ lệch logit tối đa **0,0**, best epoch 15. Đây là receipt trong gói; kiểm tra tại máy này là kiểm toán tensor/metric, không phải chạy lại toàn bộ forward DINOv3.
- `completion.json` còn `replay: PENDING` là trạng thái cũ trước bước Replay. Receipt `replay_20261118T162539.json` là bằng chứng bước Replay đã hoàn tất.

Chi tiết máy: NVIDIA L4 (~22 GiB VRAM), Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, FP32, seed43. Tổng thời gian train+eval được log khoảng **49,7 phút**, chưa bao gồm toàn bộ thời gian giải nén, lưu checkpoint/Drive và xuất biểu đồ.

## 3. Lỗi code tìm thấy và đã sửa

Hàm cosine LR cũ về **0 ngay khi bắt đầu epoch 20**. Log có bốn LR đều bằng 0; train-eval epoch 19 và 20 giống nhau. Epoch cuối vẫn chạy forward/backward nhưng optimizer không cập nhật trọng số.

Đã sửa `scheduler_for()` để LR dương trong mọi epoch được huấn luyện; về 0 sau cập nhật của epoch cuối. Thêm kiểm tra LR trong vòng train và regression test xác nhận tham số thực sự thay đổi ở epoch cuối, với nhiều cặp tổng epoch/warmup.

**Lỗi này không giải thích toàn bộ gap:** validation đã chững trước epoch 20, best nằm ở epoch 15. Sửa lịch LR chưa đồng nghĩa đã chữa overfitting hay accuracy chắc chắn tăng. Lịch LR mới thay đổi nhẹ cả pha cosine, nên phải dùng một đối chứng mới.

Không ghi đè ZIP/kit/C01 cũ. Không resume checkpoint C01 bằng mã mới vì hash nguồn khác. Các run mới đều bắt đầu lại từ R0 để so sánh công bằng.

## 4. Thử có đối chứng

| Thứ tự | Preset | Block học | Head dropout | Weight decay | Khác với đối chứng |
|---|---|---:|---:|---:|---|
| 1 | C01S | 2 | 0 | 0,01 | Đối chứng với lịch LR mới |
| 2 | C03S | 2 | 0,1 | 0,01 | Chỉ thêm head dropout |
| 3, nếu cần | C02S | 1 | 0 | 0,01 | Chỉ học một block cuối |

Cùng R0, seed43, ảnh/split, batch16 ảnh, crop microbatch8, LR backbone 1e-5 / head 1e-4, 20 epochs, warmup2, patience5, label smoothing0, flip ngang0,5, FP32. Weight decay áp dụng theo optimizer hiện có, không áp dụng cho bias/LayerNorm.

C01 đang **dropout=0** nên không thể giảm nữa. C03S thử 0,1 để tăng regularization tại đặc trưng trước head; chưa có bằng chứng đây là mức tối ưu. Trong PyTorch, `p` là xác suất đặt phần tử về 0 khi train; khi eval dropout không tác động. [Tài liệu PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html).

Không tăng 100 epoch hoặc mở thêm nhiều block ngay vì validation đã chững. Không đổi dropout, LR, augmentation, weight decay và smoothing đồng thời rồi quy kết yếu tố nào hiệu quả.

Chọn theo macro-F1 validation của best checkpoint, xem kèm accuracy, CE và recall các lớp yếu. Không chọn chỉ vì train/validation gần nhau. Xác nhận thêm seed44/45 cho ứng viên có triển vọng; không lặp vô hạn để tối ưu riêng 600 ảnh validation. Khóa lựa chọn trước khi đánh giá Test.

## 5. Lớp nào cần chú ý?

Mỗi lớp validation có 75 ảnh.

| Lớp | Đúng/75 | Recall | F1 |
|---|---:|---:|---:|
| large_antlered_muntjac | 54 | 72,00% | 78,83% |
| annamite_striped_rabbit | 72 | 96,00% | 94,74% |
| sambar | 63 | 84,00% | 82,35% |
| chinese_serow | 69 | 92,00% | 91,39% |
| common_palm_civet | 65 | 86,67% | 86,67% |
| masked_palm_civet | 57 | 76,00% | 78,62% |
| silver_pheasant | 72 | 96,00% | 95,36% |
| eurasian_wild_pig | 67 | 89,33% | 83,23% |

Các hướng nhầm nhiều nhất: mang lớn → nai 10 ảnh; masked_palm_civet → common_palm_civet 8 ảnh; hướng ngược lại 7 ảnh; mang lớn → lợn rừng 5 ảnh. Có 5/81 lỗi với max softmax score ≥0,9; điểm này **không phải xác suất đã hiệu chỉnh**.

Danh sách đủ 81 lỗi: `validation_errors.csv`, có image ID, chuỗi, địa điểm, nhãn và điểm. Dùng để kiểm tra chất lượng box/ảnh và mô tả lỗi; không tự sửa nhãn validation chỉ vì mô hình đoán khác.

## 6. Chạy ngay

1. Mở `notebooks/CameraTrapML_Colab_C01_Followup.ipynb` trên Colab bằng Upload notebook. File chỉ khoảng 56 KB; trainer mới đã nhúng sẵn.
2. Chọn Python3 / GPU L4 như C01. Giữ ZIP dữ liệu và `.zip.sha256` cũ tại `My Drive/CameraTrapML_Colab`.
3. Chạy các ô từ trên xuống. Ô cấu hình để `EXPERIMENT='C01S'`, `RESUME=False`. Không chạy đồng thời notebook C01 cũ.
4. Sau train, chạy xem biểu đồ → Replay → xuất ZIP. Lưu kết quả trên Drive `CameraTrapML_Colab/results/`.
5. Đổi `EXPERIMENT='C03S'`, vẫn `RESUME=False`, rồi chạy lại từ ô cấu hình đến xuất ZIP. C02S làm tương tự nếu cần. Không sửa LR/dropout giữa một run.
6. Nếu Colab ngắt: cùng notebook/config/run ID, chạy lại các ô chuẩn bị, đặt `RESUME=True`. Epoch dang dở chạy lại từ checkpoint epoch đã hoàn tất. Nếu runtime/GPU thay đổi, chỉ bật `ALLOW_RUNTIME_CHANGE=True` khi chấp nhận và ghi nhận việc tiếp tục không bảo đảm giống từng bit.

Bản sửa vượt **9 tests**, gồm lịch LR, loss nhiều crop, metric cấp ảnh, đóng băng/dropout/eval, tiếp tục sau ngắt, backup bị hỏng và phục hồi xuất checkpoint. Chưa chạy C01S/C03S/C02S full trên Colab; chưa có kết quả chứng minh mức tăng điểm.

Biên bản máy đọc: `audit.json`. SHA ZIP gốc: `da36d22297bf2997582a19b1862ab181bae155626cbb1f68212412b4f5a74645`.
