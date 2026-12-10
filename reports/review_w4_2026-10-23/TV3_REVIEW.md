# Rà soát TV3 tuần 4 - 23/10/2026

**Kết luận: CHƯA ĐẠT bàn giao đầy đủ. B2 đạt; B3 nạp được nhưng chưa tái lập chính xác báo cáo gốc. Cần bổ sung hồ sơ và sửa hướng dẫn tích hợp trước nghiệm thu toàn bộ. Không bắt buộc train lại B3.**

Nhánh: `feat/crop-classifier`, commit `65b99b9def6a147abe6a4d436c18a067f3f37dc4`.
Đã chạy 99/99 kiểm thử thành công, 21,715 giây. Không sửa code nhánh, không thay checkpoint, không suy luận trên Test, không push/merge.

## Các vấn đề cần xử lý

### 1. [P2] B3 chưa tái lập báo cáo và thiếu bằng chứng của lần huấn luyện gốc

Nguồn: [train_b3.py dòng 444](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/scripts/train_b3.py#L444), [quyết định dòng 77](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/reports/tv3/TV3_W4_DECISION.md#L77).

Phần reload sau train hiện kiểm tra epoch/marker và một tensor ngẫu nhiên, chưa chạy lại validation để đối chiếu kết quả. Báo cáo nói lưu đầy đủ log B3, nhưng nhánh đang bàn giao và thư mục B3 trên máy này chưa có log huấn luyện B3 gốc, runtime gốc, training commit/run ID hay bộ dự đoán đầy đủ chưa làm tròn. Log đã có ở `reports/tv3/train_log.jsonl` là của B2, không thay thế log B3.

Đã nạp file người dùng cung cấp bằng `weights_only=True`, kiểm tra cấu hình/nhãn/manifest và SHA toàn bộ 3.400 ảnh train+val; chạy mới trên 600 ảnh validation / 680 crop. Hai dự đoán khác báo cáo gốc:

| image_id | Nhãn thật | Báo cáo gốc B3 | Chạy lại CPU |
|---|---|---|---|
| cc293eb4-8c29-11eb-81b9-000d3a74c7de | sambar | eurasian_wild_pig | sambar |
| cbdf50b3-8c29-11eb-a63b-000d3a74c7de | common_palm_civet | common_palm_civet | annamite_striped_rabbit |

Tổng đúng vẫn 446/600 nhưng ma trận nhầm lẫn, danh sách lỗi, precision và một số F1 từng lớp khác nhau. Không thể bỏ qua bằng cách chỉ so accuracy hoặc làm tròn. Native model và adapter cho logits giống nhau hoàn toàn trong lần kiểm định này; chưa có bằng chứng lỗi do adapter hay file checkpoint hỏng. Chưa đủ chứng cứ kết luận nguyên nhân gốc của sai lệch.

**Cần bàn giao:** log B3 gốc, cấu hình, SHA checkpoint do TV3 xác nhận, runtime thực tế (Python, torch, torchvision, Pillow, GPU/CUDA/cuDNN, TF32/determinism), training commit/run ID và dự đoán/logits chưa làm tròn nếu còn. Không điền suy đoán vào thông tin thiếu.

Nếu không khôi phục được, bổ sung một bản đính chính ghi rõ `B3 reference reproduction UNRESOLVED; exploratory only; excluded from Test`, liên kết các lần kiểm định và giữ B2. Không thay báo cáo gốc bằng kết quả mới để tạo cảm giác đã khớp; không train lại/chọn lại mô hình sau khi đã xem Test. Cập nhật phần reload cho các lần chạy tương lai để kiểm tra toàn bộ validation và lưu sai lệch.

### 2. [P2] Công cụ phân tích lỗi có thể ghi đè bằng chứng gốc

Nguồn: [error_analysis.py dòng 454](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/scripts/error_analysis.py#L454), [dòng 557](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/scripts/error_analysis.py#L557).

Chạy lại với cùng output mặc định ghi đè `error_analysis_b3.json/.md`; dữ liệu ảnh không được preflight hash vì `preflight_hash_check=False`. JSON chỉ ghi đường dẫn checkpoint, không gắn SHA checkpoint/manifest/runtime. Khi CPU/GPU đã có sai lệch quan sát được, chạy chẩn đoán có thể thay mất báo cáo tham chiếu bằng một kết quả khác mà không lưu đủ nguồn gốc.

**Cần sửa:** output theo run/attempt mới, từ chối thư mục đã có kết quả; xác minh checkpoint và dữ liệu đã khóa trước suy luận; ghi SHA/runtime đầy đủ; kiểm thử từ chối ghi đè và ảnh sai hash. Giữ nguyên các báo cáo cũ. Dùng `weights_only=True` cho checkpoint hiện có, không cần cơ chế pickle không giới hạn ở dòng 403 hoặc hướng dẫn dòng 90 của báo cáo quyết định.

### 3. [P2] Không gộp mọi box của ảnh demo thành một loài

Nguồn: [TV3_W4_DECISION.md dòng 102](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/reports/tv3/TV3_W4_DECISION.md#L102).

Khuyến nghị bắt adapter TV4 lấy trung bình softmax của tất cả box rồi argmax chỉ đúng với benchmark đã lọc một loài xác định trên mỗi ảnh. Ảnh demo có thể chứa nhiều loài. Gộp như vậy làm mất kết quả từng box và trái yêu cầu nhiều box/top-3 của TV4; cũng không bảo đảm accuracy 74,67% trên box do detector dự đoán.

**Cần sửa:** phân biệt benchmark một nhãn/ảnh với inference demo. Demo giữ top-3 và điểm dự đoán riêng cho từng box; score không phải xác suất đã hiệu chỉnh. Khuyến nghị ngưỡng 0,50 ở dòng 101 chỉ được ghi là heuristic chưa kiểm định, không coi là ngưỡng chính thức hoặc chỉnh ngưỡng dựa trên Test.

### 4. [P3] Sửa số B1 và giảm mức khẳng định nguyên nhân

Nguồn: [TV3_W4_DECISION.md dòng 26](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/reports/tv3/TV3_W4_DECISION.md#L26), [dòng 54](https://github.com/huyryan220806/Camera-Trap-ML/blob/65b99b9def6a147abe6a4d436c18a067f3f37dc4/reports/tv3/TV3_W4_DECISION.md#L54).

- Macro-Precision B1 phải là **57,49%** (`0.574861036874385`), không phải 56,88%. Nguồn: `experiments/B1_run01/results/val_metrics.json` tại nhánh TV2 `5fe9083`.
- Chênh lệch phần trăm giữa các mô hình nên ghi bằng **điểm phần trăm**.
- Một run chưa chứng minh trọng số là nguyên nhân duy nhất làm giảm điểm; confusion matrix cũng không chứng minh lỗi do ảnh ban đêm. Viết là giả thuyết/quan sát; chỉ mô tả ảnh đã kiểm tra thực sự.
- Ảnh train đã cân bằng 350 ảnh/lớp. B3 đang dùng tần suất crop để tạo một biến thể thăm dò; không nên gọi đó là sửa mất cân bằng ở cấp ảnh.

## Kết quả kiểm định checkpoint

| Hạng mục | B2 | B3 |
|---|---:|---:|
| Best epoch | 21 | 14 |
| Số byte | 89.548.866 | 89.548.994 |
| Nạp an toàn / cấu hình / class map | PASS | PASS |
| Train/validation ảnh đúng SHA | 3.400 / 3.400 | 3.400 / 3.400 |
| Validation ảnh / crop | 600 / 680 | 600 / 680 |
| Macro-F1 chạy mới | 0.7454765175212033 | 0.7410527051783586 |
| Accuracy chạy mới | 0.7466666666666667 | 0.7433333333333333 |
| Logits native vs TV4 adapter, max delta | 0 | 0 |
| Ma trận và danh sách lỗi khớp tham chiếu | PASS | FAIL |

B3 tham chiếu có macro-F1 `0.7410465262846234`, macro-precision `0.7406316201298413`; chạy CPU mới cho macro-precision `0.7408712201097654`. Bằng chứng chẩn đoán CUDA đã lưu bên TV2 cũng không khớp hoàn toàn, nhưng **lượt rà soát này chỉ chạy CPU**, không xác nhận CUDA bằng một lần chạy mới.

SHA-256 B3: `93ae48dd4b42fa6062daed3a9a1869d620bd7ba9e7ae2aa274085b061f76300b`.
SHA-256 B2: `8787ffaf1e56e6316a137e2f94f81b0a21608910bb3198fe6724c129242127e5`.

Đường dẫn file đã kiểm tra trên máy người dùng:

- B3: `D:/VLU/261/ML/CameraTrapML/outputs/tv3/b3/best_model.pt`.
- B2: `D:/VLU/261/ML/CameraTrapML/outputs/tv3/b2/best_model.pt`.

Bằng chứng: [B3 verification](b3_verification.json), [B2 verification](b2_verification.json), [99 kiểm thử](tv3_tests.txt). Toàn bộ dự đoán validation chạy mới được giữ tại `outputs/review_w4_2026-10-23/` trên máy người dùng. Không đưa ảnh hoặc trọng số vào Git.

## Điều kiện kiểm tra lại

1. Giữ nguyên bằng chứng cũ, bổ sung hồ sơ B3 hoặc bản công bố giới hạn rõ ràng nếu không thể khôi phục.
2. Chặn ghi đè ở công cụ phân tích lỗi, bổ sung hash/runtime và kiểm thử tương ứng.
3. Sửa hướng dẫn đa box, score/ngưỡng và số liệu B1; phân biệt quan sát với giả thuyết.
4. Push sửa đổi lên `feat/crop-classifier`, cung cấp commit để review lại. Không cần tạo nhánh thành viên mới.

Việc B3 chưa hoàn tất hồ sơ không làm mất hiệu lực B2 đã kiểm định. Trong thí nghiệm hiện có, chưa có bằng chứng B3 tốt hơn B2; đây không phải kết luận B2 luôn tốt hơn hoặc khác biệt có ý nghĩa thống kê. Giữ nguyên lựa chọn B2 và không dùng Test để tiếp tục chọn mô hình.
