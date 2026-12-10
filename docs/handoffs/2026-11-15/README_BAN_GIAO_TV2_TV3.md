# Bàn giao toàn bộ phần mô hình và huấn luyện cho TV2, TV3

**Ngày 15/11/2026 — thay thế phân công TV1 tự train ngày 13/11.** TV1 không còn phụ trách chạy train; TV2 và TV3 chủ động phối hợp sửa code, kiểm định và vận hành. Chưa có lệnh train mới trong lần lập bàn giao này.

| Thành viên | Trách nhiệm chính | Tài liệu nhận việc |
| --- | --- | --- |
| TV2 — `feat/baseline` | Kiểm định checkpoint, phân tích khoảng cách train/validation, thống nhất thí nghiệm với TV3 và xác nhận ý thầy về dropout | [TV2_KIEM_DINH_R7_VA_DROPOUT.md](TV2_KIEM_DINH_R7_VA_DROPOUT.md) |
| TV3 — `feat/crop-classifier` | Tiếp nhận code và checkpoint, sửa luồng chạy/tiếp tục, triển khai thí nghiệm đã thống nhất, xuất đủ log và biểu đồ | [TV3_TIEP_NHAN_CODE_VA_TRAIN.md](TV3_TIEP_NHAN_CODE_VA_TRAIN.md) |

## 1. Trạng thái thực tế, không cần train lại từ đầu ngay

Run `R7_attempt01` đã train trên RTX 4060 Laptop 8 GB, dừng lúc khoảng **03:14 ngày 14/11/2026 (UTC+7)**. Lỗi được lưu gần nhất:

```text
BudgetExceeded('Wall-time GPU-session budget reached; keep checkpoints and ledger')
```

Đây là **chạm trần thời gian 3 giờ của bộ chạy**, không phải bằng chứng lỗi CUDA hoặc lỗi dropout. Đã hoàn tất **11 epoch**, best cũng là epoch 11; `bad_epochs=0`. Có cả `best_model.pt` và `last_model.pt`. Chưa có bằng chứng replay trong process mới cho R7, nên chưa coi là mô hình đã nghiệm thu.

| Chỉ số epoch 11 | Train ở chế độ eval, không augmentation | Validation |
| --- | ---: | ---: |
| Ảnh / crop | 4.246 / 4.729 | 600 / 680 |
| Cross-entropy cân bằng theo ảnh | 0,240854 | 0,424060 |
| Accuracy | 93,31% | 86,50% |
| Macro-F1 | 93,38% | 86,39% |

Khoảng cách accuracy là **6,81 điểm phần trăm**. Validation loss giảm từ 0,483317 xuống 0,424060; best ở epoch cuối đã hoàn tất. Cần phân tích nguy cơ overfitting và khác biệt địa điểm, chưa đủ để kết luận mô hình mất hội tụ hoặc dropout là nguyên nhân. Chỉ số trên đọc từ log/checkpoint đã lưu, **chưa phải kết quả tái đánh giá độc lập hôm nay**.

R6 tham chiếu: validation accuracy 86,50%, macro-F1 86,4187% ở epoch 13. R7 hiện macro-F1 86,3925%, thấp hơn khoảng 0,0262 điểm phần trăm; chưa thể nói R7 tốt hơn. Số epoch, runtime khác nhau cũng cần được ghi khi so sánh.

## 2. Ý kiến của thầy về giảm dropout

TV1 chuyển lại nguyên ý: **nghi overfitting, thầy bảo giảm Dropout**. Kiểm tra kiến trúc R7 thực tế cho thấy **36 module Dropout đều có `p=0`; 12 block có `sample_drop_ratio=0`; head là `Linear(384,8)`, không có dropout**. Vì vậy không thể giảm `p` của R7 xuống thấp hơn hiện tại.

Trong PyTorch, `p` là xác suất loại bỏ phần tử; giảm `p` làm giảm mức regularization do dropout. `keep probability = 1-p` là đại lượng ngược lại. TV2 cần xác nhận thầy đang nói tới mô hình/lớp nào, `p` hay xác suất giữ lại, và giá trị trước/sau. Không tự đổi lời thầy thành “tăng dropout”, cũng không thêm dropout vào R7 rồi gọi là “giảm”. Nguồn: [PyTorch — Dropout](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html).

Bằng chứng kỹ thuật: [DROPOUT_AUDIT.json](../../../reports/post_w6/handoff_2026-11-15/DROPOUT_AUDIT.json). Audit khởi tạo kiến trúc trên CPU để kiểm tra module; không train hay chạy suy luận dữ liệu.

## 3. Gửi những gì?

**Gói chính:** `outputs/handoffs/2026-11-15/CameraTrapML_R7_TV2_TV3_2026-11-15.zip` cùng file `.sha256` và `PACKAGE_CONTENTS.json` cạnh ZIP. Gói gồm code local của R7, hướng dẫn, manifest dữ liệu, checkpoint R0, cả hai checkpoint R7, log/biểu đồ, binding/runtime, ledger và bằng chứng kiểm tra. Code R7 hiện chưa commit/push; chỉ pull GitHub sẽ chưa có đủ phần này.

**Ảnh gửi riêng nếu thành viên chưa có:**

| File trên máy TV1 | Dung lượng xấp xỉ, GB thập phân | Giải nén tại |
| --- | ---: | --- |
| `data/images/swg_pilot_v2.zip` | 6,16 GB | Thư mục `data/images/` trong repo; ZIP đã có lớp `swg_pilot_v2/` |
| `outputs/tv1_w6/swg_train_expansion_w6_v1_additional.zip` | 2,25 GB | Gốc repo; ZIP đã chứa đường dẫn `data/images/...` |

Không giải nén pilot ở gốc repo; không giải nén gói bổ sung vào `data/images/` lần nữa. Hai ZIP ảnh không được lồng vào gói chính. Snapshot có metadata holdout để bảo toàn bản phát hành; **không dùng Test để lựa chọn thí nghiệm**.

### Cài nhận gói trên máy thành viên

1. Dùng một bản clone riêng của [Camera-Trap-ML](https://github.com/huyryan220806/Camera-Trap-ML), tránh ghi đè checkout đang sửa. Commit nền của run: `bda4eaa6bbc185420680ab00887dddb7b74b88dd`. Giải nén gói chính vào gốc clone, giữ cấu trúc thư mục. Kiểm SHA-256 của ZIP và `PACKAGE_CONTENTS.json` trước khi dùng.
2. Giải nén hai gói ảnh theo bảng nếu thiếu. Không đổi manifest/split/class map để khớp ảnh có sẵn; thiếu ảnh thì bổ sung đúng ảnh hoặc báo lỗi.
3. Tạo môi trường Python 3.12 riêng, PyTorch 2.6.0 + torchvision 0.21.0 CUDA 12.4 và `requirements-post-w6.txt`. Lệnh cài nằm trong [hướng dẫn cũ](../../TRAIN_R7_TV1.md), chỉ áp dụng phần môi trường; **không chạy tiếp lệnh train/resume cũ**. Nếu môi trường khác, ghi lại đầy đủ và để TV2 kiểm định tính tương đương.
4. Vendor DINOv3 không đi kèm trong ZIP. Tại gốc repo, nếu chưa có thư mục vendor, tạo checkout chính thức:

   ```powershell
   git clone https://github.com/facebookresearch/dinov3.git outputs/tv4/w5/dinov3_architecture
   git -C outputs/tv4/w5/dinov3_architecture checkout 6876159a11b4df116f30f667f8c9888617df0751
   git -C outputs/tv4/w5/dinov3_architecture status --short
   ```

   Nếu đã có checkout, kiểm commit và trạng thái sạch trước; không xóa công việc đang sửa. Checkpoint R0 trong gói đã chứa backbone và head, không cần tải thêm pretrained để khởi tạo R7.
5. Dùng `scripts/dino_post_w6.py status` để đọc ledger. `check --pixels --output outputs/post_w6/check_tv3_intake01.json` kiểm ảnh/runtime, không train; chọn tên output mới nếu đã tồn tại. Trên máy CPU cần chỉ rõ `--device cpu`. Smoke cũ là bằng chứng lịch sử, không tự coi là smoke đạt trên máy mới.

## 4. Thứ tự xử lý trước báo cáo ngày 16

1. **TV3 nhận gói; TV2 kiểm bằng chứng hiện có** và xác nhận ý thầy về dropout. Giữ nguyên toàn bộ R7_attempt01.
2. **TV3 ưu tiên luồng replay trên máy nhận**, TV2 độc lập đánh giá best epoch 11. Chỉ train thêm sau khi chốt một giả thuyết, run ID, thời gian và điều kiện dừng.
3. `--resume` hiện không giải quyết hết ngân sách: trần 3 giờ đã dùng hết và binding kiểm chặt code/config/runtime/Git HEAD. Chuyển máy hoặc đổi ngân sách cần triển khai continuation có nguồn gốc rõ ràng; không sửa checkpoint hay xóa ledger để vượt kiểm tra.
4. Thống nhất mốc dừng trước buổi báo cáo để còn kiểm định, tích hợp và viết kết quả. 11 epoch mất gần 3 giờ; 20 epoch trên cấu hình này ước tính khoảng 5,4 giờ, chưa tính mọi bước chuẩn bị/kiểm định. Không chạy hàng loạt R cho đến khi “đủ 88%”.
5. Nếu ứng viên mới chưa được nghiệm thu, dùng mô hình đã được duyệt trước đó và trình bày R7 là thí nghiệm đang kiểm định. Không đưa checkpoint mới vào demo chỉ vì điểm validation cao hơn.

## 5. Bằng chứng và giới hạn bàn giao

- [R7_STATUS_AUDIT.json](../../../reports/post_w6/handoff_2026-11-15/R7_STATUS_AUDIT.json): trạng thái, số liệu, SHA, source, runtime và giới hạn kiểm tra.
- `outputs/post_w6/runs/R7_attempt01/`: toàn bộ checkpoint, source snapshot, CSV/JSON và ba hình loss/accuracy/macro-F1.
- `outputs/post_w6/usage.json`: ledger gốc, giữ nguyên.
- Checkpoint R6 chưa có tại đường dẫn demo trên máy này. Gói chỉ chứa báo cáo/log R6; TV3 cung cấp đúng checkpoint R6 nếu cần replay R6, không thay bằng checkpoint khác.
- Các nhãn `owner=TV1` trong config/binding cũ là nguồn gốc lịch sử, không phải phân công mới. Không sửa chúng trong artifact đã chạy.
- Đã lưu bàn giao local; chưa gửi tin nhắn, chưa upload Drive và chưa push GitHub thay người dùng.
