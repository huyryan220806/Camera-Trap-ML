# Kiểm tra lại TV3 tuần 4 - 25/10/2026

**Kết luận: CHƯA ĐẠT hoàn toàn. Có nhiều sửa đổi đúng, nhưng còn 3 lỗi kỹ thuật và 1 điểm cần đính chính trong hồ sơ. Chưa chuyển sang TV4 tuần 4 theo điều kiện người dùng đặt ra.**

Nhánh: `feat/crop-classifier`, commit `4b4a691`.
Toàn bộ kiểm thử: **101/101 PASS**, 26,076 giây. Các lỗi dưới đây được kiểm tra thêm ngoài bộ test của TV3. Không train lại mô hình chính thức, không chạy suy luận Test, không đổi ảnh/nhãn/checkpoint hay báo cáo cũ.

## Các lỗi còn lại

### 1. [P2] Reload vẫn có thể báo tái lập thành công khi kết quả khác

Nguồn: [scripts/train_b3.py dòng 463](https://github.com/huyryan220806/Camera-Trap-ML/blob/4b4a691/scripts/train_b3.py#L463).

Đã thêm chạy toàn bộ validation sau reload, nhưng chỉ so macro-F1 đã làm tròn, chấp nhận chênh lệch tới `0.01` (1 điểm phần trăm). Nếu lớn hơn ngưỡng thì chỉ ghi warning; hàm vẫn xuất báo cáo bình thường. Ma trận nhầm lẫn/dự đoán không được đối chiếu, và kết quả reload không được lưu vào báo cáo JSON.

Đã kiểm tra luồng điều khiển bằng dữ liệu giả lập, không huấn luyện thật:

- Đưa vào kết quả B3 gốc và kết quả kiểm định CPU ngày 23/10: F1 `0.7410` và `0.7411`, ma trận khác nhau. Code vẫn ghi **mô hình tái lập kết quả validation**.
- Giả lập F1 giảm `0.02`: chỉ có warning, vẫn trả về báo cáo thành công và không lưu kết quả reload.

**Sửa tối thiểu:** lưu một file kiểm định reload riêng gồm trạng thái, ma trận, metrics chưa làm tròn, danh sách dự đoán/ID và sai lệch. Đối chiếu nhãn dự đoán và ma trận chính xác; tách dung sai số thực cho logits/loss nếu cần. Khi không khớp phải ghi FAIL/UNRESOLVED, không in thành công và không tự đổi báo cáo tham chiếu. Thêm test cho sai ma trận dù F1 gần nhau và sai lệch vượt ngưỡng. Giữ nguyên checkpoint/báo cáo huấn luyện cũ để chẩn đoán.

### 2. [P2] Mẫu code bàn giao mới không nạp được checkpoint B2 thật

Nguồn: [reports/tv3/TV3_W4_DECISION.md dòng 105](https://github.com/huyryan220806/Camera-Trap-ML/blob/4b4a691/reports/tv3/TV3_W4_DECISION.md#L105).

Ví dụ mới tạo `torchvision.models.resnet18` rồi gán `model.fc`. Checkpoint B2 thực tế được lưu từ `B2CropClassifier`: tên trọng số là `backbone.*` và `classifier.1.*`. Nạp thẳng vào ResNet18 trả lỗi `Missing key(s)` / `Unexpected key(s)`.

Đã tái hiện bằng chính `outputs/tv3/b2/best_model.pt`, SHA-256 `8787ffaf1e56e6316a137e2f94f81b0a21608910bb3198fe6724c129242127e5`. Nạp cùng file bằng `B2CropClassifier` thì PASS. Không có lỗi ở bản checkpoint.

**Sửa tối thiểu:** dùng lớp native của repo hoặc adapter TV4 đã kiểm định, ví dụ:

```python
import torch
from src.models.b2_classifier import B2CropClassifier

ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model = B2CropClassifier(
    num_classes=ckpt["num_classes"],
    backbone_name=ckpt["backbone_name"],
    pretrained=False,
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

Trong đó `checkpoint_path` là đường dẫn B2 đã xác minh checksum. Giữ nguyên preprocessing và class mapping đã khóa; không dùng `strict=False` để che lỗi key. Thêm test chạy đúng mẫu bàn giao bằng một checkpoint native giả lập.

### 3. [P2] Phân tích lỗi vẫn không mặc định xác minh dữ liệu đã khóa

Nguồn: [scripts/error_analysis.py dòng 412](https://github.com/huyryan220806/Camera-Trap-ML/blob/4b4a691/scripts/error_analysis.py#L412), [dòng 493](https://github.com/huyryan220806/Camera-Trap-ML/blob/4b4a691/scripts/error_analysis.py#L493).

`preflight_hash_check=False` vẫn là mặc định; CLI chỉ bật khi người chạy nhớ thêm cờ. Hash checkpoint/manifest/provenance hiện được tính để ghi vào metadata, nhưng không so với hash dự kiến của bản đã khóa. Vì vậy, một bộ dữ liệu đã thay đổi vẫn có thể sinh báo cáo trông hợp lệ với hash của dữ liệu mới.

Kiểm tra tổng hợp với ảnh giả lập có hash sai: dataset mặc định vẫn mở ảnh; khi bật preflight mới bị chặn. Test mới của TV3 chỉ chứng minh nhánh `preflight=True` hoạt động, chưa chứng minh đường chạy mặc định của công cụ phân tích lỗi an toàn.

**Sửa tối thiểu:** đường chạy chính thức bắt buộc kiểm tra ảnh, manifest và provenance đối chiếu bản khóa trước suy luận; đối chiếu checksum và metadata checkpoint dự kiến. Nếu cần chế độ chẩn đoán dữ liệu chưa khóa thì đặt tên/marker riêng, không công bố như kết quả chính thức. Thêm test ở mức `run_error_analysis`/CLI, không chỉ gọi dataset trực tiếp. Ghi đủ runtime để lần sau so sánh được: torchvision/Pillow/CUDA/cuDNN/TF32/determinism, thiết bị và cỡ lô.

### 4. [P2] Không khẳng định nguyên nhân CPU/CUDA khi chưa có bằng chứng gốc

Nguồn: [reports/tv3/TV3_W4_DECISION.md dòng 20](https://github.com/huyryan220806/Camera-Trap-ML/blob/4b4a691/reports/tv3/TV3_W4_DECISION.md#L20).

Đã thêm dòng UNRESOLVED, nhưng câu tiếp theo lại kết luận sai lệch **do** CPU/CUDA cuDNN non-determinism. Hồ sơ bổ sung chưa có log/runtime/predictions gốc xác minh nguyên nhân này. Chẩn đoán CUDA của TV2 trước đây cũng chưa tái lập hoàn toàn báo cáo gốc. Có khác biệt giữa runtime không đồng nghĩa đã chứng minh nguồn gốc của mọi sai lệch.

**Sửa tối thiểu:** ghi đây là một giả thuyết; nguyên nhân gốc chưa xác định. Nêu rõ tài liệu nào còn thiếu, dẫn tới kiểm định CPU/CUDA đã có, giữ B3 ở trạng thái thăm dò và ngoài Test. Nếu không còn log gốc, công bố thiếu log thay vì nói đã bàn giao toàn bộ nhật ký. Không bắt buộc train lại B3 và không bịa thông tin môi trường cũ.

## Phần đã sửa đạt

- B1 macro-precision sửa thành 57,49%, phân biệt điểm phần trăm.
- Demo giữ top-3 theo từng box, không gộp nhiều loài thành một nhãn.
- Softmax là score chưa hiệu chỉnh; ngưỡng 0,50 chỉ là heuristic, không phải ngưỡng chính thức.
- `weights_only=True` cho đường nạp checkpoint mặc định.
- Mặc định từ chối ghi đè báo cáo đã tồn tại, có tham số attempt để tạo bản mới.
- JSON/Markdown phân tích lỗi thêm hash và thông tin runtime cơ bản.
- Báo cáo lỗi B2/B3 gốc, log B2 và dữ liệu comparison_v1 giữ nguyên so với commit 65b99b9.

Không dùng `--overwrite` để sửa báo cáo gốc khi chạy chẩn đoán; lưu attempt mới. Bộ test PASS không thay thế kiểm định checkpoint/dữ liệu thật.

## Bằng chứng và trạng thái TV4

- [Log 101 kiểm thử](tv3_tests.txt).
- [Kiểm tra tái hiện](reproduction_evidence.json): lỗi mẫu load với checkpoint thật, hai kiểm tra synthetic cho reload, kiểm tra hash ảnh giả lập; SHA checkpoint trước/sau giữ nguyên.
- [Log tái hiện](reproduction_log.txt). Cảnh báo scheduler trong log phát sinh do chủ động mock bỏ bước train/optimizer, không phải một lỗi mới được quy cho TV3.
- Script kiểm tra cục bộ: `outputs/review_w4_2026-10-25/reproduce_tv3_findings.py`.

Chưa chạy lại validation thật vì bản checkpoint không thay đổi và bằng chứng ngày 23/10 còn nguyên; các kiểm tra lần này nhằm xác minh code sửa mới. Chưa chạy Test, chưa merge, chưa push, chưa triển khai TV4 W4.

Người dùng yêu cầu chỉ chuyển sang TV4 khi TV3 đã ổn. Vì còn các lỗi trên, hiện chờ TV3 sửa hoặc người dùng cho phép sửa nốt TV3 tại đây. B2 đã được kiểm định trước đó vẫn dùng được; các phát hiện này không hủy kết quả Test B2 đã khóa.

Lưu ý tích hợp: `src/models/b2_classifier.py` đã thay đổi trong bản sửa. Không sửa lại hash trong hồ sơ Test đã khóa để làm nó khớp code mới; giữ lịch sử và tái kiểm tra bằng đúng phiên bản được ghi trong từng lần chạy.
