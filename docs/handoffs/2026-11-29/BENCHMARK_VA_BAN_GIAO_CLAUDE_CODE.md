# Bàn giao cho Claude Code · Benchmark SWG và bước nâng cấp mô hình

**Ngày 29/11/2026** · Repository `CameraTrapML` · Thư mục làm việc trên máy Huy: `D:\VLU\261\ML\CameraTrapML`.

**Mốc cần vượt là phiên 03.** Trên 600 ảnh validation thuộc 8 loài, phiên này đúng **582 ảnh**, đạt **96,99663% Macro-F1** và **0,146635 cross-entropy**. C24 là mô hình hiện tại của nhóm. Phiên 01, 02 và 03 là các đối chứng chạy trên cùng dữ liệu SWG. Mục tiêu tiếp theo là cải thiện dự đoán trên camera mới, đồng thời xác định thành phần nào tạo ra mức tăng.

## 1. Bảng benchmark đã đối chiếu theo từng ảnh

| Mô hình và đầu vào khi suy luận | Đúng / 600 | Accuracy | Macro-F1 | Cross-entropy ↓ |
|---|---:|---:|---:|---:|
| C24 · gộp ảnh cùng chuỗi | 560 | 93,33% | 93,27% | 0,24992 |
| 01 · Google SpeciesNet v4.0.3a gốc, giới hạn 8 lớp, từng ảnh | 558 | 93,00% | 93,00% | 0,24310 |
| 01 · cùng trọng số, gộp chuỗi | 562 | 93,67% | 93,66% | 0,22995 |
| 02 · SpeciesNet tinh chỉnh trên SWG, từng ảnh | 573 | 95,50% | 95,51% | 0,25406 |
| 02 · cùng trọng số, gộp chuỗi | 576 | 96,00% | 96,01% | 0,24204 |
| 03 · adapter đã học, suy luận từng vùng riêng lẻ | 582 | 97,00% | 97,00% | 0,14666 |
| **03 · cùng adapter, xét các vùng trong chuỗi** | **582** | **97,00%** | **97,00%** | **0,14663** |

C24 còn có cấu hình đọc vùng chiếu sang khung hình lân cận, có thêm đầu vào cho 520/600 ảnh. Cấu hình này đúng 565/600, đạt Macro-F1 94,12% và CE 0,27567. Khi so sánh với 01–03 trên cùng các vùng ảnh có sẵn, dùng dòng C24 gộp chuỗi ở bảng trên. [Báo cáo C24](../../../reports/colab/C24/KET_QUA.md)

**Điều đáng thử tiếp.** Phiên 03 còn sai 18 ảnh. Trong đó, phiên 02 đúng 5 ảnh và C24 đúng 4 ảnh. Tổng cộng có **7 ảnh khác nhau** mà ít nhất một trong hai mô hình nhận đúng. Số đếm này dùng nhãn validation để nhìn lại các lỗi. Một bộ kết hợp thực tế phải tự chọn đúng loài khi chưa biết nhãn, nên cần thử trước trên các fold train. Trong 18 lỗi của 03 có 5 ảnh cầy vòi mốc bị nhận thành cầy vòi hương và 3 ảnh mang lớn bị nhận thành nai.

**Tác dụng của chuỗi.** Có 175 ảnh có ít nhất một ảnh khác cùng chuỗi trong manifest validation. Trên nhóm này, 02 tăng từ 168 lên 171 ảnh đúng khi gộp chuỗi. Với 03, hai cách suy luận đều đúng 172/175 và cho cùng nhãn top-1 trên cả 600 ảnh. Bằng chứng hiện tại ủng hộ adapter đã học trên SWG. Hiệu quả riêng của việc cho adapter xem thêm vùng lân cận lúc suy luận mới chỉ thể hiện ở mức giảm CE khoảng 0,00003.

**Độ chắc chắn.** So với C24, 03 sửa đúng 26 ảnh và sai thêm 4 ảnh. So với 02, 03 sửa đúng 11 ảnh và sai thêm 5 ảnh. Chênh Macro-F1 của 03 so với 02 là **+0,99 điểm phần trăm** với khoảng bootstrap 95% **[−0,29; +2,75]**. Phép tính lấy lại mẫu ghép cặp 4.000 lần theo 102 địa điểm, seed 43. Thứ hạng trên camera mới còn bất định.

## 2. Giao thức cần giữ để so sánh công bằng

- **Dữ liệu.** Train gồm 4.721 ảnh, 5.211 vùng động vật và 5 fold theo địa điểm. Validation gồm 600 ảnh, 680 vùng, 102 địa điểm, 508 chuỗi và 75 ảnh mỗi loài. Manifest tách train và validation theo địa điểm, chuỗi, ID ảnh và ID vùng. Tập test vẫn đóng. Validation đã được xem qua nhiều vòng phát triển.
- **Ý nghĩa phép đo.** Mỗi ảnh có một nhãn loài và có thể có nhiều vùng động vật đã được đánh dấu. Accuracy và Macro-F1 tính theo **ảnh**, sau khi lấy trung bình điểm các vùng trong ảnh. CE tính trên từng vùng rồi lấy trung bình trong từng ảnh, để mỗi ảnh có trọng số như nhau. Tệp điểm theo ảnh đủ để tính lại Accuracy và Macro-F1. Muốn tính lại CE đúng giao thức, cần điểm từng vùng hoặc chạy lại checkpoint. Các số trên đo bộ phân loại với vùng chuẩn. Đánh giá toàn bộ demo cần tính thêm những ảnh detector bỏ sót.
- **Khóa ghép dữ liệu.** Ghép dự đoán theo `image_ids`, kiểm tra nhãn trùng khớp rồi mới so sánh. Nhóm ngữ cảnh theo cặp `(location, seq_id)`. Ở 01/02, nếu có ảnh khác trong nhóm, điểm cuối là trung bình 50/50 giữa điểm ảnh hiện tại và điểm trung bình các ảnh còn lại. Ở 03, adapter đã dùng ngữ cảnh trước bước gộp vùng thành ảnh.
- **Cách chọn checkpoint.** Seed 43. Phiên 02 và 03 dùng fold camera 0 trong train (920 ảnh) để chọn epoch theo Macro-F1, rồi khởi tạo lại và huấn luyện trên đủ 4.721 ảnh. Phiên 02 chọn epoch 5, phiên 03 chọn epoch 1. Sau đó mới chấm 600 ảnh validation. Cả hai checkpoint đã được chạy lại trên RTX 4060 và khớp toàn bộ nhãn dự đoán Colab. Các log hiện có chưa đủ để kết luận khoảng cách train–validation của 02/03 theo cùng chế độ suy luận.
- **Phương pháp.** Phiên 02 tinh chỉnh đầu ra 8 lớp, `block7` và `top_conv` của SpeciesNet theo hướng Rajmohan và cộng sự. Phiên 03 giữ cố định bộ trích đặc trưng và lớp phân loại của SpeciesNet, học một khối Transformer 8 head theo ý tưởng Multi-Crop Attention của Dussert và cộng sự. Các con số trong bảng là kết quả triển khai của nhóm trên SWG. Mức trùng giữa dữ liệu tiền huấn luyện của Google và ảnh SWG chưa được xác minh. [Trọng số Google](https://www.kaggle.com/models/google/speciesnet/pyTorch/v4.0.3a/1) · [Rajmohan và cộng sự, 2026](https://doi.org/10.1016/j.scitotenv.2026.181926) · [Dussert và cộng sự, 2026](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210x.70260)

## 3. File cần có ở máy nhận

Trên máy Huy, mở Claude Code ngay tại thư mục gốc của dự án. Nếu chuyển máy, giữ nguyên cấu trúc đường dẫn bên dưới. Một số runner và kết quả đang ở bản làm việc cục bộ. Chỉ clone GitHub có thể thiếu chúng.

| Cần dùng để | Đường dẫn tương đối từ gốc dự án |
|---|---|
| Mang sang Colab | [Thư mục Colab](../../../outputs/handoffs/2026-11-29/SpeciesNet_SWG_Colab/) gồm `SWG_SpeciesNet_v1.zip` (4,42 GB) và ba notebook `01_SpeciesNet_base.ipynb`, `02_SpeciesNet_finetune.ipynb`, `03_Dussert_MCA_sequence.ipynb`. ZIP chứa ảnh vùng, `rows.json`, `class_map.json`, taxonomy và trọng số Google. |
| Sửa cách train và chấm | [Runner 01/02](../../../scripts/speciesnet_swg_colab.py), [runner 03](../../../scripts/dussert_mca_colab.py) và [script đóng gói notebook](../../../scripts/package_speciesnet_colab.py). Notebook có bản sao mã trong cell `%%writefile`. Khi đổi runner, đồng bộ bản notebook trước khi chạy Colab. |
| Đối chiếu 01/02/03 | [01 gốc](../../../reports/colab/SpeciesNet/base/run01/), [02 tinh chỉnh](../../../reports/colab/SpeciesNet/finetune/run01/) và [03 adapter](../../../reports/colab/SpeciesNet/dussert_mca/run01/). Mỗi thư mục có `config.json`, `metrics.json`, `validation.npz`. Phiên 02/03 còn có lịch sử chọn epoch và huấn luyện lại. |
| Nạp mô hình đã học | [Trọng số phiên 02](../../../outputs/speciesnet_colab_check/finetune_run01/swg8_adapter.pt) và [trọng số phiên 03](../../../outputs/speciesnet_colab_check/dussert_run01/mca_adapter.pt). Mỗi tệp chỉ chứa phần đã học và thông tin cấu hình. Cần ghép đúng backbone Google trong ZIP. Hai thư mục này cũng chứa `replay_metrics.json` từ RTX 4060. |
| Nâng cấp C24 của nhóm | [Giao thức C24](../../../reports/colab/C24/GIAO_THUC.md), [mã tổ hợp C24](../../../scripts/c24_fusion.py), [dự đoán theo ảnh/vùng](../../../outputs/c24/fusion_full/validation.npz) và [số liệu đã kiểm tra](../../../reports/colab/C24/verified.json). Nếu chạy lại toàn bộ C24 ở máy khác, mang theo các đặc trưng và checkpoint phụ thuộc của C24 theo runner. Kit SpeciesNet phục vụ chạy các phiên 01–03. |

**SHA-256 để kiểm tra sau khi chép**

| Tệp | SHA-256 |
|---|---|
| `SWG_SpeciesNet_v1.zip` | `2c8a3e1a139b8bb98d7854671b02f403663bd161df358a24037f470758fa1242` |
| `rows.json` trong ZIP | `27f26baf1e3f517e4ae6108e6114cbd06f1155d038afb371e2dfc30a2d5cf7bc` |
| `swg8_adapter.pt` của 02 | `71cc917b1801ee8ead8e07135401dc8ea8f98b26d11b65d4cf41a65b22cd0dcf` |
| `mca_adapter.pt` của 03 | `ea35ca2efc1f24ae4df5baf9da04184509d0d5e34226204a9454afef719ba82e` |

**Chạy lại trên Colab.** Đặt ZIP vào `MyDrive/SpeciesNet_SWG/SWG_SpeciesNet_v1.zip`, mở notebook tương ứng, chọn GPU rồi dùng **Run all**. Notebook ghi vào `MyDrive/SpeciesNet_SWG/results/<mode>/<RUN_ID>/`, với mode lần lượt là `base`, `finetune`, `dussert_mca`. Phiên 03 lưu cả cache đặc trưng trên Drive. Dùng lại cùng cấu hình và `RUN_ID` để tiếp tục sau khi ngắt. Khi sửa mã, mô hình hoặc tham số, dùng `RUN_ID` mới để giữ nguyên các mốc trong bảng.

**Kiểm tra nhanh trên CPU.** Chạy đoạn Python bên dưới từ thư mục gốc dự án với NumPy. Bốn số đếm kỳ vọng là 560, 562, 576 và 582.

```python
from pathlib import Path
import numpy as np

root = Path("reports/colab/SpeciesNet")
files = [
    ("C24", Path("outputs/c24/fusion_full/validation.npz"), "sequence_predicted"),
    ("01", root / "base/run01/validation.npz", "sequence_scores"),
    ("02", root / "finetune/run01/validation.npz", "sequence_scores"),
    ("03", root / "dussert_mca/run01/validation.npz", "mca_sequence"),
]
reference = {}
for name, path, key in files:
    with np.load(path, allow_pickle=False) as run:
        ids, truth = run["image_ids"], run["labels"]
        labels = dict(zip(ids.tolist(), truth.tolist()))
        assert len(ids) == len(labels) == 600
        assert np.bincount(truth, minlength=8).tolist() == [75] * 8
        if reference:
            assert labels == reference
        reference = labels
        values = run[key]
        pred = values if values.ndim == 1 else values.argmax(axis=1)
        cm = np.bincount(8 * truth + pred, minlength=64).reshape(8, 8)
        macro_f1 = (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
        print(name, int(cm.trace()), f"Macro-F1 {macro_f1:.5%}")
```

## 4. Việc giao cho Claude Code

> Hãy đọc file này trong repo CameraTrapML. Trước hết xác nhận đủ dữ liệu và tái lập số đếm 560/562/576/582. Sau đó thử nâng cấp mô hình nhóm bằng cách kiểm tra xem C24 có bổ sung được tín hiệu cho phiên 03 hay không. Lưu riêng mô hình mới, ghi rõ thành phần kế thừa của Google và của nhóm. Hãy báo cả kết quả khi thử nghiệm không vượt 03.

1. **Thí nghiệm đầu tiên.** Sinh dự đoán ngoài fold của C24 và 03 cho train. Mỗi ảnh phải được chấm bởi các thành phần có giám sát chưa học trên camera của ảnh đó, kể cả khi chọn epoch. Thử trộn điểm từng vùng với một trọng số chung, sau khi mỗi nhánh đã xử lý ngữ cảnh đúng một lần. Kiểm tra trọng số 0 và 1 tái lập đúng hai đầu mút trước khi thử giá trị ở giữa. Chọn trọng số trên các fold train, cố định trước khi chấm validation. `mca_adapter.pt` bàn giao đã học đủ 4.721 ảnh, phù hợp để suy luận trên validation. Các tệp `validation.npz` dành cho bước đánh giá sau khi đã khóa cấu hình.
2. **Đo đóng góp.** Báo riêng C24, 03 và tổ hợp mới trên cùng đầu vào. Với biến thể dùng ngữ cảnh, chấm thêm từng vùng độc lập và nhóm 175 ảnh có ảnh khác cùng chuỗi. Ghi số ảnh sửa đúng, số ảnh sai thêm, kết quả từng loài và khoảng bootstrap ghép cặp theo địa điểm. Nếu chỉ muốn một mô hình triển khai, ghi thêm số bộ mã hóa và thời gian suy luận để nhóm cân nhắc mức tăng so với chi phí.
3. **Tiêu chí quyết định.** Mục tiêu chính là vượt Macro-F1 chính xác của 03 (0,9699662996756747) trên cùng 600 ảnh. Có 583/600 ảnh đúng thì mới vượt 03 về Accuracy. Theo dõi thêm CE so với 0,1466346167 và mô tả rõ mọi đánh đổi. Đích phụ của nhóm là chênh tuyệt đối train–validation tối đa **1 điểm phần trăm** cho Accuracy và Macro-F1, **0,10** cho CE. Để đo gap, chạy checkpoint cuối cùng trên cả hai tập ở chế độ đánh giá với cùng tiền xử lý, cách gộp và cách tính CE. Điểm ngoài fold phục vụ chọn mô hình, ghi riêng với điểm train này.
4. **Đầu ra cần trả lại.** Bàn giao cấu hình đã khóa, seed/fold, lệnh chạy và tiếp tục, checkpoint kèm SHA-256, điểm từng vùng và dự đoán từng ảnh, bảng so sánh cùng biểu đồ train/validation từ log thực. Nếu khoảng 95% của chênh Macro-F1 còn chứa 0, chỉ kết luận mức tăng quan sát được trên validation. Giữ test đóng đến khi nhóm khóa phương pháp và quyết định chấm cuối.
