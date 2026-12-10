# TV1 tự train R7 và xem biểu đồ

> **Hướng dẫn lịch sử — cập nhật 15/11/2026:** đã chuyển toàn bộ vận hành cho TV3, kiểm định cho TV2. R7_attempt01 đã hoàn tất 11 epoch và chạm trần 3 giờ. Không dùng lại lệnh train/resume bên dưới như bước chạy tiếp mặc định; đổi máy còn có ràng buộc binding. Đọc [bàn giao mới](handoffs/2026-11-15/README_BAN_GIAO_TV2_TV3.md). Phần cài môi trường và mô tả chỉ số vẫn dùng tham khảo; cấu hình/bằng chứng cũ giữ nguyên.

Cập nhật 13/11/2026. Chạy PowerShell tại `D:\VLU\261\ML\CameraTrapML`. Bạn trực tiếp vận hành; code không tự chạy train khi mở app hoặc import module.

## 1. Đợt này train gì?

R7 dùng DINOv3 ViT-S/16, mở hai block cuối + norm + head. Khởi tạo từ **toàn bộ checkpoint R0/DINOv3_LP**, tăng AdamW weight decay từ 0,01 của R6 lên **0,03**. Bias/norm vẫn không decay. Đây là thử nghiệm regularization, chưa bảo đảm tốt hơn R6 hoặc đạt 88%.

| Thành phần | Giá trị |
| --- | --- |
| Train | 4.246 ảnh, 4.729 crop, `train_expansion_w6_v1` |
| Validation | 600 ảnh, 680 crop, giữ nguyên `comparison_v1` |
| Số lớp | 8, class map giữ nguyên |
| Seed | 43 |
| Batch | 16 ảnh cha; xử lý từng nhóm tối đa 8 crop trên GPU |
| Learning rate | Backbone 1e-5, head 1e-4; warmup 2 epoch rồi cosine |
| Thời lượng | Tối đa 20 epoch, patience 5; chọn **macro-F1 validation** cao nhất, hòa lấy epoch sớm |
| Dữ liệu Test | Không dùng trong các lệnh này |

`configs/post_w6/R7.json` là config chạy. `experiments/post_w6/R7.plan.json` chỉ là tài liệu kế hoạch. CLI mới chỉ hỗ trợ **R7**; R8/R9 cần quyết định sau khi đọc kết quả, không đổi ID rồi train vô hạn. Điểm tham chiếu R6: validation accuracy **86,50%**, macro-F1 **86,4187%**.

## 2. Chuẩn bị Python có GPU — làm một lần

Đã kiểm tra máy này có **RTX 4060 Laptop 8 GB**. `.venv` hiện là PyTorch **2.8.0+cpu**, nên dùng nó sẽ không train GPU. Tạo môi trường `.venv-r7` riêng theo các bước dưới; không cần activate môi trường.

```powershell
Set-Location -LiteralPath 'D:\VLU\261\ML\CameraTrapML'
& .\.venv\Scripts\python.exe -m venv .venv-r7
if ($LASTEXITCODE -ne 0) { throw 'Tao moi truong that bai' }
$pyR7 = (Resolve-Path '.\.venv-r7\Scripts\python.exe').Path

& $pyR7 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw 'Cai PyTorch CUDA that bai' }
& $pyR7 -m pip install -r requirements-post-w6.txt
if ($LASTEXITCODE -ne 0) { throw 'Cai thu vien that bai' }
& $pyR7 -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Thu vien dang xung dot' }

& $pyR7 -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'Chua nhan GPU'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Dung lai: chua nhan GPU' }
```

Chọn torch 2.6.0/cu124 và torchvision 0.21.0 theo môi trường train R6 đã ghi nhận và [hướng dẫn cài chính thức của PyTorch](https://docs.pytorch.org/get-started/previous-versions/). Các thư viện còn lại được ghim trong `requirements-post-w6.txt`; sklearn dùng bản 1.7.2 đã kiểm thử cục bộ, khác log R6 1.9.0. Runtime thực tế được ghi vào mỗi run, không khẳng định tái lập bit-for-bit với máy R6 cũ.

Mỗi lần mở PowerShell mới chỉ cần chạy:

```powershell
Set-Location -LiteralPath 'D:\VLU\261\ML\CameraTrapML'
$pyR7 = (Resolve-Path '.\.venv-r7\Scripts\python.exe').Path
```

## 3. Kiểm tra code và dữ liệu trước khi train

```powershell
& $pyR7 -m unittest discover -s tests -p test_dino_post_w6.py -v
if ($LASTEXITCODE -ne 0) { throw 'Kiem thu chua dat' }
& $pyR7 scripts/dino_post_w6.py check --pixels --output outputs/post_w6/check_cuda01.json
if ($LASTEXITCODE -ne 0) { throw 'Du lieu/runtime chua dat' }
```

`check --pixels` kiểm metadata, hash ảnh, kích thước và nội dung RGB của toàn bộ ảnh train/validation; có thể mất hơn 10 phút trên ổ dữ liệu này, CLI in tiến độ mỗi 250 ảnh. Kết quả cần `status: PASS`, `training_ready: true` và đúng support ở bảng trên. Chữ `training_ready` chỉ xác nhận preflight CUDA; vẫn cần smoke ở bước 4. Nếu file `check_cuda01.json` đã tồn tại, dùng tên mới `check_cuda02.json` để giữ lịch sử.

Các đường dẫn mặc định trên máy này:

- R0: `outputs/tv4/w5/intake_20261102/DINOv3_LP_run01/best_model.pt`.
- Mã backbone: `outputs/tv4/w5/dinov3_architecture`.
- Metadata: `data/processed/train_expansion_w6_v1` và `data/processed/comparison_v1`.
- Ảnh gốc: đường dẫn `quality.local_path` trong manifest, dưới `data/images/`; không cần chép ảnh thành thư mục từng lớp.

**Đo lại R6 khi có checkpoint:** chưa tìm thấy file R6 tại đường dẫn cấu hình demo trên máy này. Để kiểm chứng nghi ngờ overfitting, đặt đúng checkpoint R6 rồi chạy lệnh dưới, thay đường dẫn ví dụ bằng đường dẫn thật:

```powershell
& $pyR7 scripts/dino_post_w6.py audit-r6 --checkpoint 'D:\duong-dan-thuc\best_model.pt' --attempt R6_eval01
```

Lệnh kiểm hash checkpoint R6 và đo cả train/validation cùng chế độ eval, không augmentation. Nó không tái tạo đường train accuracy của các epoch R6 cũ. Khi thiếu file, ghi audit đang chờ; R7 có thể chạy thử từ R0 nhưng chưa được kết luận đã chứng minh R6 overfitting.

## 4. Chạy thử ngắn, rồi train chính thức

Cắm sạc, đóng demo và tác vụ GPU khác; giữ máy không sleep trong khi chạy. Chạy từng lệnh, chỉ tiếp tục khi lệnh trước thành công.

```powershell
& $pyR7 scripts/dino_post_w6.py smoke --attempt R7_smoke01
if ($LASTEXITCODE -ne 0) { throw 'Smoke chua dat; khong train tiep' }

& $pyR7 scripts/dino_post_w6.py train --attempt R7_attempt01
```

Smoke chỉ cập nhật một mô hình thử trên **19 ảnh train có nhiều crop**, kiểm gradient, phần đóng băng và nạp lại checkpoint. Mô hình thử không dùng để khởi tạo run chính thức; train R7 nạp lại R0 từ đầu. Smoke CPU dùng cho kiểm tra code không thay được smoke CUDA. Nếu phải chạy lại smoke, dùng tên mới, ví dụ `R7_smoke02`, rồi truyền `--smoke outputs/post_w6/smoke/R7_smoke02/receipt.json` cho cả train và resume.

Sau mỗi epoch, terminal in train-eval accuracy, validation accuracy, validation macro-F1 và best epoch. Đồng thời code lưu checkpoint, CSV/JSON và ba ảnh biểu đồ. Đo toàn bộ train ở eval làm mỗi epoch chậm hơn code cũ; đổi lại có hai đường đo trong điều kiện tương đương.

Đợt thử có sổ thời gian riêng: trần **9 giờ chạy các phiên tính toán**, train R7 tối đa **3 giờ cộng dồn**, bao gồm những lần resume/gián đoạn của run đó. Audit/smoke/replay có mục riêng nhưng vẫn tính tổng. Đây là **wall time**, không phải phép đo GPU utilization; kiểm hash/đọc ảnh ở preflight nằm ngoài sổ này. Không xóa sổ để chạy lại khi hết trần.

## 5. Mất phiên, hết quota, dừng rồi chạy tiếp

Quota chat hết không tự xóa file hay làm mất checkpoint. Nếu Python vẫn chạy trong PowerShell của bạn, cứ để nó chạy; không mở một lượt train thứ hai. Nếu đã dừng, dùng **cùng môi trường, code, config, dữ liệu và attempt**:

```powershell
& $pyR7 scripts/dino_post_w6.py train --attempt R7_attempt01 --resume
```

`last_model.pt` lưu model, optimizer, scheduler, RNG Python/NumPy/PyTorch/CUDA, epoch, best checkpoint, patience và lịch sử. Epoch đang dở sẽ chạy lại từ đầu; các epoch hoàn tất giữ nguyên. Nếu lỗi ngay khi nạp mô hình trước epoch 0, `--resume` cho phép khởi tạo lại trong cùng lượt và vẫn cộng thời gian đã dùng. Run đã có `completion.json` thì dùng `evaluate`, không resume.

Muốn dừng gọn sau epoch đang chạy, mở PowerShell khác tại repo:

```powershell
New-Item -ItemType File -Path 'outputs/post_w6/runs/R7_attempt01/STOP.request'
```

Khi tiến trình đã dừng, xóa đúng dấu dừng rồi resume:

```powershell
Remove-Item -LiteralPath 'outputs/post_w6/runs/R7_attempt01/STOP.request'
& $pyR7 scripts/dino_post_w6.py train --attempt R7_attempt01 --resume
```

`Ctrl+C` cũng lưu thời gian phiên, nhưng phần epoch chưa hoàn tất phải chạy lại. Nếu máy tắt đột ngột/tiến trình bị kill, ledger có thể còn `RUNNING`. Chỉ khi chắc chắn tiến trình cũ đã dừng, xem `status` rồi dùng `reconcile` với **số giây thực tế của riêng phiên bị ngắt**, không lấy số 0 hoặc giảm thời gian đã ghi:

```powershell
& $pyR7 scripts/dino_post_w6.py status
# Thay ID_PHIEN và 1234 bằng ID và số giây thực tế; đây chỉ là cú pháp ví dụ.
& $pyR7 scripts/dino_post_w6.py reconcile --session-id ID_PHIEN --seconds 1234 --reason 'Mat dien; thoi gian doi chieu tu log'
```

Trong một run, không sửa source/config, đổi Python/GPU hoặc commit/checkout Git rồi resume: binding gồm runtime, hash dữ liệu/code và Git HEAD. Nếu cần thay code, giữ nguyên artifact cũ và ghi nhận lượt lỗi trước khi lập lượt mới. Không dùng `best_model.pt` thay cho `last_model.pt` để tiếp tục optimizer.

## 6. Biểu đồ và kết quả nằm ở đâu?

Thư mục: **`outputs/post_w6/runs/R7_attempt01/`**.

| File | Nội dung |
| --- | --- |
| `plots/loss.png` | Train online CE, train eval CE và validation CE theo epoch |
| `plots/accuracy.png` | Accuracy train eval và validation (%) |
| `plots/macro_f1.png` | Macro-F1 train eval và validation (%) |
| `metrics.csv` | Ba metric theo epoch, LR backbone/head, số ảnh/crop, thời gian; mở bằng Excel |
| `train_log.json` | Log đầy đủ các epoch hoàn tất |
| `best_model.pt`, `best_model.sha256` | Checkpoint tốt nhất theo macro-F1 validation và hash |
| `last_model.pt` | Toàn bộ trạng thái để resume |
| `validation.json` | Metric, per-class, confusion matrix dạng số, dự đoán từng ảnh/crop của best checkpoint |
| `config.json`, `binding.json`, `source/` | Config, hash, runtime và bản sao source đã chạy |
| `PROGRESS.md`, `completion.json` | Tiến độ và dấu hoàn tất; chỉ có completion khi train xong |

Muốn dựng lại biểu đồ sau khi tiến trình train đã dừng:

```powershell
& $pyR7 scripts/dino_post_w6.py plot --attempt R7_attempt01
```

Chỉ có biểu đồ thật sau ít nhất một epoch hoàn tất. Code không tạo số giả để điền đường còn thiếu. Accuracy/macro-F1 trong JSON/CSV nằm trong [0,1]; trên hình hiển thị phần trăm.

**Cách đọc:** `Train online` là loss thu thập trong lúc thay đổi trọng số, có horizontal flip. `Train eval` và `Validation` đo cuối epoch, cùng trọng số, không augmentation, dùng `eval()` cùng `inference_mode()`. Đây là hai đường nên so để xem khoảng cách tổng quát hóa. [PyTorch lưu ý `inference_mode()` không tự gọi `eval()`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html).

Loss là **cross-entropy trung bình crop trong từng ảnh rồi trung bình các ảnh**. Accuracy/F1 tính ở cấp ảnh: trung bình softmax của các crop để dự đoán một nhãn ảnh, macro-F1 trung bình đều 8 lớp. Điểm softmax không phải xác suất đã hiệu chỉnh. Validation loss đi ngang trong khi train giảm là tín hiệu cần xem xét; không bắt buộc hai loss bằng nhau và không tự động có nghĩa code sai.

## 7. Kiểm tra best checkpoint bằng tiến trình mới

Sau khi train hoàn tất:

```powershell
& $pyR7 scripts/dino_post_w6.py evaluate --attempt R7_attempt01 --tag 01
if ($LASTEXITCODE -ne 0) { throw 'Replay chua dat; chua dung checkpoint moi cho demo' }
```

Xem `replay_01.json`: cần `status: PASS`, nhãn khớp, chênh logits/metric không quá 1e-6. Đây là kiểm tra tái lập do TV1 chạy, không ghi thành kiểm định độc lập của TV2. `completion.json` là biên bản kết thúc train và giữ trường replay `PENDING`; kết quả replay mới nằm trong file riêng.

Nếu run dừng do hết thời gian nhưng đã hoàn tất ít nhất một epoch, best checkpoint và `validation.json` cũng đã lưu để chạy `evaluate`. Ghi rõ run dừng vì ngân sách; không ghi là đã hoàn tất 20 epoch hoặc early stopping. Nếu chưa qua epoch đầu thì chưa có ứng viên để đánh giá.

Ứng viên tốt hơn theo kế hoạch cần macro-F1 > **0,8641867348386344**, accuracy >= **0,865**, replay đạt và xem thêm per-class. Một vài ảnh đúng thêm chưa chứng minh cải thiện ổn định. Nếu chưa đạt, giữ R6 và đọc lỗi/đường học trước khi quyết định R8/R9. Không tự đổi model mặc định của demo; format checkpoint R7 cần adapter riêng khi có ứng viên được chọn.

## 8. Lỗi thường gặp

- **Missing smoke receipt / FileNotFoundError với `smoke/R7_smoke01/receipt.json`:** chưa có kết quả smoke GPU đúng tên. Chạy `smoke --attempt R7_smoke01` bằng `.venv-r7`, kiểm receipt PASS rồi train. Hai receipt `R7_cpu_smoke01/02` là thử CPU, không thay thế được. CLI đã sửa để báo trường hợp này trước khi quét toàn bộ ảnh. Trong lần hỗ trợ lỗi này, `R7_smoke01` CUDA đã được chạy PASS; dùng nó nếu source/config/runtime vẫn giữ nguyên.
- **CUDA unavailable:** đang dùng nhầm `.venv` CPU hoặc cài torch CUDA chưa thành công; kiểm `$pyR7` và bước 2.
- **CUDA out of memory trong smoke:** đóng tác vụ GPU khác. Nếu vẫn lỗi, trước khi train chính thức có thể hạ `crop_microbatch` từ 8 xuống 4 trong config rồi tạo smoke mới. Giữ parent batch 16; thay microbatch vẫn phải ghi lại vì có thể đổi sai số số học. Nếu run chính thức đã bắt đầu thì không âm thầm đổi config/resume.
- **Hash/ảnh thiếu/ảnh hỏng:** khôi phục đúng ảnh gốc rồi kiểm tra lại. Không bỏ hàng khỏi manifest để lệnh chạy qua.
- **Binding differs:** xác định thứ đã đổi; không sửa JSON checkpoint để vượt kiểm tra.
- **Output exists:** giữ file cũ. Check/smoke/replay dùng tên mới; train đang dở dùng `--resume`.
- **Writer lock:** có tiến trình khác đang ghi trong đợt này; chờ nó dừng, không xóa file guard.
- **Hết ngân sách:** checkpoint đã hoàn tất vẫn được giữ; không xóa `usage.json`. Ghi tiến độ rồi quyết định kế hoạch tiếp theo.
