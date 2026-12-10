# Tiến độ CameraTrapML ngày 19/10/2026

## Kết luận

Tuần 1-2 đã tích hợp vào `main`. Tuần 3 chưa đủ điều kiện chốt toàn nhóm:
TV1 đã khóa dữ liệu, TV2 đã bàn giao B1, TV4 đã tích hợp B0; TV3 còn phải hoàn
thiện và huấn luyện B2. Chưa có bảng so sánh B1/B2 đủ bằng chứng để chọn mô hình.

Giữ nguyên yêu cầu của người dùng: làm trên các nhánh `feat/*`, chỉ merge sau
khi các thành viên hoàn tất và được kiểm tra. Lượt này không merge hoặc push.
Không quy đổi số commit hoặc số test thành phần trăm hoàn thành đồ án.

## Các nhánh đã kiểm tra

Đã fetch và đối chiếu lại remote bằng `git ls-remote --heads origin`.

| Vai trò | Nhánh | Commit | Trạng thái |
| --- | --- | --- | --- |
| Bản chung | `main` | `468d81f` | Bản tích hợp tuần 2, giữ nguyên có chủ đích |
| TV1 | `feat/metadata-split` | `7e9b194` | Tuần 3 đã push, manifest so sánh đã khóa |
| TV2 | `feat/baseline` | `8a7c99c` | Có B1 chính thức, config/log/validation và hồ sơ checkpoint |
| TV3 | `feat/crop-classifier` | `c01a751` | Đã sửa một phần review; chưa có bàn giao B2 chính thức |
| TV4 | `feat/demo` | `f65b936` | Tuần 3 đã push; demo B0, nhiều box, top 3, cache |

Remote hiện có đúng 5 nhánh trên; không còn nhánh `codex/*`.

## Theo thành viên

### TV1: Hoàn thành bàn giao tuần 3

- `comparison_v1`: 4.000 ảnh, 8 lớp; train/val/test = 2.800/600/600.
- B2 có 3.125/680/680 crop tương ứng, cùng ảnh nguồn và nhãn với B1.
- Giữ 4.000, loại 0; không đổi split. Không giao nhau qua split về image ID,
  file name, sequence hoặc location; có một cặp trùng RGB cùng nhãn/cùng split.
- Chạy lại validator metadata ngày 19/10: PASS, provenance SHA-256
  `d9fd5461e47be8b75cb214b988632405bcf3e629e258e35066115470b84b0a5f`.
- Đối chiếu Git: toàn bộ `comparison_v1` trên nhánh TV3 giống bản TV1.
- Không giải mã lại toàn bộ ảnh trong lượt này, không kiểm ảnh gần giống.

Bằng chứng: [bàn giao TV1](../docs/handoff_tv1_w3.md),
[validator mới](../outputs/progress_2026-10-19/comparison_validation.json).
File validator ở `outputs` chỉ lưu cục bộ, không đưa lên Git.

### TV2: Có kết quả B1 chính thức, chờ nghiệm thu tích hợp

- `B1_run01`: ResNet18 full fine-tune; 29 epoch, best epoch 22.
- 600 ảnh validation: macro-F1 **0,5624506868**, accuracy **0,565**.
- Đã tính lại macro-F1/precision/recall/accuracy từ confusion matrix: khớp
  báo cáo; log huấn luyện có đúng 29 dòng epoch.
- Có hồ sơ tải checkpoint Google Drive, kiểm SHA/size và reload trên 600 ảnh
  validation. SHA: `5a44c6a82aba7458dcd7d436ba88d76dfeafdae5aa647b7100ccd5b1a8d1328c`,
  size 44.815.625 byte. Đây là bằng chứng do TV2 công bố ngày 18/10; lượt kiểm
  tra tiến độ này chưa tải lại checkpoint hoặc chạy lại suy luận 600 ảnh.
- Chạy lại toàn bộ test nhánh TV2: **87/87 PASS**.
- Chưa thể kết luận B1 tốt hơn B2; không so trực tiếp điểm B0 trên 64 ảnh cũ
  với B1 trên 600 ảnh để suy ra mức cải thiện.

Nguồn: [checkpoint B1](https://github.com/huyryan220806/Camera-Trap-ML/blob/8a7c99c022fecec22778a6775428dc789a7becdd/reports/tv2/TV2_W3_CHECKPOINT.md),
[bằng chứng xác minh](https://github.com/huyryan220806/Camera-Trap-ML/blob/8a7c99c022fecec22778a6775428dc789a7becdd/reports/tv2/w3_evidence/continuation_04/verification_summary.json).

### TV3: Chưa hoàn thành tuần 3

Đã có code B2, dữ liệu so sánh, cấu hình gần khớp B1 và một số sửa lỗi quan trọng:
đường dẫn dữ liệu, smoke riêng, giữ batch cuối, best/last epoch. Tuy nhiên chưa
tìm thấy checkpoint B2 chính thức, log train thật, validation/reload và báo cáo
bàn giao trên nhánh đã fetch. Không kết luận về những file có thể chỉ nằm ở máy TV3.

Bốn nhóm vấn đề đã đối chiếu lại trực tiếp trong code:

1. **Kiểm tra dữ liệu chưa bắt buộc đầy đủ.** `configs/b2_crop_classifier.json:33`
   tắt `preflight_hash_check`. `scripts/train_b2.py:125` chỉ kiểm sự tồn tại của
   manifest và hash của `provenance.json`, chưa đối chiếu hash của từng manifest
   và class map với danh sách trong provenance. Cần chặn chạy nếu dữ liệu thay đổi.
2. **Loss theo ảnh chưa đúng khi crop tách qua nhiều batch.**
   `scripts/train_b2.py:186` chỉ nhóm parent trong batch; loader tại
   `src/data/b2_dataset.py:317` shuffle từng crop. Cần giữ toàn bộ crop của parent
   trong cùng nhóm hoặc chứng minh weighting tương đương protocol cấp ảnh.
3. **Run chính thức có thể ghi đè.** `scripts/train_b2.py:323` dùng
   `exist_ok=True`; dòng 363 mở log bằng `w`; checkpoint/report dùng tên cố định.
   Cần run ID riêng và từ chối run đã tồn tại trước khi ghi bất kỳ artifact nào.
4. **Chưa có kiểm định reload và metadata checkpoint đủ cho bàn giao.** Training
   không gọi validator độc lập ở tiến trình mới. Payload tại
   `src/models/b2_classifier.py:95` chưa có class mapping hai chiều, dấu
   `OFFICIAL`, provenance/hash và preprocessing độc lập mà adapter TV4 yêu cầu.

Hai điểm bổ sung cần xử lý trước nghiệm thu:

- Full suite trên checkout chưa có `outputs`: 90 test, **4 error** do
  `TemporaryDirectory(dir=ROOT / 'outputs')` không tạo thư mục cha
  (`tests/test_tv3_w3_b2.py:414`, `scripts/train_b2.py:504`). Sau khi chỉ tạo
  thư mục ignored `outputs`, không sửa code, chạy lại **90/90 PASS**.
- Augmentation chưa giống B1: `src/data/b2_dataset.py:41` dùng saturation 0,2;
  `src/data/b0_dataset.py:83` trên nhánh TV2 dùng 0,1. Cần đồng bộ hoặc ghi nhận
  khác biệt được thống nhất trước khi chạy, không gọi protocol hoàn toàn giống nhau.

PASS unit test không thay thế những kiểm tra còn thiếu hoặc kết quả train thật.
Các lỗi trên được đọc từ commit `c01a751`; chưa sửa nhánh TV3 trong lượt này.

### TV4: Đạt phần tích hợp B0; chưa bật B1/B2 thật

- B0 thật đã được tích hợp với detector, cache, nhiều box, top 3 từng box,
  JSON đầu ra và cảnh báo điểm số không phải xác suất đã hiệu chỉnh.
- Chạy lại suite hiện tại trên `feat/demo`: **191/191 PASS**.
- Bằng chứng detector + B0 thật và browser desktop/mobile là kết quả ngày
  18/10 trong [reports/tv4_w3](tv4_w3/REPORT.md), không chạy lại browser hôm nay.
- Registry vẫn tắt B1/B2. B1 đã có bàn giao mới từ TV2 nên bước tiếp theo là
  xác minh tải/checkpoint, nạp thử và bật B1 có kiểm soát trên `feat/demo`.
- B2 còn chờ model chính thức và metadata đúng hợp đồng. Khi nhận checkpoint,
  cập nhật preprocessing registry theo model đã bàn giao, không dùng mặc định cũ.
- B0/B1 học toàn ảnh, suy luận trên crop là thay đổi phân bố. MegaDetector đã
  dùng SWG khi huấn luyện; demo không phải đánh giá end-to-end độc lập.

## Mốc 6 tuần

| Mốc | Tình trạng theo bằng chứng trên các nhánh |
| --- | --- |
| Tuần 1 | Đã hoàn thành và tích hợp |
| Tuần 2 | Đã hoàn thành và tích hợp |
| Tuần 3 | Chưa chốt toàn nhóm; B2 là phần còn thiếu chính |
| Tuần 4 | Chưa thấy bàn giao chốt mô hình và đánh giá test chính thức |
| Tuần 5 | Chưa thấy bàn giao ứng dụng hoàn chỉnh và báo cáo đầy đủ |
| Tuần 6 | Chưa thấy gói nộp, slide, video và biên bản tái lập cuối |

Đây là trạng thái theo mốc công việc, không kết luận chậm bao nhiêu ngày vì
kế hoạch nguồn không quy định ngày bắt đầu/kết thúc lịch tuyệt đối cho từng tuần.

## Thứ tự tiếp theo

1. TV3 sửa các điểm còn lại, chạy lại kiểm thử trên checkout sạch, rồi thực hiện
   B2 trên frozen data với ngân sách được duyệt; giữ kín test khi chọn model.
2. TV2 kiểm tra B2, xác minh cùng parent IDs/protocol và lập bảng validation B1/B2;
   bổ sung kiểm định độc lập B1 nếu cần cho nghiệm thu của nhóm.
3. TV4 xác minh và kết nối B1 trước; kết nối B2 khi có checkpoint đủ metadata.
4. TV1 kiểm tra bàn giao, chốt điều kiện hết tuần 3; chỉ merge khi người dùng
   cho phép. Sau đó mới chốt phương án tuần 4 và đánh giá test theo kế hoạch.

## Phạm vi và tiếp tục

- Không huấn luyện chính thức, không chạy suy luận/tối ưu trên test, không đổi split.
- Các unit test có chạy mô hình với dữ liệu tổng hợp trong thư mục tạm;
  không coi đó là thí nghiệm B1/B2 chính thức.
- Thời gian suite: TV2 13,376 giây; TV3 sau chuẩn bị outputs 12,024 giây;
  TV1/TV4 trên feat/demo 18,359 giây. Không cộng các suite thành số test duy nhất
  vì có test chung và trạng thái nhánh khác nhau.
- Tái sử dụng hai worktree review ở detached HEAD; cả hai sạch sau kiểm thử.
  Không thay đổi local branch của TV2/TV3. Workspace chính vẫn ở `feat/demo`.
- Báo cáo này mới lưu cục bộ, chưa commit/push. Giữ nguyên các báo cáo cũ,
  notebook untracked, dữ liệu/weights và stash có sẵn.
- Khi tiếp tục: đọc báo cáo này, kiểm tra `git status`, fetch rồi đối chiếu SHA;
  không dựa vào đoạn trạng thái cũ trong README hoặc báo cáo lịch sử để kết luận.
