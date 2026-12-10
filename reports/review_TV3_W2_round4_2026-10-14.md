# Review TV3 tuần 2 - Vòng 4

Ngày kiểm tra: 14/10/2026. Nhánh: `feat/crop-classifier`.
Commit: `d2b5c0ab0a88a6ebf9f17fe91d764a5e09348365`.
Đối chiếu với vòng 3 tại `268debe337a81faf82a35c43e6c2d1c757755131`.

## Kết luận và phần còn thiếu

**Code đã đạt kiểm tra sửa lỗi vòng 3: cả 4 vấn đề cũ đều được xác nhận đã sửa.**
Không phát hiện lỗi code mới chặn bàn giao trong phạm vi kiểm tra này.

**Dữ liệu chưa hoàn tất: còn 9/4.000 ảnh train chưa có kết quả crop do tải thất bại.**
Đây là phần thiếu của run, không phải lỗi code mới. Cần chạy tiếp 9 ảnh này hoặc
thống nhất loại có biên bản trước khi nghiệm thu dữ liệu đầy đủ. Bằng chứng:
[crop_errors_train.jsonl, dòng 1-9](https://github.com/huyryan220806/Camera-Trap-ML/blob/d2b5c0ab0a88a6ebf9f17fe91d764a5e09348365/data/crops/v1_run03/crop_errors_train.jsonl#L1-L9).
Danh sách ID còn thiếu nằm trong `artifact_audit.json`, mục
`train.unresolved_parent_ids`.

Không tự sửa code thành viên, merge hoặc push trong lần kiểm tra này.
Kết quả review code không thay thế kiểm tra tích hợp với `main` trước khi merge.

## Kết quả Run Mới

Run được kiểm tra: `data/crops/v1_run03`, nguồn manifest **v1**.

| Chỉ số | Train | Validation |
| --- | ---: | ---: |
| Ảnh nguồn mục tiêu | 4.000 | 1.000 |
| Ảnh nguồn có crop trong manifest | 3.991 | 1.000 |
| Dòng crop | 4.471 | 1.131 |
| Ảnh chưa xử lý xong | 9 | 0 |
| Số lớp | 8 | 8 |
| Crop ID trùng | 0 | 0 |
| Sai ánh xạ annotation/nhãn/class ID/bbox/split | 0 | 0 |

- Hash manifest nguồn và class map khớp metadata của cả hai split.
- Không có image ID ngoài tập mục tiêu; không trùng image ID giữa train/val.
- Validation ghi nhận 1 box bị loại vì cạnh quá nhỏ (`invalid_box_geometry`).
  Ảnh đó vẫn có crop hợp lệ khác, nên không mất cả ảnh validation.
- Metadata train còn thiếu của `v1_run02` đã được bổ sung, hash khớp nguồn.

## Đóng Bốn Lỗi Cũ

| Vấn đề vòng 3 | Kết quả kiểm tra độc lập |
| --- | --- |
| Chờ cuối batch mới lưu, mất tiến độ khi worker lỗi | Sau khi ảnh A hoàn tất và ảnh B lỗi I/O, manifest vẫn giữ A; chạy lại chỉ xử lý B. |
| Output có dữ liệu nhưng thiếu metadata vẫn được chấp nhận | Runner từ chối trước khi xử lý/ghi; không tự tạo metadata để hợp thức hóa dữ liệu cũ. |
| HTTP không đối chiếu SHA nguồn | HTTP bytes đúng được chấp nhận; bytes ảnh khác nhưng vẫn decode được bị từ chối với `source_hash_mismatch`. |
| JSONL bị cắt cuối vẫn hỏng khi pending bằng 0; bỏ qua lỗi giữa file | Đuôi bị cắt được sửa trên đĩa trước khi return; lỗi giữa file bị từ chối và không ghi đè file. |

Các thay đổi chính nằm tại `scripts/crop_dataset.py`: dòng 87, 114, 173, 209,
và 469 ở commit được review.

## Bằng Chứng Kiểm Thử

- Unit suite của nhánh: **67/67 đạt**, không failure/error/skip, 14,552 giây.
- Kiểm tra end-to-end độc lập: **8/8 đạt**, không failure/error/skip.
  Ngoài bốn lỗi cũ, đã kiểm tra phục hồi crop thiếu trong ảnh nhiều box,
  không nhân đôi crop khi resume, giữ nguyên limit, từ chối đổi nguồn và
  metadata train/val cùng tồn tại trong một output directory.
- Audit đủ **5.602 dòng crop** về metadata và ánh xạ với nguồn.
- Tái tạo **8 crop từ 8 ảnh train thật, mỗi lớp một ảnh** từ cache TV1:
  SHA ảnh nguồn khớp manifest TV1 v2; cả 8 SHA crop khớp manifest run03.
  Tạo trong thư mục tạm, không tải HTTP, không sửa artifact của TV3.
- Môi trường: Python 3.12.10, torch 2.8.0+cpu, torchvision 0.23.0+cpu.

File bằng chứng tại `reports/review_w2_round4/`:

- `regression_verification.json`: kết quả 8 kiểm tra độc lập.
- `artifact_audit.json`: số lượng, hash, ID còn thiếu và kết quả 8 crop thật.
- `verify_tv3.py`: bộ kiểm tra độc lập, dùng fixture helper tại
  `reports/review_w2_round2/reproduce_tv3.py`.
- `audit_tv3.py`: audit metadata và tái tạo mẫu từ cache TV1.

## TV3 Cần Hoàn Tất

1. Trên máy đã tạo run03 và còn giữ ảnh crop, chạy lại đúng nguồn, limit và output:

   ```powershell
   python scripts/crop_dataset.py --split train --out data/crops/v1_run03 --manifest-version v1 --limit 4000 --workers 4
   ```

   Không xóa run/metadata, không đổi split hoặc limit để bỏ qua ảnh lỗi.
   Pipeline tự kiểm tra crop đã có và xử lý phần còn thiếu; trên máy không có
   crop cache, số ảnh phải tái tạo có thể lớn hơn 9.

2. Đối chiếu lại ID còn thiếu theo crop thành công và lỗi box đã được chấp nhận.
   Log lỗi giữ lịch sử, nên số dòng `download_failed` không tự giảm về 0 sau
   retry thành công. Không dùng riêng số dòng log để kết luận pending.

3. Nếu ảnh vẫn không tải được, bàn giao danh sách ID/lý do và xin thống nhất
   loại có biên bản; không âm thầm thay ảnh hay chuyển split.

4. Bàn giao nơi lấy ảnh crop thực tế, lệnh chạy và manifest/meta tương ứng.
   Khi dùng loader cho run này, truyền rõ `crop_dir="data/crops/v1_run03"`;
   bật `preflight_hash_check=True` để kiểm tra ảnh trên máy nhận dữ liệu.

## Giới Hạn Kiểm Tra

- Checkout Git không chứa các JPEG crop. Chưa kiểm tra toàn bộ 5.602 file ảnh
  thực tế; chỉ tái tạo và đối chiếu hash 8 crop mẫu nêu trên.
- Run03 dùng v1 với 4.000 train và 1.000 val, không phải pilot v2 của TV1
  (2.800 train, 600 val). Trước so sánh B0/B1/B2 cần thống nhất tập đánh giá
  và nguồn dữ liệu; không đổi nguồn của run03 tại chỗ.
- Chưa chạy huấn luyện, đánh giá mô hình hay kiểm tra tích hợp sau merge.
- Chỉ review TV3; không đánh giá lại TV2 trong lần này.
