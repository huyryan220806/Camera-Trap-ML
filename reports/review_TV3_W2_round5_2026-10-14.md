# Review TV3 tuần 2 - Vòng 5

Ngày kiểm tra: 14/10/2026.
Nhánh: `feat/crop-classifier`.
Commit: `2c3c9928edb8f913f24df657464f47d480e3ae95`.
So với vòng 4: `d2b5c0ab0a88a6ebf9f17fe91d764a5e09348365`.

## Kết Luận

**Đạt review phần cập nhật. Không phát hiện vấn đề mới chặn merge trong phạm vi
kiểm tra này. Toàn bộ 9 ảnh train còn thiếu ở vòng 4 đã có crop hợp lệ trong
manifest; đã tái tạo độc lập cả 9 crop và xác nhận hash khớp.**

Commit chỉ thêm 9 dòng vào `data/crops/v1_run03/crop_manifest_train.jsonl`
(dòng 4472-4480); giữ nguyên các dòng cũ, code, manifest nguồn, metadata và split.
Bốn lỗi code đã đóng ở vòng 4 không tái xuất hiện trong bộ kiểm tra chạy lại.

Kiểm tra bằng `git merge-tree --write-tree origin/main origin/feat/crop-classifier`
trả về thành công, không có xung đột với `main` tại `4e7ad47`.
Có thể chuyển sang bước tích hợp/merge; kết quả này không thay thế kiểm thử
trên cây sau merge. **Chưa thực hiện merge hoặc push.**

## Dữ Liệu Đã Đối Chiếu

| Chỉ số run `v1_run03` | Train | Validation |
| --- | ---: | ---: |
| Ảnh nguồn mục tiêu | 4.000 | 1.000 |
| Ảnh nguồn có crop trong manifest | 4.000 | 1.000 |
| Dòng crop | 4.480 | 1.131 |
| Ảnh còn chưa xử lý theo annotation/manifest | 0 | 0 |
| Số lớp | 8 | 8 |
| Crop ID trùng | 0 | 0 |
| Sai ánh xạ annotation/nhãn/class ID/bbox/split | 0 | 0 |

- Kiểm tra đủ 5.611 dòng crop; không có image ID ngoài tập mục tiêu.
- Không giao image ID giữa train và validation.
- Hash nguồn và class map khớp `run_meta_train.json` / `run_meta_val.json`.
- 9 image ID được bổ sung khớp chính xác danh sách còn thiếu của vòng 4.
- `crop_errors_train.jsonl` vẫn có 9 lỗi tải **lịch sử**. Các ảnh tương ứng đã
  có crop thành công; không được hiểu số dòng log là số ảnh còn thiếu hiện tại.
- Validation vẫn có 1 box quá nhỏ được loại có log; ảnh đó có crop hợp lệ
  khác nên đủ 1.000 ảnh nguồn có crop. Không đổi tiêu chí hay split.

## Kiểm Thử Đã Chạy

1. **67/67 unit test đạt**, không failure/error/skip, 7,878 giây.
2. **8/8 kiểm tra end-to-end độc lập đạt**, không failure/error/skip:
   persist/resume sau lỗi worker, thiếu metadata, HTTP hash, JSONL hỏng,
   sửa crop bị mất, không tạo trùng, cố định nguồn/limit và metadata từng split.
3. **9/9 crop mới tái tạo thành công** bằng pipeline hiện tại, khớp SHA-256,
   bbox, kích thước ảnh/crop, nhãn, class ID và các trường manifest khác
   (trừ đường dẫn đầu ra tạm). Không lỗi xử lý.

Nguồn tái tạo: 8 ảnh tải trực tiếp từ URL nguồn SWG trong manifest; 1 ảnh từ
cache TV1 có SHA nguồn được đối chiếu với manifest v2. Với 8 ảnh HTTP, đã ghi
SHA nguồn quan sát được, không tuyên bố đối chiếu SHA nguồn với TV1 vì v1 không
có giá trị tham chiếu đó. SHA của cả 9 crop đều khớp artifact đã commit.

Crop kiểm tra được tạo trong thư mục tạm và dọn tự động. Không chỉnh sửa
artifact hoặc code TV3. Môi trường: Python 3.12.10, torch 2.8.0+cpu,
torchvision 0.23.0+cpu.

## Bằng Chứng Và Tái Chạy

Trong `reports/review_w2_round5/`:

- `artifact_audit.json`: audit 5.611 dòng, số lượng, hash, membership và lớp.
- `added_crops_verification.json`: kết quả đối chiếu 9 crop bổ sung.
- `regression_verification.json`: kết quả 8 kiểm tra độc lập.
- `verification_summary.json`: SHA review, unit suite và kiểm tra xung đột.
- `verify_added_crops.py`: script tái tạo 9 crop; cần giữ báo cáo JSON vòng 4.

Từ checkout gốc, thay đường dẫn worktree nếu cần:

```powershell
$review = 'C:/Users/loval/.codex/worktrees/review-tv3-week2/CameraTrapML'
.venv/Scripts/python.exe -X utf8 reports/review_w2_round4/audit_tv3.py --repo $review --tv1 . --output reports/review_w2_round5/artifact_audit.json
.venv/Scripts/python.exe -X utf8 reports/review_w2_round4/verify_tv3.py --repo $review --output reports/review_w2_round5/regression_verification.json
.venv/Scripts/python.exe -X utf8 reports/review_w2_round5/verify_added_crops.py --repo $review --tv1 . --output reports/review_w2_round5/added_crops_verification.json
```

Các lệnh kiểm tra không đổi split hay ghi lại manifest thật của TV3.

## Giới Hạn Và Bàn Giao

- Checkout Git không chứa toàn bộ JPEG crop. Kết luận đủ ảnh ở trên dựa trên
  manifest; lần này chỉ tái tạo và xác minh file của 9 crop vừa bổ sung.
  Vòng 4 đã kiểm tra thêm 8 crop train mẫu thuộc 8 lớp.
- TV3 vẫn cần bàn giao nơi lấy ảnh crop thực tế và hướng dẫn tái tạo.
  Trên máy nhận, dùng đúng `crop_dir="data/crops/v1_run03"` và bật
  `preflight_hash_check=True` để kiểm tra toàn bộ crop đã nhận.
- Run này dùng v1 (4.000 train, 1.000 val), không phải pilot v2 của TV1.
  Cần thống nhất tập đánh giá trước so sánh mô hình; không đổi nguồn run tại chỗ.
- Chưa chạy huấn luyện hoặc kiểm thử tích hợp sau merge. Không review TV2.
- Báo cáo/bằng chứng mới chỉ lưu local, chưa commit hoặc push.
