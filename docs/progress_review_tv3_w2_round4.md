# Progress review TV3 tuần 2, vòng 4

Ngày 14/10/2026. Yêu cầu chỉ kiểm tra TV3, không sửa code/merge/push tự động.

- Đã fetch `origin/feat/crop-classifier`: `d2b5c0a`, sau bản vòng 3 `268debe`.
- Dùng lại managed worktree `C:/Users/loval/.codex/worktrees/review-tv3-week2/CameraTrapML`.
- Unit suite: 67/67 đạt (14,552 giây), Python 3.12.10, torch 2.8.0+cpu.
- Đã đọc diff: persist từng ảnh, fail-closed thiếu meta, hash local/HTTP chung,
  repair JSONL trước kiểm tra pending. Run mới: `data/crops/v1_run03`.
- Đã hoàn tất 8/8 regression end-to-end độc lập tại
  `reports/review_w2_round4/verify_tv3.py`, dùng fixture helper vòng 2.
- Audit run03: train 3.991/4.000 ảnh có 4.471 crop, còn 9 ảnh download_failed;
  val 1.000/1.000 ảnh có 1.131 crop, 1 box quá nhỏ được loại có log.
- Không trùng crop ID, không sai ánh xạ annotation/class/bbox/split,
  không có ảnh ngoài target; hash metadata nguồn khớp, không giao train/val ID.
- Tái tạo 8 crop train thật (mỗi lớp một ảnh) từ cache TV1 trong thư mục tạm:
  hash nguồn đã kiểm tra, 8/8 hash crop khớp manifest run03. Chưa kiểm tra
  toàn bộ JPEG crop của TV3 vì checkout Git không chứa ảnh.
- Bốn lỗi code cũ đã sửa. Dữ liệu chưa hoàn tất 9 ảnh train; cần retry hoặc
  biên bản loại được thống nhất. Không coi đây là lỗi code mới.
- Báo cáo hoàn tất: `reports/review_TV3_W2_round4_2026-10-14.md`.
- Bằng chứng: `reports/review_w2_round4/regression_verification.json` và
  `reports/review_w2_round4/artifact_audit.json`; có script tái chạy kèm theo.
- Đã xác nhận remote TV3 vẫn ở `d2b5c0a` khi chốt review.
- Không sửa code TV3, không merge/push. Báo cáo và bằng chứng chỉ lưu local;
  giữ nguyên các file review cũ và thay đổi không liên quan.

Khi tiếp tục sau quota: đọc file này, báo cáo, kết quả JSON và git status.
Review vòng 4 đã hoàn tất, không cần chạy lại từ đầu nếu SHA không đổi.
Nếu TV3 cập nhật, fetch và so diff từ `d2b5c0a`, ưu tiên xác nhận 9 ID còn thiếu.
Không chạy crop trên artifact thật của worktree review; không xóa ảnh/cache/run.
