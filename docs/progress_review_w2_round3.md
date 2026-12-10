# Progress review tuần 2, vòng 3

Cập nhật: 11/10/2026. Yêu cầu kiểm tra TV2/TV3 sau sửa, không tự merge.

- TV2: `origin/feat/baseline` tại `8988d28`, đã bổ sung link checkpoint Drive
  và bằng chứng kiểm tra chéo TV4. 52/52 unit test đạt trên máy review.
- TV3: `origin/feat/crop-classifier` tại `268debe`. 62/62 unit test đạt.
- Dùng lại managed worktree `review-tv2-week2` và `review-tv3-week2`, detached
  HEAD tương ứng. Không sửa code nhánh thành viên.
- Đã kiểm chứng độc lập B0 thật: `reports/review_w2_round3/verify_tv2.py`.
  Cache weights ở `outputs/review_w2_round3/`, chỉ sử dụng 64 ảnh val TV1 đã tải;
  không train lại, không suy luận trên test, không sửa artifact B0_run01.
- TV2 PASS: tải public không đăng nhập, hash/size khớp, reload thật 64 val,
  cả bốn metric chính khớp tuyệt đối. Đã đọc/xem bằng chứng cross-review TV4
  và validate JSON export theo schema; không tự chạy vòng UI TV4 mới.
- TV3 đã tái hiện 4 vấn đề còn lại: không persist giữa đợt, nhận output cũ
  thiếu metadata như run mới, không kiểm hash HTTP, JSONL đuôi hỏng còn nguyên
  khi pending=0. Các lỗi crop trùng/thiếu box/mixed box vòng trước đã sửa đạt.
- Run mới v1_run02: 4.120 crop train/3.673 ảnh, 1.123 crop val/993 ảnh;
  còn 327 train + 7 val download_failed, thiếu run_meta_train.json.
- Báo cáo hoàn tất: `reports/review_TV2_W2_round3_2026-10-11.md` và
  `reports/review_TV3_W2_round3_2026-10-11.md`; evidence trong `reports/review_w2_round3`.
- Lần này chỉ kiểm tra, báo cáo lưu cục bộ, chưa commit/push hoặc merge.

Tiếp tục sau quota: đọc file này và evidence JSON trong `reports/review_w2_round3`.
Kiểm tra cache SHA trước khi tải lại weights. Không ghi đè báo cáo vòng 1/2,
không chạy crop thật vào `data/crops` để test và không merge nhánh vào main.
