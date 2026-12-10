# Progress review tuần 2, vòng 2

Yêu cầu: kiểm tra TV2/TV3 sau sửa. Không merge hoặc thay code nhánh thành viên.

- TV2: `d0242aa`, `origin/feat/baseline`; 52/52 test đạt ở máy review.
- TV3: `21dc8fd`, `origin/feat/crop-classifier`; 52/52 test đạt ở máy review.
- Dùng lại managed worktree `review-tv2-week2` và `review-tv3-week2`; detached
  HEAD đã cập nhật sau khi xác nhận checkout sạch.
- TV2 đã sửa hai lỗi cũ qua code và regression tests. Checkpoint shared URL và
  kiểm tra chéo TV4 vẫn ghi PENDING trong báo cáo TV2; chưa nghiệm thu artifact.
- TV3 sửa limit/split/mapping nhưng vẫn có lỗi end-to-end: repair sinh duplicate,
  skip ảnh mới hoàn tất một phần/ảnh có một box lỗi, tự chuyển và trộn v1/v2,
  không kiểm hash nguồn v2, JSONL cắt đuôi không phục hồi được.
- Probe đã chạy thành công: `reports/review_w2_round2/reproduce_tv3.py`, fixture
  tạm, không tải ảnh thật và không sửa manifest nguồn. Bằng chứng JSON cùng thư mục.
- Báo cáo hoàn tất: `reports/review_TV2_W2_round2_2026-10-09.md` và
  `reports/review_TV3_W2_round2_2026-10-09.md`.
- Audit lại artifact đã lưu `reports/review_w2_round2/artifact_audit.json`;
  `verification.json` ghi môi trường/commit/kết quả test và giới hạn kiểm chứng.
- Báo cáo vòng 2 lưu cục bộ; chưa commit/push trong yêu cầu chỉ kiểm tra này.
  Remote TV2/TV3 khớp commit đã review; main giữ `4e7ad47`.

Tiếp tục sau quota: đọc file này, kết quả probe và git status. Không chạy lại
pipeline crop thật vào `data/crops` chỉ để kiểm tra; không ghi đè evidence vòng 1.
Khi nhóm sửa tiếp, fetch remote rồi đối chiếu lại từng mục theo báo cáo vòng 2;
giữ nguyên bằng chứng cũ để truy vết và lưu kết quả mới ở thư mục vòng sau.
