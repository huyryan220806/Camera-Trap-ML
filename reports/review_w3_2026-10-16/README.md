# Review TV2/TV3 tuần 3 - 16/10/2026

## Kết Luận

Chưa sẵn sàng nghiệm thu B1/B2 chính thức.

- TV2 `8c0039e`: 77/77 test đạt; gate đang chờ phát hành dữ liệu và chưa khớp
  schema nhiều crop/ảnh của `comparison_v1`.
- TV3 `d08eba7`: 76/76 test đạt; tái hiện 6 nhóm lỗi trong entrypoint, frozen gate,
  bảo vệ run, coverage/loss và metadata checkpoint. Xem báo cáo chi tiết.
- B1/B2 chưa thống nhất protocol. Chưa có checkpoint/metric chính thức trong
  bàn giao Git của các commit này; không suy ra không có file riêng trên máy họ.
- TV1 W3 vẫn là thay đổi local chưa commit/push. Remote chưa có nhánh tuần 3,
  nên TV2 báo chờ nhận dữ liệu qua Git là đúng; không quy lỗi này cho thành viên.

## Báo Cáo Gửi Thành Viên

- [TV2](../review_TV2_W3_2026-10-16.md).
- [TV3](../review_TV3_W3_2026-10-16.md).

## Phạm Vi

Fetch và đọc diff từ lần review tuần 2, chạy toàn bộ unittest từng worktree,
thêm probe synthetic/temp và kiểm tra cấu trúc snapshot TV1 local. Không sửa
code thành viên, không train chính thức, không inference ảnh test, không merge/push.
Metadata TV1 vẫn đúng hash đã bàn giao; không giải mã lại cả 4.000 ảnh lần này.

## Chạy Lại

Từ repo gốc, giữ worktree ở đúng commit review:

```powershell
$tv2 = 'C:/Users/loval/.codex/worktrees/review-tv2-week2/CameraTrapML'
$tv3 = 'C:/Users/loval/.codex/worktrees/review-tv3-week2/CameraTrapML'
.venv/Scripts/python.exe -X utf8 reports/review_w3_2026-10-16/run_suite.py --repo $tv2 --output reports/review_w3_2026-10-16/tv2_tests.json
.venv/Scripts/python.exe -X utf8 reports/review_w3_2026-10-16/run_suite.py --repo $tv3 --output reports/review_w3_2026-10-16/tv3_tests.json
.venv/Scripts/python.exe -X utf8 reports/review_w3_2026-10-16/probe_tv2.py --repo $tv2 --tv1 . --output reports/review_w3_2026-10-16/tv2_probes.json
.venv/Scripts/python.exe -X utf8 reports/review_w3_2026-10-16/probe_tv3.py --repo $tv3 --tv1 . --output reports/review_w3_2026-10-16/tv3_probes.json
```

Probe ghi lại hành vi hiện tại, không phải suite nghiệm thu: sau khi thành viên
sửa, cần thay kiểm tra bằng assertions kỳ vọng từ chối lỗi/giữ đúng dữ liệu.
Không tạo approval/receipt giả để chạy B1 chính thức.
