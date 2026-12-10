# TV2 tuần 2: review vòng 2

Ngày: 09/10/2026. Đã fetch và kiểm tra commit
[`d0242aa`](https://github.com/huyryan220806/Camera-Trap-ML/commit/d0242aac1977ead56be40801971f723ae7430ead)
trên `feat/baseline`, so với bản review trước `8a48b86`.

**Kết luận: hai lỗi code vòng trước đã được sửa, 52/52 test đạt. Chưa phát hiện
lỗi code mới cần chặn trong phạm vi thay đổi đã review. Chưa nghiệm thu đầy đủ
checkpoint và chưa có xác nhận kiểm tra chéo TV4.** Không merge trong lần này.

## Vướng mắc bàn giao còn lại

**Checkpoint chưa có link tải thực tế.**
[`TV2_W2_CHECKPOINT.md:14`](https://github.com/huyryan220806/Camera-Trap-ML/blob/d0242aac1977ead56be40801971f723ae7430ead/reports/tv2/TV2_W2_CHECKPOINT.md#L14)
vẫn ghi PENDING. Fresh checkout không chứa `best_model.pth`, nên người nhận chưa
thể reload độc lập checkpoint đã báo cáo. Đây là việc bàn giao còn thiếu, không
phải bằng chứng kết quả B0 sai.

TV2 cần đưa file đang có lên nơi chia sẻ phù hợp, rồi bổ sung URL thật, quyền tải,
dung lượng `44,837,567` bytes và SHA-256:

`d1ba497f1c21a5a259a99f55335d47288ee047f7f1c6236ec8b8dfa439649680`

Không cần train lại để tạo checkpoint khác; không commit weights vào Git.

**TV4 cross-review vẫn PENDING.**
[`TV2_REVIEW_TV4_W2.md:5`](https://github.com/huyryan220806/Camera-Trap-ML/blob/d0242aac1977ead56be40801971f723ae7430ead/reports/tv2/TV2_REVIEW_TV4_W2.md#L5)
ghi rõ chưa chạy kiểm tra UI/runtime độc lập. TV2 cần thực hiện checklist và ghi
kết quả thật; không dùng báo cáo của người triển khai thay cho kiểm tra chéo.

## Các mục đã sửa đạt

| Mục vòng 1 | Kiểm tra vòng 2 | Kết luận |
|---|---|---|
| Smoke ghi đè manifest run cũ | Smoke dùng TemporaryDirectory; test giữ byte/hash run cũ khi đủ ảnh, thiếu ảnh và ném lỗi | Đã sửa |
| Train đè run đã hoàn thành | Chặn run có artifact, khóa tạo độc quyền, yêu cầu run ID mới; không tuyên bố hỗ trợ resume | Đã sửa |
| Ghi manifest một phần khi prepare lỗi | Kiểm tra cả hai split trước khi publish; staging/fsync, rollback khi lỗi Python | Đã sửa trong phạm vi đã công bố |
| Reload bỏ qua hash validation | Kiểm tra hash source/validation/class map, mapping hai chiều, membership trước loader/model | Đã sửa |
| Ảnh v2 bị đổi nhưng vẫn giải mã được | `quality.local_path` giới hạn trong image root và `quality.sha256` được kiểm tra; fixture bị sửa ảnh bị từ chối | Đã sửa |

Code chính:
[`src/training/b0.py`](https://github.com/huyryan220806/Camera-Trap-ML/blob/d0242aac1977ead56be40801971f723ae7430ead/src/training/b0.py),
[`run_artifacts.py`](https://github.com/huyryan220806/Camera-Trap-ML/blob/d0242aac1977ead56be40801971f723ae7430ead/src/training/run_artifacts.py),
[`provenance.py`](https://github.com/huyryan220806/Camera-Trap-ML/blob/d0242aac1977ead56be40801971f723ae7430ead/src/training/provenance.py).

Atomic replace vẫn là từng file, không phải transaction đa file khi mất điện.
Bản sửa đã nêu đúng giới hạn này và không cho chạy lại run bị gián đoạn dưới
cùng ID. Không xem đó là tính năng resume training đã hoàn thiện.

## Bằng chứng kiểm tra

- Chạy `python -X utf8 -m unittest discover -s tests -v`: **52/52 đạt**, gồm
  29 test cũ và 23 test mới; Python 3.12.10, torch 2.8.0+cpu, torchvision 0.23.0+cpu.
- Test bao phủ: bảo vệ run, smoke thất bại, rollback publication, thêm/xóa/đổi
  dòng validation, đổi ID/source/map/ảnh, và train-save-reload fixture một lần.
- `git diff 8a48b86..d0242aa -- experiments/B0_run01` rỗng: artifact được commit
  của run cũ không bị sửa trong bản cập nhật.
- Audit lại: 128 train/64 validation khớp pilot v1; cả 192 ID có trong v2,
  hash manifest khớp, không trùng ID giữa hai split.
- Metric tính lại từ confusion matrix vẫn khớp: macro-F1 `0.3616866793`,
  precision `0.4677350427`, recall và accuracy `0.375`.

[Audit máy đọc](review_w2_round2/artifact_audit.json),
[kết quả test](review_w2_round2/verification.json).

## Giới hạn và việc tiếp theo

Người review chưa có checkpoint thật nên chưa chạy lại inference/reload B0 thật,
chưa chạy notebook có weights, không huấn luyện lại và không tải lại dataset.
Kết quả reload thật trong báo cáo TV2 vẫn là bằng chứng do TV2 cung cấp, không
được diễn đạt thành một lần xác minh độc lập trên máy review.

Run v1 không có hash ảnh lịch sử; code mới báo rõ giới hạn này. Không thể bổ sung
hash hôm nay rồi tuyên bố đã xác minh đúng byte ảnh ở thời điểm train trước đó.

- [ ] Gửi URL checkpoint dùng được, giữ nguyên hash/dung lượng đã nộp.
- [ ] Người nhận tải, kiểm tra hash, chạy validator và lưu kết quả độc lập.
- [ ] Hoàn tất checklist TV4, ghi rõ mục đạt/lỗi/chưa kiểm tra.
- [ ] Thống nhất tập đánh giá B0/B1/B2 với TV1/TV3 trước lượt chạy tiếp.

Có thể chuyển phần sửa code sang bước review tích hợp; chưa gọi là hoàn thành
toàn bộ bàn giao tuần 2 và chưa đánh giá một bản merge kết hợp các nhánh.
