# TV2 tuần 2: review vòng 3

Ngày kiểm tra: 11/10/2026. Nhánh `feat/baseline`, commit
[`8988d28`](https://github.com/huyryan220806/Camera-Trap-ML/commit/8988d2812ab2ab22715f6fc686bf47cad74942a4).

**Kết luận: đạt kiểm tra bàn giao TV2 tuần 2 trong phạm vi đã thống nhất.**
Hai lỗi code cũ đã đóng ở vòng 2; vòng này đã có checkpoint tải được, reload
độc lập đạt và báo cáo kiểm tra chéo TV4 đầy đủ. Không phát hiện vấn đề mới cần
chặn trong thay đổi đã review. Chưa merge hoặc chạy test trên bản tích hợp các nhánh.

## Checkpoint đã xác minh độc lập

Đã tải trực tiếp từ [link Drive bàn giao](https://drive.google.com/file/d/18ESoOAV8KqvSV2StS808BvKkcWaNSpUr/view?usp=drive_link)
bằng request không đăng nhập. Không dùng bản checkpoint ở máy của TV2 để thay cho
kiểm tra quyền tải. File tải về:

- Dung lượng: **44.837.567 bytes**, đúng bàn giao.
- SHA-256: `d1ba497f1c21a5a259a99f55335d47288ee047f7f1c6236ec8b8dfa439649680`.
- Chỉ load sau khi hash và dung lượng khớp; dùng validator `weights_only=True`.
- Cache ở `outputs/review_w2_round3/best_model.pth`, không đưa weights lên Git.

Đã chạy **checkpoint thật** trên đúng 64 dòng `used_val.jsonl`. Ảnh dùng lại từ
TV1 v2, đã xác minh đủ 64 SHA-256 trước khi đặt vào cache ảnh của checkout review.
Không tải lại dataset, không train lại, không suy luận trên test.

| Kiểm tra | Kết quả |
|---|---:|
| Provenance source/validation/class map/membership | PASS |
| Checkpoint reload | PASS |
| Best epoch | 4 |
| Số ảnh validation | 64 |
| Macro-F1 | 0.3616866793337382 |
| Macro-Precision | 0.46773504273504274 |
| Macro-Recall | 0.375 |
| Accuracy | 0.375 |
| Sai khác tuyệt đối của bốn metric chính | 0 |
| Artifact `B0_run01` trước/sau | Không đổi |

Môi trường review: Python 3.12.10, torch 2.8.0+cpu, torchvision 0.23.0+cpu.
Val loss là `1.7887234091758728`, lệch khoảng `1.2e-7` so với môi trường TV2
Python 3.14.3/torch 2.13.0; không khẳng định tái lập mọi số thực ở mức bit.

[Bằng chứng máy đọc](review_w2_round3/tv2_checkpoint_verification.json),
[script tải/xác minh/reload](review_w2_round3/verify_tv2.py).

## Code và unit tests

- **52/52 unittest đạt**, không lỗi/bỏ qua, chạy từ checkout TV2 mới nhất.
- Code, tests và artifact `B0_run01` không thay đổi so với `d0242aa`; commit mới
  bổ sung tài liệu và bằng chứng bàn giao, không tái huấn luyện.
- Cơ chế smoke tạm, bảo vệ run cũ, hash/membership trước reload tiếp tục được
  regression tests kiểm tra. Không mở lại các lỗi đã được sửa ở vòng 2.

## Kiểm tra chéo TV4

TV2 đã cung cấp [báo cáo kiểm tra chéo](https://github.com/huyryan220806/Camera-Trap-ML/blob/8988d2812ab2ab22715f6fc686bf47cad74942a4/reports/tv2/TV2_REVIEW_TV4_W2.md)
cho đúng commit TV4 `f61ca6d`: 6/6 mục checklist PASS, 91 test PASS,
pip check PASS, detector smoke thật và các trường hợp lỗi/không phát hiện.

Ở vòng review này đã đọc log/JSON, xem ảnh desktop/mobile và xác minh JSON xuất
ra khớp schema detector-demo của TV4. Model/hash/threshold, SWG warning và
`species=null` nhất quán giữa báo cáo và artifact. Người review không chạy lại
một vòng UI TV4 mới; đây là kiểm tra bằng chứng do TV2 nộp, không thay tên người
thực hiện cross-review.

## Giới hạn còn giữ nguyên

- B0 là lượt thử 128 train/64 val, chưa phải kết quả toàn pilot hoặc triển khai.
- Run v1 không đóng băng hash ảnh ở thời điểm training. Việc kiểm tra 64 ảnh
  với TV1 v2 hôm nay không chứng minh byte ảnh lịch sử của lần train v1.
- Chưa so sánh B0/B1/B2, chưa dùng test để chọn mô hình/ngưỡng, không claim
  độ chính xác độc lập của MegaDetector trên SWG.
- Có thể chuyển TV2 sang bước tích hợp/PR sau review này; cần test tích hợp
  khi nhóm thực sự merge. Không tự merge trong yêu cầu chỉ kiểm tra.
