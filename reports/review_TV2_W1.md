# TV2 - Báo cáo yêu cầu chỉnh sửa tuần 1

Ngày lập: 01/10/2026  
Nhánh đã kiểm tra: `feat/baseline`  
Commit đã kiểm tra: `acd6c59`  
Trạng thái: **Chưa đủ điều kiện gộp vào main.**  
Người kiểm tra theo phân công: TV3.

Báo cáo này dựa trên phiên bản nêu trên, không phải kết luận về các commit sửa
sau đó. TV1 và TV4 đã được gộp vào main. Mục tiêu lần sửa này là làm phần môi
trường và đánh giá chạy được, tái lập được và tương thích với cấu trúc chung;
chưa yêu cầu huấn luyện mô hình thật của tuần 2.

## 1. Bắt buộc: Sửa notebook bị cắt dở

**File:** `notebooks/TV2_baseline_evaluation.ipynb`.

Cell được đánh số từ 0 theo thứ tự trong file, không phải số lần chạy `[1]` của Jupyter.

| Vị trí | Lỗi đã xác nhận | Ảnh hưởng |
|---|---|---|
| Cell 1, dòng mã 35 | `SyntaxError: unterminated string literal`; dừng giữa câu `print` | Không chạy được phần kiểm tra môi trường |
| Cell 2, dòng mã 34 | Cùng lỗi cú pháp; dừng giữa `ax.set_title` | Không định nghĩa/chạy được phần đánh giá |
| Cell 3 | Không có mã | Không có bước chạy demo để tái tạo kết quả trong notebook |

**Cách sửa:**

1. Khôi phục đầy đủ nội dung các cell, đóng chuỗi và lời gọi hàm còn thiếu.
2. Bổ sung bước chạy demo bằng dữ liệu giả có ghi rõ là dữ liệu giả.
3. Khởi động lại kernel rồi chạy tất cả cell từ đầu; không dựa vào biến còn sót từ lần chạy cũ.
4. Sinh lại report môi trường và hình confusion matrix bằng chính code đã sửa.
5. Chỉ kết luận GPU sẵn sàng sau khi chạy kiểm tra thực tế. Nếu chỉ chạy CPU, ghi đúng trạng thái CPU; không giữ kết luận GPU có sẵn trong Markdown.

**Đạt khi:** Toàn notebook chạy hết không có lỗi; người khác có thể tái tạo report
và hình theo hướng dẫn. Log ghi phiên bản Python, thư viện và thiết bị đã kiểm tra.

## 2. Bắt buộc: Cố định danh sách lớp khi tính metric

**Vị trí:** Các hàm `compute_metrics` và `plot_confusion_matrix` trong cell 2.

Code hiện chưa truyền `labels` cho các hàm metric. Khi một tập nhỏ/batch không
có đủ lớp, sklearn có thể tính macro trung bình trên tập lớp khác với 8 lớp đã
chốt; `classification_report` cũng có thể không khớp số `target_names`.

**Cách sửa:**

- Đọc `data/processed/v1/class_map.json`; sắp xếp ID theo giá trị số.
- Dùng cùng danh sách ID này cho `f1_score`, `precision_score`, `recall_score`, `classification_report` và `confusion_matrix` qua tham số `labels`.
- `target_names` phải cùng thứ tự với danh sách ID; giữ `zero_division=0`.
- Không truyền `labels` cho `accuracy_score`; hàm này không có tham số đó.
- Từ chối đầu vào rỗng, độ dài không khớp hoặc nhãn ngoài class map với thông báo rõ ràng.
- Ghi rõ cách tính macro trên toàn bộ 8 lớp, kể cả lớp không có mẫu trong tập đang đánh giá.

**Test tối thiểu cần bổ sung:**

| Tình huống | Kỳ vọng |
|---|---|
| Đủ 8 lớp, dự đoán đúng toàn bộ | Accuracy và Macro-F1 bằng 1 |
| Chỉ có lớp 0 và dự đoán đúng lớp 0 | Không lỗi; confusion matrix vẫn 8 x 8; Macro-F1 bằng 1/8 theo quy ước toàn bộ 8 lớp |
| Một lớp có mẫu thật nhưng không được dự đoán | Không NaN; recall/F1 lớp đó bằng 0 |
| Đầu vào rỗng, lệch độ dài hoặc ID lạ | Báo lỗi rõ ràng |

## 3. Bắt buộc: Đưa phần TV2 lên nền main chung

Nhánh TV2 có commit gốc riêng `e75942a`, không có tổ tiên chung với main.
Kiểm tra gộp trả về `refusing to merge unrelated histories`. Đây không chỉ là
xung đột nội dung thông thường.

**Cách làm đề nghị:**

1. Commit hoặc sao lưu công việc đang sửa trước khi đổi nhánh; giữ nguyên nhánh cũ làm bản đối chiếu.
2. Lấy main mới nhất và tạo nhánh sửa mới từ `origin/main`.
3. Chuyển có chọn lọc notebook, tài liệu, test và report thuộc TV2 sang nhánh mới. Có thể mở bản cũ ở một checkout riêng để lấy nội dung.
4. Không chép đè cả repo, không ép gộp lịch sử bằng `--allow-unrelated-histories`, không force-push main.
5. Giữ các dependency và file chung của TV1/TV4. Nếu cần bộ thư viện huấn luyện riêng, ghi rõ cách cài và phiên bản đã thử.

Ví dụ sau khi công việc cũ đã được lưu an toàn:

```powershell
git fetch origin
git switch -c codex/tv2-w1-fixes origin/main
```

Hai lệnh này chỉ tạo nền làm việc; chưa tự chuyển phần code TV2 sang nhánh mới.

## 4. Bắt buộc: Sửa hướng dẫn và đường dẫn bàn giao

- Giữ duy nhất `README.md` chung. Không thêm `Readme.md` chỉ khác hoa/thường vì có thể xung đột trên Windows.
- Chuyển hướng dẫn riêng TV2 sang `docs/handoff_tv2_w1.md` hoặc tài liệu tương đương.
- README TV2 và `docs/experiment_protocol.md` đang nhắc tới `check_environment.py` ở gốc và `src/evaluation/metrics.py`, nhưng hai file này không còn ở commit đã kiểm tra. Cập nhật theo vị trí triển khai thật.
- Report thực tế nằm trong `reports/`; sửa các link cũ trỏ tới gốc repo.
- Phân biệt `scripts/check_environment.py` của TV4 chỉ kiểm tra môi trường CPU tuần 1 với bước kiểm tra PyTorch/GPU của TV2.
- Ví dụ cấu hình còn `num_classes: 5`; đồng bộ với class map 8 lớp hoặc đọc số lớp tự động.

## 5. Checklist trước khi gửi lại

- [ ] Nhánh sửa bắt đầu từ main chung, không làm mất nội dung TV1/TV4.
- [ ] Notebook chạy từ kernel mới, không lỗi cú pháp hoặc thực thi.
- [ ] Metric có test cho lớp vắng mặt, đầu vào sai và confusion matrix 8 x 8.
- [ ] Report GPU/CPU phản ánh đúng lần chạy thực tế, không dùng kết luận viết sẵn.
- [ ] Hướng dẫn và tất cả đường dẫn bàn giao mở/chạy được.
- [ ] Test hiện có của nhóm vẫn đạt; test mới của TV2 cũng đạt.
- [ ] Không đưa dữ liệu thô, môi trường ảo, trọng số hoặc token lên Git.
- [ ] Push nhánh sửa, mở PR vào main; gửi TV3 kiểm tra kèm kết quả chạy.

Lệnh kiểm tra chung tại thư mục gốc, ngoài việc chạy notebook và test riêng TV2:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/check_environment.py
.venv/Scripts/python.exe scripts/validate_results.py
.venv/Scripts/python.exe scripts/validate_gpu_schedule.py
git diff --check
```

Khi bàn giao lại, gửi: link nhánh/PR, commit mới, danh sách file sửa, lệnh đã chạy,
kết quả kiểm thử và các giới hạn còn lại. Chưa đánh dấu nghiệm thu thay cho TV3.

## Phạm vi kiểm tra

Lỗi cú pháp được xác nhận bằng biên dịch code từng cell; lịch sử Git và đường
dẫn được đối chiếu trực tiếp. Chưa chạy notebook TV2 trên GPU, chưa huấn luyện
hoặc kiểm chứng tốc độ/số liệu mô hình thật.
