# TV2 - Kết quả kiểm tra lại tuần 1, lần 2

Ngày kiểm tra: **02/10/2026**  
Nhánh: `feat/baseline`  
Commit: `8a2d69922690daed8e44043e447d94710767b27b`  
Kết luận: **Đã sửa các lỗi code chính; chưa đủ điều kiện gộp vào main.**  
Người kiểm tra theo phân công: TV3.

Báo cáo này cập nhật kết quả kiểm tra ngày 01/10. Không cần sửa lại những mục
đã đạt bên dưới; tập trung vào phần tích hợp và xác nhận thực thi.

## 1. Những mục đã sửa đạt qua kiểm tra mã nguồn

- Cả 3 cell code trong `notebooks/TV2_baseline_evaluation.ipynb` đều qua kiểm tra cú pháp; không còn đoạn chuỗi bị cắt dở.
- Các hàm metric đã truyền đầy đủ danh sách class ID, có xử lý lớp vắng mặt và đầu vào không hợp lệ.
- Demo đã có các kiểm thử: dự đoán đúng đủ lớp, chỉ có một lớp, lớp không được dự đoán và đầu vào sai.
- Confusion matrix được cố định theo class map; demo xác nhận kích thước 8 x 8.
- Demo ghi rõ sử dụng dữ liệu giả, không phải kết quả mô hình đã huấn luyện.
- Hướng dẫn đã trỏ tới notebook và report ở vị trí mới.
- Log đã lưu ghi `PyTorch: 2.8.0+cpu`, `CUDA available: False` và kết luận chỉ kiểm tra CPU, không tự nhận GPU đã sẵn sàng.

Lưu ý: Đây là kết quả kiểm tra code và log đã commit, không phải xác nhận đã
chạy lại notebook trên máy người kiểm tra.

## 2. Bắt buộc: Đưa phần TV2 lên nền main chung

### Bằng chứng

Nhánh TV2 vẫn có lịch sử gốc riêng, không có tổ tiên chung với main. Kiểm tra:

```powershell
git merge-tree --write-tree --name-only origin/main origin/feat/baseline
```

Kết quả hiện tại:

```text
fatal: refusing to merge unrelated histories
```

Nhánh cũng chưa có `data/processed/v1/class_map.json` của nhóm. Notebook đã có
fallback cho demo, nhưng fallback không thay cho việc tích hợp vào repo chung.

### Cách xử lý đề nghị

1. Commit hoặc sao lưu toàn bộ phần đang sửa trước khi đổi nhánh. Giữ nguyên nhánh cũ làm bản đối chiếu.
2. Tạo nhánh sửa mới từ main đã cập nhật:

```powershell
git fetch origin
git switch -c codex/tv2-w1-integration origin/main
```

3. Chuyển có chọn lọc notebook, tài liệu và report thuộc TV2 từ nhánh cũ sang nhánh mới. Hai lệnh trên chưa tự chuyển các file TV2.
4. Giữ nguyên các file chung của TV1/TV4. Không chép đè toàn bộ repo hoặc toàn bộ `requirements.txt` của nhánh cũ.
5. Bổ sung dependency TV2 theo cách không làm mất các phiên bản môi trường chung; có thể dùng file requirements riêng cho phần đánh giá/huấn luyện.
6. Không ép gộp lịch sử bằng `--allow-unrelated-histories`; không force-push main hoặc xóa nhánh cũ.

## 3. Bắt buộc: Giữ một README chung

Nhánh TV2 vẫn dùng `Readme.md`, trong khi main dùng `README.md`. Hai tên này
có thể xung đột trên Windows vì chỉ khác chữ hoa/thường.

- Giữ `README.md` của nhóm.
- Chuyển phần bàn giao riêng của TV2 thành `docs/handoff_tv2_w1.md`.
- Thêm link tới tài liệu TV2 trong README chung, không thay nội dung của TV1/TV4.
- Nếu di chuyển tài liệu vào `docs/`, sửa các link tương đối: notebook/report ở thư mục gốc cần tiền tố `../`.

## 4. Kiểm tra sau khi tích hợp

Chạy notebook từ kernel mới trên nhánh sửa. Khi class map chung đã tồn tại,
notebook phải dùng map đó, không chạy bằng danh sách lớp demo dự phòng.

```powershell
.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/TV2_baseline_evaluation.ipynb --ExecutePreprocessor.timeout=120
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/check_environment.py
.venv/Scripts/python.exe scripts/validate_results.py
.venv/Scripts/python.exe scripts/validate_gpu_schedule.py
git diff --check
```

Cài đủ dependency TV2 và kernel Jupyter trong môi trường trước khi chạy. Các
assertion metric hiện nằm trong notebook, nên chạy unittest chung không thay
cho chạy notebook. Lệnh nbconvert sẽ cập nhật output trong notebook; kiểm tra
diff trước khi commit. Chưa cần huấn luyện mô hình thật cho lần sửa tuần 1 này.

## 5. Checklist gửi lại

- [ ] Nhánh sửa có nền main chung và có class map v1.
- [ ] Không còn file `Readme.md` riêng; bàn giao TV2 ở docs, link chính xác.
- [ ] Không mất code, hướng dẫn hoặc dependency của TV1/TV4.
- [ ] Notebook chạy từ kernel mới, mọi assertion metric đạt với class map chung.
- [ ] Log CPU/GPU được sinh lại từ lần chạy thực tế; hình vẫn ghi rõ dữ liệu giả.
- [ ] Test chung đạt và không có conflict khi gộp vào main.
- [ ] Gửi link nhánh/PR, commit mới, lệnh đã chạy và kết quả cho TV3 kiểm tra.

## Giới hạn của lần kiểm tra này

Đã kiểm tra cú pháp notebook, đọc code metric/log và kiểm tra khả năng gộp Git.
Chưa chạy lại toàn notebook do môi trường người kiểm tra thiếu PyTorch,
scikit-learn và seaborn. Chưa xác minh GPU hoặc hiệu năng mô hình thật.
