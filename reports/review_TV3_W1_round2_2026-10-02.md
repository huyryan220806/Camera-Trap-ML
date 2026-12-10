# TV3 - Kết quả kiểm tra lại tuần 1, lần 2

Ngày kiểm tra: **02/10/2026**  
Nhánh: `feat/crop-classifier`  
Commit: `4a8d72a4aaf3ce19c45809f84df43e0283e98aa7`  
Kết luận: **Đã sửa chọn mẫu train và tích hợp main; còn lỗi đọc metadata và bàn giao.**  
Người kiểm tra theo phân công: TV1.

Báo cáo này cập nhật kết quả ngày 01/10. Không cần làm lại các mục đã đạt;
tập trung vào lỗi mới được xác nhận và phần đầu ra còn thiếu.

## 1. Những mục đã sửa đạt

- Tái tạo logic lấy mẫu cho kết quả **80 ảnh khác nhau, tất cả thuộc train**.
- Cả 3 ảnh xem thử tại các vị trí `[0, 3, 20]` cũng lấy từ train.
- Notebook dùng box pixel đã làm sạch trong train manifest khi vẽ ảnh.
- Quy tắc hình học trong bản sao `valid_bbox` đã khớp code TV1 khi đầu vào là số Python phù hợp.
- Bốn cell code đều qua kiểm tra cú pháp.
- Đã tích hợp main; kiểm tra gộp không còn conflict.
- Các file manifest, script và test chung không khác main.

## 2. P1 - Sửa cách đọc số của ijson

**File:** `notebooks/crop_classifier_eda.ipynb`, cell 4, phần quét ZIP metadata.
Cell được đánh số từ 0 theo thứ tự trong file, không phải số lần chạy Jupyter.

### Nguyên nhân

Hai lần gọi `ijson.items` chưa có `use_float=True`. Mặc định, các số thập phân
được đọc thành `Decimal`; trong khi `valid_bbox` chỉ chấp nhận `int` hoặc
`float`. Vì vậy box có tọa độ thập phân bị loại với trạng thái `nonfinite_bbox`,
dù các tọa độ có thể hoàn toàn hợp lệ.

### Kết quả đã tái tạo trên cùng metadata

| Trạng thái từ valid_bbox | Code hiện tại | Khi đọc với use_float=True |
|---|---:|---:|
| `valid` | 0 | 101.384 |
| `nonfinite_bbox` | 101.659 | 0 |
| `no_bbox` | 32.178 | 32.178 |
| `outside_or_nonpositive_bbox` | 0 | 275 |

Đây là lỗi kiểu dữ liệu khi đọc JSON, **không phải toàn bộ box của SWG bị hỏng**.

### Cách sửa

Thêm tham số ở cả hai vòng đọc:

```python
for img in ijson.items(f, 'images.item', use_float=True):
    ...

for ann in ijson.items(f, 'annotations.item', use_float=True):
    ...
```

Các dấu `...` chỉ biểu diễn phần thân vòng lặp hiện có, không thay thế phần
code xử lý của notebook. Nên import `valid_bbox` từ `scripts/prepare_swg.py`
thay vì duy trì bản sao trong notebook để tránh lệch quy tắc về sau.

**Đạt khi:** Chạy lại cell quét trên toàn bộ ZIP metadata cho đúng ba nhóm:
101.384 hợp lệ, 32.178 thiếu bbox, 275 lỗi hình học. Không sửa tay các con số.

## 3. P2 - Sửa gitignore để bàn giao được JSON báo cáo

**File:** `.gitignore`, dòng 23 có `*.json`; còn có quy tắc bỏ qua riêng
`bien_ban_loi_w1.json`.

Hai file notebook tạo ra nhưng chưa có trong nhánh trên GitHub:

- `reports/sampled_audit.json`
- `reports/bien_ban_loi_w1.json`

Quy tắc `*.json` còn khiến các config/schema JSON mới của cả nhóm dễ bị bỏ sót.
Các JSON đã được Git theo dõi không tự mất đi, nhưng file mới bị bỏ qua.

**Cách sửa:**

1. Bỏ quy tắc bỏ qua toàn bộ JSON và bỏ quy tắc loại riêng biên bản lỗi.
2. Chỉ bỏ qua dữ liệu thô ở đường dẫn cụ thể, ví dụ `data/raw/`; nếu cần, thêm tên file metadata nguồn cụ thể thay vì `*.json`.
3. Chạy lại notebook và commit hai JSON báo cáo. Audit cần có image ID, loài, split, location, sequence; bổ sung seed 42 và commit/phiên bản manifest để tái lập.
4. Kiểm tra các ID trong audit thực sự thuộc train manifest; không chỉ tin giá trị `"split": "train"` viết sẵn trong log.

## 4. P2 - Không đưa ảnh gốc vào Git

Nhánh hiện theo dõi **80 file `*_raw_*.jpg`, tổng 91.913.242 byte**, khoảng
92 MB. Đây là ảnh dữ liệu, không phải code; quy ước nhóm không commit ảnh gốc.

- Gỡ theo dõi các file raw khỏi Git nhưng giữ bản cục bộ để làm việc.
- Thêm quy tắc bỏ qua ảnh raw đầu ra hoặc chuyển chúng vào thư mục dữ liệu đã được bỏ qua.
- Giữ có chọn lọc hình minh họa bbox/lưới cần thiết cho báo cáo và liên kết với audit.
- Không xóa thư mục reports của thành viên khác; không tự viết lại lịch sử hoặc force-push. Gỡ theo dõi ở commit mới không tự làm nhẹ các commit cũ.

## 5. Đồng bộ README và báo cáo với code mới

- README vẫn ghi **205 box lỗi** từ bản cũ. Chạy lại phần quét đã sửa và cập nhật thành kết quả thực tế, ghi rõ phạm vi toàn bộ metadata box.
- Hướng dẫn còn yêu cầu JSON đặt cạnh notebook, nhưng code mới đọc train manifest và ZIP trong `data/raw/`. Sửa hướng dẫn và thư mục chạy cho nhất quán.
- Khôi phục các link bàn giao TV4 trong README chung; phần riêng TV3 nên có mục riêng hoặc chuyển sang docs, không bỏ hướng dẫn của thành viên khác.
- Code đang in số ảnh đã lưu theo số ảnh được chọn, kể cả khi HTTP/decode thất bại. Đếm số file lưu thành công riêng và báo lỗi đúng thực tế.
- Không kết luận SHA-256 trên 80 ảnh mẫu đã kiểm tra trùng nội dung toàn dataset.

## 6. Kiểm thử cần bổ sung

Nhánh hiện chưa bổ sung test mới so với main. Cần thêm ít nhất:

- [ ] Đọc JSON có tọa độ thập phân bằng ijson và đưa vào `valid_bbox` cho đúng kết quả.
- [ ] Kiểm tra biên box: tọa độ âm, box 1 pixel, tràn mép trong/ngoài dung sai, thiếu bbox.
- [ ] Lấy mẫu với seed 42 có thể lặp lại; mọi ID được chọn thuộc train và không trùng nhau.
- [ ] Giả lập tải ảnh lỗi: log ghi nhận lỗi, tổng số file thành công không tăng sai.

Không tải hoặc xem ảnh test để làm các kiểm thử này. Có thể dùng dữ liệu tổng
hợp và train manifest cho kiểm thử lấy mẫu.

## 7. Checklist gửi lại

- [ ] Sửa `use_float=True`, chạy lại và xác nhận thống kê metadata đúng.
- [ ] Commit audit và biên bản lỗi; không còn quy tắc bỏ qua mọi JSON.
- [ ] Ảnh raw không còn được theo dõi ở phiên bản hiện tại của nhánh.
- [ ] README và số liệu được cập nhật từ lần chạy mới; hướng dẫn chung được giữ.
- [ ] Test mới và test chung của nhóm đều đạt.
- [ ] Manifest v1 không thay đổi; không có ảnh test trong mẫu EDA phát triển.
- [ ] Gửi TV1 link nhánh/PR, commit mới, lệnh chạy và kết quả.

## Giới hạn của lần kiểm tra này

Đã kiểm tra cú pháp, tái tạo lỗi ijson trên metadata cục bộ, tái tạo danh sách
mẫu và kiểm tra cây Git. Chưa chạy toàn notebook để tải ảnh mới hoặc kiểm tra
trực quan tất cả hình đã lưu. Hai nhánh chưa được gộp trong lần kiểm tra lại.
