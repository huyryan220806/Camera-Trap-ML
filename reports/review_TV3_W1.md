# TV3 - Báo cáo yêu cầu chỉnh sửa tuần 1

Ngày lập: 01/10/2026  
Nhánh đã kiểm tra: `feat/crop-classifier`  
Commit đã kiểm tra: `1576c08`  
Trạng thái: **Chưa đủ điều kiện gộp vào main.**  
Người kiểm tra theo phân công: TV1.

Báo cáo này dựa trên phiên bản nêu trên, không phải kết luận về các commit sửa
sau đó. TV1 và TV4 đã được gộp vào main. Mục tiêu là thống nhất EDA/box với
manifest v1 và giữ kín tập test; chưa yêu cầu hoàn thành mô hình tuần 2.

## 1. Bắt buộc: Không lấy ảnh test để xem trước trong EDA phát triển

**File:** `notebooks/crop_classifier_eda.ipynb`, cell 12.
Các số cell trong báo cáo tính từ 0 theo thứ tự file, không phải số lần chạy Jupyter.

Hiện code lấy ảnh đầu tiên ở mỗi location từ metadata gốc, không lọc theo
manifest hay split. Khi tái tạo danh sách 80 ảnh mà code sẽ chọn và đối chiếu
image ID với manifest v1, kết quả là:

| Phạm vi | Số ảnh |
|---|---:|
| Train | 54 |
| Validation | 11 |
| Test | 11 |
| Không thuộc manifest v1 | 4 |

Ví dụ ảnh thuộc test: `c7f84c16-8c29-11eb-8b90-000d3a74c7de`.
Code sẽ tải/hiển thị các ảnh này nếu chạy. Kiểm tra này chỉ tái tạo danh sách
metadata, không khẳng định thành viên đã xem ảnh hoặc đã dùng test để chọn mô hình.

**Cách sửa:**

1. Dùng `data/processed/v1/train.jsonl` làm nguồn chọn ảnh EDA trực quan. Lấy label, image ID, location và box đã làm sạch từ manifest.
2. Lọc train trước khi chọn mẫu, tải ảnh hoặc vẽ. Rà soát cả cell 5 đang lấy theo các chỉ số `[0, 3, 20]` của metadata gốc, không chỉ cell 12.
3. Chọn mẫu đa dạng location/sequence trong train; dùng seed cố định 42 nếu có lấy mẫu ngẫu nhiên và lưu danh sách ID đã chọn.
4. Nếu không đủ 10 ảnh hợp lệ hoặc tải thất bại, lấy bổ sung trong train hoặc báo đúng số thực tế; không lấy từ val/test để đủ số lượng.
5. Nếu đã dùng ảnh test để đưa ra quyết định thiết kế, ghi nhận trung thực trong báo cáo. Không tự đổi split hoặc chỉnh manifest v1.

**Đạt khi:** Mọi ảnh tải để EDA phát triển đều thuộc train manifest; có test tự
động kiểm tra điều kiện này. Các thống kê kiểm tra tính toàn vẹn metadata có thể
bao quát dữ liệu gốc, nhưng phải tách biệt với việc mở ảnh test và chọn mô hình.

## 2. Bắt buộc: Dùng cùng quy tắc box với TV1

**Vị trí:** Các cell 3, 5, 8 và 12 của notebook.

Cell 3 hiện cho phép x/y âm tới -1, trong khi hàm chung
`scripts/prepare_swg.py:valid_bbox` loại tọa độ âm. Kiểm tra cùng metadata cho thấy:

| Chỉ tiêu | Code TV3 hiện tại | Quy tắc TV1 |
|---|---:|---:|
| Box được chấp nhận | 101.454 | 101.384 |
| Box lỗi hình học | 205 | 275 |
| Bản ghi thiếu bbox | 32.178 | 32.178 |

Có **70 box** TV3 chấp nhận nhưng TV1 loại. Ví dụ box có x = -0.8101248.
Ngoài ra, cell 8 và `has_valid_box` tại cell 12 chỉ kiểm tra bbox tồn tại, chưa
kiểm tra hình học. Chú thích gọi đó là box hợp lệ vì vậy chưa chính xác.

Code còn suy đoán tọa độ chuẩn hóa dựa trên `w <= 1` và `h <= 1`. Một box pixel
nhỏ cũng có thể thỏa điều kiện này, nên không dùng kích thước để đoán hệ tọa độ.

**Cách sửa:**

- Khi kiểm tra metadata gốc, dùng chung `valid_bbox`; không viết một bộ điều kiện khác trong từng cell.
- Khi chọn mẫu/vẽ/cắt ảnh từ manifest, dùng trực tiếp `boxes[].bbox_xywh` đã làm sạch theo đơn vị pixel của ảnh gốc.
- Phân biệt tường minh `bbox` và `bbox_relative` khi đọc metadata thô.
- Loại tọa độ âm. Với trường hợp tràn mép trong dung sai 1 pixel mà hàm chung chấp nhận, dùng box đã được hàm trả về sau khi giới hạn vào biên ảnh; không dùng lại box thô.
- Chỉ đếm box thực sự hợp lệ; tách bản ghi thiếu bbox khỏi box lỗi hình học.
- Cập nhật README và report sau khi chạy lại; không sửa số thống kê thủ công để khớp bảng.

**Test tối thiểu cần bổ sung:**

| Tình huống | Kỳ vọng |
|---|---|
| x hoặc y âm, kể cả -0.1 | Loại |
| Pixel bbox có w/h bằng 1 | Không tự nhân với kích thước ảnh |
| Bbox tương đối với trường `bbox_relative` | Đổi sang pixel theo hàm chung |
| Tràn mép trong dung sai được phép | Dùng tọa độ đã giới hạn do hàm chung trả về |
| Tràn quá dung sai, w/h không dương, NaN | Loại |
| Bản ghi thiếu bbox | Bỏ qua có thống kê, không lỗi và không coi là crop hợp lệ |
| Ảnh được chọn để EDA | Thuộc train manifest và có box hợp lệ |

Các số tổng trong bảng chỉ áp dụng khi quét toàn bộ metadata box gốc. Nếu chỉ
thống kê train hoặc 8 lớp mục tiêu, phải ghi rõ phạm vi; không kỳ vọng cùng số tổng.

## 3. Bắt buộc: Giải quyết xung đột với main chung

Gộp thử với nền TV1+TV4 phát hiện xung đột ở:

- `.gitignore`
- `README.md`
- `requirements.txt`

**Cách sửa:**

1. Commit hoặc sao lưu công việc hiện tại trước khi cập nhật nhánh.
2. Lấy main mới nhất và gộp main vào nhánh TV3.
3. Xử lý từng file: giữ nội dung chung TV1/TV4, bổ sung phần TV3; không chọn bỏ toàn bộ một phía.
4. Không thay class map, split hoặc checksum manifest đã khóa.
5. Không thêm metadata JSON/ZIP, ảnh tải xuống, môi trường ảo hoặc trọng số vào commit. Với hình báo cáo cần nộp, chỉ chọn file cần thiết và ghi nguồn/phạm vi mẫu.

Ví dụ khi công việc đã được lưu và nhánh TV3 đã có trên máy:

```powershell
git fetch origin
git switch feat/crop-classifier
git merge origin/main
```

Lệnh merge có thể dừng ở conflict; cần giải quyết và kiểm tra trước khi commit.
Không force-push main hoặc xóa thay đổi của thành viên khác.

## 4. Chuẩn hóa đường dẫn và đầu ra bàn giao

- Hướng dẫn rõ chạy notebook từ đâu và lấy metadata ở đâu; không phụ thuộc ngầm vào thư mục đang mở của Jupyter.
- Lưu danh sách ảnh mẫu gồm image ID, label, split, location, sequence và seed.
- Biên bản lỗi phân biệt ảnh lỗi/tải thất bại, thiếu box, box không hợp lệ và ảnh trùng.
- SHA-256 của vài ảnh mẫu chỉ kiểm tra trùng byte trong mẫu đã tải; không kết luận toàn dataset hoặc các split đã sạch trùng nội dung.
- Nếu cung cấp bảng tình trạng bảo tồn, bổ sung nguồn đánh giá cụ thể và ngày tra cứu; không dùng bảng này làm bằng chứng đã được xác minh chỉ vì notebook có ghi tên IUCN.

## 5. Checklist trước khi gửi lại

- [ ] Nhánh đã cập nhật main và giải quyết conflict, không làm mất phần TV1/TV4.
- [ ] Chọn ảnh EDA từ train trước khi tải/vẽ; có danh sách mẫu để kiểm tra.
- [ ] Thống nhất toàn bộ kiểm tra box với hàm chung hoặc manifest sạch.
- [ ] Đã thêm và chạy các test biên ở mục 2.
- [ ] Notebook chạy từ kernel mới, đường dẫn và hướng dẫn tái lập rõ ràng.
- [ ] Số liệu report được sinh lại đúng phạm vi; ghi rõ giới hạn kiểm tra trùng ảnh.
- [ ] Test chung vẫn đạt; manifest v1 không thay đổi.
- [ ] Push nhánh sửa và gửi PR cho TV1 kèm commit, lệnh chạy và kết quả.

Lệnh kiểm tra chung, ngoài việc chạy notebook và test riêng TV3:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/check_environment.py
.venv/Scripts/python.exe scripts/validate_results.py
.venv/Scripts/python.exe scripts/validate_gpu_schedule.py
git diff --check
```

## Phạm vi kiểm tra

Các cell Python thông thường của TV3 qua kiểm tra cú pháp; cell lệnh cài thư viện
IPython không được chạy. Những sai lệch box và lựa chọn split nêu trên được tái
tạo trên metadata cục bộ, không tải ảnh mới và không chạy toàn bộ notebook.
Chưa xác minh độc lập bảng IUCN hoặc chất lượng trực quan của tất cả ảnh mẫu.
