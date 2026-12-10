# TV3 tuần 2: review vòng 3

Ngày kiểm tra: 11/10/2026. Nhánh `feat/crop-classifier`, commit
[`268debe`](https://github.com/huyryan220806/Camera-Trap-ML/commit/268debe337a81faf82a35c43e6c2d1c757755131),
gồm các sửa đổi sau `21dc8fd` và crop run mới `v1_run02`.

**Kết luận: có tiến bộ rõ, nhưng chưa đạt nghiệm thu/chưa nên merge.**
62/62 unit test đạt. Các probe end-to-end xác nhận đã sửa crop trùng và thiếu
box, đồng thời tái hiện bốn vấn đề còn lại dưới đây. Không sửa nhánh TV3 hoặc
chạy lại crop thật trong quá trình review.

## 1. [P1] Chỉ ghi trạng thái sau toàn bộ đợt, gián đoạn làm mất tiến độ mới

Vị trí: [`scripts/crop_dataset.py:410-424`](https://github.com/huyryan220806/Camera-Trap-ML/blob/268debe337a81faf82a35c43e6c2d1c757755131/scripts/crop_dataset.py#L410).

Runner gom mọi kết quả vào RAM, chỉ ghi manifest/error log sau khi tất cả future
xong. Nếu process bị ngắt hoặc một future ném lỗi I/O, những ảnh mới hoàn thành
trong đợt này chưa có bản ghi bền vững. File crop có thể vẫn nằm trên đĩa nhưng
lần chạy sau không biết chúng đã xong, nên tải/crop lại.

Fixture 2 ảnh, xử lý ảnh `a` thành công rồi ảnh `b` gặp lỗi đĩa: đã có 1 JPEG,
nhưng chưa có manifest. Resume gọi lại xử lý cả **`a,b`**. Đây là mất thông tin
tiến độ mới của đợt hiện tại, không phải xóa manifest hoàn tất của đợt trước.

Sửa: persist/upsert sau từng ảnh hoặc batch nhỏ có giới hạn; khi ngắt chỉ làm
lại phần chưa checkpoint. Giữ write nguyên tử và chống duplicate. Kiểm tra cả
process bị dừng giữa đợt và future ném lỗi, không chỉ chạy một lượt hoàn tất.

## 2. [P1] Output có dữ liệu nhưng thiếu run metadata vẫn bị nhận là run mới

Vị trí: [`scripts/crop_dataset.py:151-153`](https://github.com/huyryan220806/Camera-Trap-ML/blob/268debe337a81faf82a35c43e6c2d1c757755131/scripts/crop_dataset.py#L151).

Nếu `run_meta_<split>.json` thiếu, code ghi fingerprint hiện tại mà không kiểm
tra crop/error manifest đã có. Như vậy output cũ có thể được gán nguồn mới và
giữ lại crop ngoài tập nguồn. Trường hợp này có ngay trong bàn giao:
`data/crops/v1_run02` chứa manifest train nhưng **không có `run_meta_train.json`**;
chỉ có metadata của val.

Fixture: run v1 có ảnh `a`, thiếu metadata, sau đó gọi v2 chỉ gồm `b` vào cùng
output. Code nhận fingerprint v2 và tạo manifest chứa **`a,b`**. Ngược lại,
trường hợp metadata còn nguyên đã được kiểm tra và từ chối đổi nguồn đúng.

Sửa: output của split đã có artifact nhưng thiếu metadata phải fail-closed;
chỉ cho phép khởi tạo metadata khi split output thật sự mới. Nếu cần migration
từ tên `run_meta.json` cũ, phải xác minh nguồn/target cũ, không tự nhận theo lệnh
hiện tại. Bàn giao đầy đủ `run_meta_train.json` đúng hash; không hướng dẫn xóa
metadata để reset trong khi giữ nguyên manifest/crop cũ.

## 3. [P2] Hash ảnh nguồn chỉ được kiểm tra ở nhánh local, HTTP bị bỏ qua

Vị trí: [`scripts/crop_dataset.py:175-178`](https://github.com/huyryan220806/Camera-Trap-ML/blob/268debe337a81faf82a35c43e6c2d1c757755131/scripts/crop_dataset.py#L175).

Local file sai `quality.sha256` đã bị chặn, nhưng `resp.content` được trả về
ngay khi tải thành công. Máy mới chưa có ảnh local sẽ đi vào nhánh chưa được
xác minh này, dù manifest v2 có SHA-256 nguồn.

Fixture dùng cùng bytes ảnh bị thay đổi: đọc local bị `source_hash_mismatch`,
nhưng trả bytes đó qua HTTP mock lại tạo **1 crop, không lỗi**. Đây không phải
lỗi của dịch vụ HTTP mà là thiếu kiểm tra sau tải.

Sửa: gom việc kiểm SHA-256 sau bước lấy bytes, áp dụng cho cả local lẫn network
trước decode/crop. Thêm test HTTP trả ảnh decode được nhưng hash sai; không sửa
hash nguồn để hợp thức hóa file mới. Đối chiếu kích thước với metadata trước crop.

## 4. [P2] JSONL bị cắt vẫn làm Dataset lỗi khi không còn ảnh cần xử lý

Vị trí: [`scripts/crop_dataset.py:394-396`](https://github.com/huyryan220806/Camera-Trap-ML/blob/268debe337a81faf82a35c43e6c2d1c757755131/scripts/crop_dataset.py#L394),
liên quan parser ở dòng 102-106.

Parser bỏ phần JSON cuối bị cắt trong RAM; file chỉ được rewrite nếu có ảnh
pending. Khi các crop trong target đã đủ, runner return sớm và giữ nguyên file
JSONL hỏng. Fixture 1 crop hợp lệ cộng đuôi `{"crop_id":`: runner trả về bình
thường, nhưng `CropDataset` vẫn ném `JSONDecodeError`.

Parser cũng đang bỏ qua JSON lỗi ở giữa file (có warning), trái với comment
"không chấp nhận ở giữa". Điều đó có thể làm mất record mà không chặn run.

Sửa: phục hồi phần đuôi hợp lệ với backup và rewrite trước nhánh return sớm;
JSON lỗi ở giữa file phải dừng để kiểm tra. Thêm test parse toàn bộ file bằng
parser chuẩn và khởi tạo Dataset sau resume, kể cả pending bằng 0.

## Những mục đã sửa đạt

| Tình huống | Kết quả probe vòng 3 |
|---|---|
| Xóa crop rồi tạo lại | 1 dòng cho 1 crop ID, Dataset nạp được, hash đúng |
| Gián đoạn sau 1/2 box của một ảnh đã có manifest một phần | Khôi phục đủ 2 crop |
| Một box xấu và crop tốt bị mất | Crop tốt được khôi phục, không skip cả ảnh |
| Đổi nguồn khi metadata còn nguyên | Từ chối fingerprint khác |
| Ảnh local khác hash v2 | Bị từ chối với `source_hash_mismatch` |
| Chọn version nguồn | Có `--manifest-version`, không tự chuyển v1/v2 theo file tồn tại |

Unit suite có **62 test đạt**, tăng từ 52 ở vòng 2. Tuy nhiên nhiều test mới
chỉ kiểm tra helper độc lập; cần bổ sung runner -> ghi file -> resume -> Dataset.

## Audit run mới v1_run02

| Chỉ số | Train | Val |
|---|---:|---:|
| Ảnh trong target | 4.000 | 1.000 |
| Ảnh cha có crop | 3.673 | 993 |
| Dòng crop | 4.120 | 1.123 |
| Ảnh chưa hoàn tất do `download_failed` | 327 | 7 |
| Lỗi box geometry | 0 | 1 |
| Crop ID trùng | 0 | 0 |
| Dòng sai annotation/label/class/split so với nguồn | 0 | 0 |
| Metadata run được commit | Thiếu | Có, hash nguồn khớp |
| Ảnh cha có crop thuộc pilot v2 | 560 | 145 |

Không coi 4.000/1.000 target là số ảnh đã thành công. Có **334 ảnh tải lỗi chưa
hoàn tất** trong metadata mới, cần retry hoặc có quyết định loại/đối chiếu mẫu
rõ ràng; không âm thầm thay split để bù ảnh. Đây vẫn là run **v1**, chưa phải
crop của pilot v2 chung. Nhóm cần thống nhất tập đánh giá trước khi so B0/B1/B2.

Các JPEG crop không có trong Git theo quy ước, nên audit này không khẳng định
đã kiểm tra pixel/hash JPEG thật của run mới. Cần artifact dùng chung hoặc quy
trình tái tạo đáng tin cậy sau khi sửa các vấn đề trên.

## Bằng chứng và kiểm tra lại

- [Probe và kết quả chi tiết](review_w2_round3/tv3_reproduction.json).
- [Audit run mới](review_w2_round3/artifact_audit.json).
- [Script probe](review_w2_round3/reproduce_tv3.py), dùng fixture helper được giữ
  tại `reports/review_w2_round2/reproduce_tv3.py`.
- [Môi trường, commit và test](review_w2_round3/verification.json).

```powershell
python reports/review_w2_round3/reproduce_tv3.py --repo C:/path/to/TV3-checkout --output outputs/tv3-round3.json
```

Probe dùng ảnh tổng hợp tạm, HTTP mock và lỗi I/O có chủ đích; không tải/crop
lại bộ ảnh thật. Nó mô tả commit đang review, không phải bộ nghiệm thu PASS/FAIL
cho mọi bản sửa tương lai. Bổ sung regression tests với kết quả mong đợi sau sửa.

- [ ] Persist tiến độ theo ảnh/batch nhỏ; test ngắt giữa đợt và lỗi I/O.
- [ ] Chặn output thiếu metadata, bàn giao đủ fingerprint train/val.
- [ ] Kiểm hash ở nhánh HTTP; phục hồi JSONL cả khi không có pending.
- [ ] Retry/giải trình 334 ảnh tải lỗi và xuất thống kê run hoàn tất.
- [ ] Push nhánh TV3, gửi SHA mới và bằng chứng test để review tiếp.
