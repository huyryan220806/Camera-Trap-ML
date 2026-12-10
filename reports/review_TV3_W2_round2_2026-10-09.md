# TV3 tuần 2: review vòng 2

Ngày: 09/10/2026. Đã fetch và kiểm tra commit
[`21dc8fd`](https://github.com/huyryan220806/Camera-Trap-ML/commit/21dc8fd886d1bc0e60144420c174c3f7e2f889b4)
trên `feat/crop-classifier`, so với bản review trước `a63d9b3`.

**Kết luận: đã sửa một phần, nhưng chưa nên merge/nghiệm thu pipeline.**
52/52 test đạt, song các kiểm tra end-to-end bổ sung vẫn tái hiện lỗi khôi phục
và thay đổi nguồn dữ liệu. Không chỉnh code hoặc crop thật trên nhánh TV3.

## 1. [P1] Khôi phục crop thiếu tạo dòng trùng, Dataset không đọc được

Vị trí: [`scripts/crop_dataset.py:214-215`](https://github.com/huyryan220806/Camera-Trap-ML/blob/21dc8fd886d1bc0e60144420c174c3f7e2f889b4/scripts/crop_dataset.py#L214).

Đã kiểm tra file tồn tại/hash trước skip, nhưng sau khi tạo lại crop thì runner
append thêm bản ghi mà không thay thế bản ghi cũ. Fixture: chạy 1 ảnh/1 box,
xóa crop, chạy lại cùng lệnh. File được khôi phục, manifest thành **2 dòng cùng
`crop_id`**; `CropDataset` ném `ValueError: Trùng lặp crop_id`.

Fresh checkout của nhánh hiện có manifest nhưng không có JPEG, nên tình huống
khôi phục này chính là đường đi bình thường khi một thành viên nhận bàn giao.
Không có duplicate trong artifact đã commit; lỗi phát sinh khi dùng chức năng
repair của bản code mới.

Sửa: cập nhật/thay thế trạng thái theo `crop_id` hoặc ảnh cha một cách nguyên tử,
không append duplicate. Giữ nguyên kiểm tra trùng ID trong Dataset; đừng bỏ
validator chỉ để che lỗi writer. Thêm test mất file/sai hash/chạy lại nhiều lần
và nạp Dataset sau mỗi lần, kết quả phải giữ đúng một dòng cho mỗi crop.

## 2. [P1] Đánh dấu hoàn tất khi thiếu box, hoặc bỏ cả ảnh vì một box lỗi

Vị trí: [`scripts/crop_dataset.py:194-198`](https://github.com/huyryan220806/Camera-Trap-ML/blob/21dc8fd886d1bc0e60144420c174c3f7e2f889b4/scripts/crop_dataset.py#L194),
liên quan `check_completed()` và `existing_fatal`.

`check_completed()` chỉ xét những dòng đã có, không so với danh sách box nguồn.
Nếu bị ngắt sau khi ghi 1/2 box, crop đầu còn hợp lệ thì ảnh bị skip và box thứ
hai không bao giờ được phục hồi. Fixture tái hiện: sau resume vẫn **1/2 crop**.

Ngoài ra, mọi error khác `download_failed` được nâng thành lỗi vĩnh viễn của cả
`image_id`. Một box geometry lỗi có thể chặn phục hồi các box hợp lệ khác cùng
ảnh. Fixture 1 box tốt + 1 box quá nhỏ: xóa crop tốt, chạy lại, file vẫn thiếu
vì ảnh bị bỏ qua trước khi kiểm tra cache. `decode_failed` cũng đang bị xem là
vĩnh viễn dù ảnh đầu vào có thể được khôi phục sau đó.

Sửa: theo dõi hoàn thành theo annotation/box và version nguồn, so đủ tập box
kỳ vọng. Lỗi một box chỉ loại box đó có lý do; lỗi ảnh có thể phục hồi phải có
chính sách retry riêng. Thêm test ngắt giữa ảnh đa-box, mixed valid/invalid,
decode lỗi rồi thay bằng ảnh đúng, và chuyển máy chỉ có manifest.

## 3. [P1] Tự đổi v1 sang v2 và trộn kết quả trong cùng manifest

Vị trí: [`scripts/crop_dataset.py:39-42`](https://github.com/huyryan220806/Camera-Trap-ML/blob/21dc8fd886d1bc0e60144420c174c3f7e2f889b4/scripts/crop_dataset.py#L39).

Nguồn tự chọn theo file hiện có, chưa lưu hash/target list bất biến. Nhánh TV3
chưa chứa `data/processed/v2`; fresh checkout vẫn dùng v1. Khi tích hợp TV1,
cùng lệnh sẽ chuyển sang v2 nhưng vẫn giữ và append vào manifest crop cũ.

Fixture: v1 chọn `a` với `--limit 1`; sau khi thêm v2 chỉ gồm `b`, chạy lại cùng
lệnh sinh manifest chứa **`a,b`**, trong đó `a` không thuộc nguồn v2 đang chọn.
Việc đưa limit lên trước lọc cache đã sửa lỗi cũ khi nguồn không đổi, nhưng chưa
giải quyết thay đổi nguồn hoặc membership của artifact cũ.

Sửa: nhận `--manifest`/version rõ ràng, lưu SHA-256 nguồn/class map/config và
target ID khi khởi tạo run. Resume phải từ chối sai fingerprint; dùng output/run
mới khi chuyển v1 sang v2. Không tự fallback sang toàn bộ v1 khi yêu cầu v2.

## 4. [P2] Đọc ảnh v2 nhưng không kiểm tra hash nguồn

Vị trí: [`scripts/crop_dataset.py:69-86`](https://github.com/huyryan220806/Camera-Trap-ML/blob/21dc8fd886d1bc0e60144420c174c3f7e2f889b4/scripts/crop_dataset.py#L69).

Pipeline đọc `quality.local_path` hoặc tải URL, nhưng không đối chiếu
`quality.sha256` trước crop. Fixture đổi ảnh đỏ thành ảnh xanh cùng kích thước,
vẫn giữ hash cũ trong metadata: code tạo **1 crop, không báo lỗi**, dù hash ảnh
nguồn không khớp. Hash crop đầu ra không chứng minh ảnh nguồn đúng bản TV1.

Sửa: xác minh SHA-256 sau khi đọc/tải, đối chiếu kích thước với metadata, từ chối
hoặc log lỗi rõ ràng trước crop. Kiểm tra cả nhánh local lẫn HTTP; không đổi
hash nguồn để hợp thức hóa file mới. Thêm test ảnh vẫn decode được nhưng sai hash.

## 5. [P2] JSONL bị cắt khi gián đoạn không được phục hồi

Vị trí: [`scripts/crop_dataset.py:166-169`](https://github.com/huyryan220806/Camera-Trap-ML/blob/21dc8fd886d1bc0e60144420c174c3f7e2f889b4/scripts/crop_dataset.py#L166)
và writer append tại dòng 214.

Parser bỏ qua dòng JSON lỗi nhưng không sửa/loại phần đuôi bị cắt. Writer sau đó
ghi nối vào chính phần JSON dở. Fixture bắt đầu bằng `{"image_id":` không có
newline: runner báo hoàn tất, nhưng manifest vẫn gây `JSONDecodeError` khi đọc.

Sửa: journal/atomic rewrite hoặc phục hồi phần đuôi với bản sao lưu trước khi
ghi tiếp. Không bỏ qua lỗi JSON ở giữa file một cách im lặng. Thêm test ngắt
ở giữa một dòng rồi resume, file sau phục hồi phải parse được toàn bộ.

## Những điểm đã cải thiện

- `download_failed` không còn bị skip vĩnh viễn; probe xác nhận có xử lý lại.
- Cùng nguồn và limit, chạy lại không tăng target: probe `--limit 1` ổn định.
- Dataset từ chối sai split, sai mapping và duplicate ID; không âm thầm bỏ file
  thiếu. Probe sai split/mapping đều bị từ chối.
- `preflight_hash_check=True` từ chối crop sai hash. Cờ mặc định vẫn là False;
  quy trình nghiệm thu cần bật cờ hoặc có preflight chất lượng tương đương.
- 52/52 unittest đạt. Test mới duy nhất chỉ gọi `check_completed()` với file
  không tồn tại, chưa thử chuỗi writer-repair-loader hoặc hash mismatch thực.

## Artifact hiện tại và giới hạn

Manifest/error log `data/crops` không thay đổi so với `a63d9b3`:
4.479 crop train/3.999 ảnh cha và 2.416 crop val/1.997 ảnh cha. Mapping, annotation,
split khớp v1; không trùng `crop_id` hay ID train/val trong bản đã commit.
Chỉ 595 ảnh train và 261 ảnh val có crop thuộc pilot v2. Chưa có crop manifest
v2 mới hoặc báo cáo đối chiếu v2 để bàn giao. Cần tạo run riêng sau khi sửa code,
không xóa dấu vết thí nghiệm v1 cũ.

Các lỗi trên được tái hiện bằng ảnh tổng hợp tạm, chạy runner/decoder/writer/
Dataset thật; chỉ chặn mạng và đổi ROOT/manifest dir sang thư mục tạm. Không
tải lại dữ liệu, không sửa artifact thật và không chạy training B1/B2.

## Cách kiểm tra và nộp lại

[Script tái hiện](review_w2_round2/reproduce_tv3.py),
[kết quả probe](review_w2_round2/tv3_reproduction.json),
[audit artifact](review_w2_round2/artifact_audit.json).

Từ workspace chứa báo cáo, với dependencies TV3, thay đường dẫn checkout:

```powershell
python reports/review_w2_round2/reproduce_tv3.py --repo C:/path/to/TV3-checkout --output outputs/tv3-round2.json
```

Đây là probe mô tả commit đang review, không phải bộ test nghiệm thu PASS/FAIL.
Bản sửa có thể từ chối fixture sớm và kết thúc bằng exception; hãy bổ sung
regression tests có assertion cho hành vi đúng, không sửa fixture để né lỗi.

- [ ] Sửa writer repair và completion theo từng box (mục 1, 2).
- [ ] Chốt version/hash/target, không tự chuyển nguồn hoặc trộn run (mục 3).
- [ ] Kiểm tra ảnh nguồn và phục hồi JSONL sau gián đoạn (mục 4, 5).
- [ ] Chạy test resume end-to-end, rồi xuất crop run v2 mới kèm báo cáo số mẫu.
- [ ] Push `feat/crop-classifier`, gửi commit mới và log test để review lại.
