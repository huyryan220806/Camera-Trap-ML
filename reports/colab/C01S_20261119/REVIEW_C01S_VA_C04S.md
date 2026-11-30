# C01S: kiểm tra kết quả và chuẩn bị dropout 0,3 — 19/11/2026

**Kết luận:** C01S gần như không cải thiện validation so với C01. Việc sửa lịch learning rate đã khắc phục lỗi LR về 0 sớm, nhưng không giải quyết khoảng cách train–validation. Đã chuẩn bị C04S để thử riêng head dropout **0,3** theo yêu cầu người dùng.

## Kết quả đã kiểm tra

| Chỉ số tại best checkpoint | C01 | C01S |
|---|---:|---:|
| Best epoch | 15 | 13 |
| Epoch hoàn tất | 20 | 18 |
| Train eval accuracy | 94,0886% | 94,0415% |
| Validation accuracy | 86,5000% | 86,5000% |
| Validation macro-F1 | 86,3993% | 86,4116% |
| Validation CE | 0,422109 | 0,420215 |
| Đúng / tổng ảnh validation | 519 / 600 | 519 / 600 |

Macro-F1 chỉ tăng **0,01235 điểm phần trăm**; chưa có cải thiện thực tế đáng kể. Ba ảnh đổi dự đoán: sửa đúng một lỗi, phát sinh một lỗi mới, một ảnh vẫn sai nhưng đổi lớp dự đoán. C01S dừng sớm ở epoch18 sau 5 epoch không vượt macro-F1 tốt nhất tại epoch13.

Tại epoch13: train CE **0,225131**, validation CE **0,420215**; train macro-F1 **94,1165%**, validation macro-F1 **86,4116%**. Gap accuracy **7,5415 điểm %**.

Validation CE có giảm: epoch1 **0,482277** → epoch13 **0,420215**, khoảng **12,9%**. Sau đó CE dao động quanh 0,42 trong khi train CE tiếp tục giảm đến **0,213024** ở epoch18. Điều này phù hợp với việc mô hình học thêm vào train nhưng cải thiện ít trên địa điểm validation; chưa chứng minh dropout là nguyên nhân duy nhất.

Đã xác nhận:

- SHA ZIP khớp file `.sha256`; CRC và đường dẫn thành viên ZIP hợp lệ.
- Trainer SHA đúng bản sửa `a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6`.
- Dataset/class map/vendor/R0 hash, config và preflight khớp; checkpoint nạp an toàn với `weights_only=True`.
- Chỉ tensor thuộc hai block cuối, norm cuối và head thay đổi; tensor đóng băng giữ nguyên, không thấy NaN/Inf.
- Tính lại metric, confusion matrix, ID và dự đoán từ logits: khớp. Checkpoint đúng epoch13.
- Receipt replay Colab **PASS**, sai khác logit **0**. Kiểm toán tại máy này không phải một lần forward lại toàn bộ checkpoint.
- Không có epoch đã chạy với LR bằng0; epoch18 còn LR backbone khoảng6,0263e-7.
- Không đánh giá Test. `completion.json` còn replay=PENDING là trạng thái trước bước replay; receipt riêng ghi PASS.

## Vì sao hình không giống mẫu tham khảo?

1. **Điểm xuất phát khác.** Code nạp backbone DINOv3 đã tiền huấn luyện và head R0 đã huấn luyện cho tám lớp. Không khởi tạo ngẫu nhiên toàn bộ mô hình hoặc head. Ngay epoch1, train accuracy đã87,99% và validation84,00%; không có lý do bắt buộc đường học phải bắt đầu thấp như hình mẫu.
2. **Cách đo train được giữ nhất quán.** Cuối mỗi epoch, code đo cả train và validation bằng `model.eval()`, không flip và không dropout, cùng phép tổng hợp crop ở cấp ảnh. Vì vậy đường train phản ánh kết quả trên các ảnh đã học, không phải accuracy đo trong lúc đang bật dropout.
3. **Dropout0,3 không tự hạ đường train eval xuống30%.** Dropout hoạt động khi train; khi eval nó không bỏ phần tử. `train_loss_online` có dropout/flip và trọng số thay đổi trong epoch, nên có thể cao hơn train eval loss. [Định nghĩa PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html).
4. **Train/validation khác địa điểm.** Bối cảnh camera và điều kiện ảnh có thể góp phần vào gap. Làm hai đường sát nhau bằng cách trộn lại địa điểm sẽ làm sai thiết kế đánh giá đã khóa.
5. **Ảnh mẫu chưa cho biết dataset, cách split hoặc loại F1.** Không thể dùng riêng hình dáng đường cong để xác nhận mô hình nào tốt hơn. Hai đường sát nhau có thể là kết quả tốt, cũng có thể cùng thấp do underfitting.

Mục tiêu của C04S là macro-F1/accuracy validation tốt hơn hoặc ổn định hơn, kèm CE và recall lớp yếu hợp lý. Chỉ giảm train accuracy hoặc làm biểu đồ đẹp hơn chưa phải cải tiến.

## C04S đã chuẩn bị

Run ID: **COLAB_C04S_dropout03_seed43**. Notebook: `notebooks/CameraTrapML_Colab_C04S_Dropout03.ipynb`.

| Tham số | Giá trị |
|---|---|
| Head dropout | **0,3**, đặt trên CLS feature384 chiều trước Linear384→8 |
| Trainable blocks | 2 block cuối + norm cuối + head |
| Khởi tạo | R0 giống C01S; không tiếp tục từ best C01S |
| LR backbone / head | 1e-5 / 1e-4 |
| Weight decay / label smoothing | 0,01 / 0 |
| Parent batch / crop microbatch | 16 / 8 |
| Epoch tối đa / warmup / patience | 20 / 2 / 5 |
| Seed / precision | 43 / FP32 |
| Dữ liệu | 4.246 ảnh train, 600 ảnh validation, giữ nguyên split |

So với C01S chỉ đổi `run_id` và `head_dropout`. Giữ nguyên source trainer, scheduler, batch, augmentation, optimizer, dữ liệu và tiêu chí chọn best. Không tăng microbatch trong lượt này dù đã bàn về hiệu suất GPU ở lượt trao đổi trước, để đo riêng tác động của dropout.

Không cần chạy lại C01S. Nếu C04S làm validation kém đi thì không chọn chỉ vì gap nhỏ; dropout0,3 có thể quá mạnh. Preset C03S dropout0,1 vẫn có để thử sau nếu cần. Không có cam kết đạt88% từ việc tăng dropout.

## Biểu đồ và cách chạy

Notebook thêm hình ba ô **Loss / Accuracy / Macro-F1**, lấy đúng log từng epoch. Có bản trục Y phóng to và bản đầy đủ từ0, ghi rõ nhãn; không làm mượt hay sửa số liệu. Việc vẽ chạy sau train, không thay hash trainer. Các hình riêng cũ vẫn giữ.

Bản vẽ lại từ **C01S thật**, không phải kết quả C04S:

![C01S: biểu đồ ba ô từ log thật](plots/training_history.png)

1. Upload notebook C04S lên Colab, chọn GPU L4 như trước.
2. Giữ nguyên ZIP ảnh và `.zip.sha256` cũ ở Drive/CameraTrapML_Colab; không cần upload lại3,60GB.
3. Chạy từ trên xuống; mặc định `EXPERIMENT='C04S'`, `RESUME=False` đã đặt sẵn.
4. Sau train, chạy ô biểu đồ, Replay rồi Export. ZIP kết quả chứa cả hình ba ô.
5. Nếu bị ngắt: cùng notebook/config/run ID, chạy lại các ô chuẩn bị và đặt `RESUME=True`. Không đổi thông số giữa run; epoch dở sẽ chạy lại từ checkpoint đã hoàn tất.

QA: cú pháp10 ô code, trainer và plotter nhúng đúng SHA, config đúng preset, command trỏ mã mới đã kiểm và kit cũ. Đã chạy **smoke DINOv3 thật trên CPU, 2 ảnh train/4 crop**, dropout0,3: gradient, cập nhật head, đóng băng và reload checkpoint PASS. Đây là kiểm tra kỹ thuật, **chưa full train C04S hoặc có kết quả mới trên Colab**.

File kiểm toán: `audit.json`, `C04S_QA.json`; đủ81 ảnh sai: `validation_errors.csv`. Đã lưu progress để tiếp tục sau gián đoạn.
