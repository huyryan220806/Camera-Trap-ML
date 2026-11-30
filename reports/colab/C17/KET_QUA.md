# C17 · Kiểm tra việc dừng ở epoch 6

C16+ đổi từ 541 xuống 540 rồi 539 ảnh đúng ở epoch 4, 5 và 6. Quy tắc cũ so mỗi epoch với đỉnh validation đã thấy. Hai lần liên tiếp hụt ít nhất một ảnh ở accuracy hoặc 0,10 điểm phần trăm ở macro-F1 đủ để dừng sau epoch 5. Cả hai điều kiện phân loại đều kích hoạt ở epoch 6. Loss vẫn giảm. Checkpoint cũ lấy epoch 4 vì có loss thấp nhất trong số các epoch đạt sàn accuracy và macro-F1.

HR-Attrition bắt đầu đếm patience từ epoch 24, chờ 10 epoch, mức cải thiện loss tối thiểu 0,0001, tối đa 40 epoch. Nhóm đo lại train gốc và validation bằng mô hình EMA ở chế độ đánh giá. Mô hình HR chọn epoch 39, dự đoán đúng 5/36 ca nghỉ việc ở test theo ma trận nhầm lẫn đã công bố. Với ảnh bẫy, mỗi epoch ở đây cập nhật trọng số kết hợp những bộ phân loại đã học. Giữ cách đo trên train gốc và áp dụng quy tắc theo loss của HR cho thí nghiệm đối chứng. [Notebook HR-Attrition](https://github.com/huyryan220806/HR-Attrition/blob/f7eaffd186b6db323bd6b4182768db89e1ad3afb/HRAttrition.ipynb) · [Kết quả HR](https://github.com/huyryan220806/HR-Attrition/blob/f7eaffd186b6db323bd6b4182768db89e1ad3afb/README.md)

![Đối chứng chỉ thay quy tắc dừng](doi_chung_40_epoch.png)

## Kết quả trên 600 ảnh validation

| Mô hình / seed | Chọn / dừng | CE val | Accuracy val | Macro-F1 val | Đúng | Chênh CE | Chênh acc / F1 (điểm %) | Chênh acc / F1 lớn nhất 5 epoch cuối |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C16 / 43 | 8 / 10 | 0,3369 | 90,17% | 90,06% | 541 | 0,0851 | 2,50 / 2,64 | 2,71 / 2,85 |
| C16+ / 43 | 4 / 6 | 0,3614 | 90,17% | 90,05% | 541 | 0,0751 | 2,38 / 2,52 | 2,67 / 2,84 |
| Đối chứng / 43 | 40 / 40 | 0,3286 | 89,67% | 89,58% | 538 | 0,1018 | 3,45 / 3,58 | 3,45 / 3,58 |
| C17 hai cặp loài / 43 | 40 / 40 | 0,3302 | 89,83% | 89,75% | 539 | 0,1349 | 4,49 / 4,56 | 4,68 / 4,74 |
| Đối chứng / 44 | 40 / 40 | 0,3286 | 90,00% | 89,90% | 540 | 0,1005 | 3,12 / 3,24 | 3,12 / 3,24 |
| C17 hai cặp loài / 44 | 40 / 40 | 0,3246 | 90,17% | 90,04% | 541 | 0,1266 | 4,02 / 4,13 | 4,02 / 4,13 |
| Đối chứng / 45 | 40 / 40 | 0,3276 | 90,17% | 90,06% | 541 | 0,1001 | 2,90 / 3,04 | 2,90 / 3,04 |
| C17 hai cặp loài / 45 | 40 / 40 | 0,3289 | 89,67% | 89,56% | 538 | 0,1315 | 4,47 / 4,56 | 4,47 / 4,56 |

## So với dừng sớm và so với C16 chính

Seed 43, nếu áp lại sàn phân loại cũ sau khi quan sát đủ 40 epoch của đối chứng, epoch tốt nhất theo loss trong số đủ điều kiện vẫn là 4. Ở nhánh hai cặp loài, số ảnh mang lớn bị nhận thành nai sambar là 10 (đối chứng 11); số ảnh cầy vòi mốc bị nhận thành cầy vòi hương là 7 (đối chứng 8).

Đối chứng (seed 43) so với C16 chính sửa đúng 3 ảnh và sai thêm 6 ảnh. Khoảng bootstrap 95% ghép cặp theo 102 camera là [-1,56, 0,46] điểm % cho accuracy và [-0,0192, 0,0036] cho chênh CE. Trên 4.246 ảnh train gốc, các khoảng cách là 0,0985 CE, 3,36 điểm accuracy và 3,47 điểm macro-F1.

C17 hai cặp loài (seed 43) so với C16 chính sửa đúng 9 ảnh và sai thêm 11 ảnh. Khoảng bootstrap 95% ghép cặp theo 102 camera là [-2,02, 1,27] điểm % cho accuracy và [-0,0273, 0,0188] cho chênh CE. Trên 4.246 ảnh train gốc, các khoảng cách là 0,1307 CE, 4,33 điểm accuracy và 4,40 điểm macro-F1.

Giữ C16 làm mốc phát triển và C13-ES cho demo. Chọn checkpoint chỉ theo CE cải thiện validation loss ở seed 43 nhưng làm giảm số ảnh đúng, mở rộng khoảng cách train–validation. Sáu lần chạy dùng cùng bộ validation phát triển, trong đó seed 43 là kết quả chính. Tập test tiếp tục được giữ kín.

Từ thư mục gốc, chạy lại trong môi trường C16 bằng `python scripts/c17_train.py` và `python scripts/report_c17.py`. Checkpoint, lịch sử từng epoch và dự đoán theo ảnh nằm trong `outputs/c17/`. [Thiết kế thử nghiệm](PROTOCOL.md)
