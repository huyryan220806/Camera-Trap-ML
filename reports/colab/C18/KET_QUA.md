# Khoảng cách giữa train và validation

## Checkpoint và toàn bộ quỹ đạo

Seed 43 là lượt chính. Mỗi dòng ghi số epoch đồng thời đạt chênh CE ≤ 0,10, chênh accuracy và macro-F1 ≤ 1 điểm phần trăm. Epoch 0 được lưu riêng. Các quyết định của C18 dùng năm fold chia theo địa điểm trong train, trước khi chấm validation. Khi suy luận, train và validation qua đúng cùng mô hình.

| Lượt chạy | Epoch chọn | CE val | Acc val | Macro-F1 val | Chênh CE / acc / F1 tại checkpoint | Epoch đạt cả ba | Đạt trong 5 cuối |
|---|---:|---:|---:|---:|---:|---:|---:|
| C16 | 8 | 0,3369 | 90,17% | 90,06% | 0,0851 / 2,50 / 2,64 | 0/10 | 0/5 |
| C16+ | 4 | 0,3614 | 90,17% | 90,05% | 0,0751 / 2,38 / 2,52 | 0/6 | 0/5 |
| C18 / 43 | 40 | 0,3265 | 89,50% | 89,40% | 0,0949 / 2,78 / 2,96 | 0/40 | 0/5 |
| C18 / 44 | 40 | 0,3266 | 89,67% | 89,56% | 0,0950 / 2,56 / 2,75 | 0/40 | 0/5 |
| C18 / 45 | 40 | 0,3264 | 89,50% | 89,40% | 0,0952 / 2,78 / 2,96 | 0/40 | 0/5 |
| C18 + phương án SigLIP / 43 | 40 | 0,3265 | 89,50% | 89,40% | 0,0949 / 2,78 / 2,96 | 0/40 | 0/5 |
| C18 + phương án SigLIP / 44 | 40 | 0,3266 | 89,67% | 89,56% | 0,0950 / 2,56 / 2,75 | 0/40 | 0/5 |
| C18 + phương án SigLIP / 45 | 40 | 0,3264 | 89,50% | 89,40% | 0,0952 / 2,78 / 2,96 | 0/40 | 0/5 |
| Kết hợp ít tham số / 43 | 23 | 0,3830 | 89,17% | 89,05% | 0,1172 / 1,91 / 2,12 | 0/40 | 0/5 |
| Kết hợp ít tham số / 44 | 34 | 0,3832 | 89,17% | 89,05% | 0,1177 / 1,95 / 2,17 | 0/40 | 0/5 |
| Kết hợp ít tham số / 45 | 40 | 0,3833 | 89,17% | 89,05% | 0,1178 / 1,95 / 2,17 | 0/40 | 0/5 |

![Các giá trị đo và khoảng cách theo epoch](train_validation.png)

## Các ngưỡng ở seed 43

Cấu hình cuối chọn trên train dùng các đặc trưng dino, visual, cls, patch, cùng điểm loài DINOv3 và BioCLIP. Khoảng cách lớn nhất trong 40 lần cập nhật, theo thứ tự CE / accuracy / macro-F1, là 0,1006 / 2,80 / 2,99. Các cực đại lần lượt ở epoch 21, 35, 35. Trong 5 epoch cuối, các giá trị lớn nhất là 0,0949 / 2,80 / 2,99.

Xét riêng từng ngưỡng có 34/40 epoch đạt chênh CE ≤ 0,10, 0/40 đạt chênh accuracy ≤ 1 điểm và 0/40 đạt chênh macro-F1 ≤ 1 điểm. Ở epoch 0, ba khoảng cách là 0,0676 / 2,37 / 2,52.

| Tập tại checkpoint | Số ảnh | CE | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Train | 4402 | 0,2316 | 92,28% | 92,36% |
| Validation | 600 | 0,3265 | 89,50% | 89,40% |

Trên cùng 600 ảnh so với C16, mô hình sửa đúng 4 ảnh và sai thêm 8 ảnh. Bootstrap ghép cặp theo 102 camera cho khoảng 95% của chênh accuracy [-2,05, 0,54] điểm và chênh loss [-0,0327, 0,0139]. Các lần thử trước đã dùng bộ validation này. 4.322 ảnh train của C16 là tập con của 4.402 ảnh ở C16+ và C18.

## Bộ kết hợp ít tham số

![Quỹ đạo của bộ kết hợp ít tham số](train_validation_fusion.png)

Seed 43 dùng tỷ trọng SigLIP 0,00 và tỷ trọng BioCLIP trong phần còn lại 0,15. Tại epoch 23, train có CE / accuracy / macro-F1 bằng 0,2657 / 91,07 / 91,17, validation có 0,3830 / 89,17 / 89,05. Chênh lệch lớn nhất trong 40 epoch là 0,1178 / 1,95 / 2,17 và trong năm epoch cuối là 0,1178 / 1,95 / 2,17.

Số epoch đạt từng ngưỡng theo thứ tự chênh CE ≤ 0,10 / accuracy ≤ 1 điểm / macro-F1 ≤ 1 điểm là [0, 0, 0] trên 40. Có 0/40 epoch đạt đồng thời. Ở epoch 0 các chênh lệch bằng 0,1093 / 1,88 / 2,09.

[Số liệu train, validation và ba khoảng cách của từng epoch](tung_epoch.csv) · [Thiết kế thử nghiệm](PROTOCOL.md)

Các lượt chính chưa đồng thời đạt cả ba ngưỡng ở mọi epoch và giữ hiệu năng validation của C16. Tiếp tục dùng C16 làm mốc so sánh.
