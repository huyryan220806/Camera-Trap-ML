# Đánh đổi giữa khoảng cách và chất lượng nhận dạng

Cùng 4.402 ảnh train và 600 ảnh validation. Mỗi tỷ trọng có checkpoint chọn bằng các fold train. Chỉ tiêu xét trên cả 40 lần cập nhật gồm chênh CE ≤ 0,10 và hai chênh lệch điểm phân loại ≤ 1 điểm phần trăm. Lưới ban đầu có 11 tỷ trọng. Sau khi 90% đạt 38/40 epoch, thử thêm sáu tỷ trọng lân cận. Tỷ trọng cuối được chọn trên validation phát triển.

| Tỷ trọng tên loài | Epoch | CE val | Accuracy val | Macro-F1 val | Chênh CE / acc / F1 tại checkpoint | Cả ba ngưỡng |
|---:|---:|---:|---:|---:|---:|---:|
| 0,0% | 40 | 0,3383 | 90,00% | 89,89% | 0,1033 / 2,64 / 2,80 | 0/40 |
| 10,0% | 40 | 0,3516 | 89,83% | 89,70% | 0,1065 / 2,76 / 2,96 | 0/40 |
| 20,0% | 40 | 0,3677 | 89,83% | 89,70% | 0,1079 / 2,65 / 2,85 | 0/40 |
| 30,0% | 40 | 0,3882 | 89,67% | 89,56% | 0,1083 / 2,59 / 2,76 | 0/40 |
| 40,0% | 40 | 0,4148 | 89,00% | 88,98% | 0,1032 / 2,80 / 2,93 | 0/40 |
| 50,0% | 40 | 0,4542 | 88,00% | 87,96% | 0,0958 / 2,71 / 2,86 | 0/40 |
| 60,0% | 40 | 0,5106 | 86,00% | 86,03% | 0,0876 / 2,03 / 2,14 | 0/40 |
| 70,0% | 40 | 0,5897 | 82,00% | 82,04% | 0,0778 / 2,19 / 2,39 | 0/40 |
| 80,0% | 40 | 0,6965 | 76,33% | 76,46% | 0,0582 / 1,65 / 1,71 | 1/40 |
| 82,5% | 40 | 0,7273 | 74,17% | 74,42% | 0,0517 / 1,94 / 1,84 | 0/40 |
| 85,0% | 40 | 0,7598 | 72,67% | 73,04% | 0,0451 / 1,78 / 1,53 | 3/40 |
| 87,5% | 40 | 0,7940 | 71,17% | 71,62% | 0,0383 / 1,12 / 0,81 | 17/40 |
| 90,0% | 40 | 0,8302 | 70,33% | 70,79% | 0,0313 / 0,29 / 0,02 | 38/40 |
| 92,5% | 40 | 0,8687 | 69,17% | 69,72% | 0,0242 / 0,18 / 0,65 | 15/40 |
| 95,0% | 40 | 0,9103 | 68,67% | 69,20% | 0,0168 / 1,45 / 1,95 | 0/40 |
| 97,5% | 40 | 0,9566 | 67,50% | 68,12% | 0,0089 / 1,73 / 2,37 | 0/40 |
| 100,0% | 40 | 1,0137 | 65,50% | 66,18% | 0,0006 / 1,42 / 2,17 | 0/40 |

Không có tỷ trọng nào đạt đồng thời ba ngưỡng tại cả 40 lần cập nhật.

Tỷ trọng có nhiều epoch đạt nhất là 90,0%, đạt 38/40. Các epoch còn vượt ngưỡng là 1, 2. Ở tỷ trọng này, chỉ số cao nhất của chênh CE / accuracy / macro-F1 lần lượt là 0,0313 / 0,97 / 1,52. Tại checkpoint, mô hình đúng 422/600 ảnh. C16 đúng 541/600. So sánh này dùng lại validation để tìm tỷ trọng.

![Cấu hình có nhiều epoch đạt nhất](frontier_train_validation.png)

[Số đo tại từng epoch](frontier_epoch.csv) · [Giao thức chọn](PROTOCOL.md)
