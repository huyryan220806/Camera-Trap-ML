# C16 trên ảnh bẫy camera Trường Sơn

![Train và validation theo epoch](duong_hoc_C16.png)

| Checkpoint | CE val | Accuracy val | Macro-F1 val | Đúng / 600 | Chênh CE | Chênh accuracy / macro-F1 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| C15 / 43 | 0,3840 | 90,00% | 89,91% | 540 | 0,1076 | 3,96 / 4,06 |
| C15-R / 43 | 0,3632 | 89,50% | 89,38% | 537 | 0,1253 | 3,05 / 3,23 |
| C16_43 | 0,3369 | 90,17% | 90,06% | 541 | 0,0851 | 2,50 / 2,64 |
| C16_no_v2_43 | 0,4749 | 85,50% | 85,53% | 513 | 0,0901 | 2,31 / 2,41 |
| C16_44 | 0,3382 | 89,83% | 89,70% | 539 | 0,0863 | 2,95 / 3,10 |
| C16_45 | 0,3810 | 90,17% | 90,07% | 541 | 0,0664 | 2,36 / 2,48 |

## Địa điểm và loài

C15 sai trên 33/102 địa điểm validation. C16 seed 43 sai trên 31/102 địa điểm. So với C15, C16 sửa đúng 22 ảnh và nhận sai thêm 21 ảnh. Bootstrap ghép cặp 4.000 lần theo địa điểm cho chênh accuracy C16 trừ C15 từ -2,45 đến 2,89 điểm % (khoảng 95%).

| Loài | Ảnh val | Ảnh sai C15 → C16 | CE train C15 | CE val C15 → C16 |
|---|---:|---:|---:|---:|
| large_antlered_muntjac | 75 | 15 → 21 | 0,299 | 0,587 → 0,578 |
| annamite_striped_rabbit | 75 | 2 → 6 | 0,164 | 0,243 → 0,242 |
| sambar | 75 | 14 → 13 | 0,364 | 0,642 → 0,702 |
| chinese_serow | 75 | 2 → 3 | 0,306 | 0,220 → 0,141 |
| common_palm_civet | 75 | 6 → 2 | 0,292 | 0,338 → 0,232 |
| masked_palm_civet | 75 | 14 → 9 | 0,340 | 0,476 → 0,324 |
| silver_pheasant | 75 | 1 → 2 | 0,110 | 0,137 → 0,189 |
| eurasian_wild_pig | 75 | 6 → 3 | 0,297 | 0,428 → 0,288 |

Trên cùng mẫu bootstrap theo địa điểm, khoảng 95% cho chênh cross-entropy C16 trừ C15 là [-0,0819, -0,0142]. Khoảng tương ứng cho macro-F1 là [-2,25, 2,84] điểm phần trăm.

Với C15, khi cân lại train theo tỉ lệ 16 nhóm loài × màu/gần đơn sắc của validation, CE train chuyển từ 0,2765 sang 0,2821. So với validation vẫn còn chênh 0,1020.

Với C16, khi cân lại train theo tỉ lệ 16 nhóm loài × màu/gần đơn sắc của validation, CE train chuyển từ 0,2518 sang 0,2595. So với validation vẫn còn chênh 0,0774.

## Chọn và kiểm tra checkpoint

Dùng 766 ảnh thuộc 102 địa điểm giữ lại trong train để chọn số fold cho mỗi head (2/5) và nhánh kernel (bỏ). Trên cùng validation, đối chứng bỏ DINOv2 đúng 513/600 với CE 0,4749. C16 đầy đủ đúng 541/600 với CE 0,3369.

Seed 43 khôi phục epoch 8 và dừng ở epoch 10. Khoảng cách accuracy / macro-F1 lớn nhất trong 5 epoch cuối là 2,71 / 2,85 điểm %. Trên 4.246 ảnh train cũ cố định, số tương ứng là 2,63 / 2,77 điểm %.

C16 chưa đạt đầy đủ điều kiện định trước để thay C13-ES cho demo.

C16 kế thừa điểm C13 đã sử dụng nhãn train. Việc giữ lại địa điểm ở bước chọn head mới giúp sàng lọc cấu hình. Validation chính thức đã được dùng để chọn checkpoint trong nhiều vòng. Bootstrap mô tả độ bất định trên bộ validation này. Tập test tiếp tục khóa.

Phần thử nghiệm bổ sung 4 loài có bảng chênh lệch và biểu đồ riêng. [Kết quả C16+](C16_PLUS.md)
