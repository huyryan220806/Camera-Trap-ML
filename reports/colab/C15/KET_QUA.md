# Kết quả C15

Mốc phác thảo đọc xấp xỉ từ hình: CE 0,29, accuracy và macro-F1 90,8%. Một ảnh trong validation tương ứng 0,167 điểm phần trăm accuracy. Mỗi điểm trên hình là một phép đo trực tiếp; epoch 0 là bộ phân loại trước cập nhật đầu tiên.

![Đường học C15 và C15-R](duong_hoc_C15.png)

| Run | Khôi phục / dừng | CE val | Đúng | Accuracy val | Macro-F1 val | Chênh CE | Chênh acc / F1 (điểm %) | Chênh acc / F1 lớn nhất 5 epoch cuối |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C13-ES | 14 / 19 | 0,3915 | 537/600 | 89,50% | 89,37% | 0,0845 | 1,62 / 1,77 | — |
| C14B ValStop | 15 / 15 | 0,3742 | 534/600 | 89,00% | 88,95% | 0,0905 | 1,86 / 1,97 | 1,86 / 1,97 |
| C15_43 | 16 / 18 | 0,3840 | 540/600 | 90,00% | 89,91% | 0,1076 | 3,96 / 4,06 | 3,96 / 4,06 |
| C15R_43 | 10 / 13 | 0,3632 | 537/600 | 89,50% | 89,38% | 0,1253 | 3,05 / 3,23 | 3,19 / 3,37 |
| C15_base_43 | 11 / 11 | 0,3883 | 538/600 | 89,67% | 89,54% | 0,1030 | 3,81 / 3,97 | 3,81 / 3,97 |
| C15_44 | 14 / 14 | 0,3854 | 541/600 | 90,17% | 90,07% | 0,1074 | 3,59 / 3,72 | 3,59 / 3,72 |
| C15_45 | 11 / 11 | 0,3869 | 540/600 | 90,00% | 89,93% | 0,1042 | 3,61 / 3,73 | 3,66 / 3,77 |
| C15R_44 | 5 / 5 | 0,3751 | 532/600 | 88,67% | 88,59% | 0,1257 | 3,35 / 3,47 | 3,35 / 3,47 |
| C15R_45 | 6 / 6 | 0,3738 | 529/600 | 88,17% | 88,09% | 0,1255 | 3,71 / 3,85 | 3,71 / 3,85 |

## Đọc kết quả

Các gap là trị tuyệt đối. C13, C14B và C15_base chấm train trên 4.246 ảnh. Các run mở rộng chấm toàn bộ 4.322 ảnh. Cả bảy run dùng cùng 600 ảnh từ 102 địa điểm validation. File audit lưu cả các chênh lệch khi giữ cố định 4.246 ảnh train cũ.

* C15_43: so với C13 sửa đúng 18 ảnh và sai thêm 15 ảnh. Trên train cũ cố định, chênh accuracy / F1 là 3,88 / 3,98 điểm %. Khoảng bootstrap ghép cặp 95% theo địa điểm cho chênh accuracy so với C13 là [-1,36; 2,40] điểm %. So với nét xanh, validation còn cách mốc loss khoảng 0,0940, accuracy 0,80 và macro-F1 0,89 điểm %.
* C15R_43: so với C13 sửa đúng 13 ảnh và sai thêm 13 ảnh. Trên train cũ cố định, chênh accuracy / F1 là 2,94 / 3,12 điểm %. Khoảng bootstrap ghép cặp 95% theo địa điểm cho chênh accuracy so với C13 là [-1,60; 1,63] điểm %. So với nét xanh, validation còn cách mốc loss khoảng 0,0732, accuracy 1,30 và macro-F1 1,42 điểm %.

### Ảnh validation nhận nhầm theo loài

| Nhãn loài SWG | Số ảnh | C13-ES sai | C15 sai | C15-R sai |
|---|---:|---:|---:|---:|
| large_antlered_muntjac | 75 | 19 | 15 | 20 |
| annamite_striped_rabbit | 75 | 5 | 2 | 3 |
| sambar | 75 | 13 | 14 | 13 |
| chinese_serow | 75 | 2 | 2 | 2 |
| common_palm_civet | 75 | 2 | 6 | 4 |
| masked_palm_civet | 75 | 15 | 14 | 13 |
| silver_pheasant | 75 | 2 | 1 | 1 |
| eurasian_wild_pig | 75 | 5 | 6 | 7 |

## Dữ liệu và quyết định

Từ 142 ứng viên train: cách ly 17 ảnh do bộ lọc trùng/gần trùng, 49 ảnh bị loại sau duyệt khả năng nhìn rõ trong box, giữ 76 ảnh từ 76 chuỗi và 61 địa điểm (83 crop). Bộ bổ sung gồm 26 ảnh nai sambar, 21 mang lớn, 18 lợn rừng và 11 cầy vòi hương. Không có ảnh cầy vòi mốc mới. Cùng phương pháp ở seed 43 trên train cũ đúng 538 ảnh, trên train mở rộng đúng 540 ảnh.

Giữ C13-ES trong demo. Các thử nghiệm C15 chưa đồng thời đạt sàn validation và khoảng cách theo yêu cầu.

Validation được theo dõi để dừng và chọn checkpoint, và đã được dùng ở các vòng trước. Ba seed vẫn dùng cùng bộ ảnh. Ước lượng bootstrap ở đây mô tả độ bất định trên các địa điểm validation sau chọn mô hình. Tập test khóa trong toàn bộ thử nghiệm.
