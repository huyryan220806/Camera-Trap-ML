# C16+ · Bổ sung chuỗi train

Từ 224 chuỗi SWG chỉ thuộc camera train, giữ 80 ảnh từ 74 địa điểm. Nhãn loài lấy từ SWG ở cấp chuỗi. Mỗi ảnh có một box động vật do MegaDetector đề xuất và qua duyệt hình. Các loài được giữ gồm large_antlered_muntjac (18), sambar (27), masked_palm_civet (16), common_palm_civet (19).

![Train và validation từ log C16+](duong_hoc_C16plus.png)

| Lượt chạy | Chọn / dừng | CE val | Acc val | F1 val | Đúng | Chênh CE | Chênh acc / F1 | Chênh acc / F1 lớn nhất 5 epoch cuối |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C15 / 43 | 16 / 18 | 0,3840 | 90,00% | 89,91% | 540/600 | 0,1076 | 3,96 / 4,06 | 3,96 / 4,06 |
| C16 / 43 | 8 / 10 | 0,3369 | 90,17% | 90,06% | 541/600 | 0,0851 | 2,50 / 2,64 | 2,71 / 2,85 |
| C16+ / 43 | 4 / 6 | 0,3614 | 90,17% | 90,05% | 541/600 | 0,0751 | 2,38 / 2,52 | 2,67 / 2,84 |
| C16+ / 44 | 6 / 7 | 0,3489 | 90,17% | 90,02% | 541/600 | 0,0808 | 2,50 / 2,68 | 2,73 / 2,92 |
| C16+ / 45 | 4 / 6 | 0,3612 | 90,17% | 90,05% | 541/600 | 0,0739 | 2,38 / 2,54 | 2,57 / 2,74 |

## Train và validation tại checkpoint C16+ đã chọn

| Tập | Ảnh | Cross-entropy | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Train mở rộng | 4402 | 0,2863 | 92,55% | 92,57% |
| Train cố định của C15 | 4322 | 0,2873 | 92,53% | 92,53% |
| Validation | 600 | 0,3614 | 90,17% | 90,05% |

Ở seed 43, C16+ sửa đúng 1 ảnh và sai thêm 1 ảnh so với C16. Chênh accuracy có khoảng bootstrap 95% theo địa điểm từ -0,46 đến 0,48 điểm %. Giữ cố định 4.322 ảnh train của C15, các khoảng cách CE, accuracy và macro-F1 của C16+ lần lượt là 0,0741, 2,36 và 2,48 điểm % (hai chỉ số sau).

## Ảnh sai theo loài ở seed 43

| Loài | C15 | C16 | C16+ |
|---|---:|---:|---:|
| large_antlered_muntjac | 15 | 21 | 21 |
| annamite_striped_rabbit | 2 | 6 | 6 |
| sambar | 14 | 13 | 13 |
| chinese_serow | 2 | 3 | 3 |
| common_palm_civet | 6 | 2 | 2 |
| masked_palm_civet | 14 | 9 | 9 |
| silver_pheasant | 1 | 2 | 2 |
| eurasian_wild_pig | 6 | 3 | 3 |

Các ảnh phân loại sai đóng góp 56,3% tổng validation loss. Ba nhầm lẫn thường gặp nhất (loài thật → loài dự đoán) là large_antlered_muntjac → sambar (10 ảnh), masked_palm_civet → common_palm_civet (8 ảnh), large_antlered_muntjac → common_palm_civet (3 ảnh).

Chưa đạt toàn bộ tiêu chí để thay C13-ES trong demo.

Cấu hình head giữ nguyên. Khi thêm ảnh, cách phân các địa điểm train vào fold có thể thay đổi. Hai thử nghiệm chấm cùng 600 ảnh validation trên box SWG đã khóa. Nhãn nguồn ở cấp chuỗi và bước duyệt box có thể còn sai. Không mở tập test.
