# C24 · Nhận dạng tám loài trong ảnh bẫy camera Trường Sơn

600 ảnh validation, 680 vùng động vật và 102 địa điểm. Mỗi loài có 75 ảnh. Tất cả cấu hình có giám sát dùng cùng 4.721 ảnh train và năm nhóm camera. Các điểm đo khả năng phân loại khi biết vùng con vật. Nhóm đã dùng validation qua nhiều vòng phát triển. Tập test C24 vẫn đóng.

## Đối chứng khi gộp các ảnh cùng chuỗi

| Mô hình | Đúng / 600 | Accuracy (%) | Macro-F1 (%) | CE |
|---|---:|---:|---:|---:|
| C24 | 560 | 93,33 | 93,27 | 0,2499 |
| DINOv2-L/14 | 550 | 91,67 | 91,61 | 0,2798 |
| C23 | 550 | 91,67 | 91,60 | 0,3056 |
| DINOv2 + BioCLIP 2 | 546 | 91,00 | 90,92 | 0,2916 |
| DINOv3-S/16 | 515 | 85,83 | 85,84 | 0,4198 |
| BioCLIP 2.5 Huge | 508 | 84,67 | 84,63 | 0,4620 |
| BioCLIP 2 | 494 | 82,33 | 82,27 | 0,5496 |
| SigLIP 2 B/16 | 433 | 72,17 | 72,24 | 0,7882 |
| BioCLIP 2 zero-shot | 392 | 65,33 | 65,89 | 1,1003 |

## Hiệu ứng của khung hình lân cận

C24 dùng 75% điểm của crop gốc và 25% điểm DINOv2 từ crop chiếu sang khung cùng camera, cùng chuỗi, cách tối đa 10 giây. Có khung bổ sung cho 520/600 ảnh. 80 ảnh còn lại dùng điểm gốc, sau đó tất cả dùng cùng quy tắc gộp ảnh trong chuỗi. Hai dòng ghi “tự đọc ảnh bên cạnh” dùng bộ mã hóa riêng để chấm chính crop lân cận đó. Đối chứng zero-shot chỉ áp dụng cho điểm của crop gốc, kênh điểm lân cận DINOv2 đã học có giám sát.

| Mô hình | Đúng / 600 | Accuracy (%) | Macro-F1 (%) | CE |
|---|---:|---:|---:|---:|
| C24 | 565 | 94,17 | 94,12 | 0,2757 |
| DINOv2 + BioCLIP 2 | 557 | 92,83 | 92,76 | 0,3106 |
| DINOv2-L/14 | 554 | 92,33 | 92,27 | 0,3006 |
| C23 | 552 | 92,00 | 91,96 | 0,3118 |
| DINOv3-S/16 | 541 | 90,17 | 90,17 | 0,3892 |
| BioCLIP 2.5 Huge | 525 | 87,50 | 87,48 | 0,4143 |
| DINOv3-S/16 (tự đọc ảnh bên cạnh) | 521 | 86,83 | 86,83 | 0,4430 |
| BioCLIP 2 | 515 | 85,83 | 85,90 | 0,4849 |
| BioCLIP 2.5 Huge (tự đọc ảnh bên cạnh) | 509 | 84,83 | 84,81 | 0,4729 |
| SigLIP 2 B/16 | 486 | 81,00 | 81,08 | 0,6453 |
| BioCLIP 2 zero-shot | 423 | 70,50 | 71,25 | 0,7765 |

## Tập train và phân tích sai số

| C24 | Đúng train | Đúng val | Chênh accuracy (điểm %) | Chênh macro-F1 (điểm %) | Chênh CE |
|---|---:|---:|---:|---:|---:|
| Từng ảnh | 4720/4721 | 555/600 | 7,48 | 7,55 | 0,2018 |
| Gộp chuỗi | 4720/4721 | 560/600 | 6,65 | 6,72 | 0,1945 |
| Gộp chuỗi và thêm ảnh lân cận | 4720/4721 | 565/600 | 5,81 | 5,87 | 0,1663 |

Validation độc lập với train theo camera và chuỗi. Khoảng 95% dùng 4.000 mẫu bootstrap ghép cặp theo địa điểm, chưa hiệu chỉnh cho nhiều đối chứng. Hai phép so sánh với đối chứng có macro-F1 cao nhất trong mỗi chế độ cho kết quả sau.

- Gộp chuỗi. So với DINOv2-L/14, C24 sửa đúng 13 ảnh và sai thêm 3 ảnh. Macro-F1 tăng 1,66 điểm phần trăm, khoảng 95% từ 0,15 đến 3,11.
- Thêm khung lân cận. So với DINOv2 + BioCLIP 2, C24 sửa đúng 10 ảnh và sai thêm 2 ảnh. Macro-F1 tăng 1,35 điểm phần trăm, khoảng 95% từ -0,19 đến 2,83.

| Loài | C23 gộp chuỗi | C24 gộp chuỗi | C24 thêm khung lân cận |
|---|---:|---:|---:|
| large_antlered_muntjac | 58/75 | 63/75 | 65/75 |
| annamite_striped_rabbit | 71/75 | 72/75 | 72/75 |
| sambar | 63/75 | 63/75 | 64/75 |
| chinese_serow | 72/75 | 73/75 | 73/75 |
| common_palm_civet | 74/75 | 75/75 | 75/75 |
| masked_palm_civet | 67/75 | 67/75 | 69/75 |
| silver_pheasant | 73/75 | 74/75 | 74/75 |
| eurasian_wild_pig | 72/75 | 73/75 | 73/75 |

## Mô hình và cách chạy

Nhánh kernel kết hợp hai độ tương đồng, tính từ đặc trưng DINOv2 và BioCLIP 2.5 Huge, với trọng số bằng nhau. Dự đoán ngoài fold trên train chọn hệ số chính quy 0,03. Phép gộp logarit các điểm của nhánh kernel, DINOv2 tuyến tính, DINOv3-S tuyến tính và BioCLIP 2.5 Huge tuyến tính học được các trọng số lần lượt là 42,9%, 34,4%, 15,3%, 7,3%. C24 dùng 75% điểm của tổ hợp đó và 25% điểm C23. Trong chế độ gộp chuỗi, bỏ nhánh C23 cho kết quả 561/600, macro-F1 93,44%. Bản thử chia nhỏ camera để hạn chế ghi nhớ đạt 522/600, macro-F1 86,92%. [Kết quả chia nhỏ theo camera](camera_bags.json) · [Đối chiếu các thành phần C24](fusion_full.json).

C24 là một tổ hợp cần nhiều bộ mã hóa. Kết quả chỉ xếp hạng các cấu hình đã chạy, trên tám loài và với vùng động vật đã biết. Điểm train được tính bằng đúng quy tắc dự đoán dùng cho validation, trên các ảnh từng dùng để học. Khoảng cách train–validation vẫn vượt mục tiêu 1 điểm phần trăm và 0,10 CE. Việc bổ sung khung lân cận tăng accuracy và macro-F1 nhưng cũng làm CE validation tăng so với chỉ gộp chuỗi.

Từ thư mục gốc dự án, thử một ảnh và box theo pixel. Kết quả là top 3 của từng box và điểm trung bình cho ảnh. Để dùng thêm khung sát thời điểm chụp, truyền đường dẫn bằng tùy chọn `--peer`. Lệnh từng ảnh dưới đây dùng các checkpoint trong workspace và GPU CUDA.

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/predict_c24.py --image data/images/swg_pilot_v2/public/lao/loc_0016/2017/10/image_01427.jpg --box 1939 1466 2488 1902
```

[Số liệu đầy đủ và khoảng theo địa điểm](verified.json) · [Giao thức](GIAO_THUC.md) · [Đối chứng BioCLIP 2.5 Huge](bioclip25.json) · [Đối chứng DINOv3-S](dinov3.json) · [Kiểm tra nguồn ảnh](context_audit.json)
