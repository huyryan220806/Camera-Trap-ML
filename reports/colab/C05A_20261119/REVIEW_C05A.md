# C05A: cải thiện rất nhỏ, chưa giải quyết nhóm lỗi lặp lại

Ngày kiểm tra: 19/11/2026. Nguồn: ZIP kết quả người dùng gửi; không train thêm, không sửa biểu đồ hoặc dữ liệu.

## 1. Kết luận

**C05A chưa tạo được cải thiện đáng kể so với C01S.** Trên cùng 600 ảnh validation, C05A chỉ sửa thêm **1 ảnh**; 599 dự đoán còn lại giống hệt C01S. Không đủ căn cứ từ một seed để khẳng định công thức augmentation mới tốt hơn ổn định.

Mô hình có học: so với R0 trước fine-tuning, accuracy tăng từ 84,50% lên 86,67%, đúng thêm 13 ảnh. Tuy nhiên, phần cải thiện này gần như đã có ở C01S. Thay đổi màu/sáng và grayscale của C05A chưa khắc phục nhóm lỗi dai dẳng.

| Mô hình/checkpoint | Train accuracy (eval) | Val accuracy | Val macro-F1 | Val CE | Đúng / 600 |
|---|---:|---:|---:|---:|---:|
| R0, epoch 0 của C05A | 87,14% | 84,50% | 84,44% | 0,498329 | 507 |
| C01S, epoch 13 | 94,04% | 86,50% | 86,41% | 0,420215 | 519 |
| C04S, dropout 0,3, epoch 15 | 92,65% | 86,17% | 86,09% | 0,417804 | 517 |
| C05A, augmentation, epoch 12 | 93,26% | **86,67%** | **86,57%** | 0,420679 | **520** |

C05A so với C01S: accuracy +0,1667 điểm phần trăm; macro-F1 +0,1580 điểm phần trăm; CE tăng 0,000463. Checkpoint được chọn bằng macro-F1, vì vậy không nhất thiết có CE nhỏ nhất. Mỗi ảnh validation tương ứng khoảng 0,167 điểm phần trăm accuracy; 88% tương ứng 528/600, còn cách C05A 8 ảnh đúng ròng. Đây không phải cam kết đạt 88% ở lượt sau.

## 2. Biểu đồ thực sự cho biết điều gì?

- Epoch 0 → 12: train CE 0,43399 → 0,23970; val CE 0,49833 → 0,42068 (giảm khoảng 15,58%).
- Epoch 12 → 17: train CE tiếp tục xuống 0,22416; val CE gần như đứng yên, kết thúc 0,42099. Val accuracy kết thúc 86,50%, macro-F1 86,41%.
- Chênh accuracy train–val tăng từ 2,64 điểm phần trăm ở R0 lên 6,60 ở checkpoint C05A. Đây là dấu hiệu phần fit thêm vào train không chuyển hết thành khả năng tổng quát hóa; phù hợp với overfitting ở giai đoạn sau. Không chứng minh được toàn bộ khoảng cách chỉ do overfitting.
- Best macro-F1 ở epoch 12; CE thấp nhất ở epoch 13 (0,41975). Early stopping hoạt động và dừng ở epoch 17, sau 5 epoch không vượt macro-F1 tốt nhất.

**Validation đã chững; không phải cứ hai đường cách nhau là optimizer chưa hội tụ.** Train và validation là hai tập khác nhau, tách địa điểm; hai đường không bắt buộc trùng nhau. Mục tiêu là cải thiện dự đoán trên dữ liệu ngoài train, không phải hạ train accuracy cho biểu đồ đẹp.

Đường train là đo lại toàn bộ train ở chế độ `eval`, tắt dropout và augmentation, cùng cách tính với validation. `train_loss_online` của epoch 12 là 0,26670, khác train CE (eval) 0,23970; không được trộn hai định nghĩa để làm khoảng cách trông nhỏ hơn.

Biểu đồ gốc, được xuất từ lượt chạy thực tế:

`outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43/plots/training_history.png`

## 3. Nhóm lỗi chưa được giải quyết

**78 ảnh bị phân loại sai ở cả C01S, C04S và C05A**, chiếm 78/80 lỗi của C05A. Các ảnh này không nhất thiết bị dự đoán cùng một nhãn sai giữa ba mô hình.

| Nhãn lớp | Đúng C01S / 75 | Đúng C05A / 75 | F1 C05A |
|---|---:|---:|---:|
| large_antlered_muntjac | 54 | 54 | 78,83% |
| annamite_striped_rabbit | 72 | 72 | 94,74% |
| sambar | 63 | 63 | 82,89% |
| chinese_serow | 69 | 69 | 92,00% |
| common_palm_civet | 65 | 66 | 87,42% |
| masked_palm_civet | 57 | 57 | 78,08% |
| silver_pheasant | 72 | 72 | 95,36% |
| eurasian_wild_pig | 67 | 67 | 83,23% |

Nhầm lẫn nổi bật của C05A: large_antlered_muntjac → sambar 10 ảnh; masked_palm_civet → common_palm_civet 8 ảnh; chiều ngược lại 7 ảnh. Augmentation C05A không làm tăng số ảnh đúng của hai lớp yếu nhất trong bảng.

Nhóm ảnh mà tất cả crop gần đơn sắc: sai 60/323 (18,58%); nhóm có crop màu: sai 20/277 (7,22%). So C01S, nhóm gần đơn sắc vẫn sai đúng 60 ảnh, số lỗi nhóm có màu giảm từ 21 xuống 20. Đây là proxy tính từ pixel, **không phải nhãn ban đêm/hồng ngoại đã xác minh**. Thành phần lớp và địa điểm khác nhau nên chưa thể quy nguyên nhân cho màu ảnh.

Ảnh sửa được duy nhất so C01S: `c89809d0-8c29-11eb-a74e-000d3a74c7de`, nhãn `common_palm_civet`, C01S dự đoán `eurasian_wild_pig`.

Kiểm tra ảnh ở lượt trước đã thấy một số crop mờ, cháy sáng, hoặc con vật bị cắt một phần. Đây là lý do cần xem chất lượng và độ đại diện dữ liệu; chưa đủ để kết luận nhãn sai hoặc 80 ảnh hiện tại đều không thể nhận dạng.

## 4. Có lỗi chạy hoặc data leakage không?

Audit C05A **PASS**:

- SHA-256 ZIP trùng sidecar; ZIP CRC hợp lệ; source trainer trùng bản đã kiểm thử.
- Config đúng C05A: photometric augmentation, dropout 0, train 2 block cuối; không phải C04S chạy lại với tên mới.
- Hash dataset, class map, R0 và vendor trùng kit khóa; tensor đóng băng không đổi; 30 tensor được cập nhật thuộc phần cho phép; không epoch nào dùng LR bằng 0.
- Tính lại metric từ logits đã lưu khớp; checkpoint epoch 12 khớp best macro-F1 trong log.
- Receipt replay trên Colab PASS, chênh logits tối đa 0. `completion.json` còn `replay: PENDING` vì được ghi trước replay; receipt `replay_20261119T081814.json` là bằng chứng replay hoàn tất.
- Epoch 0 xác nhận R0 đúng 84,50% accuracy / 84,44008% macro-F1 như báo cáo R0 lịch sử.

Audit dữ liệu trước đó không thấy giao nhau ảnh/chuỗi/địa điểm/hash giữa các split, và không tìm được cặp train–val gần trùng trong ngưỡng kiểm tra. C05A dùng đúng các hash dữ liệu này; lượt này không đọc lại toàn bộ 5.409 crop. **Chưa thấy bằng chứng leakage trong phạm vi đã kiểm tra**, không phải chứng minh tuyệt đối không có leakage. Cache feature R0 cũ không có đủ để kiểm độc lập; không xác minh được toàn bộ dữ liệu pretrain DINOv3. Test đã được mở trong lịch sử tuần 4, nên không mô tả nó như một holdout chưa từng sử dụng.

Lượt này không chạy inference lại toàn mô hình trên máy cá nhân; đã tính lại metric từ logits và kiểm receipt replay người dùng xuất từ Colab. Không mở Test hoặc đổi nhãn/split.

## 5. Bước tiếp theo có cơ sở

1. Giữ C01S làm mốc đối chiếu và lưu C05A epoch 12 như ứng viên có macro-F1 cao hơn rất ít. Chưa tuyên bố augmentation thành công rõ rệt; không ghi đè checkpoint cũ.
2. Ưu tiên xem 78 lỗi lặp lại để phân loại nguyên nhân: khó phân biệt loài, thiếu chi tiết trong crop, mờ/cháy sáng, hay nhãn cần chuyên gia xác minh. Rà soát thêm ảnh **train** tương ứng của hai cụm muntjac–sambar và hai loài civet. Chỉ bổ sung/chỉnh dữ liệu train theo quy trình có phiên bản; giữ validation hiện tại để so sánh, không loại ảnh khó nhằm tăng điểm.
3. Nếu vẫn chạy một thử nghiệm tham số trước khi mở rộng dữ liệu, dùng **C06A: chỉ train 1 block cuối thay 2**, giữ nguyên augmentation, LR, batch, dropout và seed. Giả thuyết là hạn chế mức thay đổi backbone để giảm fit vào train; có thể giảm cả accuracy, chưa biết kết quả. Đây là một phép kiểm có giới hạn, không phải công thức bảo đảm 88%.
4. Nếu C06A không cải thiện validation, dừng chuỗi tăng/giảm dropout ngẫu nhiên. Ưu tiên dữ liệu train đa dạng địa điểm/chất lượng phù hợp hoặc một thiết kế thử nghiệm khác có giả thuyết rõ. Khi có ứng viên cải thiện đáng kể hơn, kiểm tra thêm seed; không chọn chỉ vì train/val gần nhau. Không dùng Test để điều chỉnh từng lượt.

C06A đã có trong notebook `notebooks/CameraTrapML_Colab_C05A_AuditAugment.ipynb`. Nếu chủ động chạy lượt này, đổi cell config thành:

```python
EXPERIMENT = 'C06A'
RESUME = False
```

Run mới là `COLAB_C06A_photo_oneblock_seed43`, khởi tạo lại từ R0. Không resume C05A với config khác. Nếu chính C06A bị gián đoạn, giữ nguyên config/run ID rồi đặt `RESUME = True`. Chưa khởi chạy C06A trong lượt kiểm tra này.

## 6. Tệp kiểm chứng và nguồn phương pháp

- `audit.json`: kiểm ZIP, checkpoint, hash, metric, replay và so C01S.
- `comparison_analysis.json`: đối chiếu dự đoán, nhóm ảnh gần đơn sắc, số lỗi theo lớp.
- `validation_errors.csv`: toàn bộ 80 lỗi C05A; không phải danh sách nhãn cần tự động sửa.
- Audit dữ liệu: `reports/colab/C04S_20261119/data_audit.json` và báo cáo `REVIEW_VA_HUONG_SUA.md` cùng thư mục.
- ZIP SHA-256: `590a3afc453b2f252ad43c86b5652cf8c448e21a175cfff5e83b4283359080eb`.
- Best checkpoint SHA-256: `041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351`.

Sự suy giảm khi nhận dạng ảnh bẫy camera ở địa điểm mới đã được nghiên cứu trong [Recognition in Terra Incognita, ECCV 2018](https://arxiv.org/abs/1807.04975). Điều này hỗ trợ giả thuyết về khó khăn tổng quát hóa; không chứng minh nguyên nhân cụ thể của C05A.

Việc dùng dữ liệu tách biệt để lựa chọn mô hình và đánh giá cuối được giải thích trong [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html). Tất cả số liệu C05A trong báo cáo này đến từ kết quả dự án, không lấy từ các nguồn web.
