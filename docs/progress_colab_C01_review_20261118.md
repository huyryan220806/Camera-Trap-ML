# Tiếp tục sau kiểm tra C01 — 18/11/2026

> Cập nhật 19/11: C01S đã chạy xong, gần như không cải thiện. Người dùng chọn thử dropout0,3. Đọc `docs/progress_colab_C01S_C04S_20261119.md`; notebook mới mặc định C04S, không cần chạy lại C01S.

Yêu cầu hiện tại: người dùng gửi kết quả C01 đầu tiên, nghi overfitting và yêu cầu sửa gấp. Không có yêu cầu push/merge hoặc chạy full training tại máy.

Đã kiểm ZIP ở Downloads, extract có kiểm CRC/path vào `outputs/review_colab_C01_20261118/intake/COLAB_C01_seed43`. Không thực thi Python đính kèm. SHA nguồn gốc `62e8159db3ed06ca0afeee8c51a81d83ee730049c051a55eefeb2762268a99b1` khớp kit đã phát hành.

Kết quả: 20 epoch, best15, val accuracy86,50% / macro-F1 86,3992546%; train accuracy94,088554%, gap7,588554 điểm %. Val CE0,48228→0,42211 (min0,42058 epoch13), đã phẳng. Replay Colab PASS delta0. Không NaN; tensor đóng băng không đổi; metric tính lại từ logits khớp. 519/600 đúng. Không đánh giá Test. Không kết luận toàn bộ gap chỉ do overfit vì split khác địa điểm.

Sửa code thật: lịch cosine cũ về0 ngay đầu epoch20; sửa `src/training/colab_dino.py` để về0 sau update cuối, thêm guard LR và regression test. 9 tests PASS. Không thay đổi kit/ZIP cũ hoặc checkpoint C01; không dùng source mới resume C01 cũ. Source mới SHA `a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6`.

Đã tạo notebook nhẹ `notebooks/CameraTrapML_Colab_C01_Followup.ipynb`, 21 ô, 56.208 byte, nhúng nguồn đã sửa + SHA, dùng kit cũ trên Drive. Đối chứng C01S (2blocks/dropout0), thử C03S (dropout0,1), C02S nếu cần (1block/dropout0); đều khởi tạo R0 và giữ mọi thông số còn lại. Scheduler mới dùng chung ba lượt. Default C01S, không auto train nhiều run. Không hứa tăng điểm hoặc đạt88%.

Tài liệu: `reports/colab/C01_20261118/REVIEW_C01.md`; số liệu `audit.json`; đủ81 lỗi `validation_errors.csv`. Script kiểm toán `scripts/review_colab_c01.py`; tạo notebook `scripts/build_colab_followup_notebook.py`; configs C01S/C02S/C03S. Script kiểm toán chỉ kiểm tensor/logits, không fresh inference toàn bộ DINOv3.

Trạng thái: **HOÀN THÀNH, sẵn sàng bàn giao.** Kiểm toán, 9 tests và QA notebook PASS (10 ô code AST; nguồn nhúng đúng byte/SHA; cài lặp an toàn; từ chối source bị sửa; ba config đúng file; lệnh check/smoke/train/replay trỏ mã mới và kit cũ; chỉ thay một yếu tố mỗi ablation). Receipt `reports/colab/C01_20261118/notebook_qa.json`.

Không có full train mới hoặc sửa dữ liệu. Không push GitHub. Kit dữ liệu 3,60GB ban đầu giữ nguyên; người dùng chỉ cần notebook mới 56 KB. Mở Colab, L4, chạy C01S đối chứng → C03S dropout; C02S nếu cần. Chưa có bằng chứng nâng điểm, không hứa đạt88%. Không còn process train/QA chạy nền.
