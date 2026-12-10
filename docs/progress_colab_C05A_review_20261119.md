# Progress C05A — 19/11/2026

HOÀN THÀNH KIỂM TRA. Người dùng gửi C05A, thấy chưa cải thiện. Không train thêm, không sửa trainer/notebook/config, không commit/push. Không có process train nền.

Nguồn: `C:/Users/loval/Downloads/COLAB_C05A_photo_seed43_result_20261119T081815.zip`. SHA trùng sidecar: `590a3afc453b2f252ad43c86b5652cf8c448e21a175cfff5e83b4283359080eb`. Intake: `outputs/review_colab_C05A_20261119/intake/COLAB_C05A_photo_seed43`.

Generic audit PASS: `reports/colab/C05A_20261119/audit.json`. Best epoch12, earlystop17. Train accuracy93,26425%, F193,34128%, CE0,2396953. Val accuracy86,66667%=520/600, macro-F186,56964%, CE0,4206786. Best SHA041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351. Replay Colab PASS delta0; không inference lại toàn bộ tại máy local. Metric được tính độc lập từ saved logits, tensor đóng băng/source/hash đã kiểm.

Epoch0 thật: train acc87,14084%, CE0,4339925; val84,5%, F184,44008%, CE0,4983293. Trùng R0 lịch sử (CE sai khác float~7e-8). Gap tăng2,64084→6,59758điểm%. ValCE chững~0,42, trainCE tiếp tục xuống0,22416e17. Không phải chỉ do thiếu epoch; có dấu hiệu fit thêm vào train ở cuối.

So C01S: chỉ1/600 dự đoán khác, sửa đúng1 ảnh common_palm_civet (image_id c89809d0-8c29-11eb-a74e-000d3a74c7de, C01S dự đoán wild pig). Acc+0,1667điểm%, F1+0,1580điểm%, CE xấu hơn0,0004634. So C04S:9predictionskhác, sửa5 lỗi, thêm2 lỗi,2sai→sai. 78ảnh sai ở cảC01S/C04S/C05A, chiếm78/80lỗiC05A.

Nhóm gần đơn sắc C05A sai60/323 (C01S cũng60), nhóm có màu20/277 (C01S21). Không coi grayscaleproxy là nhãnbanđêm. Yếu nhấtmuntjac54/75đúng,F178,83%;maskedcivet57/75,F178,08%. Topconfusionmuntjac→sambar10;masked→commoncivet8,ngượclại7. Đây là lỗi/dữ liệu cần rà soát, chưa có bằng chứng nhãn sai.

Báo cáo: `reports/colab/C05A_20261119/REVIEW_C05A.md`; phân tích máy đọc: `comparison_analysis.json`; danh sách80lỗi: `validation_errors.csv`. Đã mở xem biểu đồ gốcC05A. Không làm/sửađồ thịchođẹp.

Audit dữ liệuC04S giữ hiệu lực trong phạm vi hash dataset unchanged; lượt này không hash lại 5.409crop. Không thấy leakage trong phạm vi kiểm, vẫn giữ giới hạncacheR0/pretraining/Test lịch sử. Không đổi dữ liệu/nhãn/split.

Khuyến nghị: chưa thể nói augmentation cải thiện ổn định; giữcheckpoint và mốcC01S. Ưu tiên ràsoát78lỗi và train đại diệncho các cụmloài haynhầm. Nếu người dùng chọn chạy thêm1ablation thìC06A (sẵntrongnotebookC05A):trainable_blocks1, tấtcảkhácgiữnguyên, khởitạoR0runmới, khôngresumeC05A. Chưa chạyC06A; khônghứa88%hoặc2đườngtrùngnhau. Nếu khôngcải thiện, chuyển sang dữ liệu/thửnghiệm cógiảthuyếtrõthayvìtiếptụcđổi dropout/ngẫu nhiên.

Tiếp tục từ đây khi có phản hồi hoặc ZIP C06A; không cần làm lại audit C05A. Xem progressC04S chochi tiếtkỹthuậtColabkit/trainer.
