# Lời thuyết trình kết thúc

## Slide 1

Mở đầu

Em xin trình bày quy trình dữ liệu, so sánh mô hình và ứng dụng nhận dạng động vật từ ảnh bẫy camera. Nhóm đã tích hợp các phần tuần 6; báo cáo sử dụng số liệu đã được đối chiếu đến ngày 13/11.

NGUỒN
https://lila.science/datasets/swg-camera-traps
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/docs/integration_week6.md
NGUỒN HÌNH
D:/VLU/261/ML/CameraTrapML/data/images/swg_pilot_v2/public/lao/loc_0296/2019/07/image_00862.jpg

Mốc số liệu: 13/11/2026.

## Slide 2

Bài toán và phạm vi

Nhóm dùng tám lớp có đủ ảnh và box phù hợp. Hai lớp trọng tâm là mang lớn và thỏ vằn Trường Sơn. Ảnh đêm làm mất thông tin màu; đối tượng ở xa thường chỉ chiếm một phần nhỏ khung hình. Đồ án hỗ trợ xử lý ảnh và người dùng duyệt, chưa thực hiện nhận dạng cá thể, ước lượng quần thể hoặc loài chưa biết. Hai ảnh có box chuẩn chỉ minh họa độ khó.

NGUỒN
https://lila.science/datasets/swg-camera-traps
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/eda/EDA_member1.md
NGUỒN HÌNH
D:/VLU/261/ML/CameraTrapML/reports/tv3/annamite_striped_rabbit/01_cc0ef60f_bbox.jpg
D:/VLU/261/ML/CameraTrapML/reports/tv3/large_antlered_muntjac/01_c86053f5_bbox.jpg

Mốc số liệu: 13/11/2026.

## Slide 3

Câu hỏi nghiên cứu

Câu hỏi đầu xét việc tập trung vào vùng động vật. Câu hỏi thứ hai xét lợi ích thực nghiệm của biểu diễn DINOv3 và các cách thích nghi. Đóng góp chủ yếu của nhóm là thiết kế dữ liệu, kiểm chứng thực nghiệm và ứng dụng, không phải đề xuất một kiến trúc nền tảng mới.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/eda/EDA_member1.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md

Mốc số liệu: 13/11/2026.

## Slide 4

Cơ sở lý thuyết

Nghiên cứu của Beery nhấn mạnh rủi ro khi chỉ đánh giá tại địa điểm quen thuộc. ResNet cung cấp mốc học chuyển giao có chi phí vừa phải. DINOv3 cung cấp biểu diễn đã học tự giám sát, nhóm không tiền huấn luyện lại. MegaDetector tìm vùng động vật, còn classifier nhận dạng loài. Dùng một backbone hiện đại khác với việc chứng minh toàn hệ thống đạt SOTA.

NGUỒN
https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html
https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html
https://arxiv.org/abs/2508.10104
https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md

Mốc số liệu: 13/11/2026.

## Slide 5

Tập dữ liệu

Trang SWG công bố 101.659 box. EDA của nhóm kiểm tra tọa độ và giữ 101.384 box hợp lệ, nên hai con số có phạm vi khác nhau. Từ 31.589 ảnh đủ điều kiện, nhóm dùng pilot 4.000 ảnh để phù hợp tài nguyên. Tập gốc cân bằng 350/75/75 ảnh mỗi lớp. Kiểm tra metadata không có giao image ID, đường dẫn, chuỗi hoặc địa điểm giữa các split. Đây không phải chứng minh mọi nhãn đã đúng hoặc mọi near-duplicate đã được loại.

NGUỒN
https://lila.science/datasets/swg-camera-traps
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/eda/EDA_member1.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/comparison_v1/summary.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv1_w6/REPORT.md

Mốc số liệu: 13/11/2026.

## Slide 6

Dữ liệu train mở rộng

Việc mở rộng giữ thêm 1.446 ảnh và cách ly 219 ảnh. Cờ nghi gần trùng không đồng nghĩa bản trùng đã xác nhận. Mẫu rà trực quan có 80 ảnh, được hỗ trợ bởi trợ lý AI, chưa phải chuyên gia xác nhận toàn bộ release. Thỏ vằn chỉ thêm 10 ảnh nên train mới mất cân bằng. Không đổi split hoặc dùng điểm mô hình để loại ảnh khó. 109 ảnh holdout tải để kiểm chất lượng chưa phải Test mới.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv1_w6/REPORT.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json

Mốc số liệu: 13/11/2026.

## Slide 7

Phân biệt hai luồng

Các bộ phân loại được so sánh trên cùng ảnh cha. Với B2 và DINOv3, nhóm dùng tất cả crop GT, tính softmax mỗi crop rồi trung bình vector theo ảnh trước argmax. Demo phải tự phát hiện box, nên có thêm sai số detector. Nếu detector bỏ sót thì classifier chưa có vùng để nhận dạng. Vì thế số trong bảng mô hình không được gọi là độ chính xác website.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md

Mốc số liệu: 13/11/2026.

## Slide 8

Phương pháp DINOv3

R0 học head tuyến tính trên vector CLS 384 chiều. R1 thử nối CLS với trung bình patch token. Recipe R2 mở hai block cuối cùng, norm và head; dùng AdamW, backbone LR 1e-5, head 1e-4, warmup hai epoch rồi cosine, lật ngang 0,5. R2–R4 xét ba seed với train gốc. R5–R6 dùng train mở rộng. R5 đã thất bại, vì vậy không dùng điểm trung gian trong kết quả cuối.

NGUỒN
https://arxiv.org/abs/2508.10104
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md

Mốc số liệu: 13/11/2026.

## Slide 9

Thiết kế đánh giá

Loss được lấy trung bình các crop trong một ảnh rồi trung bình các ảnh, tránh cho ảnh nhiều box trọng số quá lớn. Validation lấy trung bình vector softmax các crop rồi argmax. Chọn checkpoint theo macro-F1 ảnh; hòa chọn epoch sớm. Thí nghiệm FP32, deterministic, tắt AMP và TF32. TV2 thực hiện replay riêng. Độ lệch chuẩn qua seed không phải khoảng tin cậy. Không dùng Test để chọn cấu hình.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md

Mốc số liệu: 13/11/2026.

## Slide 10

So sánh các mốc

B1 accuracy 56,50%, macro-F1 56,25%. B2 đạt 74,67% và 74,55%. DINOv3 LP tuần 5 đạt 84,50% và 84,44%. R6 đạt 86,50% và 86,42%. Đây là cùng 600 ảnh validation nhưng train R6 đã mở rộng. Mục tiêu 88% cần 528/600 ảnh đúng, R6 còn thiếu chín ảnh. B1 là kết quả lịch sử, không replay lại khi viết báo cáo.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md

Mốc số liệu: 13/11/2026.

## Slide 11

Biến thiên và phạm vi suy luận

Recipe R2 với train gốc có accuracy lần lượt 85,17%, 84,33%, 85,17%. Trung bình 84,89% với SD 0,48 điểm phần trăm. R6 dùng train khác và không được gộp vào ba seed này. R5 lỗi Windows khi ghi tệp tại epoch 14, ghi FAILED không resume. Do chỉ một seed expanded train hoàn thành, chưa thể kết luận lợi ích ổn định hay tách ảnh hưởng riêng của dữ liệu.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R3_R4_INDEPENDENT_ACCEPTANCE_2026-11-07.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md

Mốc số liệu: 13/11/2026.

## Slide 12

Phân tích lỗi

Ma trận có tổng 600 ảnh, đường chéo 519. Lớp mang lớn đúng 54/75, cầy vòi mốc 57/75; thỏ vằn và gà lôi trắng đều 72/75. Hai lớp cầy nhầm trực tiếp 16 ảnh, tăng từ 13 ở R0 dù accuracy chung tăng. R6 cải thiện 19 ảnh mà R0 sai nhưng làm sai bảy ảnh mà R0 đúng. Những số này phản ánh dự đoán thực; muốn xác nhận nguyên nhân cần xem ảnh và chuyên gia, không tự sửa nhãn.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv3/w6/results/R6_attempt01/confusion_matrix.csv
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md

Mốc số liệu: 13/11/2026.

## Slide 13

Trình diễn ứng dụng

B2 là mặc định, DINOv3 và R6 được chọn tường minh. Registry kiểm tra checkpoint, cấu hình và preprocessing; cache được ràng buộc vào định danh mô hình. Lỗi không âm thầm fallback. Ảnh chụp này do TV4 lưu trong đợt QA và vẫn có dòng trạng thái tại thời điểm trước merge. Toàn bộ W6 đã tích hợp vào main sau đó. Kết quả sửa nhãn trong demo không tự ghi ngược vào nhãn dữ liệu khóa. Điểm softmax chưa hiệu chỉnh, không gọi là xác suất đúng hoặc suy ra loài lạ.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/docs/integration_week6.md
NGUỒN HÌNH
D:/VLU/261/ML/CameraTrapML/reports/tv4_w6_r6/evidence/desktop.png

Mốc số liệu: 13/11/2026.

## Slide 14

Chi phí suy luận

Benchmark dùng cùng 24 ảnh train, ba mỗi lớp, hai vòng warm. 144 request tổng không phải 144 ảnh độc lập. Bốn luồng CPU, một interop, FP32; MDv5a resize1280 ngưỡng0,20, crop256 và microbatch8. Pipeline gồm decode, detector, classifier và kiểm tra liên quan; không gồm HTTP, upload, UI, nhật ký hay người duyệt. R6 mean10,961 giây, classifier0,732 và detector9,837. Detector cùng geometry và scores nhưng thời gian dao động. Không có box không tự đồng nghĩa detector đúng hoặc ảnh trống.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md

Mốc số liệu: 13/11/2026.

## Slide 15

Bằng chứng và giới hạn

TV2 nạp lại R6 từ checkpoint bằng process mới, so 5440 logits, 5440 điểm crop, 4800 điểm ảnh và nhãn với sai khác0 trên runtime đã pin. Không khẳng định bitwise equality trên mọi môi trường. Kiểm thử551cases xác nhận phần mềm không thay thế accuracy. Test cũ B2 là600 ảnh khác; DINO chưa có Test. Validation lặp nhiều để chọn model/epoch có thể lạc quan. Detector đã dùng SWG; các điểm chưa hiệu chỉnh.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W4_TEST_EVALUATION.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/docs/integration_week6.md
https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md

Mốc số liệu: 13/11/2026.

## Slide 16

Kết luận

Nhóm đã có dữ liệu quản lý theo phiên bản, thí nghiệm tái lập và ứng dụng. R6 tốt hơn R0 trên validation trong điều kiện train khác, nhưng chưa đạt88% và chưa chứng minh test độc lập. Giai đoạn báo cáo ưu tiên khóa bằng chứng, hoàn thiện bài và demo. Hướng nghiên cứu sau là tập độc lập đủ mẫu, rà chuyên gia, thêm seed trên train mở rộng và đánh giá toàn luồng. Đây là đề xuất tiếp theo, không phải các việc đã thực hiện.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv1_w6/REPORT.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/docs/integration_week6.md

Mốc số liệu: 13/11/2026.

## Slide 17

Tài liệu tham khảo

Các tài liệu này trùng thứ tự đánh số trong báo cáo. Dữ liệu ảnh minh họa thuộc SWG. Các số liệu kết quả và giao diện lấy từ các báo cáo, receipt và bằng chứng đã lưu của nhóm; không lấy điểm benchmark của paper DINOv3 làm điểm của đồ án.

NGUỒN
https://lila.science/datasets/swg-camera-traps
https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html
https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html
https://arxiv.org/abs/2508.10104
https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/eda/EDA_member1.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv1_w6/REPORT.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/comparison_v1/summary.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/W5_EXPERIMENT_CHAPTER.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_R3_R4_INDEPENDENT_ACCEPTANCE_2026-11-07.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/docs/integration_week6.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W4_TEST_EVALUATION.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv3/w6/results/R6_attempt01/confusion_matrix.csv

Mốc số liệu: 13/11/2026.