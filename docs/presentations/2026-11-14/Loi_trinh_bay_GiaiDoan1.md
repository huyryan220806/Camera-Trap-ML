# Lời trình bày giai đoạn 1 — 14/11/2026

Phần chính: slide 1–14, khoảng 10–12 phút. Phụ lục 15–16 chỉ dùng khi được hỏi.

## Slide 1. Nhận dạng động vật quý hiếm ở Trường Sơn

Mở đầu

Em xin trình bày ba chương đầu của đề tài “Ứng dụng học máy trong giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera”. Nội dung gồm bài toán, cơ sở lý thuyết và dữ liệu cùng phương pháp. Kết quả mô hình đang được rà soát, nên phần chính hôm nay tập trung vào thiết kế nghiên cứu. Phần thực nghiệm và thảo luận sẽ được hoàn thiện cho báo cáo kết thúc.

NGUỒN
https://lila.science/datasets/swg-camera-traps
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
ẢNH / BẰNG CHỨNG
D:/VLU/261/ML/CameraTrapML/data/images/swg_pilot_v2/public/lao/loc_0296/2019/07/image_00862.jpg

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 2. Bài toán từ ảnh bẫy camera

Bài toán

Bẫy camera tạo nhiều ảnh nhưng chất lượng quan sát thay đổi theo ánh sáng, khoảng cách và che khuất. Hai ảnh train SWG minh họa các điều kiện này. Box trong hình đến từ annotation. Nhóm hướng tới hỗ trợ tìm vùng động vật, gợi ý loài và để người dùng duyệt, thay vì thay thế chuyên gia bảo tồn.

NGUỒN
https://lila.science/datasets/swg-camera-traps
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
ẢNH / BẰNG CHỨNG
D:/VLU/261/ML/CameraTrapML/reports/tv3/annamite_striped_rabbit/01_cc0ef60f_bbox.jpg
D:/VLU/261/ML/CameraTrapML/reports/tv3/large_antlered_muntjac/01_c86053f5_bbox.jpg

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 3. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu và phạm vi

Câu hỏi thứ nhất khảo sát lợi ích của vùng động vật so với toàn ảnh. Câu hỏi thứ hai xem cách khai thác DINOv3 có cải thiện mốc ResNet18 hay không. Tám lớp là phạm vi dữ liệu, không có nghĩa tất cả đều cùng tình trạng bảo tồn. Mang lớn và thỏ vằn Trường Sơn là hai lớp trọng tâm. Nhóm không huấn luyện foundation model từ đầu và chưa có cơ sở tuyên bố hệ thống đạt SOTA.

NGUỒN
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
https://arxiv.org/abs/2508.10104

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 4. Cơ sở lựa chọn phương pháp

Cơ sở lý thuyết

Nghiên cứu Recognition in Terra Incognita cho thấy kết quả ở địa điểm quen thuộc chưa bảo đảm khả năng tổng quát hóa sang địa điểm mới. ResNet18 là mốc học chuyển giao vừa sức tài nguyên. DINOv3 cung cấp đặc trưng học tự giám sát để nhóm học bộ phân loại tám lớp. MegaDetector chỉ xác định vùng và nhóm đối tượng, không trực tiếp trả nhãn loài.

NGUỒN
https://arxiv.org/abs/1807.04975
https://arxiv.org/abs/1512.03385
https://arxiv.org/abs/2508.10104
https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 5. Dữ liệu SWG và phạm vi sử dụng

Nguồn dữ liệu

SWG là dữ liệu Bắc và Trung Trường Sơn tại Việt Nam và Lào. Các tổng ảnh, chuỗi và địa điểm lấy từ trang công bố và EDA. Box công bố và box đạt kiểm tra tọa độ là hai phạm vi khác nhau. Sau lọc điều kiện dữ liệu, manifest v1 giữ 31.589 ảnh. Nhóm chọn pilot 4.000 ảnh để phù hợp tài nguyên, không huấn luyện toàn bộ hơn hai triệu ảnh.

NGUỒN
https://lila.science/datasets/swg-camera-traps
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/eda/EDA_member1.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/comparison_v1/summary.json
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 6. Chia tập theo địa điểm và chuỗi

Chia dữ liệu

Nhóm dùng location làm đơn vị chia và giữ toàn bộ chuỗi trong cùng tập. Phép chia dùng seed 42 và chỉ dựa trên metadata. Pilot có 2.800 ảnh train, 600 validation và 600 Test cũ. Số crop tương ứng là 3.125, 680 và 680. Không coi nhiều crop trong cùng một ảnh là các quan sát độc lập. Test cũ từng dùng cho B2, vì vậy không gọi đó là một tập hoàn toàn chưa từng sử dụng. Các lựa chọn DINO trong đợt này dựa trên validation.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/comparison_v1/summary.json
https://arxiv.org/abs/1807.04975
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 7. Phân bố tám lớp sau mở rộng train

Phân bố lớp

Train mở rộng có số ảnh theo class ID 0–7 là 584, 360, 572, 514, 536, 521, 570, 589. Thỏ vằn chỉ có thêm 10 ảnh, trong khi các lớp khác tăng nhiều hơn. Vì vậy cần xem macro-F1 và kết quả từng lớp, không chỉ accuracy tổng. Danh sách nhãn: 0 large_antlered_muntjac; 1 annamite_striped_rabbit; 2 sambar; 3 chinese_serow; 4 common_palm_civet; 5 masked_palm_civet; 6 silver_pheasant; 7 eurasian_wild_pig. Summary release giữ trạng thái lịch sử chờ review; receipt TV2 riêng đã xác nhận phê duyệt chính thức.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/train_expansion_w6_v1/summary.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 8. Kiểm tra chất lượng trước huấn luyện

Chất lượng dữ liệu

Nhóm giữ 1.446 ảnh và cách ly 219 ảnh, gồm 5 ảnh trùng RGB chính xác, 191 ảnh nghi gần trùng và 23 ảnh mơ hồ khi rà. Tất cả quyết định có log và manifest. Mẫu rà trực quan gồm 80 ảnh, 10 ảnh mỗi lớp, có trợ lý AI hỗ trợ; chưa thay thế chuyên gia rà toàn bộ nhãn. Nhóm không sửa nhãn theo dự đoán hoặc thay mẫu âm thầm.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/train_expansion_w6_v1/summary.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 9. Luồng đánh giá và luồng ứng dụng

Hai luồng xử lý

Luồng đánh giá dùng box GT để đo riêng bộ phân loại. Luồng ứng dụng dùng MegaDetector tìm box nên có thêm sai số phát hiện. Nếu detector bỏ sót, bộ phân loại chưa có vùng để nhận loài. Vì vậy không gọi accuracy GT là accuracy của website. MDv5a kế thừa dữ liệu huấn luyện MDv5b, trong đó có SWG, nên đánh giá detector trên nguồn này chưa độc lập. Sơ đồ giữ cấu trúc hai luồng của bộ slide trước.

NGUỒN
https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 10. Thiết kế so sánh các mô hình

Mô hình và đối chứng

B1 và B2 dùng cùng ảnh cha nhưng khác dạng đầu vào. DINOv3 dùng trọng số ViT-S/16 đã công bố. R0 chỉ học head tuyến tính. R1 thử ghép CLS với trung bình patch token. Recipe tinh chỉnh mở hai block cuối, norm và head; đồng thời thay optimizer và augmentation, nên không tách riêng tác động của số block. R2–R4 dùng train gốc qua ba seed, R5–R6 dùng train mở rộng. Ở thời điểm báo cáo giai đoạn một, nhóm ưu tiên trình bày phương pháp và rà soát mô hình thay vì công bố kết luận mới.

NGUỒN
https://arxiv.org/abs/1512.03385
https://arxiv.org/abs/2508.10104
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 11. Đánh giá ở cấp ảnh và từng lớp

Phép đánh giá

Accuracy trả lời có bao nhiêu ảnh được phân loại đúng. Macro-F1 trung bình đều F1 của tám lớp để quan sát cả lớp khó. F1_k = 2TP_k/(2TP_k+FP_k+FN_k), trường hợp mẫu số bằng không nhận 0. Với ảnh i có m_i crop, điểm ảnh là trung bình softmax(z_ij), sau đó argmax. Loss cũng lấy trung bình crop trong từng ảnh rồi trung bình các ảnh để ảnh nhiều box không có trọng số lớn hơn. Checkpoint chọn theo macro-F1 validation, hòa lấy epoch sớm. Báo support, per-class và confusion matrix khi hoàn thiện thực nghiệm.

NGUỒN
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 12. Ứng dụng có bước duyệt của con người

Thiết kế ứng dụng

Ứng dụng nhận ảnh, vẽ box, hiển thị top 3 và cho người dùng xác nhận hoặc sửa nhãn. Điểm thấp chuyển cần kiểm tra, không suy luận thành loài lạ. Không có box, ảnh lỗi và lỗi mô hình là các trạng thái khác nhau. Người dùng có thể ghi trường hợp detector bỏ sót và xuất kết quả đã lưu. Nhãn sửa trong ứng dụng không tự ghi ngược vào bộ dữ liệu khóa. Ảnh là bằng chứng giao diện đã lưu, không phải lần chạy demo trực tiếp hôm nay.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
ẢNH / BẰNG CHỨNG
D:/VLU/261/ML/CameraTrapML/reports/tv4_w6_r6/evidence/desktop.png

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 13. Tiến độ và nội dung hoàn thiện tiếp

Tiến độ và bước tiếp theo

Ba chương đầu có đủ nội dung để trình bày trong ngày 14/11. Phần dữ liệu, protocol và giao diện đã có bằng chứng. Mô hình và các đường học đang được rà soát, thí nghiệm mới tạm gác theo quyết định của nhóm. Với buổi 16/11, nhóm ưu tiên tổng hợp thực nghiệm có nguồn, phân tích lỗi và giới hạn, không hứa một mức accuracy chưa đạt. Mục tiêu 88% chỉ là hướng cải tiến, không phải lý do sửa nhãn hay thay validation.

NGUỒN
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/data/processed/comparison_v1/summary.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv4_w6_r6/REPORT.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 14. Tài liệu tham khảo chính

Tài liệu tham khảo

Các tài liệu làm cơ sở cho bài toán và phương pháp. Số liệu dữ liệu của nhóm lấy từ manifest và receipt. Không dùng điểm benchmark của paper DINOv3 làm điểm của đồ án. Kết thúc phần trình bày chính tại đây. Hai slide tiếp theo là phụ lục để trao đổi về nhật ký huấn luyện khi giảng viên hỏi.

NGUỒN
https://lila.science/datasets/swg-camera-traps
https://arxiv.org/abs/1807.04975
https://arxiv.org/abs/1512.03385
https://arxiv.org/abs/2508.10104
https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 15. Phụ lục A. Đường loss từ nhật ký R6

Phụ lục loss

Chỉ sử dụng khi được hỏi về huấn luyện. Biểu đồ lấy đủ 18 epoch từ train_log.json của R6 đã lưu trước đó. Train loss giảm từ khoảng 0,4306 xuống 0,2220; validation loss giảm từ 0,4833 rồi đi ngang quanh 0,42. Hai loss đo trong điều kiện khác nhau nên chưa đủ chứng minh lỗi code, không hội tụ hoặc overfitting. Cần đánh giá train và validation cùng checkpoint, eval và không augmentation. Nhóm đang rà soát, không coi phụ lục là xác nhận chất lượng cuối.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv3/w6/results/R6_attempt01/train_log.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.

## Slide 16. Phụ lục B. Accuracy và macro-F1 validation

Phụ lục metric

Log R6 chọn epoch 13 với accuracy 0,865 và macro-F1 0.8641867348386344. Việc chỉ số dao động quanh 86% không tự chứng minh huấn luyện thất bại. Mốc này là validation GT, chưa phải kết quả Test độc lập hoặc hiệu năng toàn ứng dụng. Log cũ không có train accuracy/macro-F1 từng epoch nên không dựng thêm đường train. Mô hình đang được rà soát; R7 không có kết quả trong bộ slide này.

NGUỒN
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/reports/tv3/w6/results/R6_attempt01/train_log.json
https://github.com/huyryan220806/Camera-Trap-ML/blob/bda4eaa6bbc185420680ab00887dddb7b74b88dd/configs/w6/tv3/R6.3h.frozen.json
D:/VLU/261/ML/CameraTrapML/docs/reports/2026-11-13/noi_dung_bao_cao_6_trang.md

Mốc dữ liệu đã lưu: 13/11/2026. Bài trình bày giai đoạn 1: 14/11/2026.