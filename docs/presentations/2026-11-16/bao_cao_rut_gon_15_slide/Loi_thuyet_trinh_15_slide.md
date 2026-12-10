# Lời thuyết trình — Báo cáo khoa học rút gọn

Đúng 15 slide tổng cộng: slide 1–10 là ba chương đầu (tính cả bìa), 11–13 là thực nghiệm/thảo luận, 14 là kết luận, 15 là tài liệu tham khảo. Ngày biên soạn: 16/11/2026. Nội dung khóa trước R7, đến R6 tại snapshot 13/11. Dự kiến 15–18 phút cho toàn bài; 10–12 phút cho ba chương đầu.

## Slide 1. Nhận dạng động vật từ ảnh bẫy camera tại Trường Sơn

Kính thưa thầy, nhóm trình bày đề tài ứng dụng học máy hỗ trợ giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera. Mười slide đầu trình bày tổng quan, cơ sở lý thuyết và phương pháp; năm slide cuối tóm tắt kết quả, kết luận và tài liệu tham khảo. Nhóm sử dụng dữ liệu SWG và mô hình tiền huấn luyện để xây dựng một công cụ hỗ trợ người rà ảnh. Phạm vi kết quả được khóa ở snapshot ngày 13/11/2026, đến R6, trước đợt thử nghiệm R7 và các thay đổi sau đó.

Nguồn: [4], [9].

## Slide 2. Nghiên cứu trước và vấn đề tại Trường Sơn

Bài toán này đã được nghiên cứu trước đây. Norouzzadeh và cộng sự dùng học sâu để trích thông tin động vật từ ảnh Serengeti. Beery và cộng sự chỉ ra thách thức khi chuyển sang địa điểm camera chưa thấy, và đề xuất pipeline tách phát hiện khỏi phân loại. Vì thế, nhóm không tuyên bố phát minh bài toán nhận dạng động vật. Nguồn SWG có hơn hai triệu ảnh tại Việt Nam và Lào; quy mô cùng ảnh thật ở đây tạo động lực xây dựng công cụ hỗ trợ rà ảnh. Đầu vào nghiên cứu là ảnh có một loài xác định, box chuẩn và metadata; đầu ra là một trong tám nhãn ở địa điểm không có trong train. Giám sát được hiểu là hỗ trợ xử lý ảnh, chưa phải ước lượng quần thể. Nhu cầu giảm công sức là mục tiêu ứng dụng, chưa phải mức tiết kiệm đã đo.

Nguồn: [1], [2], [3], [4], [9].

## Slide 3. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu chính là một công cụ có thể kiểm chứng để giúp người rà ảnh, không chỉ tối đa hóa một con số accuracy. Ba mục tiêu phụ là quản lý dữ liệu so sánh, lựa chọn bộ phân loại và tích hợp luồng duyệt. Chúng dẫn tới ba câu hỏi cụ thể: tập trung vào vùng động vật có giúp nhận loài tốt hơn; biểu diễn DINOv3 và cách thích nghi cải thiện tới đâu; và mô hình có vận hành trong luồng duyệt có lưu vết không. RQ1 và RQ2 dùng so sánh định lượng trên cùng ảnh validation. RQ3 dùng kiểm thử chức năng và thời gian trong cấu hình rõ ràng, chưa trả lời mức giảm thời gian của chuyên gia. Nhóm chỉ xét tám lớp có dữ liệu phù hợp, không gọi điểm thấp là một loài chưa biết. Không phải mọi lớp đều có cùng tình trạng bảo tồn.

Nguồn: [9].

## Slide 4. Cơ sở lý thuyết và khoảng trống áp dụng

Phát hiện đối tượng trả vị trí, trong khi phân loại trả nhãn loài. GT box là tọa độ chuẩn, crop là phần ảnh cắt theo tọa độ đó. ResNet18 học đặc trưng qua tích chập và kết nối phần dư y bằng F(x) cộng x; ViT biểu diễn các patch thành token và dùng self-attention để trao đổi thông tin. Tự giám sát nói về cách backbone được tiền huấn luyện; chuyển giao nói về cách nhóm dùng nó cho tám loài. Linear probe giữ nguyên backbone và chỉ học head; fine-tuning cập nhật thêm một phần backbone. Khoảng trống ở đây là thiếu bằng chứng để áp dụng trong phép chia SWG của nhóm: kết quả trên dữ liệu khác không chọn sẵn mô hình tốt nhất, và đánh giá trên box chuẩn không bao quát pipeline thực tế. Đóng góp dự kiến là dữ liệu có phiên bản, phép so sánh truy vết được và quy trình duyệt, không phải kiến trúc nền tảng mới hoặc tuyên bố SOTA trên SWG.

Nguồn: [2], [3], [5], [6], [7], [9].

## Slide 5. Kiến trúc DINOv3 ViT-S/16 trong đồ án

DINOv3 là họ mô hình tự giám sát với cơ chế teacher–student và tín hiệu cấp patch; Gram anchoring giúp giữ cấu trúc quan hệ đặc trưng khi tiền huấn luyện dài. Nhóm dùng checkpoint công bố, không tự chạy tiền huấn luyện hoặc Gram anchoring. Với ảnh 256 nhân 256 và patch 16, backbone tạo 16 nhân 16 bằng 256 patch token. Thêm một CLS và bốn storage/register token thành 261 token, mỗi token 384 chiều. ViT-S/16 có 12 block, mỗi attention có sáu head. Vị trí được biểu diễn bằng RoPE trong attention, không vẽ thêm một positional embedding cộng vào token như ViT nguyên bản. Sau chuẩn hóa cuối, nhóm lấy x_norm_clstoken rồi đưa qua linear head tám đầu ra. Sơ đồ lược bớt LayerScale ở nhãn chính để dễ đọc, code vendor có LayerScale ở các nhánh residual. Kích thước 256 là tiền xử lý của đồ án, không nhầm với img_size 224 mặc định của factory.

Nguồn: [6], [7], [9], [10].

## Slide 6. Dữ liệu SWG và nguyên tắc chia tập

Metadata nguồn có 2.039.657 ảnh, 436.617 chuỗi và 982 địa điểm. Từ nguồn này, nhóm lọc đường dẫn public, ảnh giải mã được, metadata đủ, một nhãn trong tám lớp và box hợp lệ nhất quán với nhãn ảnh. Manifest v1 có 31.589 ảnh; pilot comparison_v1 khóa 4.000 ảnh với 350, 75 và 75 ảnh mỗi lớp cho train, validation, Test. Chuỗi là nhóm ảnh liên quan một sự kiện; địa điểm là vị trí camera. Phép chia seed 42 dùng metadata, không dùng điểm mô hình, và giữ các nhóm không giao nhau. Có 3.125, 680 và 680 crop ở ba split tương ứng. Train mở rộng chứa train gốc cộng 1.446 ảnh được duyệt; 219 ứng viên bị cách ly vì trùng RGB, nghi gần trùng hoặc mơ hồ. Không cộng hai hàng train như hai tập độc lập. Test cũ đã dùng cho B2; DINOv3 chưa có Test độc lập mới. Đây là thiết kế dữ liệu, không phải kết quả mô hình.

Nguồn: [2], [4], [9].

## Slide 7. Phương pháp nghiên cứu tổng thể

Flowchart thể hiện trình tự quyết định có thể truy vết. Dữ liệu không đạt điều kiện được cách ly và ghi lý do, không được tự đổi nhãn để tăng điểm. Dữ liệu giữ lại được chia theo địa điểm và chuỗi, sau đó khóa manifest. Từng cấu hình được huấn luyện với tiêu chí chọn checkpoint xác định trước. TV2 kiểm định suy luận trong tiến trình khác trước khi tích hợp. Việc đánh giá Test độc lập cho DINOv3 chưa được thực hiện, vì vậy không thêm một nút “đạt Test” vào luồng kết quả đã hoàn tất.

Nguồn: [9].

## Slide 8. Thiết kế so sánh và cấu hình huấn luyện

B1 nhận toàn ảnh, B2 và DINOv3 dùng GT crop của cùng ảnh cha. R0 dùng CLS 384 chiều với head tuyến tính; R1 ghép thêm mean patch thành 768 chiều. R0 dùng SGD learning rate 0,01, momentum 0,9, weight decay 0,0001, tối đa 50 epoch, patience 7 và batch 32 ảnh. Recipe fine-tuning khởi tạo từ toàn bộ checkpoint R0, mở hai block cuối, final norm và head; dùng AdamW với learning rate backbone 10 mũ trừ 5 và head 10 mũ trừ 4. Bias và norm không weight decay. Crop RGB được resize bilinear có antialias về 256 nhân 256 rồi chuẩn hóa ImageNet; fine-tuning dùng lật ngang p bằng 0,5, FP32, deterministic, tắt AMP và TF32. R2–R4 chạy ba seed trên train gốc; R6 dùng train mở rộng. R5 là lượt lỗi quyền ghi file, vẫn lưu trong lịch sử nhưng không tính thành một seed hoàn thành. So sánh R6 với R0 đồng thời thay cách học và dữ liệu; không coi đó là ablation thuần của một yếu tố. Slide chỉ mô tả protocol trước R7, chưa trình bày kết quả.

Nguồn: [5], [7], [9].

## Slide 9. Gộp dự đoán và quy trình đánh giá

Với ảnh i có m_i crop và cùng nhãn y_i, loss lấy trung bình cross-entropy các crop trong ảnh trước rồi trung bình các ảnh trong batch. Nhờ vậy, ảnh có nhiều box không nhận trọng số lớn hơn chỉ vì số vùng. Dự đoán ảnh lấy trung bình vector softmax tất cả crop rồi argmax; không chọn riêng crop dự đoán đúng. Accuracy bằng số ảnh đúng chia tổng ảnh. Với mỗi lớp, F1 bằng 2TP chia 2TP cộng FP cộng FN; macro-F1 là trung bình F1 của tám lớp, mẫu số bằng không nhận không. Validation cố định 600 ảnh, mỗi lớp 75 ảnh. Chọn checkpoint macro-F1 cao nhất, hòa lấy epoch sớm; sau đó replay trong tiến trình khác với runtime đã pin. Replay kiểm đúng suy luận, không thay cho Test. Test cũ từng được dùng cho B2, nên khi đánh giá DINOv3 ngoài phát triển cần protocol Test độc lập sau khóa mô hình. Đo demo phải công bố CPU/GPU, phiên bản, batch, warmup, mean/p50/p95 và cả trường hợp không tìm box. Không gọi điểm GT-classifier là accuracy website.

Nguồn: [9], [11].

## Slide 10. Thiết kế ứng dụng và bước người dùng duyệt

Đến đây kết thúc mười slide của ba chương đầu. Phần tiếp theo tóm tắt các kết quả và giới hạn trước R7. Demo dùng MDv5a.0.1, ngưỡng phát hiện 0,20 và kích thước 1.280. Theo tài liệu chính thức, MDv5a đã sử dụng SWG trong huấn luyện, nên thử detector trên SWG chưa phải đánh giá độc lập. Ứng dụng giải mã ảnh trước, sau đó MegaDetector tìm vùng động vật. Không có box là trạng thái no_detection, không phải kết luận ảnh trống. Mỗi box được phân loại và hiển thị top 3. Ngưỡng 0,70 là quy tắc chuyển sang cần kiểm tra trong demo, không phải ngưỡng chứng minh một loài chưa biết. Gợi ý điểm cao vẫn có thể được người dùng duyệt và sửa. Trạng thái hiển thị gợi ý cũng đi tới thao tác duyệt/lưu, như nhãn mô tả trên slide. Các lỗi detector hoặc classifier có nhánh báo lỗi riêng trong code và không được âm thầm chuyển sang mô hình khác.

Nguồn: [8], [9], [11].

## Slide 11. Kết quả trên cùng 600 ảnh validation

B1 đạt 56,50 phần trăm accuracy và 56,25 phần trăm macro-F1. B2 đạt 74,67 và 74,55 phần trăm. R0 DINO linear probe đạt 84,50 và 84,44 phần trăm. R1 không tốt hơn R0. R6 đạt 519 trên 600 ảnh đúng, accuracy 86,50 phần trăm và macro-F1 86,4187 phần trăm. Tất cả là validation trên cùng ảnh cha, không phải điểm toàn bộ website. R6 có train mở rộng, nên dấu sao là điều kiện so sánh quan trọng. Biểu đồ giữ trục từ 0 đến 100 phần trăm và không dùng kết quả R7.

Nguồn: [9].

## Slide 12. Đường học R6: chọn checkpoint ở epoch 13

Train loss giảm từ khoảng 0,4306 xuống 0,2220. Validation loss giảm từ 0,4833 rồi quanh 0,42, nhỏ nhất khoảng 0,4211 tại epoch 13. Train loss đo trong lúc cập nhật có augmentation, còn validation đo cuối epoch trong chế độ eval. Khoảng cách vì vậy chưa đủ để định lượng overfitting ở cùng điều kiện. Epoch 11 và 13 cùng có accuracy 86,50%, nhưng macro-F1 epoch 13 cao hơn, đúng tiêu chí chọn. Sau năm epoch không cải thiện, run dừng ở epoch 18. Đường metric chỉ là validation vì log không lưu train accuracy và train macro-F1. R6 khởi tạo từ checkpoint R0 nên không học từ ngẫu nhiên. Phần này mô tả dữ liệu trước R7, không có kết quả sửa hay train lại sau đó.

Nguồn: [9].

## Slide 13. Phân tích lỗi và kiểm tra khả năng vận hành

Ma trận có 600 ảnh, 75 mỗi lớp. Mang lớn đúng 54/75, cầy vòi mốc 57/75. Có 10 ảnh mang lớn bị nhận thành sambar và hai lớp cầy nhầm 8 ảnh mỗi chiều. Đây là nhầm phân loại dù đã có GT box, chưa xác định nguyên nhân hoặc nhãn sai. Demo là phép kiểm khác: adapter, nhiều box, top 3, sửa nhãn và log đã có; chưa đo hiệu quả với người dùng thực tế. Benchmark R6 dùng CPU i5-12450H, RAM 15,71 GiB, Windows 11, PyTorch 2.8.0 CPU, bốn thread và một interop; 24 ảnh train, hai vòng warm tạo 48 request, batch ảnh 1 và microbatch crop 8. Mean 10,961 giây, p50 10,315, p95 13,591; detector trung bình 9,837 và classifier 0,732 giây. Bốn request không tìm box vẫn giữ trong log. Không gồm upload, HTTP, trình duyệt, ghi nhật ký hoặc người duyệt. Thứ tự benchmark chưa ngẫu nhiên hóa và chưa kiểm soát nhiệt độ, nên không suy ra chênh lệch kiến trúc. No_detection chưa phải số bỏ sót có GT đối chiếu. TV2 đã replay checkpoint R6 trên runtime pin, xác nhận suy luận trong điều kiện đó; đây không phải Test mới.

Nguồn: [8], [9].

## Slide 14. Kết luận và hướng phát triển

Kết quả chính là một quy trình có thể truy vết từ dữ liệu đến mô hình và ứng dụng. GT crop mang lại kết quả tốt hơn mốc toàn ảnh trong điều kiện đã thử. DINOv3 linear probe cải thiện so với mốc ResNet18, còn R6 đạt điểm validation tốt nhất trong các run được trình bày. Tuy nhiên, nhóm chưa có Test độc lập cho DINOv3, chưa đạt 88 phần trăm và chưa chứng minh hiệu quả sử dụng thực địa. Hướng tiếp theo ưu tiên tăng chất lượng bằng chứng: đánh giá ngoài địa điểm huấn luyện sau khi khóa model, lặp seed có ngân sách, đo bỏ sót toàn luồng và thử nghiệm với người dùng. Không trình bày các bước này như đã hoàn thành.

Nguồn: [9].

## Slide 15. Tài liệu tham khảo

Danh mục nguồn được đánh số nhất quán trên slide. Tên công trình được rút gọn trên màn chiếu để dễ đọc; thư mục đầy đủ, DOI và liên kết nằm ngay dưới phần lời nói của file Markdown và trong Notes. Nguồn thực nghiệm là cấu hình, manifest, checkpoint/log và báo cáo kiểm định tại snapshot trước R7. Không dùng điểm benchmark trong bài DINOv3 làm điểm của đồ án.

Nguồn: [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11].

## Tài liệu tham khảo

[1] M. S. Norouzzadeh et al., “Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning,” PNAS, vol. 115, no. 25, pp. E5716–E5725, 2018, doi: 10.1073/pnas.1719367115. [Liên kết](https://doi.org/10.1073/pnas.1719367115).

[2] S. Beery, G. Van Horn, and P. Perona, “Recognition in Terra Incognita,” Proc. ECCV, pp. 456–473, 2018. [Liên kết](https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html).

[3] S. Beery, D. Morris, and S. Yang, “Efficient Pipeline for Camera Trap Image Review,” KDD AI for Conservation Workshop, arXiv:1907.06772, 2019. [Liên kết](https://arxiv.org/abs/1907.06772).

[4] SWG, “Northern and Central Annamites Camera Traps 2.0,” IUCN SSC Asian Wild Cattle Specialist Group’s Saola Working Group, dataset, 2021. [Liên kết](https://lila.science/datasets/swg-camera-traps).

[5] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” Proc. IEEE CVPR, pp. 770–778, 2016. [Liên kết](https://arxiv.org/abs/1512.03385).

[6] A. Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” ICLR, 2021. [Liên kết](https://arxiv.org/abs/2010.11929).

[7] O. Siméoni et al., “DINOv3,” arXiv:2508.10104, 2025, doi: 10.48550/arXiv.2508.10104. [Liên kết](https://arxiv.org/abs/2508.10104).

[8] D. Morris et al., “MegaDetector documentation,” version history and training data for MDv5a/MDv5b. [Liên kết](https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md).

[9] Nhóm CameraTrapML, “Mã nguồn, manifest, cấu hình và báo cáo kiểm định,” snapshot bda4eaa, 13/11/2026. [Liên kết](https://github.com/huyryan220806/Camera-Trap-ML/tree/bda4eaa6bbc185420680ab00887dddb7b74b88dd).

[10] Meta FAIR, “DINOv3 reference implementation,” pinned commit 6876159, ViT-S/16 backbone. [Liên kết](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/backbones.py).

[11] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” Proc. ICML, 2017. [Liên kết](https://arxiv.org/abs/1706.04599).
