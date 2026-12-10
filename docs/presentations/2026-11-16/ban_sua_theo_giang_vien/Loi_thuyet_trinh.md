# Lời thuyết trình theo góp ý giảng viên

Trọng tâm là ứng dụng DINOv3. ResNet18 là mô hình đã thử trong giai đoạn lựa chọn ban đầu. Ba chương đầu nằm trong slide 1–10; toàn bài 15 slide. Kết quả đến R6, trước R7.

## Slide 1 Ứng dụng học máy trong giám sát và nhận dạng
động vật quý hiếm tại khu vực Trường Sơn
từ ảnh bẫy camera

Kính thưa thầy, nhóm em trình bày đề tài ứng dụng học máy để nhận dạng động vật từ ảnh bẫy camera tại khu vực Trường Sơn. Trọng tâm là ứng dụng DINOv3 để nhận dạng tám lớp và hỗ trợ người dùng duyệt kết quả. Nhóm đã thử ResNet18 ở giai đoạn đầu, sau đó chọn DINOv3 dựa trên kết quả thực nghiệm của dự án. Mười slide đầu gồm tổng quan, cơ sở lý thuyết và phương pháp. Phần sau trình bày kết quả đến R6, mốc 13/11/2026, trước R7.

Nguồn: [9].

## Slide 2 Bối cảnh và vấn đề nghiên cứu

Bẫy camera cung cấp hình ảnh để theo dõi và nghiên cứu động vật. Dữ liệu SWG có 2.039.657 ảnh, 436.617 chuỗi và 982 địa điểm. Hai ví dụ cho thấy động vật có thể rất nhỏ, bị nền cây che hoặc khó nhìn trong điều kiện ánh sáng thực địa. Từ đó, nhóm đặt ra nhu cầu hỗ trợ người rà ảnh bằng gợi ý loài. Giám sát trong phạm vi đồ án là hỗ trợ xử lý dữ liệu hình ảnh, chưa bao gồm ước lượng quần thể hay triển khai camera trực tiếp ngoài rừng. Nhóm chưa đo mức công sức tiết kiệm cho chuyên gia.

Nguồn: [4].

## Slide 3 Mục tiêu nghiên cứu

Mục tiêu tổng quát bám theo tên đề tài: ứng dụng học máy vào nhận dạng động vật để hỗ trợ giám sát bằng ảnh. Bốn mục tiêu cụ thể gồm chuẩn bị dữ liệu, chia tập, nghiên cứu sử dụng DINOv3 và tích hợp ứng dụng. ResNet18 là lựa chọn đã được thử trong giai đoạn phát triển ban đầu. Việc so sánh ResNet18 với DINOv3 không phải mục tiêu chính của đề tài. Tám lớp gồm các loài trọng tâm như mang lớn và thỏ vằn cùng những loài dùng để phân biệt. Các lớp này không có cùng tình trạng bảo tồn.

Nguồn: [9].

## Slide 4 Câu hỏi và phạm vi nghiên cứu

RQ1 xác định chất lượng nhận dạng DINOv3 trên tập dữ liệu của nhóm khi các địa điểm camera được tách giữa train và đánh giá. RQ2 khảo sát các cách thích nghi DINOv3 và thay đổi dữ liệu huấn luyện, với điều kiện so sánh được ghi rõ. RQ3 đo thời gian pipeline trên cấu hình máy cụ thể. RQ2 không quy thay đổi của R6 cho riêng mở rộng dữ liệu: R0 và R6 đồng thời khác cách học và tập train. Tập pilot 4.000 ảnh có datetime từ 18/07/2015 đến 20/08/2020 theo manifest, dù trang LILA dùng tên SWG Camera Traps 2018–2020. Đây là thời gian chụp dữ liệu, khác thời gian thực hiện đồ án và mốc tổng hợp kết quả 13/11/2026. Phạm vi không gian là các địa điểm thuộc Bắc và Trung Trường Sơn tại Việt Nam và Lào trong SWG. Nhóm chưa nghiên cứu nhận dạng cá thể, ước lượng quần thể hoặc phát hiện loài chưa biết.

Nguồn: [4], [9].

## Slide 5 Các khái niệm sử dụng trong đề tài

Phát hiện đối tượng trả về vị trí con vật bằng khung bao. Phân loại trả nhãn loài cho vùng ảnh. Khi đánh giá bộ phân loại, nhóm dùng khung bao chuẩn do dữ liệu cung cấp. Khi vận hành ứng dụng, detector phải tìm vùng trước. Học chuyển giao là sử dụng trọng số học trước cho tác vụ mới. Học tự giám sát mô tả cách Meta đã học biểu diễn DINOv3. Trong linear probe, nhóm giữ backbone cố định và học head. Fine-tuning mở thêm một số lớp để cập nhật. ViT chuyển patch ảnh thành token, dùng attention và MLP để tạo biểu diễn. Các khái niệm này là cơ sở để hiểu công trình liên quan và phương pháp ở các slide sau.

Nguồn: [3], [6], [7].

## Slide 6 Công trình liên quan và vấn đề cần kiểm chứng

Norouzzadeh và cộng sự năm 2018 sử dụng học sâu để nhận loài, đếm và mô tả động vật trên Serengeti. Beery và cộng sự năm 2018 nghiên cứu khó khăn khi chuyển mô hình sang địa điểm camera chưa thấy. Công trình năm 2019 đề xuất kết hợp detector tổng quát với classifier theo dự án. DINOv3 cung cấp biểu diễn tự giám sát có thể thích nghi sang tác vụ mới. Sau khi giới thiệu các công trình, nhóm xác định phần cần kiểm chứng: cách sử dụng DINOv3 trong tập tám lớp SWG, phép chia địa điểm và ứng dụng của nhóm. Đây là vấn đề áp dụng trong phạm vi đồ án. Nhóm không khẳng định rằng chưa ai nghiên cứu SWG, không đề xuất kiến trúc DINOv3 mới và không lấy benchmark của bài gốc làm điểm của đồ án.

Nguồn: [1], [2], [3], [7].

## Slide 7 Kiến trúc DINOv3 và mạng nhận dạng của nhóm

Phần trên tóm lược tiền huấn luyện tự giám sát của Meta. Student được cập nhật bằng gradient, còn teacher nhận cập nhật EMA. Các mục tiêu gồm DINO ở mức ảnh, iBOT ở mức patch và DKoleo. Bước refinement thêm Gram anchoring với Gram teacher lấy từ checkpoint trước để duy trì quan hệ giữa các đặc trưng patch. Nhóm không tự thực hiện tiền huấn luyện này. ViT-S/16 là một biến thể được Meta chưng cất và công bố trọng số. Ở phần dưới, nhóm nạp backbone đó, xử lý crop RGB 256 nhân 256 thành 256 patch token, thêm một CLS và bốn register token, mỗi token 384 chiều. Backbone có 12 block, sáu attention head, RoPE trong attention và MLP ratio 4. Sau chuẩn hóa cuối, lấy CLS qua đầu tuyến tính tám lớp. R0 chỉ học head; các run fine-tuning cập nhật hai block cuối, final norm và head. Sơ đồ mô tả các khối chính, không phải từng phép toán bên trong Transformer.

Nguồn: [7], [9], [10].

## Slide 8 Dữ liệu và quy trình nghiên cứu

Nhóm khóa tập so sánh 4.000 ảnh thuộc tám lớp: train 2.800, validation 600, test 600. Mỗi lớp ban đầu có 350, 75, 75 ảnh ở ba tập. Phép chia dùng seed 42, tách theo địa điểm và kiểm tra giao nhau của chuỗi, image ID và đường dẫn. Train mở rộng bổ sung 1.446 ảnh, thành 4.246 ảnh, không cộng hai hàng train như hai tập độc lập. 219 ứng viên được cách ly vì trùng RGB, nghi gần trùng hoặc khó rà. Flowchart bắt đầu từ dữ liệu đã lọc. Khi kiểm tra cả tập không đạt, hệ thống ghi lỗi và dừng lượt chạy trước huấn luyện. Nhánh Không không nối lại vào nhánh train. Ở bước chuẩn bị trước đó, ảnh không hợp lệ được ghi lý do và loại riêng. Đánh giá test độc lập của DINOv3 chưa hoàn thành trong phạm vi báo cáo.

Nguồn: [9].

## Slide 9 Thiết kế thí nghiệm với DINOv3

Sau giai đoạn lựa chọn mô hình, nhóm tập trung vào các cách sử dụng DINOv3. R0 là linear probe từ CLS 384 chiều. R1 ghép CLS và mean patch thành 768 chiều. R2, R3, R4 tinh chỉnh hai block cuối, final norm và head trên train gốc với ba seed 42, 43, 44. R6 dùng recipe fine-tuning với train mở rộng, seed 43. R5 bị lỗi quyền ghi tệp tại epoch 14 và được giữ trong lịch sử, không tính là seed hoàn tất. R0 dùng SGD LR 0,01, momentum 0,9, weight decay 0,0001, tối đa 50 epoch, patience 7. Fine-tuning dùng AdamW, LR backbone 1e-5, head 1e-4, weight decay 0,01, warmup hai epoch rồi cosine, batch 16 ảnh cha và microbatch tám crop, lật ngang p=0,5, FP32 deterministic. Dữ liệu crop resize bilinear về 256 nhân 256 và chuẩn hóa ImageNet. Loss lấy trung bình crop trong từng ảnh rồi trung bình ảnh cha. Chọn macro-F1 validation cao nhất, hòa thì chọn epoch sớm hơn. R6 so với R0 thay đổi cả cách học và dữ liệu, nên không coi đây là phép tách tác động riêng của từng yếu tố. Replay checkpoint kiểm tra tái lập suy luận, chưa thay thế test độc lập.

Nguồn: [9].

## Slide 10 Ứng dụng nhận dạng và phương pháp đo tốc độ

Ứng dụng kiểm tra ảnh trước khi suy luận. Ảnh hỏng được báo lỗi và kết thúc xử lý ảnh đó. Với ảnh hợp lệ, MegaDetector tìm vùng động vật rồi classifier đưa ra top 3 cho từng box. Nếu không có box, ứng dụng lưu trạng thái không phát hiện và cho người dùng kiểm tra, không tự kết luận ảnh trống. Điểm thấp hơn 0,70 được chuyển cần kiểm tra; đây là quy tắc demo, không phải phép phát hiện loài mới hoặc xác suất đã hiệu chỉnh. Người dùng vẫn có thể sửa gợi ý điểm cao. Lỗi mô hình được báo riêng trong phần mềm, không tự chuyển sang model khác. MegaDetector MDv5a.0.1 chạy kích thước 1280, ngưỡng 0,20 và đã sử dụng SWG khi huấn luyện. Phép đo tốc độ công bố cấu hình máy, batch ảnh, microbatch crop, warmup và mean/p50/p95. Thời gian pipeline gồm detector và classifier, chưa gồm HTTP, upload, hiển thị trình duyệt, ghi log hoặc thời gian người duyệt. B2 vẫn là mặc định kỹ thuật trong snapshot cũ; DINOv3 là lựa chọn người dùng chủ động nạp. Việc nhóm chọn DINOv3 làm hướng nghiên cứu không thay đổi sự thật về cấu hình mặc định của snapshot.

Nguồn: [8], [9], [11].

## Slide 11 Kết quả nhận dạng bằng DINOv3

Trọng tâm phần kết quả là các cách sử dụng DINOv3. R0 đạt accuracy 84,50% và macro-F1 84,44%. R1 ghép đặc trưng chưa cải thiện. R2, R3, R4 có macro-F1 lần lượt khoảng 85,07%, 84,28%, 85,06%, trung bình 84,80% và độ lệch chuẩn mẫu 0,46 điểm phần trăm. R6 dùng train mở rộng đạt accuracy 86,50% và macro-F1 86,4187%, tương ứng 519/600 ảnh đúng. R6 chỉ có một seed hoàn thành. Dòng cuối ghi lại lý do lựa chọn mô hình: trong giai đoạn đầu, B2 ResNet18 với GT crop đạt macro-F1 74,55%, thấp hơn DINOv3 LP 84,44% trên cùng validation và cùng train 2.800 ảnh. Đây là bằng chứng lựa chọn trong dự án, không phải kết luận DINOv3 luôn tốt hơn ResNet trên mọi dữ liệu và cũng không phải mục tiêu nghiên cứu đối đầu hai kiến trúc. Tất cả điểm trong biểu đồ là validation classifier trên box chuẩn, chưa phải accuracy toàn website hoặc test độc lập.

Nguồn: [9].

## Slide 12 Diễn biến huấn luyện R6

Đồ thị giữ đủ 18 epoch từ log, không làm trơn và không thêm giá trị. R6 khởi tạo từ R0 nên accuracy ở epoch đầu đã khoảng 84,33%. Train loss giảm từ 0,4306 xuống 0,2220. Validation loss giảm từ 0,4833 xuống khoảng 0,4225, thấp nhất 0,4211 tại epoch 13. Epoch 11 và 13 cùng đạt accuracy 86,50%, nhưng macro-F1 epoch 13 cao hơn nên checkpoint đó được chọn. Sau năm epoch không cải thiện, run dừng ở epoch 18. Train loss đo trong lúc cập nhật với augmentation còn validation đo ở chế độ eval. Khoảng cách giữa hai đường cần được phân tích cùng điều kiện đo; chưa đủ để xác định đầy đủ nguyên nhân overfitting. Log không lưu train accuracy hay train macro-F1, vì vậy đồ thị metric chỉ có validation. Biểu đồ dùng checkpoint và dữ liệu trước R7, chưa có các thay đổi trong lần train lại.

Nguồn: [9].

## Slide 13 Các lớp nhầm lẫn và tốc độ ứng dụng

Ma trận nhầm lẫn là kết quả trên 600 ảnh validation với 75 ảnh mỗi lớp. R6 nhận đúng 54/75 ảnh mang lớn và 57/75 ảnh cầy vòi mốc. Có 10 ảnh mang lớn bị dự đoán thành sambar. Hai lớp cầy nhầm trực tiếp tám ảnh theo mỗi chiều. Đây là số nhầm phân loại dù đã có GT box, chưa chứng minh nguyên nhân là nhãn sai. Phép đo ứng dụng trả lời câu hỏi về thời gian: mean R6 10,961 giây/ảnh, p50 10,315, p95 13,591. Máy Intel i5-12450H, RAM 15,71 GiB, Windows 11, PyTorch 2.8.0 CPU, bốn compute thread và một interop. Cỡ lô ảnh 1, microbatch crop 8. 24 ảnh train chạy hai vòng warm thành 48 request, không phải 48 ảnh độc lập. Bốn request không phát hiện box vẫn giữ trong log. Chưa đối chiếu GT phát hiện đầy đủ nên không suy ra tỷ lệ bỏ sót detector. Detector trung bình 9,837 giây, classifier 0,732 giây. Phép đo không gồm upload, HTTP, trình duyệt, log hoặc người duyệt; chưa kiểm soát đầy đủ nhiệt độ và thứ tự benchmark.

Nguồn: [9].

## Slide 14 Kết luận và hướng phát triển

Nhóm đã chuẩn bị dữ liệu, kiểm tra chia tập, ứng dụng DINOv3 và xây dựng giao diện có bước duyệt. Với RQ1, ứng viên R6 đạt accuracy 86,50% và macro-F1 86,42% trên validation có box chuẩn. Với RQ2, các cách học tạo kết quả khác nhau; R1 chưa tốt hơn R0, ba seed fine-tuning trên train gốc chỉ tăng trung bình nhỏ, trong khi R6 dùng dữ liệu mở rộng có điểm cao hơn nhưng mới có một seed hoàn thành. Nhóm chưa tách được toàn bộ tác động riêng của dữ liệu và fine-tuning. Với RQ3, thời gian pipeline R6 trung bình 10,961 giây/ảnh trên CPU cấu hình đã công bố. Giới hạn gồm thiếu test độc lập DINOv3, dùng validation nhiều lần và khác biệt giữa GT crop với detector crop. Bước tiếp theo là khóa mô hình, đánh giá độc lập, rà nhãn và đo toàn hệ thống có đối chiếu trường hợp bỏ sót. Các nội dung này là hướng tiếp theo ở mốc báo cáo, chưa trình bày kết quả sau R6.

Nguồn: [9].

## Slide 15 Tài liệu tham khảo

Các nguồn chính gồm công trình nhận dạng động vật, nhận dạng ở địa điểm mới, kiến trúc DINOv3, dữ liệu SWG và bằng chứng thực nghiệm của nhóm. Những tên công trình rút gọn trên slide chỉ phục vụ đọc trên màn hình; thông tin thư mục đầy đủ và liên kết nằm trong danh mục dưới đây. Nguồn hình tại slide bối cảnh là ảnh SWG có annotation chuẩn. Logo lấy từ website chính thức Đại học Văn Lang. Phạm vi kết quả của bài trình bày giữ đến R6 ngày 13/11/2026.

Nguồn: [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11].

## Tài liệu tham khảo

[1] M. S. Norouzzadeh et al., “Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning,” PNAS, vol. 115, no. 25, pp. E5716–E5725, 2018, doi: 10.1073/pnas.1719367115. https://doi.org/10.1073/pnas.1719367115

[2] S. Beery, G. Van Horn, and P. Perona, “Recognition in Terra Incognita,” Proc. ECCV, pp. 456–473, 2018. https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html

[3] S. Beery, D. Morris, and S. Yang, “Efficient Pipeline for Camera Trap Image Review,” KDD AI for Conservation Workshop, arXiv:1907.06772, 2019. https://arxiv.org/abs/1907.06772

[4] SWG, “Northern and Central Annamites Camera Traps 2.0,” IUCN SSC Asian Wild Cattle Specialist Group’s Saola Working Group, dataset, 2021. https://lila.science/datasets/swg-camera-traps

[5] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” Proc. IEEE CVPR, pp. 770–778, 2016. https://arxiv.org/abs/1512.03385

[6] A. Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” ICLR, 2021. https://arxiv.org/abs/2010.11929

[7] O. Siméoni et al., “DINOv3,” arXiv:2508.10104, 2025, doi: 10.48550/arXiv.2508.10104. https://arxiv.org/abs/2508.10104

[8] D. Morris et al., “MegaDetector documentation,” version history and training data for MDv5a/MDv5b. https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md

[9] Nhóm CameraTrapML, “Mã nguồn, manifest, cấu hình và báo cáo kiểm định,” snapshot bda4eaa, 13/11/2026. https://github.com/huyryan220806/Camera-Trap-ML/tree/bda4eaa6bbc185420680ab00887dddb7b74b88dd

[10] Meta FAIR, “DINOv3 reference implementation,” pinned commit 6876159, ViT-S/16 backbone. https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/backbones.py

[11] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” Proc. ICML, 2017. https://arxiv.org/abs/1706.04599