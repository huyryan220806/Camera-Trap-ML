# Ứng dụng học máy trong giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera

TÓM TẮT: Ảnh bẫy camera hỗ trợ giám sát động vật nhưng đòi hỏi nhiều công sức phân loại. Nghiên cứu này xây dựng một quy trình quản lý dữ liệu, so sánh bộ phân loại và duyệt kết quả cho tám lớp động vật từ SWG. Nhóm khóa tập so sánh gồm 4.000 ảnh, chia theo địa điểm và kiểm tra giao nhau của chuỗi; sau đó bổ sung 1.446 ảnh vào riêng tập huấn luyện. Các mô hình ResNet18 và DINOv3 được đánh giá trên cùng 600 ảnh validation. DINOv3 đóng băng kết hợp bộ phân loại tuyến tính đạt accuracy 84,50% và macro-F1 84,44%. Ứng viên R6 tinh chỉnh hai block cuối với dữ liệu mở rộng đạt 86,50% và 86,42%, được một thành viên khác tái lập từ checkpoint. Ứng dụng kết hợp MegaDetector, dự đoán top 3 và bước duyệt thủ công. Kết quả chỉ phản ánh phân loại trên vùng chuẩn, chưa phải độ chính xác toàn hệ thống hoặc test độc lập của DINOv3. Nghiên cứu cung cấp bằng chứng thực nghiệm có thể kiểm tra và chỉ ra giới hạn về dữ liệu, nhầm lẫn giữa lớp và chi phí suy luận.

TỪ KHÓA: ảnh bẫy camera, SWG, phân loại động vật, DINOv3, học chuyển giao, kiểm soát dữ liệu.

## I Giới thiệu bài toán

Bẫy camera tạo ra chuỗi ảnh tự động, cho phép quan sát động vật trong điều kiện ít có sự hiện diện của con người. Với dữ liệu thực địa lớn, việc kiểm tra từng ảnh trở thành công việc tốn thời gian. Bộ dữ liệu SWG cung cấp ảnh tại Việt Nam và Lào, gắn với khu vực Bắc và Trung Trường Sơn [1]. Đây là nguồn phù hợp để khảo sát khả năng hỗ trợ nhận dạng bằng học máy trong phạm vi một đồ án có tài nguyên tính toán hạn chế.

Ảnh thực địa khác ảnh vật thể thông thường: đối tượng có thể rất nhỏ, xuất hiện sát biên, bị cây che khuất hoặc chỉ còn một phần cơ thể. Ảnh hồng ngoại làm giảm thông tin màu; các ảnh trong cùng chuỗi thường giống nhau. Nếu chia ngẫu nhiên từng ảnh, mô hình có thể gặp cùng bối cảnh hoặc cùng lần xuất hiện ở cả tập huấn luyện và tập đánh giá. Nghiên cứu về nhận dạng tại địa điểm mới đã chỉ ra khó khăn của việc tổng quát hóa trong ảnh bẫy camera [2]. Vì vậy, chất lượng phép chia dữ liệu cần được kiểm tra cùng với chất lượng mô hình.

Đề tài đặt ra hai câu hỏi. Thứ nhất, phân loại toàn ảnh và phân loại vùng động vật khác nhau như thế nào trên cùng tập ảnh đủ điều kiện? Thứ hai, biểu diễn DINOv3 và tinh chỉnh có kiểm soát có cải thiện được mốc ResNet18 hay không? Mục tiêu ứng dụng là gợi ý loài và hỗ trợ người dùng rà soát, đồng thời lưu lại các trường hợp điểm thấp, lỗi ảnh và detector bỏ sót.

Phạm vi thực nghiệm là bài toán đóng gồm tám lớp có đủ dữ liệu và box phù hợp. Hai lớp trọng tâm là large_antlered_muntjac và annamite_striped_rabbit; các lớp còn lại tạo đối chứng và tình huống phân biệt loài. Danh sách này không đồng nghĩa mọi lớp có cùng tình trạng bảo tồn. Hệ thống chưa thực hiện nhận dạng cá thể, ước lượng quần thể, nhận dạng mọi loài Trường Sơn hoặc phát hiện loài chưa biết. Từ “giám sát” trong báo cáo được hiểu là hỗ trợ xử lý ảnh, không thay thế kết luận của chuyên gia bảo tồn.

Đóng góp của nhóm gồm một tập so sánh được quản lý bằng manifest và kiểm tra rò rỉ; các thí nghiệm có cấu hình, checkpoint và dự đoán được đối chiếu độc lập; cùng ứng dụng duyệt kết quả nhiều vùng động vật. Báo cáo trình bày thiết kế và bằng chứng của dự án tại mốc mã nguồn bda4eaa ngày 13/11/2026 [3]. Việc dùng mô hình nền tảng hiện đại được xem là lựa chọn phương pháp, chưa phải bằng chứng hệ thống đạt mức tốt nhất hiện có trên SWG.

## II Cơ sở lý thuyết và nghiên cứu liên quan

### A Nhận dạng trong điều kiện thay đổi địa điểm

Một ảnh bẫy camera chứa cả đặc trưng của con vật lẫn đặc trưng nền. Khi camera cố định, nền có thể trở thành tín hiệu dễ học dù không mô tả loài. Beery và cộng sự nghiên cứu khả năng nhận dạng tại những địa điểm chưa thấy trong huấn luyện, cho thấy hiệu năng ở địa điểm quen thuộc không bảo đảm hiệu năng ở địa điểm mới [2]. Đồ án áp dụng chia theo địa điểm, giữ chuỗi trong cùng tập và báo cáo số địa điểm thực tế thay vì chỉ nêu tỷ lệ ảnh.

### B ResNet và học chuyển giao

ResNet học ánh xạ phần dư thông qua kết nối tắt, hỗ trợ tối ưu mạng sâu [4]. Nhóm dùng ResNet18 khởi tạo từ ImageNet làm mốc có chi phí vừa phải. B1 nhận toàn ảnh, còn B2 nhận crop từ box chuẩn. Cách đặt hai mốc trên cùng ảnh cha cho phép khảo sát lợi ích thực nghiệm của việc tập trung vào vùng động vật. Đây vẫn là so sánh các cấu hình hoàn chỉnh, vì tiền xử lý và quá trình huấn luyện cũng có thể ảnh hưởng kết quả.

### C DINOv3 và các mức thích nghi mô hình

DINOv3 là họ mô hình thị giác học tự giám sát, cung cấp biểu diễn có thể chuyển sang tác vụ mới [5]. Đồ án sử dụng trọng số công bố của ViT-S/16, không tiền huấn luyện DINOv3 từ đầu. Mốc R0 đóng băng backbone, lấy vector CLS 384 chiều rồi học lớp tuyến tính tám đầu ra. Cách này giảm số tham số cần học và tạo mốc tham chiếu trước khi tinh chỉnh.

Tuần 6 khảo sát hai hướng: nối CLS với trung bình patch token thành vector 768 chiều ở R1; hoặc cập nhật hai block cuối, lớp chuẩn hóa cuối và head ở recipe R2. Tinh chỉnh có thể thích nghi biểu diễn nhưng cũng làm tăng khả năng khớp quá mức trên tập nhỏ. Vì R2 đồng thời đổi optimizer và thêm lật ngang so với R0, kết quả không được diễn giải như tác động riêng của việc mở hai block.

### D Phát hiện vùng và con người duyệt kết quả

MegaDetector tìm vùng animal, person hoặc vehicle, không trực tiếp xác định loài [6], [7]. Quy trình tách detector và classifier cho phép thử bộ phân loại khác mà giữ giao diện đầu ra chung. Demo dùng MDv5a.0.1, rồi phân loại từng box động vật. Theo tài liệu chính thức, dữ liệu huấn luyện MDv5a bao gồm SWG thông qua tập dữ liệu của MDv5b [7]. Vì thế, thử demo trên SWG không tạo ra một đánh giá detector độc lập.

Điểm softmax dùng để xếp hạng các lớp trong tập đã biết. Điểm cao không tự bảo đảm dự đoán đúng, còn điểm thấp không chứng minh có loài lạ. Demo dùng ngưỡng để chuyển kết quả sang trạng thái cần kiểm tra; người dùng có thể xác nhận, sửa nhãn hoặc ghi nhận bỏ sót. Báo cáo gọi các giá trị này là điểm dự đoán, không gọi là xác suất đã hiệu chỉnh.

## III Dữ liệu và phương pháp đề xuất

### A Kiểm kê và xây dựng tập so sánh

Metadata SWG của dự án có 2.039.657 bản ghi ảnh, 436.617 chuỗi và 982 địa điểm. Trang công bố nêu 101.659 box [1]; kiểm tra tọa độ của nhóm giữ 101.384 box hợp lệ trên 87.921 ảnh. Chênh lệch đến từ 275 box không đạt kiểm tra, không phải hai cách đếm cùng một tập box hợp lệ. File annotation còn có 32.178 bản ghi không chứa tọa độ box, được tách khỏi số box sử dụng.

Nhóm chuẩn hóa cách viết nhãn, chỉ giữ đường dẫn public, kích thước hợp lệ, đủ mã chuỗi và địa điểm, không có cờ corrupt, đúng một nhãn thuộc tám lớp đã chọn. Ảnh phải có ít nhất một box hợp lệ; mọi box đi kèm phải hợp lệ và nhất quán với nhãn ảnh. Các nhãn chưa xác định loài, ảnh nhiều loài và xung đột nhãn không đi vào tập so sánh. Sau lọc, manifest v1 có 31.589 ảnh đủ điều kiện; pilot gồm 4.000 ảnh được chọn để phù hợp tài nguyên nhóm [3].

Phép chia dùng seed 42, nhóm theo location và khảo sát 2.000 hoán vị PCG64 theo tiêu chí phân bố ảnh, chuỗi từng lớp. Việc chọn split chỉ sử dụng metadata, không dùng điểm mô hình. Pilot giữ 350/75/75 ảnh mỗi lớp cho train/validation/test. Trình tải hỗ trợ tiếp tục, ghi sự kiện, kiểm tra decode và hash; ảnh lỗi không được thay thế âm thầm. Tập comparison_v1 giữ đủ 4.000 ảnh và không thay split. Bảng I tổng hợp đơn vị đánh giá, trong đó crop không được coi là ảnh độc lập.

TABLE: BẢNG I. PHÂN BỐ TẬP SO SÁNH VÀ TRAIN MỞ RỘNG
| Tập | Ảnh | Crop GT | Chuỗi | Địa điểm |
| Train gốc | 2.800 | 3.125 | 2.277 | 458 |
| Validation | 600 | 680 | 508 | 102 |
| Test cũ | 600 | 680 | 495 | 98 |
| Train mở rộng | 4.246 | 4.729 | 3.723 | 540 |

Các tập không giao nhau về image_id, đường dẫn, seq_id và location theo kiểm tra manifest. Số địa điểm trong các hàng train gốc và train mở rộng có quan hệ bao hàm, không được cộng thành tổng. Dữ liệu có nhãn ảnh ở cấp chuỗi, nên tính nhất quán metadata và box chưa thay thế kiểm tra loài bởi chuyên gia. Cặp ảnh trùng nội dung đã ghi nhận trong Test cũ được giữ nguyên để bảo toàn tập khóa; không có thao tác xóa mẫu khó sau khi biết kết quả. Hình 1 minh họa khó khăn của đối tượng nhỏ trong ảnh đêm.

![Hình 1. Ảnh train SWG với box chuẩn minh họa động vật nhỏ trong ảnh đêm. Nguồn ảnh và annotation: SWG [1]. Đây không phải đầu ra dự đoán.](reports/tv3/annamite_striped_rabbit/01_cc0ef60f_bbox.jpg)

### B Mở rộng riêng dữ liệu huấn luyện

Nhóm tải 1.665 ảnh ứng viên từ phần train nguồn, kiểm decode, kích thước, SHA byte và SHA RGB, đồng thời đối chiếu với các tập bảo vệ. Kết quả giữ 1.446 ảnh và cách ly 219 ảnh: 5 ảnh trùng RGB chính xác, 191 ảnh nghi gần trùng và 23 ảnh mơ hồ khi rà trực quan. Kiểm tra gần trùng dùng pHash DCT 64 bit với khoảng cách không quá 4 và dHash ngang dọc 128 bit không quá 8. Đây là sàng lọc toàn ảnh; nền giống nhau có thể tạo cờ nghi vấn, nên 191 ảnh không được gọi là các bản trùng đã xác nhận.

Mẫu rà trực quan cố định gồm 80 ảnh, 10 ảnh mỗi lớp, có hỗ trợ của trợ lý AI. Nhóm cách ly cả ảnh khi chi tiết đối tượng không đủ để rà, không sửa nhãn theo dự đoán. Việc này chưa phải thẩm định chuyên gia cho toàn bộ dữ liệu. TV2 kiểm tra và phê duyệt bản train_expansion_w6_v1 trước thí nghiệm mở rộng. Validation và Test giữ nguyên byte, nhãn và split; 109 ảnh holdout được tải để kiểm tra chất lượng và trùng nội dung, chưa tạo thành Test mới [3].

TABLE: BẢNG II. TÁM LỚP VÀ SỐ ẢNH TRAIN SAU MỞ RỘNG
| ID | Nhãn lớp | Train mới | Val/Test mỗi tập |
| 0 | large_antlered_muntjac | 584 | 75 |
| 1 | annamite_striped_rabbit | 360 | 75 |
| 2 | sambar | 572 | 75 |
| 3 | chinese_serow | 514 | 75 |
| 4 | common_palm_civet | 536 | 75 |
| 5 | masked_palm_civet | 521 | 75 |
| 6 | silver_pheasant | 570 | 75 |
| 7 | eurasian_wild_pig | 589 | 75 |

Train tăng 51,64% số ảnh nhưng không còn cân bằng: lớp thỏ vằn chỉ thêm 10 ảnh, trong khi lớp nhiều nhất có 589 ảnh. R5/R6 giữ cách tính loss theo ảnh và không tự bổ sung trọng số lớp hoặc oversampling. Như vậy, bản dữ liệu mới có thể kiểm tra được và thay đổi dữ liệu được công bố rõ khi so sánh mô hình.

### C Quy trình phân loại và gộp nhiều vùng

Trong đánh giá bộ phân loại, B1 nhận toàn ảnh; B2 và DINOv3 dùng các box chuẩn GT của cùng ảnh cha. Với DINOv3, crop RGB được resize vuông 256 × 256 bằng bilinear có antialias ở kiểu uint8, sau đó chuyển float32 và chuẩn hóa ImageNet. Không tự xoay theo EXIF, không thêm padding. Class map, tọa độ crop và thứ tự mẫu được khóa cùng cấu hình.

Giả sử ảnh i có mᵢ vùng, mô hình trả vector logits zᵢⱼ cho vùng j. Điểm cấp ảnh được tính bằng trung bình vector softmax của mọi crop, rồi lấy lớp có điểm lớn nhất. Không loại crop vì điểm thấp hoặc chọn riêng crop dự đoán đúng. Nếu hòa điểm, chọn class ID nhỏ nhất. Biểu thức gộp và loss theo ảnh như sau:

EQ: sᵢ = (1/mᵢ) Σⱼ softmax(zᵢⱼ),    ŷᵢ = argmaxₖ sᵢₖ.    (1)

EQ: L = (1/N) Σᵢ [(1/mᵢ) Σⱼ CE(zᵢⱼ, yᵢ)].    (2)

Trong (2), N là số ảnh cha của batch; batch cuối dùng đúng số ảnh thực tế. Cách lấy trung bình trong ảnh rồi giữa các ảnh tránh để ảnh có nhiều box nhận trọng số lớn hơn chỉ vì số crop. Ngược lại, demo hiển thị top 3 riêng cho từng box do detector tìm thấy. Do đầu vào box khác nhau, kết quả đánh giá classifier không được dùng như accuracy của website.

### D Thiết kế thí nghiệm và tiêu chí đánh giá

R0 dùng backbone DINOv3 đóng băng, head Linear8, seed 42, SGD với learning rate 0,01, momentum 0,9 và weight decay 0,0001. Tối đa 50 epoch, patience 7, batch 32 ảnh cha; macro-F1 validation chọn checkpoint và hòa thì chọn epoch sớm hơn. R0 không dùng augmentation ngẫu nhiên. Đây là mốc DINOv3_LP_run01 của tuần 5.

Recipe R2 khởi tạo từ toàn bộ checkpoint R0, tinh chỉnh hai block cuối, final norm và head. AdamW dùng learning rate backbone 10⁻⁵, head 10⁻⁴, weight decay 0,01; bias và norm không decay. Cấu hình dùng warmup hai epoch rồi cosine, tối đa 20 epoch, patience 5, batch 16 ảnh cha và microbatch tám crop. Lật ngang xác suất 0,5 được áp dụng riêng từng crop; không lật dọc hoặc random crop. R2/R3/R4 dùng train gốc với seed 42/43/44. R5/R6 dùng train mở rộng với seed 42/43; R6 có trần ba giờ GPU sau điều chỉnh được duyệt.

Metric chính là macro-F1, bằng trung bình F1 của tám lớp; accuracy top 1 là metric bổ sung. Với mỗi lớp k, F1ₖ = 2TPₖ/(2TPₖ + FPₖ + FNₖ); trường hợp mẫu số bằng không nhận giá trị 0. Accuracy bằng số ảnh dự đoán đúng chia tổng số ảnh. Báo cáo thêm ma trận nhầm lẫn và support để tránh che khuất lớp khó. Trong ba seed của cùng recipe, độ lệch chuẩn mẫu được tính với mẫu số n − 1 và không được gọi là khoảng tin cậy.

Thử nghiệm chạy FP32, deterministic, tắt AMP và TF32; pin phiên bản thư viện và mã DINOv3. Nhóm lưu config, checkpoint, log epoch, class map, hash và vector dự đoán. TV2 nạp mô hình trong tiến trình mới để đối chiếu độc lập. Ràng buộc tối đa sáu lượt chính thức tính cả lượt thất bại nhằm ghi đầy đủ lịch sử thử nghiệm. Các phép so sánh tuần 5–6 chỉ dùng validation; báo cáo không tự mở lại Test để chọn mô hình.

### E Thiết kế ứng dụng và quy trình duyệt

Ứng dụng nạp tối đa 10 ảnh mỗi lô, chạy MegaDetector ở kích thước 1.280 và ngưỡng 0,20, cắt vùng động vật rồi gọi classifier đã chọn. Mô hình được cache theo định danh trọng số, cấu hình, tiền xử lý, source, vendor và thiết bị. Kiểm tra toàn vẹn thất bại phải báo lỗi rõ; hệ thống không âm thầm đổi sang mô hình khác. B2 giữ vai trò mặc định, DINOv3 là lựa chọn tường minh.

Mỗi box hiển thị ba lớp đứng đầu cùng điểm dự đoán. Điểm dưới 0,70 chuyển sang cần kiểm tra, không tạo nhãn loài lạ. Ảnh hỏng, lỗi mô hình và không phát hiện được box là những trạng thái khác nhau. Người dùng có thể ghi nhận động vật bị bỏ sót, lưu bản duyệt có phiên bản và xuất CSV/JSON từ dữ liệu đã lưu. Nhãn do người dùng sửa trong demo không tự ghi ngược vào nhãn train, validation hoặc test đã khóa.

## IV Thực nghiệm và thảo luận

### A Diễn biến huấn luyện R6

Nhật ký R6_attempt01 lưu đủ 18 epoch, gồm train loss, validation loss, accuracy và macro-F1 validation. Hình 2–3 lấy trực tiếp các giá trị này, không làm trơn hoặc bổ sung điểm giả. R6 khởi tạo từ checkpoint R0 đã huấn luyện head, nên accuracy validation ở epoch đầu đạt 84,33%; đây không phải quá trình học từ trọng số ngẫu nhiên [3].

![Hình 2. Train loss và validation loss của R6 qua 18 epoch. Đường dọc đánh dấu checkpoint được chọn ở epoch 13. Nguồn: train_log.json của R6_attempt01 [3].](outputs/report_20261113/assets_6pages/r6_loss.png)

Train loss giảm từ 0,4306 xuống 0,2220; validation loss giảm từ 0,4833 xuống 0,4225 ở epoch cuối, thấp nhất 0,4211 tại epoch 13. Cả hai dùng cross-entropy trung bình theo ảnh cha. Tuy nhiên, train loss là trung bình trong quá trình cập nhật tham số và có lật ngang ngẫu nhiên; validation loss được tính cuối epoch trong chế độ đánh giá. Vì vậy, khoảng cách hai đường không phải phép đo thuần túy của mức khớp quá mức trên cùng điều kiện đầu vào.

![Hình 3. Accuracy và macro-F1 của R6 trên cùng 600 ảnh validation ở từng epoch. Trục tung phóng khoảng 83–88% để quan sát dao động. Không có đường train accuracy vì nhật ký không lưu chỉ số này.](outputs/report_20261113/assets_6pages/r6_validation_metrics.png)

Accuracy đạt 86,50% ở cả epoch 11 và 13, nhưng macro-F1 lần lượt là 86,39% và 86,42%; quy tắc chọn theo macro-F1 giữ epoch 13. Sau đó train loss tiếp tục giảm trong khi macro-F1 validation dao động và không vượt mốc tốt nhất. Lượt chạy dừng sau epoch 18, ứng với năm epoch không cải thiện. Kết quả cuối epoch 18 là accuracy 86,33%, macro-F1 86,24%; các số công bố cho R6 trong Bảng III thuộc checkpoint tốt nhất, không phải checkpoint cuối. Diễn biến này ủng hộ việc chọn điểm dừng bằng validation thay vì chỉ dựa vào loss huấn luyện thấp nhất, nhưng chưa chứng minh khả năng tổng quát hóa trên Test.

### B Kết quả trên tập validation cố định

Bảng III dùng cùng 600 ảnh validation, 75 ảnh mỗi lớp. B1 nhận toàn ảnh; các mốc còn lại nhận 680 GT crop rồi gộp ở cấp ảnh. B1 là kết quả lịch sử, không được chạy lại trong lần tổng hợp này. R0–R4 dùng train 2.800 ảnh, còn R6 dùng 4.246 ảnh. Vì vậy, cột dữ liệu huấn luyện là một phần của điều kiện so sánh, không chỉ là thông tin bổ sung.

TABLE: BẢNG III. KẾT QUẢ PHÂN LOẠI TRÊN 600 ẢNH VALIDATION
| Mô hình | Train | Đúng | Acc % | F1 macro % |
| B1 toàn ảnh | 2.800 | 339 | 56,50 | 56,25 |
| B2 GT crop | 2.800 | 448 | 74,67 | 74,55 |
| R0 DINO LP | 2.800 | 507 | 84,50 | 84,44 |
| R1 seed 42 | 2.800 | 501 | 83,50 | 83,39 |
| R2 seed 42 | 2.800 | 511 | 85,17 | 85,07 |
| R3 seed 43 | 2.800 | 506 | 84,33 | 84,28 |
| R4 seed 44 | 2.800 | 511 | 85,17 | 85,06 |
| R6 seed 43 | 4.246 | 519 | 86,50 | 86,42 |

![Hình 4. Accuracy và macro-F1 của các mô hình trên cùng 600 ảnh validation. B1 dùng toàn ảnh, các mốc còn lại dùng GT crop; R6* dùng train mở rộng 4.246 ảnh, các mốc khác dùng 2.800 ảnh. Chi tiết điều kiện và số liệu ở Bảng III [3].](outputs/report_20261113/assets_6pages/validation_comparison.png)

B2 cao hơn B1 18,30 điểm phần trăm macro-F1, phù hợp với giả thuyết vùng động vật giúp giảm ảnh hưởng của nền trong cấu hình đang xét. R0 tăng thêm 9,89 điểm phần trăm macro-F1 so với B2 và đúng thêm 59 ảnh. R1 ghép đặc trưng không cải thiện R0, cho thấy tăng chiều biểu diễn không mặc nhiên tốt hơn. Recipe R2 qua ba seed đạt accuracy trung bình 84,89% ± 0,48 điểm phần trăm và macro-F1 84,80% ± 0,46. Mức tăng trung bình so với R0 còn nhỏ; không chỉ chọn seed cao nhất để đại diện.

R6 hoàn thành 18 epoch, checkpoint tốt nhất ở epoch 13. Trên validation, R6 tăng 12 ảnh đúng so với R0, tương ứng +2,00 điểm phần trăm accuracy và +1,98 điểm phần trăm macro-F1. So sánh từng ảnh có 500 ảnh cả hai đúng, 74 ảnh cả hai sai, 19 ảnh R0 sai/R6 đúng và 7 ảnh R0 đúng/R6 sai. Vì tập train thay đổi và R6 chỉ có một seed hoàn thành, kết quả này chưa chứng minh cải thiện ổn định qua nhiều seed hoặc tác động riêng của mở rộng dữ liệu.

Mục tiêu accuracy 88% tương ứng 528/600 ảnh đúng. R6 đạt 519 ảnh, còn thiếu chín ảnh trên validation hiện tại. Không sửa nhãn, chia lại tập hoặc loại ảnh khó để đạt chỉ tiêu. R5 bị lỗi quyền ghi tệp Windows tại epoch 14, được ghi FAILED và không tiếp tục; điểm trung gian không xuất hiện trong Bảng III và R5 không được tính là seed hoàn thành.

### C Nhầm lẫn theo lớp và giới hạn dữ liệu

Hình 5 thể hiện số ảnh với hàng là nhãn thật, cột là dự đoán, theo ID ở Bảng II. R6 nhận đúng 54/75 ảnh lớp 0 và 57/75 ảnh lớp 5, thấp hơn 72/75 của lớp 1 và lớp 6. Có 10 ảnh mang lớn bị nhận thành sambar; hai lớp cầy nhầm trực tiếp 8 ảnh theo mỗi chiều. Đây là các mẫu nhầm quan sát từ dự đoán, chưa chứng minh nguyên nhân là nhãn sai hoặc đặc điểm thị giác cụ thể của từng ảnh.

![Hình 5. Ma trận nhầm lẫn R6 trên validation. Hàng là nhãn thật, cột là nhãn dự đoán; ID lớp theo Bảng II, mỗi hàng 75 ảnh.](outputs/report_20261113/assets/confusion_r6.png)

![Hình 6. Precision, recall và F1 của từng lớp ở checkpoint R6 được chọn. Mỗi lớp có 75 ảnh validation; ID theo Bảng II. Nguồn: validation.json của R6_attempt01 [3].](outputs/report_20261113/assets_6pages/r6_per_class_metrics.png)

Hình 6 bổ sung góc nhìn theo lớp cho accuracy tổng thể. Precision cho biết tỷ lệ dự đoán đúng trong các ảnh được gán vào một lớp, còn recall cho biết tỷ lệ tìm đúng trong các ảnh thật thuộc lớp đó. F1 kết hợp hai chỉ số, tránh diễn giải riêng một giá trị cao. Các lớp có cùng 75 ảnh nên macro-recall bằng accuracy ở phép đánh giá này; macro-F1 vẫn khác do precision và recall của từng lớp không bằng nhau. Ví dụ, lớp mang lớn có recall 72,00%, nghĩa là còn bỏ nhầm 21 trong 75 ảnh sang các lớp khác, dù accuracy chung đạt 86,50%. Đây là bỏ nhầm của bộ phân loại khi đã có GT box, khác với detector không tìm được vùng động vật.

So với R0, R6 tăng số ảnh đúng theo class ID lần lượt là 0, 1, 5, 1, 1, 1, 0, 3. Tuy vậy, cặp cầy nhầm trực tiếp tăng từ 13 lên 16 ảnh. Accuracy chung tăng không có nghĩa mọi loại nhầm lẫn đều giảm. Các trường hợp tối, mờ, đối tượng nhỏ và bị che cần được chuyên gia rà để xác định nguyên nhân, thay vì suy luận nhãn sai chỉ từ việc mô hình dự đoán khác metadata.

Mỗi lớp validation chỉ có 75 ảnh và các ảnh còn phụ thuộc trong chuỗi. Vì vậy, 600 ảnh không tương đương 600 quan sát thực địa độc lập. Các lớp ít dữ liệu ngoài tám lớp chưa được đánh giá; chẳng hạn nguồn đủ điều kiện ban đầu chỉ có 27 ảnh owstons_civet và 16 ảnh sun_bear. Việc chưa đưa các lớp này vào mô hình phản ánh phạm vi dữ liệu, không chứng minh hệ thống có thể nhận dạng chúng.

### D Tái lập và kết quả test đã có

TV2 kiểm tra gói R6, nạp checkpoint trong tiến trình riêng và suy luận lại toàn bộ 680 crop của 600 ảnh. Trên runtime đã pin, 5.440 logits crop, 5.440 điểm softmax crop và 4.800 điểm cấp ảnh khớp tuyệt đối; không đổi nhãn dự đoán và metric. Máy replay sử dụng RTX 4060 Laptop, Python 3.12.10, PyTorch 2.6.0+cu124 và torchvision 0.21.0+cu124. Kết quả xác nhận khả năng tái lập suy luận trong điều kiện này, không chứng minh mọi CPU/GPU đều cho giá trị từng phần tử giống nhau [3].

Lượt huấn luyện chính thức R6 tiêu thụ khoảng 2,255 giờ GPU. Tổng sổ theo dõi TV3, gồm các phiên liên quan và đối soát R5 thất bại, là 6,331 giờ trong ngân sách 12 giờ; sáu trên sáu lượt chính thức đã sử dụng. Con số tổng này không phải thời gian huấn luyện riêng của R6. B2 còn thiếu một phần provenance huấn luyện gốc, dù suy luận checkpoint đã được kiểm tra; báo cáo không đồng nhất hai mức chứng cứ này.

Test chính thức đã có từ tuần 4 chỉ áp dụng cho B2: 438/600 ảnh đúng, accuracy 73,00% và macro-F1 72,63%. Đây là tập khác với validation ở Bảng III. DINOv3 chưa có phép đánh giá Test độc lập, nên không lấy 86,50% trừ 73,00% để tuyên bố cải thiện trên test. Validation đã được dùng nhiều lần để lựa chọn cấu hình và epoch, do đó có nguy cơ ước lượng lạc quan. Những kết quả này cần được gọi đúng là kết quả phát triển mô hình.

### E Ứng dụng và chi phí suy luận

Các phần tuần 6 đã được tích hợp vào main. Bộ kiểm thử tích hợp ghi nhận 551/551 kiểm thử đạt; đây là bằng chứng kiểm tra phần mềm, không phải số mẫu đánh giá mô hình. TV4 kiểm tra adapter R6 với đường suy luận gốc trên cùng CPU, runtime và batch, có bằng chứng giao diện nhiều kích thước cùng tình huống lỗi. B2 vẫn mặc định; R6 là ứng viên người dùng chọn rõ ràng [3]. Hình 7 minh họa màn hình kết quả và duyệt nhãn trong đợt QA của TV4.

![Hình 7. Trích màn hình kết quả và duyệt nhãn R6. Bằng chứng QA của TV4 ngày 11/11/2026, ghi trước mốc tích hợp cuối; nhãn demo chưa phải xác nhận của chuyên gia [3].](reports/tv4_w6_r6/evidence/desktop.png)

Benchmark dùng CPU Intel i5-12450H, RAM 15,71 GiB, Windows 11, PyTorch 2.8.0 CPU, bốn luồng tính toán và một luồng interop. Cùng 24 ảnh train, ba ảnh mỗi lớp, chạy hai vòng warm tạo 48 request cho mỗi mô hình. Cỡ lô ảnh bằng 1, microbatch classifier bằng 8, crop 256 × 256. Bảng IV ghi thời gian pipeline; phép đo không gồm HTTP, upload, hiển thị trình duyệt, ghi nhật ký hoặc thời gian người duyệt.

TABLE: BẢNG IV. THỜI GIAN PIPELINE WARM TRÊN CPU
| Mô hình | Mean giây | p50 giây | p95 giây |
| R0 DINO LP | 6,482 | 4,433 | 11,601 |
| R2 | 7,529 | 8,592 | 12,247 |
| R6 | 10,961 | 10,315 | 13,591 |

Mỗi mô hình có bốn request không phát hiện box và tổng 50 box trong 48 request; các trường hợp này vẫn được ghi vào log. Không có box không đồng nghĩa ảnh trống, và benchmark không cung cấp tỷ lệ bỏ sót detector vì chưa đối chiếu đầy đủ với nhãn phát hiện. Trung bình classifier R6 là 0,732 giây, detector 9,837 giây; detector chiếm phần lớn thời gian trong phép đo này. Tổng 144 request của ba mô hình chỉ xuất phát từ 24 ảnh, không phải 144 ảnh độc lập.

Thứ tự đo R0, R2 rồi R6 trên laptop không được ngẫu nhiên hóa và chưa kiểm soát nhiệt độ hoặc trạng thái nguồn điện. Thời gian detector dao động dù geometry và điểm detector khớp ở các request ghép cặp. Vì vậy, không quy toàn bộ chênh lệch thời gian cho kiến trúc classifier hoặc ngoại suy sang GPU. Đo tốc độ ở đây phục vụ mô tả khả năng vận hành demo trong cấu hình cụ thể.

## V Kết luận và hướng phát triển

Đồ án đã xây dựng quy trình có thể kiểm tra từ metadata SWG đến dữ liệu so sánh, mô hình và ứng dụng duyệt kết quả. Trên cùng 600 ảnh validation với GT box, DINOv3 LP đạt macro-F1 84,44%; ứng viên R6 đạt 86,42% và accuracy 86,50% sau tinh chỉnh với train mở rộng. Checkpoint R6 đã được tái lập độc lập và tích hợp dưới dạng tùy chọn. Kết quả cho thấy hướng sử dụng biểu diễn tiền huấn luyện có triển vọng trong phạm vi tám lớp, đồng thời chưa đạt mục tiêu accuracy 88%.

Giới hạn chính là thiếu Test độc lập cho DINOv3, tái sử dụng validation, chỉ một seed hoàn thành trên train mở rộng và đánh giá classifier dựa trên box chuẩn. Nhãn chưa được chuyên gia xác nhận toàn bộ; phép chia không gian và sàng lọc trùng lặp không loại bỏ mọi nguồn phụ thuộc. Demo còn phụ thuộc MegaDetector đã dùng SWG khi huấn luyện, và điểm dự đoán chưa được hiệu chỉnh.

Hướng phát triển ưu tiên là khóa mô hình trước khi đánh giá một tập ngoài địa điểm huấn luyện có đủ hỗ trợ từng lớp, bổ sung rà nhãn bởi chuyên gia và đo toàn luồng detector–classifier với cả trường hợp bỏ sót. Khi có ngân sách thí nghiệm mới, nhóm cần thêm seed trên train mở rộng, kiểm tra hiệu chỉnh điểm trên dữ liệu riêng và đo lại tốc độ theo thứ tự ngẫu nhiên. Các bước này được đề xuất cho nghiên cứu tiếp theo; báo cáo hiện tại chỉ công bố các kết quả đã có bằng chứng.

## Tài liệu tham khảo

[1] SWG, “Northern and Central Annamites Camera Traps 2.0,” IUCN SSC Asian Wild Cattle Specialist Group’s Saola Working Group, tập dữ liệu, 2021. [Trực tuyến]. Có tại: https://lila.science/datasets/swg-camera-traps. Truy cập: 13/11/2026.

[2] S. Beery, G. Van Horn và P. Perona, “Recognition in Terra Incognita,” trong Proc. ECCV, 2018, tr. 456–473. Có tại: https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html.

[3] Nhóm CameraTrapML, “Mã nguồn, manifest, cấu hình và báo cáo kiểm định,” phiên bản bda4eaa6bbc185420680ab00887dddb7b74b88dd, 2026. [Trực tuyến]. Có tại: https://github.com/huyryan220806/Camera-Trap-ML/tree/bda4eaa6bbc185420680ab00887dddb7b74b88dd.

[4] K. He, X. Zhang, S. Ren và J. Sun, “Deep Residual Learning for Image Recognition,” trong Proc. IEEE CVPR, 2016, tr. 770–778, doi: 10.1109/CVPR.2016.90.

[5] O. Siméoni và cộng sự, “DINOv3,” arXiv:2508.10104, 2025, doi: 10.48550/arXiv.2508.10104.

[6] S. Beery, D. Morris và S. Yang, “Efficient Pipeline for Camera Trap Image Review,” arXiv:1907.06772, 2019, doi: 10.48550/arXiv.1907.06772.

[7] D. Morris và các tác giả MegaDetector, “MegaDetector documentation,” phần phiên bản và dữ liệu huấn luyện MDv5a. [Trực tuyến]. Có tại: https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md. Truy cập: 13/11/2026.
