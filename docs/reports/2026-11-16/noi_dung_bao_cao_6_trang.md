# Ứng dụng học máy trong giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera

TÓM TẮT: Ảnh bẫy camera hỗ trợ giám sát động vật nhưng đòi hỏi nhiều công sức phân loại. Nghiên cứu này xây dựng một quy trình quản lý dữ liệu, so sánh bộ phân loại và duyệt kết quả cho tám lớp động vật từ SWG. Nhóm khóa tập so sánh gồm 4.000 ảnh, chia theo địa điểm và kiểm tra giao nhau của chuỗi; sau đó bổ sung 1.446 ảnh vào riêng tập huấn luyện. Các mô hình ResNet18 và DINOv3 được đánh giá trên cùng 600 ảnh validation. DINOv3 đóng băng kết hợp bộ phân loại tuyến tính đạt accuracy 84,50% và macro-F1 84,44%. Ứng viên R6 tinh chỉnh hai block cuối với dữ liệu mở rộng đạt 86,50% và 86,42%, được một thành viên khác tái lập từ checkpoint. Ứng dụng kết hợp MegaDetector, dự đoán top 3 và bước duyệt thủ công. Kết quả chỉ phản ánh phân loại trên vùng chuẩn, chưa phải độ chính xác toàn hệ thống hoặc test độc lập của DINOv3. Nghiên cứu cung cấp bằng chứng thực nghiệm có thể kiểm tra và chỉ ra giới hạn về dữ liệu, nhầm lẫn giữa lớp và chi phí suy luận.

TỪ KHÓA: ảnh bẫy camera, SWG, phân loại động vật, DINOv3, học chuyển giao, kiểm soát dữ liệu.

## I Giới thiệu

### A Bối cảnh và nghiên cứu liên quan

Ảnh bẫy camera giúp ghi nhận động vật khi ít có sự hiện diện của con người, nhưng khối lượng dữ liệu lớn làm tăng nhu cầu rà ảnh. SWG cung cấp 2.039.657 ảnh tại Việt Nam và Lào thuộc Bắc và Trung Trường Sơn [1]. Trong ảnh thực địa, động vật có thể nhỏ, bị che, mờ hoặc xuất hiện trong điều kiện hồng ngoại. Cùng camera còn tạo nhiều ảnh có nền giống nhau; chia ngẫu nhiên từng ảnh có thể làm phép đánh giá lạc quan.

Bài toán đã có những kết quả đáng kể. Norouzzadeh và cộng sự dùng học sâu để nhận loài, đếm và mô tả động vật trên ảnh Serengeti [2]. Beery và cộng sự nghiên cứu nhận dạng tại địa điểm chưa thấy, chỉ ra thách thức chuyển miền bối cảnh [3]; một công trình tiếp theo tách detector tổng quát và classifier theo dự án để hỗ trợ rà ảnh [4]. DINOv3 cung cấp biểu diễn thị giác tự giám sát có thể chuyển sang tác vụ mới [5]. Tuy nhiên, các công trình này chưa tự xác định mô hình và cách thích nghi phù hợp với tám lớp, phép chia địa điểm và luồng duyệt SWG của nhóm. Đây là động lực kiểm chứng thực nghiệm, không phải tuyên bố chưa có ai nghiên cứu nhận dạng động vật.

### B Bài toán và mục tiêu

Cho ảnh xᵢ có nhãn yᵢ thuộc tám lớp, tập box chuẩn và metadata chuỗi, địa điểm, nhóm học bộ phân loại fθ để dự đoán loài tại địa điểm không xuất hiện trong train. Mỗi ảnh nghiên cứu có một loài xác định và có thể có nhiều box cùng loài. Ở ứng dụng, box phải được detector tìm trước, sau đó classifier đưa ra top 3 cho từng vùng và người dùng duyệt kết quả. Hai điều kiện đầu vào này cần được đánh giá riêng.

Mục tiêu chính là xây dựng và đánh giá công cụ gợi ý loài có thể hỗ trợ người rà ảnh. Các mục tiêu phụ là tạo tập so sánh có phiên bản và kiểm rò rỉ; so sánh mô hình trên cùng ảnh đủ điều kiện; tích hợp nhiều box, điểm dự đoán, duyệt nhãn và log tốc độ. Mang lớn và thỏ vằn là hai lớp trọng tâm; các lớp còn lại tạo tình huống phân biệt. Không phải mọi lớp có cùng tình trạng bảo tồn. Nghiên cứu chưa nhận dạng cá thể, ước lượng quần thể hoặc xác nhận loài chưa biết.

### C Câu hỏi và đóng góp nghiên cứu

RQ1: Khi tập trung vào con vật thay vì toàn ảnh, nhóm có nhận loài tốt hơn không? RQ2: DINOv3 và các cách thích nghi cải thiện đến đâu so với mốc ResNet18? RQ3: Mô hình có thể vận hành trong luồng gợi ý và duyệt ảnh có truy vết không? Hai câu đầu dùng so sánh định lượng; câu cuối dùng bằng chứng chức năng và tốc độ, chưa đo thời gian lao động tiết kiệm cho chuyên gia.

Đóng góp gồm manifest khóa theo nhóm địa điểm, thí nghiệm có cấu hình và dự đoán đối chiếu được, cùng ứng dụng duyệt kết quả. Báo cáo dùng snapshot bda4eaa ngày 13/11/2026 [6], đến R6, trước thử nghiệm R7 và các thay đổi sau đó. Dùng mô hình nền tảng hiện đại chưa phải bằng chứng hệ thống đạt SOTA trên SWG.

## II Cơ sở lý thuyết và khoảng trống nghiên cứu

### A Khái niệm và đơn vị đánh giá

Phát hiện đối tượng xác định vị trí bằng bounding box, còn phân loại gán một nhãn loài. GT box là tọa độ chuẩn từ annotation; crop là vùng ảnh cắt theo box. Ảnh cha là đơn vị được gán nhãn và báo cáo metric, khác số crop. Chuỗi gồm các ảnh liên quan một sự kiện; địa điểm là vị trí camera. Các đơn vị này có mức phụ thuộc khác nhau, nên cần giữ chuỗi và địa điểm trong cùng split [3].

Học chuyển giao dùng trọng số học trước cho tác vụ mới. Học tự giám sát mô tả cách học biểu diễn từ tín hiệu tạo từ dữ liệu mà không cần nhãn loài của đồ án. Linear probe (LP) đóng băng backbone và chỉ học head tuyến tính; fine-tuning cập nhật thêm một phần backbone. Những thuật ngữ này mô tả cách học, không mặc nhiên xác định mô hình nào tốt hơn.

### B ResNet và kiến trúc DINOv3

ResNet dùng kết nối phần dư y = F(x) + x để hỗ trợ tối ưu mạng sâu [7]. Nhóm chọn ResNet18 khởi tạo ImageNet cho B1 toàn ảnh và B2 GT crop. Vision Transformer (ViT) chuyển các patch ảnh thành token rồi dùng self-attention và MLP để trao đổi, biến đổi thông tin [8]. DINOv3 học biểu diễn tự giám sát; Gram anchoring giúp duy trì quan hệ đặc trưng patch trong tiền huấn luyện dài [5]. Nhóm kế thừa checkpoint công bố, không tự chạy lại tiền huấn luyện hoặc Gram anchoring.

Hình 1a tóm lược tiền huấn luyện: student học bằng gradient, teacher cập nhật qua trung bình trượt mũ (EMA). DINO dùng tín hiệu mức ảnh, iBOT mức patch, DKoleo phân tán đặc trưng; bước refinement thêm Gram loss với Gram teacher từ checkpoint trước [5]. ViT-S/16 được Meta chưng cất từ mô hình lớn. Nhóm nạp trọng số này để học chuyển giao, không huấn luyện lại cặp teacher–student.

Hình 1b mô tả ViT-S/16 theo implementation pin 6876159 [9]. Crop 256 × 256 tạo 256 patch, thêm CLS và bốn register thành 261 token, mỗi token 384 chiều. Backbone có 12 block, sáu attention head, RoPE và MLP ratio 4. Sau LayerNorm cuối, CLS 384 chiều đi qua head Linear8. R0 chỉ học head; R1 nối CLS với mean patch thành 768 chiều; fine-tuning mở hai block cuối, final norm và head.

![Hình 1. (a) Cơ chế tự giám sát DINOv3, mũi tên vòng là cập nhật student. (b) Mạng phân loại của nhóm. Vẽ lại từ [5], [9] và cấu hình [6]; hai phần thuộc hai giai đoạn học khác nhau.](outputs/report_20261116/assets/dino_architecture.png)

### C Khoảng trống và giả thuyết áp dụng

Ba điểm cần kiểm chứng là khả năng chuyển kết quả từ dữ liệu khác sang địa điểm SWG mới; lựa chọn giữa LP, ghép đặc trưng và fine-tuning; và khoảng cách giữa phân loại khi đã có GT box với ứng dụng phải tự tìm vùng. Nhóm đáp ứng bằng phép chia theo địa điểm, đối chứng trên cùng ảnh cha và tách kiểm định classifier khỏi kiểm tra demo. Giả thuyết làm việc là GT crop và biểu diễn tiền huấn luyện có thể hỗ trợ nhận loài, nhưng phải được kiểm chứng trong điều kiện cụ thể.

MegaDetector dự đoán vùng animal, person và vehicle, không trực tiếp nhận loài [4], [10]. MDv5a đã dùng SWG trong dữ liệu huấn luyện theo tài liệu chính thức [10]; do đó demo trên SWG không đánh giá detector độc lập. Điểm softmax dùng xếp hạng các lớp đã biết, chưa phải xác suất đã hiệu chỉnh [11]. Điểm thấp không chứng minh có loài lạ, nên ứng dụng cần bước người dùng duyệt.

## III Dữ liệu và phương pháp đề xuất

Phương pháp gồm kiểm điều kiện dữ liệu, khóa split, huấn luyện theo cấu hình, chọn checkpoint bằng validation, khóa trọng số và kiểm định suy luận độc lập (Hình 2). Mỗi bước lưu manifest hoặc log; mẫu lỗi được ghi rõ thay vì thay split hay sửa nhãn để tăng điểm. Đánh giá Test độc lập sau khóa mô hình là bước cần bổ sung cho DINOv3, không được coi là đã hoàn thành trong báo cáo này.

![Hình 2. Flowchart nghiên cứu. Hình thoi là điều kiện, chữ nhật là xử lý, bình hành là dữ liệu, elip là điểm đầu/cuối. Nhánh loại ghi lý do; replay không thay cho Test mới.](outputs/report_20261116/assets/research_flow.png)

### A Kiểm kê và xây dựng tập so sánh

Metadata SWG của dự án có 2.039.657 bản ghi ảnh, 436.617 chuỗi và 982 địa điểm. Trang công bố nêu 101.659 box [1]; kiểm tra tọa độ của nhóm giữ 101.384 box hợp lệ trên 87.921 ảnh. Chênh lệch đến từ 275 box không đạt kiểm tra, không phải hai cách đếm cùng một tập box hợp lệ. File annotation còn có 32.178 bản ghi không chứa tọa độ box, được tách khỏi số box sử dụng.

Nhóm chuẩn hóa cách viết nhãn, chỉ giữ đường dẫn public, kích thước hợp lệ, đủ mã chuỗi và địa điểm, không có cờ corrupt, đúng một nhãn thuộc tám lớp đã chọn. Ảnh phải có ít nhất một box hợp lệ; mọi box đi kèm phải hợp lệ và nhất quán với nhãn ảnh. Các nhãn chưa xác định loài, ảnh nhiều loài và xung đột nhãn không đi vào tập so sánh. Sau lọc, manifest v1 có 31.589 ảnh đủ điều kiện; pilot gồm 4.000 ảnh được chọn để phù hợp tài nguyên nhóm [6].

Phép chia dùng seed 42, nhóm theo location và khảo sát 2.000 hoán vị PCG64 theo tiêu chí phân bố ảnh, chuỗi từng lớp. Việc chọn split chỉ sử dụng metadata, không dùng điểm mô hình. Pilot giữ 350/75/75 ảnh mỗi lớp cho train/validation/test. Trình tải hỗ trợ tiếp tục, ghi sự kiện, kiểm tra decode và hash; ảnh lỗi không được thay thế âm thầm. Tập comparison_v1 giữ đủ 4.000 ảnh và không thay split. Bảng I tổng hợp đơn vị đánh giá, trong đó crop không được coi là ảnh độc lập.

TABLE: BẢNG I. PHÂN BỐ TẬP SO SÁNH VÀ TRAIN MỞ RỘNG
| Tập | Ảnh | Crop GT | Chuỗi | Địa điểm |
| Train gốc | 2.800 | 3.125 | 2.277 | 458 |
| Validation | 600 | 680 | 508 | 102 |
| Test cũ | 600 | 680 | 495 | 98 |
| Train mở rộng | 4.246 | 4.729 | 3.723 | 540 |

Các tập không giao nhau về image_id, đường dẫn, seq_id và location theo kiểm tra manifest. Số địa điểm trong các hàng train gốc và train mở rộng có quan hệ bao hàm, không được cộng thành tổng. Dữ liệu có nhãn ảnh ở cấp chuỗi, nên tính nhất quán metadata và box chưa thay thế kiểm tra loài bởi chuyên gia. Cặp ảnh trùng nội dung đã ghi nhận trong Test cũ được giữ nguyên để bảo toàn tập khóa; không có thao tác xóa mẫu khó sau khi biết kết quả. Hình 3 minh họa khó khăn của đối tượng nhỏ trong ảnh đêm.

![Hình 3. Ảnh train SWG với box chuẩn minh họa động vật nhỏ trong ảnh đêm. Nguồn ảnh và annotation: SWG [1]. Đây không phải đầu ra dự đoán.](reports/tv3/annamite_striped_rabbit/01_cc0ef60f_bbox.jpg)

### B Mở rộng riêng dữ liệu huấn luyện

Nhóm tải 1.665 ảnh ứng viên từ phần train nguồn, kiểm decode, kích thước, SHA byte và SHA RGB, đồng thời đối chiếu với các tập bảo vệ. Kết quả giữ 1.446 ảnh và cách ly 219 ảnh: 5 ảnh trùng RGB chính xác, 191 ảnh nghi gần trùng và 23 ảnh mơ hồ khi rà trực quan. Kiểm tra gần trùng dùng pHash DCT 64 bit với khoảng cách không quá 4 và dHash ngang dọc 128 bit không quá 8. Đây là sàng lọc toàn ảnh; nền giống nhau có thể tạo cờ nghi vấn, nên 191 ảnh không được gọi là các bản trùng đã xác nhận.

Mẫu rà trực quan cố định gồm 80 ảnh, 10 ảnh mỗi lớp, có hỗ trợ của trợ lý AI. Nhóm cách ly cả ảnh khi chi tiết đối tượng không đủ để rà, không sửa nhãn theo dự đoán. Việc này chưa phải thẩm định chuyên gia cho toàn bộ dữ liệu. TV2 kiểm tra và phê duyệt bản train_expansion_w6_v1 trước thí nghiệm mở rộng. Validation và Test giữ nguyên byte, nhãn và split; 109 ảnh holdout được tải để kiểm tra chất lượng và trùng nội dung, chưa tạo thành Test mới [6].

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

![Hình 4. Flowchart ứng dụng. Mỗi box có top 3; s là điểm top 1. Không có box vẫn chuyển được tới người duyệt để ghi bỏ sót; lỗi ảnh và lỗi mô hình được ghi riêng.](outputs/report_20261116/assets/application_flow.png)

## IV Thực nghiệm và thảo luận

### A Diễn biến huấn luyện R6

Nhật ký R6_attempt01 lưu đủ 18 epoch, gồm train loss, validation loss, accuracy và macro-F1 validation. Hình 5–6 lấy trực tiếp các giá trị này, không làm trơn hoặc bổ sung điểm giả. R6 khởi tạo từ checkpoint R0 đã huấn luyện head, nên accuracy validation ở epoch đầu đạt 84,33%; đây không phải quá trình học từ trọng số ngẫu nhiên [6].

![Hình 5. Train loss và validation loss của R6 qua 18 epoch. Đường dọc đánh dấu checkpoint được chọn ở epoch 13. Nguồn: train_log.json của R6_attempt01 [6].](outputs/report_20261113/assets_6pages/r6_loss.png)

Train loss giảm từ 0,4306 xuống 0,2220; validation loss giảm từ 0,4833 xuống 0,4225 ở epoch cuối, thấp nhất 0,4211 tại epoch 13. Cả hai dùng cross-entropy trung bình theo ảnh cha. Tuy nhiên, train loss là trung bình trong quá trình cập nhật tham số và có lật ngang ngẫu nhiên; validation loss được tính cuối epoch trong chế độ đánh giá. Vì vậy, khoảng cách hai đường không phải phép đo thuần túy của mức khớp quá mức trên cùng điều kiện đầu vào.

![Hình 6. Accuracy và macro-F1 của R6 trên cùng 600 ảnh validation ở từng epoch. Trục tung phóng khoảng 83–88% để quan sát dao động. Không có đường train accuracy vì nhật ký không lưu chỉ số này.](outputs/report_20261113/assets_6pages/r6_validation_metrics.png)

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

B2 cao hơn B1 18,30 điểm phần trăm macro-F1, phù hợp với giả thuyết vùng động vật giúp giảm ảnh hưởng của nền trong cấu hình đang xét. R0 tăng thêm 9,89 điểm phần trăm macro-F1 so với B2 và đúng thêm 59 ảnh. R1 ghép đặc trưng không cải thiện R0, cho thấy tăng chiều biểu diễn không mặc nhiên tốt hơn. Recipe R2 qua ba seed đạt accuracy trung bình 84,89% ± 0,48 điểm phần trăm và macro-F1 84,80% ± 0,46. Mức tăng trung bình so với R0 còn nhỏ; không chỉ chọn seed cao nhất để đại diện.

R6 hoàn thành 18 epoch, checkpoint tốt nhất ở epoch 13. Trên validation, R6 tăng 12 ảnh đúng so với R0, tương ứng +2,00 điểm phần trăm accuracy và +1,98 điểm phần trăm macro-F1. So sánh từng ảnh có 500 ảnh cả hai đúng, 74 ảnh cả hai sai, 19 ảnh R0 sai/R6 đúng và 7 ảnh R0 đúng/R6 sai. Vì tập train thay đổi và R6 chỉ có một seed hoàn thành, kết quả này chưa chứng minh cải thiện ổn định qua nhiều seed hoặc tác động riêng của mở rộng dữ liệu.

Mục tiêu accuracy 88% tương ứng 528/600 ảnh đúng. R6 đạt 519 ảnh, còn thiếu chín ảnh trên validation hiện tại. Không sửa nhãn, chia lại tập hoặc loại ảnh khó để đạt chỉ tiêu. R5 bị lỗi quyền ghi tệp Windows tại epoch 14, được ghi FAILED và không tiếp tục; điểm trung gian không xuất hiện trong Bảng III và R5 không được tính là seed hoàn thành.

### C Nhầm lẫn theo lớp và giới hạn dữ liệu

Hình 7 thể hiện số ảnh với hàng là nhãn thật, cột là dự đoán, theo ID ở Bảng II. R6 nhận đúng 54/75 ảnh lớp 0 và 57/75 ảnh lớp 5, thấp hơn 72/75 của lớp 1 và lớp 6. Có 10 ảnh mang lớn bị nhận thành sambar; hai lớp cầy nhầm trực tiếp 8 ảnh theo mỗi chiều. Đây là các mẫu nhầm quan sát từ dự đoán, chưa chứng minh nguyên nhân là nhãn sai hoặc đặc điểm thị giác cụ thể của từng ảnh.

![Hình 7. Ma trận nhầm lẫn R6 trên validation. Hàng là nhãn thật, cột là nhãn dự đoán; ID lớp theo Bảng II, mỗi hàng 75 ảnh.](outputs/report_20261113/assets/confusion_r6.png)

So với R0, R6 tăng số ảnh đúng theo class ID lần lượt là 0, 1, 5, 1, 1, 1, 0, 3. Tuy vậy, cặp cầy nhầm trực tiếp tăng từ 13 lên 16 ảnh. Accuracy chung tăng không có nghĩa mọi loại nhầm lẫn đều giảm. Các trường hợp tối, mờ, đối tượng nhỏ và bị che cần được chuyên gia rà để xác định nguyên nhân, thay vì suy luận nhãn sai chỉ từ việc mô hình dự đoán khác metadata.

Mỗi lớp validation chỉ có 75 ảnh và các ảnh còn phụ thuộc trong chuỗi. Vì vậy, 600 ảnh không tương đương 600 quan sát thực địa độc lập. Các lớp ít dữ liệu ngoài tám lớp chưa được đánh giá; chẳng hạn nguồn đủ điều kiện ban đầu chỉ có 27 ảnh owstons_civet và 16 ảnh sun_bear. Việc chưa đưa các lớp này vào mô hình phản ánh phạm vi dữ liệu, không chứng minh hệ thống có thể nhận dạng chúng.

### D Tái lập và kết quả test đã có

TV2 kiểm tra gói R6, nạp checkpoint trong tiến trình riêng và suy luận lại toàn bộ 680 crop của 600 ảnh. Trên runtime đã pin, 5.440 logits crop, 5.440 điểm softmax crop và 4.800 điểm cấp ảnh khớp tuyệt đối; không đổi nhãn dự đoán và metric. Máy replay sử dụng RTX 4060 Laptop, Python 3.12.10, PyTorch 2.6.0+cu124 và torchvision 0.21.0+cu124. Kết quả xác nhận khả năng tái lập suy luận trong điều kiện này, không chứng minh mọi CPU/GPU đều cho giá trị từng phần tử giống nhau [6].

Test chính thức đã có từ tuần 4 chỉ áp dụng cho B2: 438/600 ảnh đúng, accuracy 73,00% và macro-F1 72,63%. Đây là tập khác với validation ở Bảng III. DINOv3 chưa có phép đánh giá Test độc lập, nên không lấy 86,50% trừ 73,00% để tuyên bố cải thiện trên test. Validation đã được dùng nhiều lần để lựa chọn cấu hình và epoch, do đó có nguy cơ ước lượng lạc quan. Những kết quả này cần được gọi đúng là kết quả phát triển mô hình.

### E Ứng dụng và chi phí suy luận

Các phần tuần 6 đã được tích hợp vào main. Bộ kiểm thử tích hợp ghi nhận 551/551 kiểm thử đạt; đây là bằng chứng kiểm tra phần mềm, không phải số mẫu đánh giá mô hình. TV4 kiểm tra adapter R6 với đường suy luận gốc trên cùng CPU, runtime và batch, có bằng chứng giao diện nhiều kích thước cùng tình huống lỗi. B2 vẫn mặc định; R6 là ứng viên người dùng chọn rõ ràng [6]. Luồng suy luận và duyệt được mô tả ở Hình 4.

Benchmark dùng CPU Intel i5-12450H, RAM 15,71 GiB, Windows 11, PyTorch 2.8.0 CPU, bốn luồng tính toán và một luồng interop. Cùng 24 ảnh train, ba ảnh mỗi lớp, chạy hai vòng warm tạo 48 request cho mỗi mô hình. Cỡ lô ảnh bằng 1, microbatch classifier bằng 8, crop 256 × 256. Bảng IV ghi thời gian pipeline; phép đo không gồm HTTP, upload, hiển thị trình duyệt, ghi nhật ký hoặc thời gian người duyệt.

TABLE: BẢNG IV. THỜI GIAN PIPELINE WARM TRÊN CPU
| Mô hình | Mean giây | p50 giây | p95 giây |
| R0 DINO LP | 6,482 | 4,433 | 11,601 |
| R2 | 7,529 | 8,592 | 12,247 |
| R6 | 10,961 | 10,315 | 13,591 |

Mỗi mô hình có bốn request không phát hiện box và tổng 50 box trong 48 request; các trường hợp này vẫn được ghi vào log. Không có box không đồng nghĩa ảnh trống, và benchmark không cung cấp tỷ lệ bỏ sót detector vì chưa đối chiếu đầy đủ với nhãn phát hiện. Trung bình classifier R6 là 0,732 giây, detector 9,837 giây; detector chiếm phần lớn thời gian trong phép đo này. Tổng 144 request của ba mô hình chỉ xuất phát từ 24 ảnh, không phải 144 ảnh độc lập.

Thứ tự đo R0, R2 rồi R6 trên laptop không được ngẫu nhiên hóa và chưa kiểm soát nhiệt độ hoặc trạng thái nguồn điện. Thời gian detector dao động dù geometry và điểm detector khớp ở các request ghép cặp. Vì vậy, không quy toàn bộ chênh lệch thời gian cho kiến trúc classifier hoặc ngoại suy sang GPU. Đo tốc độ ở đây phục vụ mô tả khả năng vận hành demo trong cấu hình cụ thể.

## V Kết luận và hướng phát triển

Với RQ1, B2 dùng GT crop tốt hơn B1 toàn ảnh trong cấu hình đã thử. Với RQ2, DINOv3 LP cải thiện mốc ResNet18 và R6 có điểm validation cao nhất trong các run được trình bày. Với RQ3, nhóm đã tích hợp adapter, top 3, duyệt nhãn và log; chưa đo hiệu quả với người dùng thực tế. Trên cùng 600 ảnh validation với GT box, DINOv3 LP đạt macro-F1 84,44%; ứng viên R6 đạt 86,42% và accuracy 86,50% sau tinh chỉnh với train mở rộng. Checkpoint R6 đã được tái lập độc lập và tích hợp dưới dạng tùy chọn. Kết quả cho thấy hướng sử dụng biểu diễn tiền huấn luyện có triển vọng trong phạm vi tám lớp, đồng thời chưa đạt mục tiêu accuracy 88%.

Giới hạn chính là thiếu Test độc lập cho DINOv3, tái sử dụng validation, chỉ một seed hoàn thành trên train mở rộng và đánh giá classifier dựa trên box chuẩn. Nhãn chưa được chuyên gia xác nhận toàn bộ; phép chia không gian và sàng lọc trùng lặp không loại bỏ mọi nguồn phụ thuộc. Demo còn phụ thuộc MegaDetector đã dùng SWG khi huấn luyện, và điểm dự đoán chưa được hiệu chỉnh.

Hướng phát triển ưu tiên là khóa mô hình trước khi đánh giá một tập ngoài địa điểm huấn luyện có đủ hỗ trợ từng lớp, bổ sung rà nhãn bởi chuyên gia và đo toàn luồng detector–classifier với cả trường hợp bỏ sót. Khi có ngân sách thí nghiệm mới, nhóm cần thêm seed trên train mở rộng, kiểm tra hiệu chỉnh điểm trên dữ liệu riêng và đo lại tốc độ theo thứ tự ngẫu nhiên. Các bước này được đề xuất cho nghiên cứu tiếp theo; báo cáo hiện tại chỉ công bố các kết quả đã có bằng chứng.

## Tài liệu tham khảo

[1] SWG, “Northern and Central Annamites Camera Traps 2.0,” tập dữ liệu, 2021. https://lila.science/datasets/swg-camera-traps.

[2] M. S. Norouzzadeh et al., “Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning,” PNAS, vol. 115, no. 25, pp. E5716–E5725, 2018, doi: 10.1073/pnas.1719367115.

[3] S. Beery, G. Van Horn, and P. Perona, “Recognition in Terra Incognita,” Proc. ECCV, pp. 456–473, 2018. https://arxiv.org/abs/1807.04975.

[4] S. Beery, D. Morris, and S. Yang, “Efficient Pipeline for Camera Trap Image Review,” KDD AI for Conservation Workshop, 2019, arXiv:1907.06772.

[5] O. Siméoni et al., “DINOv3,” 2025, arXiv:2508.10104, doi: 10.48550/arXiv.2508.10104.

[6] Nhóm CameraTrapML, “Mã nguồn, manifest và báo cáo kiểm định,” snapshot bda4eaa, 13/11/2026. https://github.com/huyryan220806/Camera-Trap-ML/tree/bda4eaa6bbc185420680ab00887dddb7b74b88dd.

[7] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” Proc. CVPR, pp. 770–778, 2016, doi: 10.1109/CVPR.2016.90.

[8] A. Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” ICLR, 2021, arXiv:2010.11929.

[9] Meta FAIR, “DINOv3 reference implementation,” ViT-S/16, commit 6876159. https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/backbones.py.

[10] D. Morris et al., “MegaDetector documentation,” phiên bản và dữ liệu huấn luyện MDv5a/MDv5b. https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md.

[11] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” Proc. ICML, 2017, arXiv:1706.04599.
