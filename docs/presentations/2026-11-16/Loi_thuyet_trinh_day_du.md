# Lời thuyết trình khoa học đầy đủ

Ngày biên soạn: 16/11/2026. Nội dung dự án khóa trước R7, đến R6 tại snapshot 13/11. Bài đầy đủ gồm 33 slide, dự kiến khoảng 25–30 phút tùy tốc độ. Slide 32–33 là tài liệu tham khảo.

## Slide 1. Nhận dạng động vật từ ảnh bẫy camera tại Trường Sơn

Kính thưa thầy, nhóm trình bày đề tài ứng dụng học máy hỗ trợ giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera. Bài trình bày đi từ những nghiên cứu đã có đến bài toán của nhóm, cơ sở lý thuyết, phương pháp, kết quả và giới hạn. Nhóm sử dụng dữ liệu SWG và mô hình tiền huấn luyện để xây dựng một công cụ hỗ trợ người rà ảnh. Phạm vi kết quả được khóa ở snapshot ngày 13/11/2026, đến R6, trước đợt thử nghiệm R7 và các thay đổi sau đó.

Nguồn: [4], [9].

## Slide 2. Những công trình đã giải quyết bài toán này

Đề tài nhận dạng động vật bằng ảnh bẫy camera đã có nhiều công trình. Norouzzadeh và cộng sự cho thấy CNN có thể tự động trích thông tin từ ảnh Serengeti. Beery và cộng sự nhấn mạnh khó khăn khi chuyển sang địa điểm mới, rồi đề xuất tách detector tổng quát khỏi bộ phân loại theo dự án. DINOv3 cung cấp một hướng biểu diễn tiền huấn luyện hiện đại. Nhóm không tuyên bố đây là bài toán mới hay sao chép một điểm benchmark. Câu hỏi thực nghiệm là các hướng này hoạt động thế nào trên tập SWG và luồng duyệt của nhóm.

Nguồn: [1], [2], [3], [7].

## Slide 3. Động lực nghiên cứu và bằng chứng thực tế

SWG cung cấp hơn hai triệu ảnh ở Việt Nam và Lào. Quy mô này là bằng chứng cho nhu cầu xử lý dữ liệu, nhưng không có nghĩa nhóm đã huấn luyện trên toàn bộ nguồn. Hai ảnh thật minh họa điều kiện quan sát khó. Động lực của nhóm là giúp người rà ảnh có vùng quan tâm, danh sách loài gợi ý và cơ chế duyệt lại khi chưa chắc chắn. Lợi ích giảm khối lượng công việc là mục đích ứng dụng, chưa được xem như kết quả đã đo bằng nghiên cứu người dùng.

Nguồn: [4], [9].

## Slide 4. Phát biểu bài toán và giới hạn phạm vi

Bài toán định lượng là phân loại đóng với tám nhãn. Mỗi ảnh đủ điều kiện có đúng một loài được xác định, có thể có nhiều box cùng loài. Mô hình được đánh giá ở địa điểm tách khỏi train theo manifest. Bài toán ứng dụng rộng hơn vì detector phải tìm box trước khi phân loại, nên cần ghi cả trường hợp không tìm thấy vùng. Mang lớn và thỏ vằn là các lớp trọng tâm của đề tài, những lớp khác tạo tình huống phân biệt. Nhóm chưa xây dựng hệ nhận dạng mọi loài Trường Sơn hay đo biến động quần thể.

Nguồn: [9].

## Slide 5. Mục tiêu chính và các mục tiêu phụ

Mục tiêu chính của nhóm là tạo một hệ thống hỗ trợ có thể đánh giá được, thay vì chỉ đạt một con số accuracy. Để làm được điều đó, nhóm đặt ba mục tiêu phụ: khóa dữ liệu để so sánh công bằng, kiểm tra lựa chọn mô hình trên đúng tập mẫu, và xây dựng luồng duyệt có lưu vết. Mục tiêu kỳ vọng accuracy 88 phần trăm có thể định hướng phát triển, nhưng không thay cho câu hỏi khoa học hoặc làm thay đổi nhãn và tập đánh giá.

Nguồn: [9].

## Slide 6. Câu hỏi nghiên cứu của nhóm

Nhóm dùng câu hỏi gần với nhu cầu thực tế: cắt đúng vùng có giúp nhận loài, DINOv3 giúp thêm được bao nhiêu, và kết quả có dùng được trong một luồng duyệt hay không. RQ1 và RQ2 được trả lời bằng số liệu validation. RQ3 được trả lời bằng bằng chứng phần mềm và tốc độ trong cấu hình cụ thể. Việc chứng minh giảm thời gian của chuyên gia hoặc tăng hiệu quả bảo tồn cần thiết kế nghiên cứu khác và chưa được thực hiện.

Nguồn: [9].

## Slide 7. Các khái niệm sử dụng trong nghiên cứu

Hai tác vụ phát hiện và phân loại không được gộp thành một điểm số nếu chưa có phép đo toàn luồng. GT box là tọa độ chuẩn được cung cấp, khác box detector tự tìm. Đơn vị báo cáo chính là ảnh cha, không phải crop. Chuỗi và địa điểm là các nhóm cần giữ khi chia tập. Học chuyển giao nói về việc dùng trọng số có sẵn, còn tự giám sát mô tả cách biểu diễn nền được học. Trong đồ án, LP chỉ học head, còn fine-tuning mở một phần backbone. Những thuật ngữ này được dùng nhất quán ở phần thực nghiệm.

Nguồn: [2], [3], [5], [6], [7], [9].

## Slide 8. Khoảng trống và lựa chọn của nhóm

Khoảng trống ở đây là điều còn thiếu để áp dụng có căn cứ trong phạm vi đồ án. Một paper về camera trap không tự trả lời hiệu năng trên tám lớp và phép chia của nhóm. Tương tự, điểm benchmark của DINOv3 không chọn sẵn cho nhóm cách dùng CLS hay fine-tuning. Nhóm giải quyết bằng thực nghiệm có dữ liệu và cách tính được khóa, đồng thời tách hiệu năng phân loại khỏi khả năng vận hành demo. Đây là đóng góp thực nghiệm và kỹ thuật, không phải một bằng chứng rằng toàn bộ cộng đồng chưa nghiên cứu hướng này.

Nguồn: [1], [2], [3], [7], [9].

## Slide 9. ResNet18 và Vision Transformer

ResNet dùng kết nối phần dư để học phần điều chỉnh so với đầu vào một khối. ViT biến ảnh thành chuỗi patch và dùng attention để trao đổi thông tin giữa token. Những cơ chế này định nghĩa cách tính đặc trưng, chưa tự bảo đảm mô hình nào tốt hơn trên SWG. Nhóm dùng ResNet18 làm mốc và DINOv3 ViT-S/16 làm hướng biểu diễn mới. Cả hai đều dùng trọng số học trước, nên đây không phải so sánh giữa học từ đầu và dùng tiền huấn luyện.

Nguồn: [5], [6], [9], [10].

## Slide 10. DINOv3: học biểu diễn và chuyển sang nhận loài

DINOv3 là một họ mô hình biểu diễn thị giác học tự giám sát. Paper mô tả Gram anchoring để giữ chất lượng đặc trưng dày đặc khi huấn luyện dài, cùng các bước mở rộng và chưng cất mô hình. Nhóm kế thừa checkpoint nhỏ ViT-S/16 được công bố. Phần code của đồ án xử lý crop, lấy đặc trưng và học phân loại tám lớp. Vì vậy sơ đồ sau mô tả kiến trúc được dùng cho tác vụ của nhóm, không mô tả một hệ tiền huấn luyện mà nhóm đã tự thực hiện.

Nguồn: [7], [10], [9].

## Slide 11. Kiến trúc DINOv3 ViT-S/16 trong đồ án

Với ảnh 256 nhân 256 và patch 16, backbone tạo 16 nhân 16 bằng 256 patch token. Thêm một CLS và bốn storage/register token thành 261 token, mỗi token 384 chiều. ViT-S/16 có 12 block, mỗi attention có sáu head. Vị trí được biểu diễn bằng RoPE trong attention, không vẽ thêm một positional embedding cộng vào token như ViT nguyên bản. Sau chuẩn hóa cuối, nhóm lấy x_norm_clstoken rồi đưa qua linear head tám đầu ra. Sơ đồ lược bớt LayerScale ở nhãn chính để dễ đọc, code vendor có LayerScale ở các nhánh residual. Kích thước 256 là tiền xử lý của đồ án, không nhầm với img_size 224 mặc định của factory.

Nguồn: [9], [10].

## Slide 12. Các cách khai thác biểu diễn DINOv3

R0 chỉ học head tuyến tính từ đặc trưng đóng băng. R1 nối thêm trung bình patch token, giữ backbone đóng băng. Recipe R2 mở hai block cuối cùng, norm cuối và head. R2, R3, R4 là ba seed của recipe trên train gốc. R6 dùng recipe đó trên train mở rộng. Đây là các công thức thực nghiệm, không phải các phiên bản DINOv3 do tác giả mô hình công bố. R2 còn thay optimizer và augmentation so với R0, nên không diễn giải chênh lệch là tác động riêng của số block được mở.

Nguồn: [9].

## Slide 13. Flowchart của quy trình nghiên cứu

Flowchart thể hiện trình tự quyết định có thể truy vết. Dữ liệu không đạt điều kiện được cách ly và ghi lý do, không được tự đổi nhãn để tăng điểm. Dữ liệu giữ lại được chia theo địa điểm và chuỗi, sau đó khóa manifest. Từng cấu hình được huấn luyện với tiêu chí chọn checkpoint xác định trước. TV2 kiểm định suy luận trong tiến trình khác trước khi tích hợp. Việc đánh giá Test độc lập cho DINOv3 chưa được thực hiện, vì vậy không thêm một nút “đạt Test” vào luồng kết quả đã hoàn tất.

Nguồn: [9].

## Slide 14. Xây dựng tập dữ liệu đủ điều kiện

Nhóm phân biệt quy mô công bố với số liệu sau lọc. SWG công bố 101.659 box, còn kiểm tra tọa độ của nhóm giữ 101.384 box. Có 275 box không đạt yêu cầu và 32.178 bản ghi annotation không chứa tọa độ được đếm riêng. Manifest v1 chỉ giữ ảnh public, đúng một loài trong tám lớp, có box hợp lệ và đủ metadata. Pilot 4.000 ảnh là tập thực sự dùng cho các so sánh ban đầu. Đây là một phép chọn dữ liệu có điều kiện, nên kết quả không đại diện tự động cho toàn bộ 120 nhóm nhãn SWG.

Nguồn: [4], [9].

## Slide 15. Chia tập theo địa điểm và chuỗi

Địa điểm là đơn vị chia quan trọng vì ảnh từ cùng camera có nền gần như cố định. Nhóm giữ chuỗi trong cùng tập và kiểm tra không giao các định danh liên quan. Seed 42 dùng khi chia dữ liệu, khác seed 43 của run R6. Train mở rộng bao hàm train gốc, nên không cộng hai hàng để tính tổng địa điểm. Việc không giao metadata không chứng minh không còn mọi loại phụ thuộc thị giác. Test cũ từng được dùng cho B2; DINOv3 chưa có Test độc lập mới. Vì vậy toàn bộ kết quả phát triển DINO trong bài phải gọi là validation.

Nguồn: [2], [9].

## Slide 16. Tám lớp và phân bố train mở rộng

Tập train mới có 4.246 ảnh, tăng 51,64 phần trăm so với 2.800 ảnh. Trong 1.665 ứng viên, nhóm giữ 1.446 và cách ly 219. Các cờ gần trùng là sàng lọc, không đồng nghĩa toàn bộ 191 ảnh đã được chuyên gia xác nhận là bản trùng. Thỏ vằn chỉ tăng từ 350 lên 360 ảnh, vì vậy thêm dữ liệu không có lợi đồng đều cho mọi lớp. ID 0 đến 7 tương ứng 0: large_antlered_muntjac, 1: annamite_striped_rabbit, 2: sambar, 3: chinese_serow, 4: common_palm_civet, 5: masked_palm_civet, 6: silver_pheasant, 7: eurasian_wild_pig. Nhãn tiếng Việt trên hình được rút gọn để dễ đọc, class map tiếng Anh là chuẩn.

Nguồn: [9].

## Slide 17. Ma trận thí nghiệm và các yếu tố thay đổi

B1 và B2 kiểm tra toàn ảnh so với GT crop trên cùng ảnh cha. R0 là DINOv3 linear probe, R1 kiểm tra ghép đặc trưng. R2 đến R4 là các seed khác nhau của một recipe fine-tuning trên train gốc. R5 lỗi quyền ghi tệp Windows ở epoch 14 và được ghi nhận là thất bại. R6 là run hoàn tất trên train mở rộng. R5 không bị xóa khỏi lịch sử và không được tính vào số seed hoàn tất. Các số liệu B3 có trong lịch sử dự án nhưng không thuộc chuỗi so sánh chính này; không gộp các thử nghiệm khác protocol để tăng mức kết luận.

Nguồn: [9].

## Slide 18. Hàm mất mát và gộp dự đoán nhiều crop

Nếu coi mỗi crop là một mẫu có trọng số như nhau, ảnh có nhiều box sẽ tác động mạnh hơn chỉ vì có nhiều crop. Loss trong đồ án lấy trung bình crop trong ảnh trước, rồi lấy trung bình giữa các ảnh. Khi đánh giá, mô hình tạo vector softmax cho từng crop, trung bình các vector rồi chọn class có điểm lớn nhất. Không chọn riêng crop đoán đúng hay loại crop có điểm thấp. Điều này áp dụng cho ảnh nghiên cứu có một loài xác định. Demo lại giữ kết quả riêng từng box vì ảnh thực tế có thể có nhiều đối tượng. Điểm dự đoán chưa được calibration.

Nguồn: [9], [11].

## Slide 19. Cấu hình huấn luyện và chọn checkpoint

R6 dùng recipe R2 với train mở rộng và seed 43. Bias và norm không weight decay. Không dùng lật dọc hoặc random crop. Runtime tắt AMP và TF32, bật deterministic, giữ phiên bản nguồn và vendor. Học tối đa 20 epoch nhưng dừng sớm khi năm epoch không cải thiện macro-F1 validation. Do đó checkpoint cuối không nhất thiết là checkpoint được dùng báo cáo. R6 hoàn tất 18 epoch và best ở epoch 13. Nhóm lưu cấu hình, log, checkpoint và hash để người kiểm định có thể nạp đúng model.

Nguồn: [9].

## Slide 20. Tiêu chí đánh giá và cách tránh diễn giải sai

TP là số ảnh của một lớp được dự đoán đúng, FP là ảnh lớp khác bị gán vào lớp đó, FN là ảnh thật của lớp đó bị gán sang lớp khác. Macro-F1 cho mỗi lớp một trọng số bằng nhau, trường hợp mẫu số bằng không dùng giá trị không. Validation có 75 ảnh mỗi lớp, nhưng ảnh trong chuỗi không độc lập hoàn toàn. Replay kiểm tra đúng checkpoint và cách suy luận. Nó không tạo thêm bằng chứng khái quát hóa. Điểm Test B2 thuộc tập khác, nên không được đưa chung với validation R6 để tính mức cải thiện.

Nguồn: [9].

## Slide 21. Flowchart suy luận và duyệt kết quả

Ứng dụng giải mã ảnh trước, sau đó MegaDetector tìm vùng động vật. Không có box là trạng thái no_detection, không phải kết luận ảnh trống. Mỗi box được phân loại và hiển thị top 3. Ngưỡng 0,70 là quy tắc chuyển sang cần kiểm tra trong demo, không phải ngưỡng chứng minh một loài chưa biết. Gợi ý điểm cao vẫn có thể được người dùng duyệt và sửa. Trạng thái hiển thị gợi ý cũng đi tới thao tác duyệt/lưu, như nhãn mô tả trên slide. Các lỗi detector hoặc classifier có nhánh báo lỗi riêng trong code và không được âm thầm chuyển sang mô hình khác.

Nguồn: [8], [9], [11].

## Slide 22. Ứng dụng nhiều box và lưu bản duyệt

Ảnh chụp là bằng chứng QA giao diện ngày 11/11, không phải một kết quả chuyên gia xác nhận. R6 được tích hợp dưới dạng lựa chọn tường minh, B2 vẫn là mặc định ở snapshot. Cache gắn với định danh trọng số, cấu hình, tiền xử lý, source, vendor và thiết bị để tránh dùng nhầm model. Dữ liệu người dùng sửa được lưu thành bản duyệt riêng, không ghi ngược vào nhãn của các split đã khóa. Ứng dụng có thể xử lý nhiều ảnh và nhiều box, nhưng chưa có nghiên cứu người dùng để đo thời gian tiết kiệm.

Nguồn: [9].

## Slide 23. Kết quả trên cùng 600 ảnh validation

B1 đạt 56,50 phần trăm accuracy và 56,25 phần trăm macro-F1. B2 đạt 74,67 và 74,55 phần trăm. R0 DINO linear probe đạt 84,50 và 84,44 phần trăm. R1 không tốt hơn R0. R6 đạt 519 trên 600 ảnh đúng, accuracy 86,50 phần trăm và macro-F1 86,4187 phần trăm. Tất cả là validation trên cùng ảnh cha, không phải điểm toàn bộ website. R6 có train mở rộng, nên dấu sao là điều kiện so sánh quan trọng. Biểu đồ giữ trục từ 0 đến 100 phần trăm và không dùng kết quả R7.

Nguồn: [9].

## Slide 24. Mức cải thiện và độ ổn định quan sát được

Nhóm báo cáo cả mức tăng và điều kiện làm phát sinh mức tăng. R2, R3, R4 trên train gốc có macro-F1 trung bình 84,80 phần trăm, độ lệch chuẩn mẫu khoảng 0,46 điểm phần trăm. Cải thiện trung bình so với R0 còn nhỏ. R6 hơn R0 12 ảnh đúng, nhưng đây là thay đổi đồng thời công thức học và lượng dữ liệu, không phải ablation chỉ thay dữ liệu. Trong các dự đoán ghép cặp, 19 ảnh được sửa đúng nhưng 7 ảnh trở nên sai. Một mức tăng tổng thể không có nghĩa mọi loại lỗi giảm. Chưa có đủ seed R6 để kết luận cải thiện ổn định.

Nguồn: [9].

## Slide 25. Diễn biến loss của R6

Đường loss lấy nguyên 18 epoch từ log, không làm trơn hoặc thêm điểm. Train loss giảm còn khoảng 0,222 ở epoch cuối, trong khi validation loss giảm rồi gần ổn định quanh 0,42. Train loss được đo trong quá trình cập nhật có lật ngang ngẫu nhiên. Validation loss đo cuối epoch ở eval. Vì điều kiện khác nhau, không thể chỉ từ khoảng cách hai đường mà định lượng overfitting. Kết quả này cho thấy cần chọn điểm dừng bằng validation thay vì chỉ lấy train loss thấp nhất. Đây là mô tả R6 ở mốc nghiên cứu, không đưa các kết quả sửa hoặc train lại sau đó vào bài.

Nguồn: [9].

## Slide 26. Accuracy và macro-F1 qua các epoch

Epoch 11 và 13 cùng đạt accuracy 86,50 phần trăm, nhưng macro-F1 ở epoch 13 cao hơn, đúng theo quy tắc chọn đã khóa. Sau đó năm epoch không vượt best nên run dừng ở epoch 18. Không dùng checkpoint cuối thay cho checkpoint đã chọn khi báo cáo. Log cũ không ghi train accuracy và macro-F1 từng epoch, do đó bài chỉ thể hiện hai đường validation thật. Trục được phóng từ 80 đến 90 phần trăm để thấy biến thiên, không so chiều cao trực quan với biểu đồ tổng hợp có trục từ không.

Nguồn: [9].

## Slide 27. Nhầm lẫn theo lớp của R6

Ma trận được tính trên 600 dự đoán ảnh của checkpoint R6. Mang lớn nhận đúng 54 trong 75 ảnh, thấp hơn mức chung. Có 10 ảnh mang lớn bị nhận thành sambar. Hai lớp cầy nhầm trực tiếp 8 ảnh theo mỗi chiều. Những số đếm này chỉ cho biết lỗi xảy ra ở đâu, chưa chứng minh nguyên nhân do nhãn sai hay một đặc điểm thị giác cụ thể. So với R0, số ảnh đúng tăng nhưng nhầm trực tiếp giữa hai lớp cầy tăng từ 13 lên 16 ảnh. Vì vậy không chỉ nhìn accuracy tổng. Recall, precision, F1 đầy đủ được lưu trong bảng nguồn đi kèm.

Nguồn: [9].

## Slide 28. Ví dụ lỗi cần được rà soát bởi người dùng

Hai ví dụ được chọn có chủ đích từ các cặp nhầm đã quan sát, không phải mẫu ngẫu nhiên đại diện toàn bộ lỗi. Ảnh bên trái có nhãn mang lớn và bị dự đoán thành sambar. Ảnh bên phải có nhãn cầy vòi hương và bị dự đoán thành cầy vòi mốc. Có điều kiện quan sát tối và che khuất, nhưng nhóm chưa xác minh quan hệ nhân quả giữa các yếu tố đó với dự đoán sai. Đây là đầu ra phân loại trên GT crop dù slide hiển thị ảnh gốc để có ngữ cảnh. Không thay nhãn chỉ vì mô hình dự đoán khác. ID đầy đủ: c82a64d7-8c29-11eb-a98d-000d3a74c7de, c8233761-8c29-11eb-a235-000d3a74c7de.

Nguồn: [4], [9].

## Slide 29. Tốc độ demo trong cấu hình đo cụ thể

Benchmark đo pipeline warm trong một cấu hình CPU cụ thể, không phải thời gian người dùng chờ toàn bộ website. Không gồm HTTP, upload, hiển thị, ghi nhật ký và thao tác duyệt. Cùng 24 ảnh được lặp hai vòng tạo 48 request cho mỗi model, không có 144 ảnh độc lập. Mỗi model có bốn request không tìm được box; các request này không bị loại để làm đẹp thời gian. Detector chiếm phần lớn mean R6, nhưng thứ tự đo R0 rồi R2 rồi R6 không được ngẫu nhiên hóa. Vì nhiệt độ và nguồn điện chưa được kiểm soát, không quy toàn bộ chênh lệch cho classifier hoặc ngoại suy sang GPU.

Nguồn: [9].

## Slide 30. Giới hạn và nguy cơ ảnh hưởng kết luận

Có bốn giới hạn chính. Thứ nhất, validation được dùng để chọn cấu hình và epoch nên không thay thế Test mới. Test B2 đã có accuracy 73 phần trăm trên tập khác, không được trừ trực tiếp với validation R6. Thứ hai, detector MDv5a sử dụng SWG trong nguồn huấn luyện theo tài liệu chính thức, nên demo SWG không là một phép đánh giá detector độc lập. Thứ ba, R6 mới có một seed hoàn tất và thay đổi dữ liệu train. Cuối cùng, các ảnh trong chuỗi có phụ thuộc và nhãn chưa được chuyên gia rà toàn bộ. Nhóm cũng chưa kiểm toán trùng dữ liệu giữa toàn bộ nguồn tiền huấn luyện DINOv3 với SWG, vì vậy không tuyên bố tính độc lập tuyệt đối của mọi giai đoạn tiền huấn luyện.

Nguồn: [8], [9].

## Slide 31. Kết luận và hướng phát triển

Kết quả chính là một quy trình có thể truy vết từ dữ liệu đến mô hình và ứng dụng. GT crop mang lại kết quả tốt hơn mốc toàn ảnh trong điều kiện đã thử. DINOv3 linear probe cải thiện so với mốc ResNet18, còn R6 đạt điểm validation tốt nhất trong các run được trình bày. Tuy nhiên, nhóm chưa có Test độc lập cho DINOv3, chưa đạt 88 phần trăm và chưa chứng minh hiệu quả sử dụng thực địa. Hướng tiếp theo ưu tiên tăng chất lượng bằng chứng: đánh giá ngoài địa điểm huấn luyện sau khi khóa model, lặp seed có ngân sách, đo bỏ sót toàn luồng và thử nghiệm với người dùng. Không trình bày các bước này như đã hoàn thành.

Nguồn: [9].

## Slide 32. Tài liệu tham khảo: bài toán và nền tảng

Các công trình về camera trap, tổng quát hóa địa điểm, pipeline nhận dạng, dữ liệu SWG, ResNet và ViT tạo cơ sở cho phát biểu bài toán và lựa chọn phương pháp. Điểm số của các paper không được dùng như điểm số của đồ án. Nguồn trực tuyến được đối chiếu ngày 16/11/2026, còn số liệu dự án giữ mốc trước R7.

Nguồn: [1], [2], [3], [4], [5], [6].

## Slide 33. Tài liệu tham khảo: DINOv3 và bằng chứng

Tài liệu DINOv3 giải thích nguồn biểu diễn, còn vendor pin cung cấp chi tiết kiến trúc ViT-S/16 được dùng. Tài liệu MegaDetector giúp ghi rõ quan hệ dữ liệu huấn luyện với SWG. Công trình calibration là cơ sở để không đồng nhất điểm softmax với xác suất đúng đã hiệu chỉnh. Kho dự án ở commit cố định lưu các kết quả thực nghiệm và giới hạn tương ứng. Em xin cảm ơn thầy và sẵn sàng trao đổi thêm về lựa chọn phương pháp và điều kiện đánh giá.

Nguồn: [7], [8], [9], [10], [11].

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
