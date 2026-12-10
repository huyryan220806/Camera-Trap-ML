# Outline trình bày theo góp ý của giảng viên

Ngày soạn: 16/11/2026. Nội dung kết quả giữ đến R6, mốc 13/11/2026, trước R7 và đợt huấn luyện lại. Đây là hướng dẫn để nhóm tự thiết kế slide, chưa chỉnh PowerPoint hoặc báo cáo Word.

Giữ 15 slide toàn bài. Slide 1–10 gồm bìa và ba chương đầu. Slide 11–14 tóm tắt kết quả, thảo luận, kết luận. Slide 15 là tài liệu tham khảo. Nếu chỉ trình bày giai đoạn 1, dừng nội dung chính ở slide 10 và để slide tài liệu ở cuối.

## Cách hiểu và xử lý nhận xét của thầy

Tôi hiểu “không có logo trường, không có tên thành viên” là nhận xét trang bìa đang thiếu hai thành phần này, nên cần bổ sung. Giảm cỡ chữ tiêu đề để tên đề tài đầy đủ vẫn dễ đọc. Các số slide dưới đây là thứ tự mới, không giữ nguyên vị trí của bản cũ.

| Nhận xét | Cách sửa trong outline mới |
|---|---|
| Trang bìa thiếu thông tin | Slide 1 bổ sung logo chính thức, thành viên/MSSV, môn học và giảng viên |
| Đi vào giải pháp quá nhanh | Slide 2 chỉ trình bày bối cảnh, khó khăn và nhu cầu |
| Công trình liên quan đặt ở cơ sở lý thuyết | Chuyển bảng công trình sang slide 6 |
| Nêu khoảng trống khi chưa giải thích | Slide 5 định nghĩa, slide 6 giới thiệu công trình rồi mới rút ra vấn đề cần kiểm chứng |
| Vẽ lại kiến trúc | Slide 7 tách tiền huấn luyện DINOv3 và mạng nhóm sử dụng |
| Từ ngữ còn máy móc | Dùng câu cụ thể về ảnh, nhãn, chia tập, mô hình và thao tác người dùng |
| Nhánh sai của flowchart vẫn chạy tiếp | Slide 8 có nhánh không đạt kiểm tra kết thúc lượt chạy, ghi rõ lý do |
| Mục tiêu, câu hỏi, phạm vi chưa rõ | Slide 3 viết mục tiêu hoàn chỉnh; slide 4 có câu hỏi và giới hạn không gian, thời gian, nội dung |

Mục tiêu tổng quát nêu kết quả nghiên cứu hướng tới. Mục tiêu cụ thể nêu các công việc có thể kiểm tra. Câu hỏi nghiên cứu nêu điều cần tìm hiểu và phải có phương pháp trả lời tương ứng. Đây là cách phân biệt trong [hướng dẫn của Curtin University](https://researchtoolkit.library.curtin.edu.au/planning/research-questions/research-questions-aims-and-objectives/). Không dùng các câu hỏi tìm trên mạng thay cho câu hỏi của đề tài; dùng tài liệu hướng dẫn để viết câu hỏi phù hợp với dữ liệu và thí nghiệm thực tế.

## Chương I Tổng quan đề tài

### Slide 1 Trang bìa

**Tên đề tài giữ đầy đủ:**

Ứng dụng học máy trong giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera

**Thông tin trên slide:** logo chính thức của Trường Đại học Văn Lang, tên trường/khoa, môn Học máy và ứng dụng, tên giảng viên, tên/MSSV bốn thành viên và ngày trình bày.

**Bố cục:** logo nhỏ ở đầu trang; tiêu đề khoảng 28–32 pt, chia 3–4 dòng theo cụm nghĩa; thông tin nhóm đặt bên dưới. Có thể dùng một ảnh bẫy camera ở một bên, nhưng không để ảnh che chữ. Không tự sửa tên đề tài thành một tên khác chỉ để rút ngắn.

**Lời mở gợi ý:** “Nhóm em nghiên cứu ứng dụng học máy để nhận dạng một số loài động vật từ ảnh bẫy camera tại Trường Sơn, đồng thời xây dựng ứng dụng hỗ trợ người dùng kiểm tra kết quả.”

### Slide 2 Bối cảnh và vấn đề nghiên cứu

**Nội dung trên slide:**

- Bẫy camera ghi lại hình ảnh động vật phục vụ theo dõi và nghiên cứu đa dạng sinh học.
- Dữ liệu SWG có hơn 2 triệu ảnh tại Việt Nam và Lào.
- Ảnh thực địa có thể thiếu sáng, mờ, bị che khuất hoặc chứa động vật rất nhỏ.
- Người rà ảnh cần công cụ gợi ý loài và giữ quyền kiểm tra lại kết quả.

**Câu chốt khi nói:** “Vấn đề nhóm đặt ra là làm thế nào nhận dạng loài từ những ảnh này với chất lượng được kiểm chứng trên các địa điểm camera chưa dùng để huấn luyện.”

**Hình:** 2–3 ảnh SWG thật, chú thích ngắn “ảnh đêm”, “đối tượng nhỏ”, “che khuất”. Một ô số liệu “2.039.657 ảnh”. Không đặt kiến trúc DINOv3, sơ đồ giải pháp hoặc điểm mô hình ở đây.

**Nguồn:** [SWG trên LILA](https://lila.science/datasets/swg-camera-traps). Nhận xét về khó khăn có thể minh họa bằng chính ảnh được chọn. Nhu cầu giảm công sức là động lực của đề tài, chưa phải lợi ích mà nhóm đã đo được.

### Slide 3 Mục tiêu nghiên cứu

**Mục tiêu tổng quát, có thể dùng nguyên câu:**

“Nghiên cứu và xây dựng ứng dụng học máy để nhận dạng một số loài động vật quý hiếm từ ảnh bẫy camera tại khu vực Trường Sơn, nhằm hỗ trợ công tác giám sát và kiểm tra dữ liệu hình ảnh.”

**Mục tiêu cụ thể:**

1. Thu thập tập con từ SWG, kiểm tra chất lượng và chuẩn hóa dữ liệu phục vụ nghiên cứu.
2. Xây dựng các tập huấn luyện, xác thực và kiểm tra theo địa điểm camera, đồng thời kiểm tra giao nhau của chuỗi ảnh.
3. Huấn luyện và so sánh ResNet18 với DINOv3 bằng accuracy, macro-F1 và kết quả từng lớp.
4. Xây dựng ứng dụng nhận ảnh, gợi ý loài, hỗ trợ người dùng sửa nhãn và ghi nhận thời gian xử lý.

**Hình thức:** mục tiêu tổng quát ở phía trên, bốn mục tiêu cụ thể ở dưới. Đây là mục tiêu của nghiên cứu, không phải danh sách các kết quả đã hoàn thành. Giải thích miệng rằng tám lớp gồm loài trọng tâm và các loài dùng để phân biệt; không gọi cả tám lớp là những loài có cùng mức độ quý hiếm.

### Slide 4 Câu hỏi và phạm vi nghiên cứu

**Ba câu hỏi nghiên cứu, dùng câu đầy đủ:**

- RQ1: Việc sử dụng vùng động vật có giúp ResNet18 phân loại chính xác hơn so với sử dụng toàn ảnh trên cùng tập SWG không?
- RQ2: DINOv3 và ResNet18 cho kết quả accuracy và macro-F1 khác nhau như thế nào trên cùng các vùng động vật chuẩn của SWG?
- RQ3: Hệ thống kết hợp phát hiện và phân loại cần bao nhiêu thời gian để xử lý một ảnh trên cấu hình máy thử nghiệm?

**Phạm vi ghi ngắn ở một dải riêng:**

- Không gian: các địa điểm SWG thuộc Bắc và Trung Trường Sơn tại Việt Nam và Lào.
- Thời gian: SWG được công bố với tên giai đoạn 2018–2020; kết quả đồ án được tổng hợp đến 13/11/2026, trước R7.
- Nội dung: tám lớp được chọn, ảnh tĩnh, phân loại loài và ứng dụng hỗ trợ duyệt ảnh.

**Nói thêm, không nhồi vào slide:** đối tượng nghiên cứu là phương pháp nhận dạng loài từ ảnh bẫy camera; dữ liệu khảo sát là ảnh và annotation SWG. Nhóm chưa nghiên cứu nhận dạng cá thể, ước lượng quần thể, phát hiện loài mới hoặc triển khai giám sát trực tiếp tại rừng. Những địa điểm trong tập con không đại diện đầy đủ cho toàn vùng Trường Sơn. Thời gian chụp ảnh của tập con phải lấy từ metadata nếu cần nêu ngày bắt đầu/kết thúc chính xác; không lấy thời gian làm đồ án thay cho thời gian thu ảnh.

**Bố cục:** ba câu hỏi ở phần chính, ba dòng phạm vi ở phần dưới. Các chi tiết giải thích để trong lời nói. [Nguồn phạm vi dữ liệu SWG](https://lila.science/datasets/swg-camera-traps).

## Chương II Cơ sở lý thuyết và nghiên cứu liên quan

### Slide 5 Những khái niệm sử dụng trong đề tài

**Giải thích trước khi so sánh công trình hoặc nêu khoảng trống:**

| Khái niệm | Cách giải thích trên slide |
|---|---|
| Phát hiện đối tượng | Mô hình xác định vị trí con vật bằng khung bao |
| Phân loại loài | Mô hình dự đoán nhãn loài cho ảnh hoặc vùng ảnh |
| Học chuyển giao | Nhóm sử dụng trọng số đã học trước để huấn luyện tác vụ mới |
| Linear probe và fine-tuning | Chỉ học đầu phân loại hoặc cập nhật thêm một phần mạng |

**Hình:** dùng cùng một ảnh, bên trái vẽ khung bao, bên phải hiển thị vùng cắt và nhãn loài. Giải thích “box chuẩn” là khung bao do dữ liệu cung cấp; khung detector tìm được là đầu ra của mô hình.

**Lời nói bổ sung:** ResNet18 là mạng tích chập có kết nối phần dư. ViT xử lý ảnh thành các patch và token. DINOv3 là họ mô hình học biểu diễn tự giám sát; nhóm chọn biến thể ViT-S/16. Không đưa nhiều công thức và toàn bộ sơ đồ Transformer lên cùng slide định nghĩa.

### Slide 6 Các công trình liên quan và vấn đề cần nghiên cứu

**Bảng bốn hàng, trình bày công trình trước:**

| Công trình | Nội dung chính | Điều nhóm tham khảo |
|---|---|---|
| Norouzzadeh và cộng sự, 2018 | Dùng học sâu nhận loài, đếm và mô tả động vật từ ảnh Serengeti | Cơ sở thực nghiệm cho nhận dạng tự động từ ảnh bẫy camera |
| Beery và cộng sự, 2018 | Đánh giá mô hình tại các địa điểm camera chưa thấy | Sự cần thiết của phép chia dữ liệu theo địa điểm |
| Beery và cộng sự, 2019 | Kết hợp detector tổng quát với classifier cho dữ liệu khu vực mới | Thiết kế phát hiện rồi phân loại |
| Siméoni và cộng sự, 2025 | Giới thiệu DINOv3 và biểu diễn thị giác tự giám sát | Sử dụng backbone tiền huấn luyện cho tác vụ tám lớp |

**Sau bảng mới nêu phần cần kiểm chứng, tối đa hai câu:**

“Kết quả của các công trình trên chưa xác định cấu hình phù hợp cho tập tám lớp SWG và phép chia địa điểm của nhóm. Nhóm cần so sánh các mô hình trong cùng điều kiện và kiểm tra khả năng vận hành của ứng dụng.”

Đây là vấn đề áp dụng cần kiểm chứng trong đồ án, không phải khẳng định toàn bộ lĩnh vực chưa có nghiên cứu về SWG. Không gán cho tác giả một thiếu sót nếu chưa khảo sát đầy đủ bài của họ. Không đưa accuracy của Serengeti và SWG vào cùng biểu đồ để xếp hạng.

**Nguồn dưới bảng:** [Norouzzadeh 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6016780/), [Beery 2018](https://arxiv.org/abs/1807.04975), [Beery 2019](https://arxiv.org/abs/1907.06772), [DINOv3](https://arxiv.org/abs/2508.10104).

### Slide 7 Kiến trúc DINOv3 và cách nhóm sử dụng

**Vẽ hai phần có nhãn rõ:**

- Phần nhỏ: cơ chế tiền huấn luyện của Meta. Ảnh không nhãn qua các góc nhìn, student và teacher; teacher cập nhật bằng EMA. Chú thích ngắn về mục tiêu DINO/iBOT và Gram anchoring ở bước refinement.
- Phần chính: crop RGB 256 × 256; chia patch 16 × 16; ViT-S/16; đặc trưng CLS 384 chiều; đầu tuyến tính tám lớp; điểm dự đoán từng lớp.

**Ba dòng bên cạnh hình:**

1. Nhóm nạp trọng số DINOv3 đã được Meta huấn luyện.
2. Linear probe giữ backbone cố định và học đầu phân loại.
3. Fine-tuning cập nhật thêm hai block cuối và lớp chuẩn hóa cuối.

**Chú thích kỹ thuật nhỏ:** 256 patch token, một CLS và bốn register token; 12 Transformer block, sáu attention head. Giữ RoPE đúng vị trí trong attention nếu vẽ sâu vào block. Không vẽ teacher–student như hai mô hình nhóm đang train cho SWG.

**Nguồn:** [bài báo DINOv3](https://arxiv.org/abs/2508.10104) và [implementation Meta đã pin](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/hub/backbones.py). Bài [Roboflow thầy gửi](https://roboflow.com/blog/train-dinov3) dùng để tham khảo cách giải thích; thông số lấy từ bài gốc và implementation.

## Chương III Dữ liệu và phương pháp nghiên cứu

### Slide 8 Dữ liệu và quy trình nghiên cứu

**Phần dữ liệu:** tập so sánh 4.000 ảnh, tám lớp; train/validation/test lần lượt 2.800/600/600. Train mở rộng là 4.246 ảnh, đã bao gồm train gốc. Validation và test giữ nguyên. Đây là số liệu dự án, không phải toàn bộ SWG.

**Flowchart nên vẽ:**

1. Bắt đầu.
2. Nạp tập dữ liệu đã lọc và danh sách chia tập.
3. Kiểm tra ảnh, nhãn và giao nhau của chuỗi/địa điểm.
4. Hình thoi: “Dữ liệu đạt yêu cầu?”
5. Nhánh “Không”: ghi lỗi, dừng lượt chạy. Nhánh này có điểm kết thúc riêng.
6. Nhánh “Có”: khóa dữ liệu, huấn luyện theo cấu hình, chọn checkpoint bằng validation, kiểm tra suy luận lại, báo cáo kết quả.

Dùng elip cho bắt đầu/kết thúc, bình hành cho dữ liệu, chữ nhật cho xử lý, hình thoi cho câu hỏi. Mũi tên “Không” không nối vào bước huấn luyện. Phân biệt việc loại một ảnh lỗi ở bước chuẩn bị với lỗi kiểm tra cả tập: loại một ảnh không có nghĩa dừng toàn bộ công việc xử lý các ảnh còn lại. Không đặt điều kiện mơ hồ “mô hình đúng chưa?” hoặc nối kết quả thấp quay lại chỉnh test.

**Từ ngữ dùng trên slide:** “kiểm tra dữ liệu”, “chia theo địa điểm”, “giữ nguyên tập đánh giá”, “ghi lý do loại ảnh”. Tránh “hệ sinh thái dữ liệu”, “tối ưu toàn diện”, “quy trình thông minh”.

### Slide 9 Thiết kế thí nghiệm và cách đánh giá

**Bảng nhóm mô hình:**

| Nhóm | Dữ liệu đầu vào | Cách học |
|---|---|---|
| B1 | Toàn ảnh | ResNet18 |
| B2 | Vùng động vật chuẩn | ResNet18 |
| R0 | Cùng vùng động vật chuẩn | DINOv3, chỉ học đầu phân loại |
| R2–R4 | Cùng vùng động vật chuẩn | Tinh chỉnh, ba seed trên train gốc |
| R6 | Vùng động vật chuẩn | Tinh chỉnh với train mở rộng |

R1 ghép CLS với mean patch và R5 bị lỗi được nêu trong lời nói hoặc phần phụ lục, không cần làm bảng chính quá dài. Ghi đầy đủ các lượt này trong báo cáo khoa học để bảo toàn lịch sử thử nghiệm.

**Cách đánh giá trên slide:**

- Nhóm so sánh trên cùng 600 ảnh validation.
- Accuracy đo tỷ lệ ảnh đúng; macro-F1 là trung bình F1 của tám lớp.
- Nhóm chọn checkpoint theo macro-F1 validation.
- Với ảnh nhiều box, nhóm lấy trung bình điểm các crop để ra dự đoán cấp ảnh.

**Nói thêm:** loss cũng được lấy trung bình theo ảnh cha; không tính crop thành ảnh độc lập. RQ1 so B1/B2; RQ2 so B2/R0 trên cùng train trước, rồi đánh giá các cách thích nghi. R6 thay đổi cả train lẫn cách học so với R0, nên không quy toàn bộ mức tăng cho riêng kiến trúc. DINOv3 chưa có test độc lập trong mốc báo cáo này. Các learning rate, optimizer, seed và batch cụ thể để trong notes/báo cáo, không phủ kín slide.

### Slide 10 Ứng dụng và phương pháp đo thời gian xử lý

**Sơ đồ ứng dụng:** ảnh đầu vào; kiểm tra ảnh; MegaDetector tìm vùng; bộ phân loại dự đoán từng vùng; hiển thị top 3; người dùng duyệt, sửa và lưu.

**Các nhánh cần thể hiện:**

- Ảnh không đọc được: báo lỗi và kết thúc xử lý ảnh đó.
- Không tìm được box: lưu trạng thái “không phát hiện”, cho người dùng kiểm tra.
- Có box: phân loại từng box. Điểm thấp chuyển “cần kiểm tra”.

Nhánh không có box không tự kết luận ảnh trống. Điểm thấp không tự kết luận loài mới. Người dùng vẫn có thể sửa gợi ý điểm cao. Phân biệt nhánh ảnh lỗi phải dừng với nhánh ảnh hợp lệ nhưng detector không tìm thấy con vật.

**Đo để trả lời RQ3:** ghi cấu hình CPU/GPU, cỡ lô ảnh, cỡ lô crop, số ảnh, số lượt đo và warmup; báo cáo mean, p50, p95. Ghi rõ thời gian đo gồm detector và classifier, chưa gồm upload/giao diện/người duyệt.

**Chú thích:** MDv5a đã dùng SWG khi huấn luyện. Điểm classifier với box chuẩn không phải accuracy của toàn ứng dụng. Điểm dự đoán chưa được hiệu chỉnh thành xác suất tin cậy. [Nguồn MegaDetector](https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md).

## Các chương sau trình bày ngắn

### Slide 11 Kết quả so sánh mô hình

Một biểu đồ cột nhóm hoặc bảng, dùng bốn mốc chính:

| Mô hình | Accuracy | Macro-F1 |
|---|---:|---:|
| B1 toàn ảnh | 56,50% | 56,25% |
| B2 vùng chuẩn | 74,67% | 74,55% |
| R0 DINOv3 LP | 84,50% | 84,44% |
| R6 train mở rộng | 86,50% | 86,42% |

Chú thích dưới hình: cùng 600 ảnh validation; các mốc crop dùng box chuẩn; R6 dùng train mở rộng. Không đưa điểm test B2 vào cùng nhóm so sánh. Kết luận ngắn trả lời RQ1 và RQ2 trong điều kiện đã thử.

### Slide 12 Diễn biến huấn luyện R6

Hai biểu đồ: train/validation loss và accuracy/macro-F1 validation. Đánh dấu epoch 13 là checkpoint được chọn.

Hai câu nhận xét: “Train loss tiếp tục giảm trong khi metric validation không vượt mốc tốt nhất sau epoch 13. Nhóm chọn checkpoint theo validation và dừng sau năm epoch không cải thiện.”

Nói thêm: có chênh lệch train/validation cần phân tích, nhưng khoảng cách hai đường chưa xác định đầy đủ nguyên nhân overfitting. Không có train accuracy/macro-F1 trong log cũ nên không thêm đường giả. Không trình bày kết quả R7 hoặc thay đổi dropout sau mốc báo cáo.

### Slide 13 Phân tích lỗi và tốc độ ứng dụng

Phần chính là ma trận nhầm lẫn hoặc hai ví dụ lỗi đã đối chiếu với dự đoán. Nếu dùng ảnh lỗi, phải gắn ảnh với đúng nhãn thật/nhãn dự đoán, không dùng ảnh bất kỳ làm minh chứng.

Nêu ngắn: R6 nhầm 10 ảnh mang lớn sang sambar; hai lớp cầy nhầm tám ảnh mỗi chiều.

Một ô tốc độ trả lời RQ3: mean pipeline R6 10,961 giây/ảnh, p95 13,591 giây; CPU i5-12450H, batch ảnh 1, microbatch crop 8, 24 ảnh chạy hai vòng warm thành 48 request. Có bốn request không tìm được box, chưa đủ để suy ra tỷ lệ detector bỏ sót. Chi tiết RAM/runtime/phạm vi phép đo nằm trong notes và báo cáo.

### Slide 14 Kết luận và hướng phát triển

**Kết luận theo mục tiêu:** nhóm đã xây dựng tập dữ liệu có kiểm tra chia tập, so sánh bộ phân loại và tích hợp ứng dụng duyệt ảnh. R6 có điểm validation tốt nhất trong các mốc trình bày.

**Giới hạn:** chưa có test độc lập cho DINOv3; validation được dùng nhiều lần; train mở rộng mới có một seed hoàn tất; chưa đo hiệu quả với người dùng thực tế.

**Hướng tiếp theo:** đánh giá mô hình đã khóa trên tập độc lập, bổ sung kiểm tra nhãn và đánh giá toàn luồng có detector. Các thử nghiệm mới được nêu là kế hoạch, không đưa kết quả sau R6 vào bản này.

### Slide 15 Tài liệu tham khảo

Liệt kê các bài đã trích ở slide 5–7, nguồn SWG và nguồn số liệu của nhóm. Số trích dẫn phải khớp chú thích trên slide. Ưu tiên bài báo gốc và tài liệu chính thức. Không dùng một đường dẫn blog làm nguồn duy nhất cho kiến trúc DINOv3.

Nguồn số liệu dự án: `So_lieu_bieu_do.json` trong thư mục `bao_cao_rut_gon_15_slide`, cùng log/prediction/kiểm định tại [snapshot 13/11/2026](https://github.com/huyryan220806/Camera-Trap-ML/tree/bda4eaa6bbc185420680ab00887dddb7b74b88dd). Các mốc trong outline đã đối chiếu với bộ số liệu này.

## Lưu ý khi tự thiết kế

- Nội dung trên slide là ý chính để trình bày; các mục “nói thêm” để trong notes, không chép toàn bộ lên màn hình.
- Giải thích từ viết tắt khi xuất hiện lần đầu. Ưu tiên “khung bao”, “vùng ảnh”, “tập xác thực” rồi ghi thuật ngữ tiếng Anh trong ngoặc nếu cần.
- Mỗi hình có chú thích và nguồn. Mỗi biểu đồ ghi rõ tập dữ liệu, đơn vị, metric và điều kiện so sánh.
- Ba chương đầu chỉ mô tả vấn đề, kiến thức và thiết kế phương pháp. Để điểm mô hình và phân tích đường học sang phần kết quả.
- Phần mục tiêu và câu hỏi đã viết lại theo góp ý mới, vì vậy khi hoàn thiện slide cần đồng bộ lại hai mục tương ứng trong báo cáo. Lần này chỉ tạo outline, chưa thay nội dung Word.
