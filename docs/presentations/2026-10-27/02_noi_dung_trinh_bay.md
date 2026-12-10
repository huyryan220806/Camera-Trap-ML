# Nội dung trình bày tiến độ dự án CameraTrapML

**Ngày báo cáo:** 27/10/2026. **Số liệu:** chốt theo bản tích hợp đến 26/10/2026.
**Mục đích:** báo cáo tiến độ sau 4/6 tuần, kết quả đã có và kế hoạch hoàn thành.
**Bản cập nhật:** đồng bộ định hướng tuần 5–6 với slide mục tiêu 88% và việc TV4
trở lại phụ trách giao diện. B2 vẫn là mô hình hiện tại; DINOv3 là hướng thử nghiệm tiếp theo.
**Cách sử dụng:** Phần A là lời nói theo [outline 12 slide](01_outline_slide_tien_do.md)
và [PowerPoint bản mục tiêu 88%](slides/CameraTrapML_TienDo_27-10-2026_MucTieu88_v3.pptx).
Nói gọn theo ý chính trong khoảng 10–12 phút, kể cả demo ngắn. Phần B–E là tài
liệu chuẩn bị, không cần đọc toàn bộ. “Em” là người đang nói; “nhóm em” là cả nhóm.

**Ba ý cần giữ xuyên suốt:** đã có đầu ra chính của 4/6 tuần; B2 Test accuracy
73,00% và macro-F1 72,63%; tuần 5 thử mô hình nền tảng thị giác, phấn đấu accuracy
≥88% cho bộ phân loại 8 lớp trên GT boxes. Mức 88% chưa phải kết quả đo.

## A. Lời trình bày theo slide

### Slide 1 — Giới thiệu và mốc tiến độ

Em chào thầy. Hôm nay nhóm em báo cáo tiến độ đề tài “Ứng dụng học máy trong
giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy
camera”, với tên dự án là CameraTrapML.

Nhóm có bốn thành viên, triển khai theo kế hoạch sáu tuần. Đến thời điểm này,
nhóm đã hoàn thành các đầu ra chính của bốn tuần đầu, tương ứng khoảng hai
phần ba lộ trình. Nhóm đã có dữ liệu được kiểm tra, mô hình được đánh giá và
ứng dụng demo chạy được. Em sẽ trình bày kết quả này, những giới hạn còn lại
và kế hoạch hai tuần cuối.

### Slide 2 — Bài toán và phạm vi

Bài toán nhóm hướng đến là hỗ trợ người dùng rà soát ảnh bẫy camera và gợi ý
loài xuất hiện trong ảnh. Thay vì chỉ trả một nhãn, ứng dụng cần chỉ ra vùng
động vật, đưa ra các gợi ý và cho phép người dùng kiểm tra lại.

Để phù hợp với thời gian và tài nguyên, phạm vi thực nghiệm hiện tại là tám
lớp trên tập con 4.000 ảnh SWG. Nhóm tập trung so sánh mô hình học trên toàn
ảnh với mô hình học trên vùng cắt chứa động vật. Dù tên đề tài hướng tới bảo
tồn, nhóm chưa khẳng định tất cả tám lớp đều có cùng tình trạng quý hiếm.
Đây cũng mới là nguyên mẫu xử lý ảnh, chưa phải hệ thống giám sát quần thể
được triển khai tại khu bảo tồn.

### Slide 3 — Kế hoạch sáu tuần

Nhóm chia công việc thành sáu chặng. Tuần một khảo sát metadata và chốt cách
chia tập. Tuần hai tải tập con, kiểm tra chất lượng, làm baseline và giao diện
detector. Tuần ba khóa dữ liệu so sánh, huấn luyện B1/B2 và kết nối classifier
vào ứng dụng. Tuần bốn chốt B2, đánh giá test, phân tích lỗi và thêm chức năng
duyệt lại.

Như vậy, nhóm đã có các đầu ra chính của bốn chặng đầu. Mốc hai phần ba được
tính theo lộ trình này; nhóm chưa xem đó là phần trăm chính xác của tổng khối
lượng. Kế hoạch hai tuần cuối được mở rộng: tuần năm thử mô hình nền tảng thị
giác để nâng chất lượng phân loại, đồng thời cải thiện giao diện và viết báo
cáo. Tuần sáu kiểm chứng kết quả, tích hợp phương án đạt yêu cầu và đóng gói.

### Slide 4 — Dữ liệu và cách chia tập

Nhóm đã khảo sát bản metadata gồm hơn hai triệu bản ghi ảnh. Theo kiểm tra
tọa độ của nhóm, có 101.384 bounding box hợp lệ. Tuy nhiên, nhóm không tải hay
huấn luyện trên toàn bộ lượng ảnh đó. Từ 31.589 ảnh đủ điều kiện ban đầu, nhóm
dùng pilot 4.000 ảnh thuộc tám lớp để thực nghiệm.

Dữ liệu được chia thành 2.800 ảnh train, 600 ảnh validation và 600 ảnh test.
Nhóm chia theo địa điểm camera và kiểm tra không có địa điểm hoặc chuỗi ảnh
giao nhau giữa các tập, nhằm giảm việc mô hình gặp lại cùng bối cảnh khi đánh
giá. B1 và B2 dùng cùng danh sách ảnh gốc và split đã khóa. Các thay đổi, ảnh
lỗi và checksum đều có dấu vết; không âm thầm chuyển ảnh giữa các tập.

### Slide 5 — Phương pháp và luồng xử lý

Backbone chính là ResNet18 với trọng số khởi tạo từ ImageNet. B1 nhận toàn
ảnh, còn B2 nhận vùng cắt chứa động vật. Trong thực nghiệm đánh giá B2, nhóm
dùng box chuẩn từ dữ liệu. Nếu một ảnh có nhiều vùng cùng loài, điểm của các
crop được gộp để tạo một dự đoán ở cấp ảnh.

Luồng demo khác ở bước đầu: MegaDetector phải tự tìm box, sau đó B2 phân loại
từng vùng và giao diện hiển thị top ba. Vì vậy, nhóm tách rõ kết quả đánh giá
classifier với chất lượng toàn bộ luồng detector và classifier. Checkpoint
được chọn bằng validation, sau đó nhóm khóa B2 trước khi đánh giá test.

### Slide 6 — Validation và lựa chọn B2

Nhóm đã xây dựng B0 làm baseline khởi động, B1 dùng toàn ảnh và B2 dùng vùng
cắt. Trên cùng 600 ảnh validation, B1 đạt macro-F1 khoảng 56,25%, còn B2 đạt
74,55%. Chênh lệch quan sát được là khoảng 18,30 điểm phần trăm.

Kết quả này ủng hộ việc dùng B2 trong phạm vi thực nghiệm hiện tại. Tuy nhiên,
nhóm chưa coi đó là bằng chứng rằng toàn bộ mức tăng chỉ do crop, vì vẫn cần
kiểm soát các yếu tố cấu hình và độ biến động giữa nhiều lần chạy.

Nhóm cũng đã thử B3 với trọng số lớp. B3 còn sai khác khi tái lập so với báo
cáo tham chiếu gốc, nên nhóm giữ B3 ở mức thăm dò và tiếp tục dùng B2. B0 chạy
trên tập thử nhỏ khác, nên nhóm không đặt điểm B0 cạnh B1/B2 để kết luận hơn kém.

### Slide 7 — Kết quả test và lỗi còn lại

Sau khi khóa B2, kết quả trên 600 ảnh test là macro-F1 72,63% và accuracy
73%. Mô hình dự đoán đúng 438 ảnh, còn 162 ảnh sai. Macro-F1 là trung bình F1
của từng lớp; nó không phải tỷ lệ ảnh đúng. Tỷ lệ ảnh đúng trong trường hợp
này là accuracy 73%.

Hiệu năng giữa các loài chưa đồng đều. F1 của gà lôi trắng khoảng 90,41%,
trong khi mang lớn khoảng 58,57%. Cặp mang lớn và nai bị nhầm 23 ảnh nếu cộng
cả hai chiều. Đây là các kết quả mô tả từ test; nhóm không sửa nhãn hoặc chọn
lại mô hình dựa trên những lỗi này. Các điểm test vừa nêu dùng box chuẩn,
chưa phải hiệu năng độc lập của toàn hệ thống MegaDetector cộng B2.

### Slide 8 — Demo ứng dụng

Ứng dụng hiện đã nạp được ảnh, vẽ nhiều box và hiển thị top ba cho từng vùng.
Nếu điểm cao nhất dưới ngưỡng duyệt, ảnh được chuyển sang cần kiểm tra. Người
dùng có thể xác nhận hoặc sửa nhãn, ghi trường hợp detector bỏ sót và xuất
kết quả JSON. Bản duyệt được lưu riêng để giữ lại dự đoán gốc.

Trên CPU Ryzen 5 7535HS, bốn threads và batch một ảnh, thời gian trung bình
khi model đã có trong cache là khoảng 5,55 giây mỗi ảnh. Lần đầu nạp model
khoảng 18,08 giây. Đây là phép đo trên mẫu train nhỏ, chưa phải cam kết tốc
độ cho mọi ảnh hoặc hệ thống thời gian thực.

**Nếu có demo trực tiếp:** Em chọn một ảnh train đã chuẩn bị, phân tích,
chỉ ra box và top ba, sau đó minh họa lưu một bản duyệt. Nhãn sửa để thử thao
tác không được coi là nhãn chuyên gia đã xác nhận.

### Slide 9 — Tiến độ theo từng vai trò

Theo phân công, TV1 phụ trách dữ liệu và điều phối; đã có EDA, manifest qua
các phiên bản, tập so sánh khóa và báo cáo kiểm kê test. TV2 phụ trách baseline,
mô hình toàn ảnh và đánh giá. TV3 phụ trách crop, B2 và khảo sát B3. TV4 phụ
trách ứng dụng, tích hợp model và log suy luận.

Trong quá trình làm, em có hỗ trợ thực hiện phần TV4 khi thành viên bận. TV4
đã trở lại; tài liệu bàn giao tuần một đến tuần bốn đã được chuẩn bị để thành
viên tiếp nhận ứng dụng và cải thiện giao diện. Code của bốn tuần đầu đã được
tích hợp vào nhánh main. Bản tích hợp ngày 25/10 đã qua 377 kiểm thử phần mềm;
đó là kiểm tra hành vi của chương trình, không phải tỷ lệ nhận dạng đúng.

### Slide 10 — Giới hạn và việc còn thiếu

Nhóm còn một số giới hạn cần giữ rõ trong báo cáo. Tập pilot chỉ có tám lớp
và được chọn có chủ đích, nên chưa đại diện đầy đủ cho dữ liệu thực địa.
MegaDetector đã dùng SWG khi huấn luyện, vì vậy kết quả demo trên SWG không
phải đánh giá detector độc lập. B3 chưa tái lập khớp hoàn toàn; điểm softmax
và ngưỡng duyệt hiện tại cũng chưa được hiệu chỉnh.

Về sản phẩm, demo hiện xử lý một ảnh mỗi lượt và xuất JSON. TV4 sẽ ưu tiên
làm giao diện rõ ràng, dễ duyệt hơn; lô nhỏ và CSV vẫn là phần dự kiến. Về
mô hình, nhóm muốn thử hướng mạnh hơn B2 nhưng phải so sánh có kiểm soát.
Mục tiêu accuracy 88% ở phần tiếp theo là tham vọng nghiên cứu, chưa phải
chất lượng đã đạt của demo.

### Slide 11 — Tuần 5: DINOv3 và mục tiêu accuracy ≥88%

Theo góp ý về hướng AI hiện đại, nhóm dự kiến thử DINOv3 ViT-S/16: tận dụng
trọng số học sẵn để lấy đặc trưng từ vùng động vật, rồi học bộ phân loại tám
lớp. Mục tiêu phấn đấu là accuracy từ 88% trở lên trên ảnh đủ điều kiện có
box chuẩn, đồng thời theo dõi macro-F1 và từng lớp. Mục tiêu này chưa phải
kết quả, và dùng mô hình hiện đại chưa có nghĩa đồ án đã đạt SOTA.

TV1 kiểm kê dữ liệu và khả năng tạo tập kiểm tra mới. TV2 chốt cách so sánh
với B2. TV3 chạy thử, lưu đặc trưng, checkpoint và log để tiếp tục được nếu
Colab ngắt. TV4 tiếp nhận ứng dụng, làm đẹp giao diện và chuẩn bị kết nối
model mới. Nhóm chốt dữ liệu và GPU ngày đầu, thử và chọn bằng validation
trong ngày hai đến năm, rồi tích hợp hai ngày cuối. Báo cáo được viết song
song; lô nhỏ và CSV được hoàn thiện theo thời gian còn lại.

### Slide 12 — Tuần 6: kiểm chứng cải tiến và bàn giao

Tuần sáu, nhóm kiểm chứng liệu ứng viên mới có cải thiện so với B2 trên cùng
dữ liệu và cách đo. Nếu chuẩn bị được tập kiểm tra mới ở các địa điểm chưa
dùng phát triển mô hình, nhóm khóa tập đó trước khi chọn ứng viên, rồi chỉ
mở sau khi đã khóa mô hình bằng validation. Nếu chưa đủ điều kiện, nhóm báo
kết quả ứng viên trên validation và giữ nguyên Test B2 đã công bố.

TV1 chốt dữ liệu và báo cáo; TV2 đối chiếu kết quả; TV3 kiểm tra nạp lại model;
TV4 tích hợp phương án đạt yêu cầu, đo tốc độ và quay demo. Nếu ứng viên chưa
đạt kiểm định, ứng dụng vẫn dùng B2. Nhóm thử cài sạch và tập bảo vệ hai lần.
Đích đến là cải thiện có bằng chứng cùng một ứng dụng dễ dùng hơn. Nhóm mong
thầy góp ý về hướng mô hình và cách đánh giá. Em cảm ơn thầy.

## B. Kế hoạch công việc hai tuần còn lại

Kế hoạch dưới đây cập nhật phần tuần 5–6 của phân công ban đầu theo định hướng
đã đưa vào slide 11–12. Chưa gắn ngày bắt đầu/hạn nộp cụ thể vì cần theo lịch
lớp; báo cáo ngày 27/10 không tự thay hạn nộp cuối. DINOv3, giao diện mới,
CSV và luồng theo lô đều là phần sắp làm, chưa phải đầu ra đã hoàn thành.

### Tuần 5 — Thử mô hình hiện đại và cải thiện trải nghiệm ứng dụng

| Chủ trì | Đầu ra | Tiêu chí bàn giao | Kiểm tra chéo |
| --- | --- | --- | --- |
| TV1 | Manifest ứng viên, kiểm kê train bổ sung, phương án tập kiểm tra mới; phần dữ liệu của báo cáo | Giữ `comparison_v1`; ghi số ảnh/chuỗi/địa điểm giữ và loại; dữ liệu bổ sung không giao các tập đánh giá | TV2 |
| TV2 | Quy trình so sánh B2–ứng viên và bảng validation | Cùng ảnh/nhãn/GT boxes, cách gộp crop và metric cấp ảnh; báo accuracy, macro-F1 và từng lớp; chọn bằng validation | TV3 |
| TV3 | Thử DINOv3 ViT-S/16 với bộ phân loại 8 lớp; đặc trưng, checkpoint, log và phần phương pháp | Nạp lại được; có seed, config, class map, preprocessing, SHA và nguồn pretrained; không tự động thay B2 | TV1 |
| TV4 | Giao diện cải tiến; adapter ứng viên khi có checkpoint đạt kiểm định; lô nhỏ/CSV nếu đủ thời gian | Giữ nhiều box, top 3, trạng thái cần kiểm tra, lưu duyệt/JSON; đo lại tốc độ trên cấu hình rõ ràng | TV2 |

- **Ngày 1:** chốt danh sách thí nghiệm, dữ liệu, chỉ số chọn model, quyền tải trọng số và lịch GPU; TV4 mở được bản B2 hiện tại và chốt bố cục UI.
- **Ngày 2–3:** TV3 trích xuất/lưu đặc trưng, huấn luyện bộ phân loại; TV2 đối chiếu validation; TV1 kiểm tra dữ liệu; TV4 chỉnh giao diện trên `feat/demo`.
- **Ngày 4–5:** chạy thêm cấu hình hoặc seed trong ngân sách đã chốt; chỉ tinh chỉnh backbone nếu tài nguyên và validation cho thấy cần thiết. Chốt ứng viên trước khi xem bất kỳ tập kiểm tra mới nào.
- **Ngày 6–7:** kiểm định nạp lại, tích hợp ứng viên đủ điều kiện, đo tốc độ và demo nội bộ; tổng hợp báo cáo. Nếu triển khai lô/CSV, kiểm tra cả ảnh lỗi, không có box và nhãn đã duyệt.

**Phạm vi mục tiêu 88%:** accuracy top-1 ở cấp ảnh cho tám lớp trên GT boxes,
gộp crop theo quy trình chung. Theo dõi trên validation để chọn ứng viên; chỉ
kết luận khả năng khái quát khi có đánh giá độc lập phù hợp. Tính trên toàn bộ
ảnh đủ điều kiện trong manifest đánh giá, kể cả ảnh điểm thấp; không chỉ tính
những ảnh model tự tin. Đây không phải mục tiêu top-3, macro-F1 hay accuracy
của toàn bộ luồng MegaDetector.

**So sánh công bằng:** lượt đầu dùng cùng train/validation với B2. Nếu bổ sung
train, ghi thành thí nghiệm riêng; không quy toàn bộ chênh lệch cho kiến trúc.
Không đưa ảnh, chuỗi hoặc địa điểm của validation/Test cũ hay tập kiểm tra mới
vào train. Giữ nguyên kết quả và manifest đã khóa của bốn tuần đầu.

**Phương án khả thi:** bắt đầu bằng backbone giữ nguyên trọng số và bộ phân
loại nhỏ, lưu đặc trưng để giảm chạy lại. Nếu chưa truy cập được DINOv3 kịp
mốc ngày 1, chuyển sang DINOv2 theo kế hoạch dự phòng và ghi đúng model đã dùng.
Đây là lựa chọn thử nghiệm của nhóm; nguồn mô hình là [DINOv3 chính thức](https://github.com/facebookresearch/dinov3)
và [model card DINOv2](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).

**Ưu tiên TV4:** theo [bàn giao tuần 1–4](../../handoff_tv4_return_ui.md), làm
đẹp giao diện và giữ đúng luồng B2 trước, rồi mới mở rộng. DINOv3 cần adapter
và preprocessing riêng sau kiểm định, không chỉ thay tên model trong dropdown.
Nếu thiếu thời gian, giảm phạm vi lô/CSV; vẫn bàn giao UI ổn định, JSON, báo cáo
thí nghiệm và video. Không bắt buộc đạt 88% bằng mọi giá để hoàn thành đồ án.

**Tiếp tục khi bị ngắt:** lưu manifest/hash, cấu hình, seed, log, đặc trưng đã
trích xuất và checkpoint lên ổ bền vững ngoài phiên Colab; ghi rõ lượt chạy
đang dở và lệnh tiếp tục. Không đổi split hoặc chạy lại Test để khôi phục tiến độ.

### Tuần 6 — Kiểm chứng cải tiến, đóng gói và tập bảo vệ

| Chủ trì | Đầu ra | Tiêu chí bàn giao | Kiểm tra chéo |
| --- | --- | --- | --- |
| TV1 | Dữ liệu có phiên bản, báo cáo cuối và phân vai nói | Nguồn/hình/số liệu nhất quán; công khai phạm vi, dữ liệu bổ sung và giới hạn đánh giá | TV4 |
| TV2 | Bảng so sánh, đánh giá độc lập nếu có tập mới đạt điều kiện; Q&A | B2 và ứng viên cùng tập/cách đo; không dùng Test cũ để chọn model; nếu thiếu tập mới chỉ kết luận trên validation | TV1 |
| TV3 | Kiểm định nạp lại, model card và slide kỹ thuật | Nạp đúng checkpoint/class map/preprocessing; ghi model và cấu hình thực tế, nguồn pretrained, giới hạn; không trình B3 như đã PASS | TV2 |
| TV4 | Demo model đạt yêu cầu, log tốc độ, video và gói nộp | UI dễ đọc, duyệt/lưu/xuất đúng; CSV nếu đã nghiệm thu; có B2 và video dự phòng; cài sạch chạy được | TV3 |

- **Ngày 1–3:** đánh giá theo quy trình đã chốt, kiểm tra cài mới, cố định phiên bản nộp và hoàn thiện báo cáo/slide.
- **Ngày 4:** tập bảo vệ lần 1; ghi câu hỏi và điểm còn khó giải thích.
- **Ngày 5:** sửa lỗi cần thiết, tập lần 2 và quay video dự phòng.
- **Ngày 6–7:** đóng gói, kiểm tra mở file/demo khi đã tải sẵn weights, sao lưu.

**Điều kiện đánh giá độc lập:** chỉ dùng tập mới khi có đủ dữ liệu phù hợp,
nhãn được kiểm tra và các địa điểm chưa dùng phát triển mô hình. TV1 khóa tập
trước khi chọn ứng viên; TV2 mở sau khi đã khóa model bằng validation. Đánh
giá B2 và ứng viên trên cùng tập mới, công khai số mẫu từng lớp và giới hạn
lớp ít mẫu. Không lấy 73% trên Test cũ trừ điểm trên tập khác để tuyên bố mức tăng.

Nếu không chuẩn bị được tập mới, chỉ báo kết quả ứng viên trên validation,
giữ Test B2 73,00% accuracy / 72,63% macro-F1 như mốc lịch sử. Không gọi
validation là Test độc lập. Quy tắc không dùng Test để chọn model phù hợp với
[hướng dẫn tránh rò rỉ dữ liệu của scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

Không thêm tính năng lớn trong tuần sáu. Nếu ứng viên chưa vượt kiểm định,
chưa cải thiện phù hợp hoặc quá chậm, demo tiếp tục dùng B2 và báo cáo nêu
đúng kết quả nghiên cứu. Checkpoint bàn giao riêng kèm SHA; không đưa file
trọng số lên Git chỉ để thuận tiện tải.

## C. Câu hỏi thầy có thể hỏi

### 1. Nhóm đã làm được gì để nói là hoàn thành hai phần ba?

Nhóm đã có đầu ra chính của bốn tuần đầu: dữ liệu khóa, B0/B1/B2, Test B2 và
demo có duyệt lại. Hai phần ba là tiến độ theo sáu chặng kế hoạch; chưa phải
phần trăm khối lượng được đo độc lập. Vẫn còn đóng gói và hoàn thiện ứng dụng.

### 2. Macro-F1 74,55% có cao chưa, sao không đạt 90%?

Không có ngưỡng 90% chung cho mọi bài toán. 74,55% là validation; test hiện
là 72,63%. Cần xét cùng dữ liệu, cách chia, baseline và từng lớp. Trong các
lượt chạy hiện có, B2 cao hơn B1 trên validation, nhưng lớp khó còn nhiều lỗi.
Nhóm dùng mô hình để hỗ trợ người duyệt, chưa coi là đủ cho tự động ra quyết định.
Mục tiêu mới là accuracy ≥88%, khác với macro-F1 74,55%; muốn so sánh phải
dùng cùng metric và cùng tập đánh giá.

### 3. Macro-F1 khác accuracy thế nào?

Accuracy là số ảnh đúng chia tổng số ảnh. Với B2 test, đó là 438/600 = 73%.
F1 của một lớp kết hợp precision và recall; macro-F1 là trung bình F1 của tám
lớp, mỗi lớp có trọng số ngang nhau. Không gọi 72,63% macro-F1 là “72,63% ảnh đúng”.

### 4. Vì sao không dùng cả hơn hai triệu ảnh?

Nhóm đã khảo sát metadata toàn bộ nhưng chọn tập con phù hợp thời gian và tài
nguyên. Chỉ một phần dữ liệu có box hợp lệ và đáp ứng điều kiện so sánh B1/B2.
Pilot 4.000 ảnh giúp hoàn thiện quy trình có kiểm tra, nhưng hạn chế khả năng
khái quát; việc mở rộng dữ liệu là hướng phát triển sau phạm vi hiện tại.

### 5. Nhóm đã tránh rò rỉ dữ liệu như thế nào?

Chia theo địa điểm và kiểm tra giao nhau về ID, file, chuỗi và địa điểm; giữ
split của ảnh gốc cho mọi crop. Có kiểm tra checksum và trùng RGB chính xác.
Không khẳng định đã loại mọi ảnh gần giống: near-duplicate chưa được quét đầy
đủ. Test có một cặp trùng RGB cùng tập, đã công khai và giữ nguyên sau khóa.

### 6. Vì sao B2 tốt hơn B1?

Giả thuyết là crop giúp mô hình tập trung vào động vật và giảm ảnh hưởng nền.
Kết quả các lượt chạy hiện tại phù hợp giả thuyết đó, nhưng chưa đủ để quy
toàn bộ mức tăng cho một yếu tố. Cần kiểm soát các cấu hình và chạy nhiều seed
để kết luận mạnh hơn. Đó là giới hạn thực nghiệm nhóm sẽ ghi trong báo cáo.

### 7. B3 mới hơn thì có tốt hơn không?

Tên B3 chỉ là nhãn một thử nghiệm trọng số lớp, không bảo đảm tốt hơn. B3 còn
sai khác dự đoán so với tham chiếu gốc khi nạp kiểm định, và thiếu một phần
nhật ký/runtime gốc. Nhóm đã sửa công cụ để không báo PASS sai, nhưng việc đó
không tự giải quyết lịch sử B3. Vì vậy B2 vẫn là mô hình chính và B3 không chạy Test.

### 8. Điểm Test này có chứng minh detector hoạt động tốt không?

Không. Điểm Test công bố là của B2 trên GT boxes. Trong demo, MegaDetector phải
tự tìm box, nên lỗi phát hiện có thể làm giảm chất lượng toàn luồng. Hơn nữa
MegaDetector đã dùng SWG khi huấn luyện; chưa có đánh giá detector độc lập trên
dữ liệu ngoài nguồn này trong phạm vi đồ án hiện tại.

### 9. Tại sao cần người duyệt, và điểm 0,9 có nghĩa là gì?

Mô hình vẫn có thể nhầm, kể cả khi điểm cao. Softmax 0,9 là điểm tương đối của
model, chưa được hiệu chỉnh thành độ tin cậy đúng 90%. Người duyệt có thể sửa
nhãn, giữ chưa xác định hoặc ghi detector bỏ sót. Bản sửa được lưu riêng để
không làm mất kết quả gốc.

### 10. Hai tuần cuối có huấn luyện lại để tăng điểm không?

Có. Kế hoạch đã cập nhật sang thử DINOv3 với bộ phân loại tám lớp, ưu tiên
giữ nguyên backbone để trích xuất đặc trưng trước; fine-tune là bước tùy
tài nguyên. Chọn cấu hình bằng validation và giữ B2 làm đối chứng. Không
dùng Test đã xem để chọn augmentation, threshold hoặc checkpoint. Nếu chưa
có tập kiểm tra mới phù hợp, kết quả cải tiến chỉ được báo ở mức validation.

### 11. Thống kê bao nhiêu ảnh có loài có phải đếm số cá thể không?

Không. Một cá thể có thể xuất hiện ở nhiều ảnh trong cùng chuỗi hoặc ở các
lần khác nhau. Nhóm chỉ báo số ảnh/box/chuỗi theo định nghĩa dữ liệu; chưa có
nhận dạng cá thể hoặc phương pháp ước lượng quần thể.

### 12. Nhóm định làm “SOTA AI” theo nghĩa nào?

SOTA là *state of the art*, tức mức tốt nhất đã được chứng minh trong một
bài toán, bộ dữ liệu và quy trình đánh giá cụ thể. Nhóm định ứng dụng mô
hình nền tảng thị giác DINOv3 thay cho việc chỉ dừng ở ResNet18. Đây là hướng
tiếp cận hiện đại để kiểm chứng trên dữ liệu nhóm, chưa phải tuyên bố đồ án
đạt SOTA trên SWG. Nguồn kiến trúc và trọng số: [DINOv3](https://github.com/facebookresearch/dinov3).

### 13. Nhóm có chắc đạt accuracy 88% không?

Chưa. Đây là mục tiêu phấn đấu, hiện chưa có kết quả DINOv3 của nhóm. Việc
thay backbone có thể giúp nhưng phải đo lại, đặc biệt với ảnh đêm, vật thể
nhỏ và lớp dễ nhầm. Nếu chỉ đạt 88% trên validation thì chỉ báo đúng như vậy;
nếu chưa đạt, vẫn báo kết quả thực tế và phân tích nguyên nhân. Không bỏ ảnh
khó, sửa nhãn để tăng điểm hoặc tính riêng các ảnh điểm cao.

### 14. TV4 trở lại thì sẽ làm gì?

TV4 nhận lại code và tài liệu tuần một đến tuần bốn, tiếp tục trên `feat/demo`.
Ưu tiên là bố cục ảnh/box/kết quả rõ ràng, trạng thái dễ hiểu và thao tác duyệt
thuận tiện, đồng thời giữ nguyên dự đoán gốc và bản duyệt. Khi có checkpoint
mới đạt kiểm định, TV4 cùng TV3 kết nối vào demo; TV2 kiểm tra chéo. Việc đổi
giao diện không cần đợi huấn luyện xong model mới.

## D. Kịch bản demo ngắn và chuẩn bị trước buổi báo cáo

Mở PowerShell tại thư mục repo và chạy:

```powershell
cd D:\VLU\261\ML\CameraTrapML
.venv\Scripts\python.exe -X utf8 scripts\run_demo.py --port 8765
```

Mở <http://127.0.0.1:8765>. Nếu server đang chạy thì dùng trang hiện tại. Giữ
PowerShell mở. Chạy trước một ảnh để model vào cache; nếu demo tốc độ, nói rõ
đang dùng cache, không gọi thời gian đó là lần nạp đầu.

| Thời gian | Thao tác | Câu giải thích |
| --- | --- | --- |
| 0–10 giây | Chọn ảnh train đã chuẩn bị, giữ MegaDetector + B2 | “Đây là ảnh minh họa luồng, không phải đánh giá Test mới.” |
| 10–25 giây | Phân tích, chỉ vào box và top 3 | “Mỗi box có gợi ý riêng; các điểm là softmax chưa hiệu chỉnh.” |
| 25–45 giây | Nhập người duyệt, giữ chưa xác định nếu không chắc | “Người dùng kiểm tra lại; không tự gắn nhãn loài lạ từ điểm thấp.” |
| 45–60 giây | Lưu và xuất JSON | “Kết quả gốc và nhận xét người duyệt được giữ tách biệt.” |

Chuẩn bị trước:

- Điền tên nhóm/thành viên và chia lời nói đúng người làm thực tế.
- Dùng PowerPoint bản `MucTieu88_v3`; slide 11–12 là kế hoạch tương lai. Nếu vẫn dùng bản PPTX này, nói bổ sung ở slide 3 rằng tuần 5 đã mở rộng sang thử model mới, và ở slide 9 rằng TV4 đã trở lại; phần chữ trên các slide 1–10 của bản đó chưa đổi.
- Mang máy đã có môi trường, MegaDetector và checkpoint B2; thử mở web trước giờ báo cáo.
- Chuẩn bị ảnh chụp hoặc video ngắn làm phương án dự phòng nếu demo gặp sự cố.
- Nếu minh họa ảnh lỗi/no detection bằng Giả lập, nói rõ đó là tình huống giả lập.
- Không dùng nhãn sửa tùy ý trong screenshot QA như bằng chứng nhận dạng đúng.
- Không chạy thêm huấn luyện, benchmark hoặc official Test để lấy số mới ngay trước buổi trình bày.

## E. Bảng số liệu và nguồn để đối chiếu

| Nội dung | Giá trị dùng trong bài | Nguồn |
| --- | --- | --- |
| Metadata gốc / box hợp lệ | 2.039.657 bản ghi ảnh / 101.384 box hợp lệ theo kiểm tra tọa độ | [EDA](../../../reports/eda/EDA_member1.md) |
| Tập đủ điều kiện / pilot | 31.589 / 4.000 ảnh | [EDA](../../../reports/eda/EDA_member1.md) |
| Train / validation / test | 2.800 / 600 / 600 ảnh; 8 lớp | [Summary](../../../data/processed/comparison_v1/summary.json) |
| Test theo nhóm | 600 ảnh / 495 chuỗi / 98 địa điểm / 680 GT crop | [TV1 tuần 4](../../../reports/tv1_w4/REPORT.md) |
| B1 validation macro-F1 | 56,25% | [TV2 tuần 3](../../../reports/tv2/TV2_W3.md) |
| B2 validation macro-F1 | 74,55% | [Kiểm định B2](../../../reports/tv4_w3_continuation/REPORT.md) |
| B2 validation accuracy | 74,67%; 448/600 ảnh đúng | [Kiểm định B2](../../../reports/tv4_w3_continuation/REPORT.md) |
| B2 Test macro-F1 / accuracy | 72,63% / 73,00% | [Test chính thức](../../../reports/tv2/TV2_W4_TEST_EVALUATION.md) |
| B2 Test đúng / sai | 438 / 162 trên 600 ảnh | [Test metrics](../../../reports/tv2/w4_evidence/continuation_02/official_test/test_metrics.json) |
| Test F1 gà lôi trắng / mang lớn | 90,41% / 58,57% | [Phân tích lỗi](../../../reports/tv2/TV2_W4_ERROR_ANALYSIS.md) |
| Mang lớn ↔ nai trên Test | 12 + 11 = 23 ảnh | [Phân tích lỗi](../../../reports/tv2/TV2_W4_ERROR_ANALYSIS.md) |
| B3 | Tái lập gốc chưa khớp; ngoài Test/demo | [Bản sửa TV3](../../../reports/tv3/W4_FINAL_FIX.md) |
| Demo warm / cold | Mean 5,55 giây/ảnh / lần đầu 18,08 giây | [Benchmark TV4](../../../reports/tv4_w4/REPORT.md) |
| Kiểm thử bản chung | 377/377 PASS ngày 25/10; không phải tỷ lệ nhận dạng | [Tích hợp tuần 4](../../integration_week4.md) |
| TV4 tiếp nhận lại | Tài liệu tuần 1–4 đã chuẩn bị; UI mới chưa triển khai | [Bàn giao TV4](../../handoff_tv4_return_ui.md) |
| Mục tiêu mới | Accuracy top-1 ≥88% ở cấp ảnh, 8 lớp, GT boxes; chưa có kết quả | [Slide 11–12 đã cập nhật](slides/CameraTrapML_TienDo_27-10-2026_MucTieu88_v3.pptx) và kế hoạch mục B |
| Hướng mô hình | DINOv3 ViT-S/16; DINOv2 dự phòng nếu chưa truy cập được trọng số kịp lịch | [DINOv3](https://github.com/facebookresearch/dinov3), [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) |
| Kế hoạch tuần 5–6 | Cập nhật tại mục B; kế hoạch gốc được giữ để truy vết | [Kế hoạch gốc local](../../../plan_outputs/ke_hoach_6_tuan/build/plan.json) |

Các giá trị phần trăm làm tròn để trình bày; báo cáo/JSON gốc giữ số đầy đủ.
Nguồn dữ liệu công khai: [SWG Camera Traps trên LILA](https://lila.science/datasets/swg-camera-traps).
Repo: [Camera-Trap-ML](https://github.com/huyryan220806/Camera-Trap-ML).
