# Outline slide báo cáo tiến độ CameraTrapML

**Buổi trình bày:** 27/10/2026 · **Số liệu chốt:** 26/10/2026, theo bản tích hợp `60516f5`.
**Quy mô đề xuất:** 12 slide chính, khoảng 10–12 phút, chưa tính hỏi đáp.
**Người trình bày:** TV1 hoặc chia theo vai trò bên dưới. Điền tên thật trước khi thiết kế.

**Thông điệp chính:** Nhóm đã hoàn thành các đầu ra chính của 4/6 tuần: dữ liệu
đã khóa, mô hình B2 đã đánh giá và demo đã chạy. Hai tuần còn lại thử mô hình
nền tảng thị giác với mục tiêu accuracy ≥88%, kiểm chứng với B2 và cải thiện
giao diện. “2/3” là mốc của lộ trình, không phải kết quả đo chính xác 67% tổng
khối lượng công việc. Mức 88% là mục tiêu, chưa phải kết quả.

Lời trình bày theo từng slide nằm trong [file 02](02_noi_dung_trinh_bay.md).
Phần “Đưa lên slide” dưới đây là nội dung ngắn để chép vào PowerPoint/Canva;
phần giải thích và nguồn không cần đưa hết lên màn hình.
PowerPoint mới nhất: [bản mục tiêu 88%](slides/CameraTrapML_TienDo_27-10-2026_MucTieu88_v3.pptx).
Outline này cập nhật cả lộ trình và việc TV4 trở lại; PPTX đó mới thay slide
11–12, nên dùng nội dung dưới đây khi chỉnh tiếp slide 3, 9 và 10.

## Slide 1 — CameraTrapML: báo cáo tiến độ tuần 4/6

**Đưa lên slide**

- Ứng dụng học máy trong giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera.
- Môn: Học máy và ứng dụng · Nhóm: [điền tên nhóm và 4 thành viên].
- Mốc hiện tại: hoàn thành các đầu ra chính của tuần 1–4, chuẩn bị tuần 5–6.

**Gợi ý trình bày:** Một ảnh camera trap hoặc ảnh demo làm nền phụ; đặt tên ngắn
CameraTrapML làm tiêu đề lớn, tên đề tài đầy đủ làm phụ đề. Chỉ dùng một ảnh.
**Thời lượng:** 25 giây · **Người nói:** TV1.

## Slide 2 — Bài toán và phạm vi đồ án

**Đưa lên slide**

- Bẫy camera tạo nhiều ảnh; cần công cụ hỗ trợ rà soát và gợi ý loài.
- Phạm vi thực nghiệm: 8 lớp, 4.000 ảnh được chọn từ SWG.
- Đầu ra: vùng động vật, top 3 gợi ý và chức năng người dùng duyệt lại.
- Câu hỏi nghiên cứu: phân loại toàn ảnh và phân loại vùng cắt khác nhau thế nào trên cùng tập ảnh?

**Gợi ý trình bày:** Ảnh đầu vào → box → gợi ý loài → người duyệt.
**Điểm cần nói:** Đây là nguyên mẫu hỗ trợ phân loại ảnh; chưa phải hệ thống
giám sát quần thể đã triển khai thực địa. Tên đề tài giữ nguyên, nhưng không
khẳng định cả 8 lớp đều là loài quý hiếm hoặc cùng mức độ đe dọa.
**Thời lượng:** 40 giây · **Người nói:** TV1.

## Slide 3 — Lộ trình 6 tuần và vị trí hiện tại

**Đưa lên slide**

| Chặng | Nội dung | Trạng thái |
| --- | --- | --- |
| Tuần 1 | Khảo sát metadata, lớp và chia tập | Đã có đầu ra |
| Tuần 2 | Tải pilot, baseline B0, demo detector | Đã có đầu ra |
| Tuần 3 | Khóa dữ liệu, B1/B2, tích hợp classifier | Đã có đầu ra |
| Tuần 4 | Chốt B2, đánh giá test, duyệt lại và đo tốc độ | Đã có đầu ra; giữ giới hạn B3 |
| Tuần 5 | Thử DINOv3, mục tiêu accuracy ≥88%; cải thiện UI, viết báo cáo | Kế hoạch cập nhật |
| Tuần 6 | Kiểm chứng cải tiến, tích hợp, cài sạch, bảo vệ và đóng gói | Tiếp theo |

**Gợi ý trình bày:** Timeline 6 ô; đánh dấu “Đang ở đây” sau tuần 4. Không dùng
vòng tròn phần trăm khiến người nghe hiểu là đã nghiệm thu 67% mọi tính năng.
**Nguồn:** [Kế hoạch gốc](../../../plan_outputs/ke_hoach_6_tuan/build/plan.json)
và [biên bản tích hợp](../../integration_week4.md); tuần 5–6 cập nhật theo
[kế hoạch hiện tại](02_noi_dung_trinh_bay.md).
**Thời lượng:** 45 giây · **Người nói:** TV1.

## Slide 4 — Dữ liệu thực sự dùng trong đồ án

**Đưa lên slide**

- Metadata SWG đã khảo sát: 2.039.657 bản ghi ảnh; 101.384 box hợp lệ theo kiểm tra tọa độ.
- Tập đủ điều kiện ban đầu: 31.589 ảnh → pilot dùng thực nghiệm: **4.000 ảnh, 8 lớp**.
- **Train 2.800 · Validation 600 · Test 600**.
- Chia theo địa điểm; kiểm tra không giao nhau về địa điểm và chuỗi giữa các tập.

**Gợi ý trình bày:** Dòng chọn dữ liệu và thanh chia 70/15/15. Chú thích rõ:
“Khảo sát metadata toàn bộ; tải và thực nghiệm trên pilot 4.000 ảnh”.
Không nói đã tải/huấn luyện trên hơn 2 triệu ảnh.
**Nguồn:** [EDA](../../../reports/eda/EDA_member1.md),
[summary comparison_v1](../../../data/processed/comparison_v1/summary.json).
**Thời lượng:** 55 giây · **Người nói:** TV1.

## Slide 5 — Phương pháp và hai luồng cần phân biệt

**Đưa lên slide**

**Đánh giá mô hình:** ảnh + nhãn/box chuẩn → toàn ảnh B1 hoặc crop B2 → metric cấp ảnh.

**Demo ứng dụng:** ảnh mới → MegaDetector → crop từng box → B2 → top 3 → người dùng duyệt.

- Backbone: ResNet18, khởi tạo từ trọng số ImageNet.
- B1/B2 dùng cùng danh sách ảnh và split đã khóa.
- Chọn checkpoint bằng validation, khóa B2 trước khi chạy test.

**Gợi ý trình bày:** Hai dòng sơ đồ tách biệt, dùng nhãn “GT box” và “Box detector”.
**Điểm cần nói:** Đánh giá B2 gộp điểm các GT crop về một dự đoán mỗi ảnh;
demo giữ kết quả riêng từng box. Hai cách sử dụng có mục đích khác nhau.
**Nguồn:** [Dữ liệu so sánh](../../handoff_tv1_w3.md),
[quy trình Test](../../../reports/tv2/TV2_W4_TEST_EVALUATION.md).
**Thời lượng:** 60 giây · **Người nói:** TV3 hoặc TV1.

## Slide 6 — Kết quả validation và quyết định chọn B2

**Đưa lên slide**

| Phương án | Vai trò / kết quả |
| --- | --- |
| B0 | Baseline khởi động trên tập thử nhỏ |
| B1, toàn ảnh | Macro-F1 **56,25%** |
| B2, vùng cắt GT | Macro-F1 **74,55%** |
| B3, thử trọng số lớp | Tái lập chưa khớp hoàn toàn; giữ ở mức thăm dò |

**Quyết định:** Khóa B2 làm bộ phân loại chính.

**Gợi ý trình bày:** Biểu đồ chỉ có hai cột B1/B2, trục 0–100%, nhãn
“Macro-F1 validation, cùng 600 ảnh”. B0/B3 để ghi chú, không thêm cột số liệu
khác tập hoặc chưa được xác nhận tái lập.
**Điểm cần nói:** Chênh lệch khoảng **18,30 điểm phần trăm** trong các lượt chạy
đã ghi nhận; không quy toàn bộ chênh lệch cho riêng thao tác crop khi chưa có
thí nghiệm kiểm soát mọi yếu tố và nhiều seed.
**Nguồn:** [B1](../../../reports/tv2/TV2_W3.md),
[B2](../../../reports/tv4_w3_continuation/REPORT.md),
[giới hạn B3](../../../reports/tv3/W4_FINAL_FIX.md).
**Thời lượng:** 60 giây · **Người nói:** TV3.

## Slide 7 — Kết quả test và các lỗi còn lại

**Đưa lên slide**

- B2 test: **Macro-F1 72,63% · Accuracy 73,00%**.
- Đúng **438/600 ảnh**, sai 162 ảnh; mỗi lớp có 75 ảnh test.
- F1: gà lôi trắng **90,41%**; mang lớn **58,57%**.
- Nhầm mang lớn ↔ nai: **23 ảnh** trên test, tính cả hai chiều.

**Gợi ý trình bày:** Hai số chính + confusion matrix; chú thích nhìn rõ:
“Đánh giá classifier trên GT boxes, không phải độ chính xác toàn hệ thống”.
**Điểm cần nói:** Macro-F1 là trung bình F1 của từng lớp, không phải phần trăm
ảnh dự đoán đúng. Lớp khó còn nhiều lỗi nên cần chức năng duyệt lại.
**Nguồn:** [Test chính thức](../../../reports/tv2/TV2_W4_TEST_EVALUATION.md),
[phân tích lỗi](../../../reports/tv2/TV2_W4_ERROR_ANALYSIS.md).
**Thời lượng:** 60 giây · **Người nói:** TV2.

## Slide 8 — Demo hiện tại đã chạy được gì?

**Đưa lên slide**

- Nạp ảnh, phát hiện nhiều box, hiển thị top 3 và điểm dự đoán.
- Điểm thấp → cần kiểm tra; sửa nhãn và ghi detector bỏ sót.
- Lưu lịch sử duyệt, giữ dự đoán gốc, xuất JSON.
- CPU Ryzen 5 7535HS, 4 threads, batch ảnh 1: **5,55 giây/ảnh khi có cache**.

**Gợi ý trình bày:** Một ảnh chụp giao diện đủ lớn; có thể demo 45–60 giây.
Ghi chú nhỏ: “Lần đầu nạp model khoảng 18,08 giây; số đo trên mẫu train nhỏ”.
Không ghi real-time, không nói đã có giao diện xử lý theo lô hoặc xuất CSV.
**Nguồn:** [TV4 tuần 4](../../../reports/tv4_w4/REPORT.md).
**Thời lượng:** 75 giây, gồm demo nếu có · **Người nói:** TV4 hoặc TV1.

## Slide 9 — Đầu ra đã hoàn thành theo vai trò

**Đưa lên slide**

| Vai trò | Đầu ra hiện có |
| --- | --- |
| TV1 — dữ liệu | EDA, manifest v1/v2, comparison_v1, kiểm kê test |
| TV2 — đánh giá | B0/B1, bảng metric và confusion matrix Test B2 |
| TV3 — vùng cắt | Pipeline crop, B2, khảo sát B3 và phân tích lỗi |
| TV4 — ứng dụng | Detector + classifier, cache, duyệt lại, log tốc độ |

- Bản chung đã gộp vào `main`; **377/377 kiểm thử phần mềm đạt ngày 25/10**.
- TV4 đã trở lại, tiếp nhận ứng dụng và cải thiện giao diện.

**Điểm cần nói:** Đây là phân công theo vai trò. TV1 đã hỗ trợ thực hiện phần
TV4 khi TV4 bận; đã chuẩn bị [bàn giao tuần 1–4](../../handoff_tv4_return_ui.md).
Khi điền tên hoặc chia lời nói, ghi đúng đóng góp thực tế.
Kiểm thử phần mềm đạt không đồng nghĩa mô hình nhận dạng đúng 100%.
**Gợi ý trình bày:** Bảng 4 hàng, không chụp màn hình log Git dài.
**Thời lượng:** 45 giây · **Người nói:** TV1.

## Slide 10 — Giới hạn và phần chưa hoàn thành

**Đưa lên slide**

- Chỉ 8 lớp và pilot 4.000 ảnh; chưa đánh giá triển khai thực địa.
- MegaDetector đã dùng SWG khi huấn luyện; kết quả SWG không độc lập với detector.
- B3 còn vấn đề tái lập; softmax và ngưỡng duyệt chưa được hiệu chỉnh.
- Tiếp theo: UI dễ dùng hơn; thử model mới, lô nhỏ/CSV và hồ sơ nộp.

**Gợi ý trình bày:** Hai nhóm “Giới hạn nghiên cứu” và “Việc cần hoàn thiện”.
**Điểm cần nói:** Điểm thấp không chứng minh loài lạ; không có box không chứng
minh ảnh trống. DINOv3 chưa được chạy trong dự án; mục tiêu accuracy 88% chưa
phải kết quả và không thay cho việc báo macro-F1/từng lớp.
**Thời lượng:** 45 giây · **Người nói:** TV1.

## Slide 11 — Tuần 5: DINOv3 và mục tiêu accuracy ≥88%

**Đưa lên slide**

**Mục tiêu phấn đấu:** accuracy top-1 ≥88% ở cấp ảnh, 8 lớp, box chuẩn GT.

| Phụ trách | Công việc | Bàn giao |
| --- | --- | --- |
| TV1 | Kiểm kê train bổ sung, kiểm tra split và khả năng có test mới | Manifest ứng viên + kế hoạch đánh giá |
| TV2 | So sánh B2–ứng viên trên cùng dữ liệu/cách đo | Accuracy, macro-F1, kết quả từng lớp |
| TV3 | Thử DINOv3 ViT-S/16 + phân loại 8 lớp | Đặc trưng lưu sẵn, checkpoint và log |
| TV4 | Cải thiện UI; nối model đủ điều kiện; lô nhỏ/CSV theo thời gian | Giao diện, adapter và log tốc độ |

**Lịch:** ngày 1 chốt dữ liệu/GPU → ngày 2–5 thử và chọn bằng validation → ngày 6–7 tích hợp.

**Gợi ý trình bày:** Mục tiêu lớn phía trên, bảng 4 hàng, chân slide ghi rõ:
“88% chưa phải kết quả; áp dụng mô hình hiện đại chưa đồng nghĩa đạt SOTA”.
**Điểm cần nói:** Thử backbone giữ nguyên trọng số và học bộ phân loại trước;
fine-tune nếu đủ tài nguyên, DINOv2 dự phòng nếu chậm quyền tải trọng số.
TV4 làm đẹp UI trên B2 trước, không phải chờ model mới. Viết báo cáo song song.
**Nguồn mô hình:** [DINOv3](https://github.com/facebookresearch/dinov3),
[DINOv2](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).
**Thời lượng:** 75 giây · **Người nói:** TV1 hoặc TV3.

## Slide 12 — Tuần 6: kiểm chứng cải tiến và bàn giao

**Đưa lên slide**

**B2 so với ứng viên mới — cùng dữ liệu, cùng cách đo.**

| Chủ trì | Bằng chứng và sản phẩm cuối |
| --- | --- |
| TV1 | Dữ liệu có phiên bản, báo cáo cuối |
| TV2 | So sánh B2; đánh giá độc lập nếu có tập kiểm tra mới đã khóa |
| TV3 | Kiểm định nạp lại, model card và slide kỹ thuật |
| TV4 | Demo model đạt yêu cầu, CSV nếu nghiệm thu, video và gói nộp |

- Cài sạch, hai lần tập bảo vệ, video dự phòng.
- **Đích đến: cải thiện có bằng chứng và ứng dụng dễ dùng hơn.**

**Chú thích bắt buộc:** Nếu chưa có tập kiểm tra mới phù hợp, báo kết quả ứng
viên trên validation và giữ nguyên Test B2 đã công bố.
**Điểm cần nói:** Khóa tập kiểm tra mới trước khi chọn ứng viên, khóa model
bằng validation rồi mới đánh giá. Không so điểm trên hai tập khác nhau để
tính mức tăng. B2 là phương án demo dự phòng nếu ứng viên chưa đạt kiểm định
hoặc quá chậm. Không thêm tính năng lớn ở tuần 6.
**Thời lượng:** 60 giây · **Người nói:** TV1.

## Tài nguyên có thể đưa vào slide

| Nội dung | File | Cách dùng |
| --- | --- | --- |
| Confusion matrix Test B2 | [PNG](../../../reports/tv2/w4_evidence/continuation_02/official_test/confusion_matrix.png) | Chú thích ma trận chuẩn hóa theo hàng; không đọc ô như số đếm tuyệt đối |
| Ma trận số đếm gốc | [CSV](../../../reports/tv2/w4_evidence/continuation_02/official_test/confusion_matrix.csv) | Dùng nếu muốn dựng lại ma trận bằng số lượng |
| Ảnh giao diện tuần 4 | [Desktop](../../../reports/tv4_w4/evidence/desktop.png) | Có sửa nhãn giả lập QA; không dùng nhãn sửa làm minh họa nhận dạng đúng |
| Số liệu chia tập | [Summary](../../../data/processed/comparison_v1/summary.json) | Vẽ 2.800 / 600 / 600; không dùng số crop thay số ảnh |
| Nguồn dữ liệu | [SWG trên LILA](https://lila.science/datasets/swg-camera-traps) | Ghi nguồn ảnh/dataset ở chân slide dùng ảnh SWG |

Nếu dùng ảnh chụp QA có sẵn, chú thích “Minh họa kiểm thử giao diện; nhãn sửa
chỉ phục vụ QA”. Tốt hơn là chụp một lần phân tích B2 mới trước buổi trình bày,
chưa sửa nhãn tùy ý. Không chọn ảnh Test mới để chứng minh mô hình tốt.

## Cách rút xuống 5–7 phút

Giữ slide 1, 2, 3, 4, 5, 6, 7, 8, 11, 12; ghép tiến độ vai trò vào lời nói
slide 3 và nêu giới hạn trong slide 7–8. Dùng ảnh demo thay chạy trực tiếp.
Phần hỏi đáp và bảng số liệu dự phòng nằm ở cuối file 02.

## Những cách diễn đạt cần tránh

| Tránh nói | Nên nói |
| --- | --- |
| “Đã làm xong chính xác 67% mọi công việc” | “Đã hoàn thành các đầu ra chính của 4/6 tuần” |
| “Hệ thống có độ chính xác 74,55% trên test” | “B2 validation macro-F1 74,55%; Test macro-F1 72,63%, accuracy 73,00%” |
| “Huấn luyện hơn 2 triệu ảnh” | “Khảo sát metadata hơn 2 triệu ảnh; thực nghiệm trên pilot 4.000 ảnh” |
| “B2 cao hơn nên crop chắc chắn là nguyên nhân” | “B2 đạt kết quả cao hơn trong các lượt chạy hiện có; còn yếu tố cấu hình và ngẫu nhiên” |
| “377 test chứng minh nhận dạng hoàn hảo” | “377 kiểm thử xác nhận các hành vi phần mềm đã kiểm tra” |
| “B3 đã vượt qua kiểm định hoàn toàn” | “B3 còn giới hạn tái lập; nhóm giữ B2” |
| “Điểm 0,9 là xác suất đúng 90%” | “Đó là điểm softmax chưa được hiệu chỉnh” |
| “Dùng DINOv3 nên đồ án đã đạt SOTA” | “Thử mô hình nền tảng thị giác hiện đại và kiểm chứng trên dữ liệu nhóm” |
| “Hệ thống đã đạt accuracy 88%” | “Mục tiêu phấn đấu ≥88% cho classifier 8 lớp trên GT boxes; chưa có kết quả” |
| “88% trên tập mới tăng 15 điểm so với 73% Test B2 cũ” | “Chỉ tính chênh lệch khi B2 và ứng viên được đo trên cùng tập và cùng cách đo” |
