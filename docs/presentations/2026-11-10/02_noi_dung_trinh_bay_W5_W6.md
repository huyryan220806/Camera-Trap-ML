# CameraTrapML: nội dung trình bày tiến độ tuần 5–6

> Cập nhật 10/11/2026. Tuần 5 đã hoàn thành. Tuần 6 đang triển khai và các thành viên vẫn đang train. Đây là báo cáo giữa chặng, chưa phải báo cáo nghiệm thu tuần 6.

Bộ slide: `slides/CameraTrapML_TienDo_W5_W6_10-11-2026.pptx`. Có thể trình bày khoảng 8–10 phút. Phần kết quả và trạng thái chính nằm ở slide 6, 7, 9, 11, 12.

## Slide 1: Báo cáo tiến độ tuần 5–6

Em xin báo cáo tiến độ đến ngày 10/11/2026. Nhóm đã hoàn thành và tích hợp phần tuần 5. Tuần 6 đang triển khai, các thành viên vẫn đang huấn luyện. Do lịch báo cáo đến sớm hơn thời điểm đóng các thử nghiệm, bài này trình bày kết quả từng phần đã có bằng chứng và phần việc còn lại, chưa xem tuần 6 là hoàn tất.

## Slide 2: Bài toán và phạm vi

Đề tài hướng đến hỗ trợ rà soát ảnh bẫy camera tại Trường Sơn. Nhóm chọn tám lớp và pilot 4.000 ảnh từ SWG để làm thực nghiệm. Ảnh đêm, động vật nhỏ và cảnh che khuất làm bài toán khó. DINOv3 được dùng để trích xuất đặc trưng từ vùng động vật. Tuần 6 nhóm đang thử tinh chỉnh và thêm dữ liệu train. Tám lớp không mặc định có cùng tình trạng bảo tồn.

## Slide 3: Lộ trình hiện tại

Bốn tuần đầu đã có dữ liệu, baseline, bộ phân loại B2 và luồng người dùng duyệt lại kết quả. Tuần 5 đã đưa DINOv3 linear probe vào thực nghiệm và demo, đồng thời hoàn thiện xử lý lô nhỏ và CSV. Sang tuần 6, nhóm mở rộng dữ liệu train, thử cách biểu diễn và tinh chỉnh DINOv3, rồi kiểm tra qua nhiều seed. Thầy đã gia hạn thời gian nên nhóm tiếp tục cải tiến. Không quy số tuần thành phần trăm hoàn thành toàn đồ án.

## Slide 4: Dữ liệu mở rộng của TV1

Từ 1.665 ảnh ứng viên, nhóm giữ 1.446 ảnh mới và cách ly 219 ảnh. Trong đó có 5 ảnh trùng chính xác, 191 ảnh nghi gần trùng và 23 ảnh còn mơ hồ khi xem trực quan. Train tăng từ 2.800 lên 4.246 ảnh với 4.729 crop. Validation và Test cũ vẫn giữ nguyên 600 ảnh mỗi tập. TV2 đã kiểm tra và chấp thuận dữ liệu. Đây là mở rộng riêng phần train, không âm thầm chia lại tập để tăng điểm. Việc rà soát thị giác chỉ trên mẫu cố định 80 ảnh, không có nghĩa chuyên gia đã xác nhận toàn bộ nhãn. Thỏ vằn chỉ thêm 10 ảnh nên mất cân bằng vẫn còn.

## Slide 5: Cách đánh giá và demo

Các kết quả accuracy và macro-F1 trong bài được tính cho bộ phân loại trên box chuẩn GT, gộp điểm crop ở cấp ảnh. Demo lại phải chạy MegaDetector trước để tìm box. Vì thế kết quả classifier trên GT chưa phải độ chính xác của toàn hệ thống ngoài thực địa. Tuần 5 dùng DINOv3 ViT-S/16 đóng băng backbone và huấn luyện lớp Linear. Tuần 6 có thêm thử nghiệm ghép CLS với mean patch và tinh chỉnh các block cuối.

## Slide 6: Kết quả tuần 5

DINOv3_LP_run01 đạt accuracy 84,50%, tương ứng 507 trên 600 ảnh validation, và macro-F1 84,44%. B2 có macro-F1 74,55% trên cùng tập, nên DINOv3 tăng 9,89 điểm phần trăm macro-F1. TV2 đã nạp checkpoint và tái lập kết quả khớp. Mô hình này trở thành mốc R0 cho tuần 6. Đây là kết quả validation, chưa phải kết quả trên Test độc lập của DINOv3.

## Slide 7: Kết quả từng phần tuần 6

Recipe tinh chỉnh R2 đã chạy với ba seed 42, 43 và 44, tương ứng R2, R3 và R4. Accuracy lần lượt là 85,17%, 84,33% và 85,17%. Trung bình đạt 84,89% với độ lệch chuẩn mẫu 0,48 điểm phần trăm. Macro-F1 trung bình là 84,80% với độ lệch chuẩn 0,46 điểm phần trăm. So với mốc DINOv3 tuần 5, mức tăng trung bình còn nhỏ và phụ thuộc seed. Nhóm không chọn riêng seed tốt nhất làm kết quả đại diện và chưa tuyên bố đạt 88%. TV2 đã tái lập R1–R4. Đây là kết quả các lượt đã kết thúc, không phải kết luận cuối tuần 6.

## Slide 8: Ứng dụng đã có và phần đang tích hợp

Demo đã có chọn DINOv3, xử lý lô tối đa 10 ảnh, nhiều box, top 3 và lưu kết quả duyệt thành CSV/JSON. Điểm thấp chuyển sang cần kiểm tra. Người dùng có thể sửa nhãn và ghi nhận detector bỏ sót. Ảnh trên slide minh họa box của MegaDetector từ demo trước, không phải minh chứng một kết quả mới của R6. Riêng nhánh tuần 6, TV4 đã làm adapter R1–R4, kiểm tra tính tương đương, đo tốc độ CPU và thử giao diện. PR số 9 còn chờ kiểm tra chéo, chưa merge. B2 vẫn là mặc định, không tự chuyển mặc định vì có một seed đạt điểm cao hơn. Benchmark TV4 tuần 6 dùng 24 ảnh train cố định, 48 warm request cho mỗi model, phải đọc cùng cấu hình máy và batch trong báo cáo.

## Slide 9: Bàn giao tuần 5 theo thành viên

TV1 chuẩn bị manifest ứng viên và kế hoạch mở rộng dữ liệu. TV2 kiểm định DINOv3, so sánh với B2 và phân tích lỗi. TV3 bàn giao checkpoint cùng cấu hình, log và cách nạp. TV4 đưa model vào demo, thêm lô nhỏ và CSV. Các phần tuần 5 đã tích hợp vào main ngày 03/11. Những cập nhật đang có ở các nhánh tuần 6 được báo riêng, chưa coi toàn bộ là đã tích hợp.

## Slide 10: Giới hạn của kết quả

Các thí nghiệm vẫn giới hạn ở tám lớp và chủ yếu so sánh trên cùng validation. Chưa có Test độc lập cho DINOv3. Kết quả Test B2 đã công bố trước đây là accuracy 73,00% và macro-F1 72,63%, nhưng không lấy hai số Test đó trừ trực tiếp số validation DINOv3 để tính mức tăng. MegaDetector đã dùng SWG khi huấn luyện nên nhóm nêu rõ hạn chế dữ liệu. Điểm softmax chưa hiệu chỉnh, điểm thấp không chứng minh có loài lạ, và không phát hiện được động vật chưa có nghĩa ảnh trống. Áp dụng DINOv3 là sử dụng mô hình nền tảng hiện đại, chưa đủ chứng minh đạt SOTA trên SWG.

## Slide 11: Trạng thái các lượt tuần 6

R1 thử ghép đặc trưng và đạt accuracy 83,50%, macro-F1 83,39%, thấp hơn R0. R2 tinh chỉnh đạt 85,17% accuracy và 85,07% macro-F1 với seed 42. R3 và R4 bổ sung hai seed để đánh giá biến thiên. R5 dùng dữ liệu train mở rộng nhưng bị gián đoạn tại epoch 14 do lỗi quyền truy cập khi ghi tệp trên Windows. Vì đây là lượt FAILED, nhóm không đưa điểm trung gian vào bảng kết quả cuối. R6 dùng train mở rộng và seed 43, đã có cấu hình được TV2 và TV3 thống nhất, giới hạn tối đa 3 giờ GPU. Đến snapshot GitHub này chưa có kết quả R6 được nghiệm thu. Nhóm xác nhận vẫn đang train, nên trạng thái tuần 6 là đang triển khai. Không khẳng định tiến trình trên máy thành viên hiện đang ở epoch nào.

## Slide 12: Việc tiếp theo trong thời gian gia hạn

Mục tiêu accuracy từ 88% vẫn được giữ như định hướng phấn đấu, đồng thời theo dõi macro-F1 và lỗi từng lớp. TV3 hoàn tất train rồi bàn giao checkpoint và log. TV2 tái lập kết quả mới và so sánh theo protocol đã khóa. TV1 giữ phiên bản dữ liệu và tổng hợp bằng chứng. TV4 tích hợp model vượt kiểm định rồi đo lại tốc độ, chuẩn bị video. Sau đó nhóm mới chốt mô hình và hoàn thiện báo cáo cuối. Nếu có tập Test độc lập mới, cần khóa tập trước khi đánh giá. Nếu chưa có, nhóm tiếp tục gọi đúng các số này là kết quả validation.

## Số liệu để đối chiếu nhanh

| Mô hình / lượt | Accuracy validation | Macro-F1 validation | Trạng thái |
|---|---:|---:|---|
| B2 | 74,67% | 74,55% | Đối chứng trước W5 |
| R0: DINOv3 LP tuần 5 | 84,50% | 84,44% | Đã kiểm định và tích hợp tùy chọn |
| R1, seed 42 | 83,50% | 83,39% | TV2 đã tái lập |
| R2, seed 42 | 85,17% | 85,07% | TV2 đã tái lập |
| R3, seed 43 | 84,33% | 84,28% | TV2 đã tái lập |
| R4, seed 44 | 85,17% | 85,06% | TV2 đã tái lập |
| Recipe R2, trung bình 3 seed | **84,89% ±0,48 điểm %** | **84,80% ±0,46 điểm %** | Trung bình ± SD mẫu |
| R5 | Chưa công bố | Chưa công bố | FAILED do lỗi ghi tệp tại epoch 14 |
| R6 | Chưa công bố | Chưa công bố | Đã khóa cấu hình, chờ kết quả cuối |

Các lượt trên dùng cùng 600 ảnh validation và 680 GT crops. R0–R4 dùng train comparison_v1 (2.800 ảnh). R5/R6 dùng train mở rộng (4.246 ảnh), phải ghi rõ thay đổi dữ liệu khi so sánh. Mục tiêu 88% tương ứng ít nhất 528/600 ảnh đúng và hiện chưa đạt.

## Nếu thầy hỏi

- **Tuần 6 đã xong chưa?** Chưa. Đã có dữ liệu mở rộng, kết quả R1–R4 và adapter thử nghiệm. Các lượt train mở rộng và kiểm định cuối chưa hoàn tất.
- **Có tốt hơn tuần 5 không?** Tinh chỉnh cho trung bình accuracy 84,89% so với mốc 84,50%, tăng khoảng 0,39 điểm phần trăm. Mức tăng nhỏ và có biến thiên giữa seed, nên chưa khẳng định cải thiện bền vững.
- **Vì sao chưa đạt 88%?** Dữ liệu còn khó và không cân bằng sau mở rộng. Kết quả hiện tại chưa đạt mục tiêu, nhóm đang kiểm chứng lợi ích của dữ liệu train bổ sung. Không đổi split, nhãn hoặc loại ảnh validation khó để tăng điểm.
- **Đã làm SOTA chưa?** Nhóm ứng dụng DINOv3, một mô hình nền tảng thị giác, rồi kiểm chứng trên bài toán cụ thể. Chưa có benchmark đầy đủ để khẳng định hệ thống đạt SOTA trên SWG.
- **Số này là độ chính xác của website à?** Là kết quả classifier trên GT boxes. Website còn phụ thuộc detector, nên cần đánh giá toàn luồng riêng.

## Nguồn và mốc phiên bản

- [w5](https://github.com/huyryan220806/Camera-Trap-ML/blob/cfcf006/docs/integration_week5.md)
- [dino](https://github.com/huyryan220806/Camera-Trap-ML/blob/cfcf006/reports/tv2/TV2_W5_DINO_ACCEPTANCE_2026-11-02.md)
- [data](https://github.com/huyryan220806/Camera-Trap-ML/blob/11e4510/reports/tv1_w6/REPORT.md)
- [approval](https://github.com/huyryan220806/Camera-Trap-ML/blob/48ecf40/reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json)
- [seeds](https://github.com/huyryan220806/Camera-Trap-ML/blob/48ecf40/reports/tv2/TV2_W6_R3_R4_INDEPENDENT_ACCEPTANCE_2026-11-07.md)
- [runs](https://github.com/huyryan220806/Camera-Trap-ML/blob/c43d1b2/reports/tv3/w6/summary02.md)
- [replay](https://github.com/huyryan220806/Camera-Trap-ML/blob/48ecf40/reports/tv2/TV2_W6_INDEPENDENT_MODEL_REPLAY_2026-11-06.md)
- [failure](https://github.com/huyryan220806/Camera-Trap-ML/blob/48ecf40/reports/tv2/TV2_W6_R5_FAILURE_AUDIT_2026-11-09.md)
- [protocol](https://github.com/huyryan220806/Camera-Trap-ML/blob/48ecf40/docs/experiment_protocol_w6.md)
- [demo](https://github.com/huyryan220806/Camera-Trap-ML/blob/3771ee4/reports/tv4_w6/REPORT.md)

Snapshot nhánh: main `cfcf006`, TV1 `11e4510`, TV2 `48ecf40`, TV3 `c43d1b2`, TV4 `3771ee4`. Một số progress/summary cũ còn chữ pending, vì vậy trạng thái dữ liệu và R6 trong bài lấy theo receipt và mục khóa protocol mới hơn. Không chạy lại training hoặc kiểm định checkpoint trong lần chỉnh slide này.
