# Dàn ý bài hội nghị: Rò rỉ vốn từ trong nhận dạng tập mở ảnh bẫy camera (16 loài Trường Sơn)

Ngày lập: 08/12/2026 · **Đổi hướng ngày 10/12/2026** (từ "điểm số mới global residual" sang "phân tích rò rỉ vốn từ
và giao thức đánh giá có kiểm soát") · Hạn nộp: 15/12/2026 · Hội nghị: CORE B (cần xác nhận số trang và khuôn mẫu)

> Lý do đổi hướng: global residual đạt AUROC 0,978 vì SpeciesNet đã có sẵn tên của chính các loài "lạ"
> (gọi đúng 83,5% ảnh loài lạ). Khi bỏ chi của loài lạ khỏi vốn từ, nó tụt xuống 0,915, thấp hơn Energy (0,932).
> Số liệu: [reports/osr16/RESULTS.md](../../reports/osr16/RESULTS.md), [ANALYSIS.md](../../reports/osr16/ANALYSIS.md),
> [leakage/LEAKAGE.md](../../reports/osr16/leakage/LEAKAGE.md), [vocab/REVIEW.md](../../reports/osr16/vocab/REVIEW.md).

## 1. Tên bài (gợi ý)

- *Does the Global Model Already Know the Unknowns? Vocabulary Leakage in Open-Set Camera-Trap Recognition*
- *Leaky Vocabularies: How Global Camera-Trap Models Inflate Open-Set Recognition of Unknown Species*

## 2. Bài toán

Thực tế triển khai thường như sau: lấy một mô hình toàn cầu (SpeciesNet, 2.498 lớp) rồi thu về một danh sách
loài vùng (16 loài Trường Sơn). Ảnh loài ngoài danh sách phải bị từ chối. Cách đánh giá thông thường lấy
các loài khác trong cùng bộ dữ liệu làm "loài lạ". Nhưng những loài đó **thường đã nằm sẵn trong vốn từ của mô hình
toàn cầu**, nên chúng chỉ là "lạ đã biết" chứ không phải "lạ thật sự". Bài báo trả lời bốn câu hỏi:

1. Vốn từ của mô hình toàn cầu phủ các loài "lạ" trong benchmark đến mức nào?
2. Điểm số đọc vốn từ (global residual và các tổ hợp) có làm kết quả tập mở bị lạc quan không, lạc quan bao nhiêu,
   và theo từng mức khoảng cách phân loại học thì sao?
3. Khi kiểm soát rò rỉ, điểm số nào còn đứng vững, và loài lạ nào khó nhất?
4. Gộp theo chuỗi ảnh có giúp ích dưới cả hai cách đánh giá không?

## 3. Đóng góp

1. **SWG-16 + SWG-OSR**: 16 loài, tách theo địa điểm, kèm 1.363 ảnh loài lạ chia theo khoảng cách phân loại học
   (gần / trung bình / xa), gom theo chuỗi để chống rò rỉ.
2. **Chẩn đoán rò rỉ vốn từ**: top-1 của SpeciesNet gọi đúng tên loài lạ ở 83,5% ảnh (đúng chi hoặc nhóm: 86,1%). Con số 70,4% trước đây không có nguồn, đã bỏ (10/12).
   Một điểm số chỉ đọc vốn từ (global residual) đạt AUROC 0,978 [0,971; 0,983], vượt mọi điểm số chuẩn
   (Energy 0,932) với cả 5 xương sống. Phần lớn mức hơn này đến từ việc loài lạ đã có trong vốn từ:
   0,989 trên nhóm được gọi đúng tên, so với 0,921 trên nhóm không được gọi đúng tên.
3. **Giao thức kiểm soát rò rỉ OTR (own-taxon removal)**: với mỗi loài lạ, bỏ các lớp cùng chi/nhóm của nó
   (không bao giờ bỏ loài quen), tính lại mọi điểm phụ thuộc vốn từ. AUROC được định nghĩa trên từng cặp
   (ảnh quen, ảnh lạ), kèm bootstrap ghép cặp theo địa điểm. Với điểm không đọc vốn từ, OTR trùng với AUROC thường,
   nên hai loại điểm so được trực tiếp. Có test xác nhận cách gộp theo nhãn tái tạo đúng AUROC gộp.
4. **Kết quả dưới OTR**: global residual 0,978 → 0,915 (loài gần 0,966 → 0,857), thấp hơn Energy một cách có ý nghĩa
   ở mức tất cả, gần và xa; chỉ hơn ở mức trung bình. Global residual sụp hẳn khi họ hàng gần còn lại
   trong vốn từ chỉ là loài quen: mang đỏ 0,549, lửng lợn 0,468, khỉ assam/rhesus 0,654. Energy + global residual
   chỉ hoà Energy (0,932). Xương sống yếu (DINOv3, BioCLIP) vẫn được lợi từ vốn từ của SpeciesNet
   (kNN 0,725 → 0,879 dưới OTR), nhưng không vượt được Energy của SpeciesNet.
5. **So sánh có hệ thống** 9 điểm số hậu xử lý trên 5 đầu phân loại, dưới cả hai cách đánh giá. **Gộp theo chuỗi**
   tăng ổn định khoảng 0,004–0,015 AUROC.
6. **Khuyến nghị**: báo cáo cả AUROC thường lẫn AUROC dưới OTR; tách rõ "lạ đã biết" (loài vùng mà mô hình toàn cầu
   đã biết: dùng vốn từ là hợp lý) với "lạ thật sự" (loài mới: không được dùng vốn từ để chứng minh năng lực).

So với SatoyamaCT và Huo 2025: các bài đó không kiểm tra vốn từ của mô hình nền có phủ loài lạ hay không,
không chia theo khoảng cách phân loại học, và không gộp theo chuỗi.

## 4. Dữ liệu: SWG-16 (đã khóa, **dùng `data/processed/swg16_v1_1`**)

> **Bản dùng chính thức là `swg16_v1_1`**, cùng tập loài lạ `swg16_osr_v1_1`. SWG nhập cùng một camera
> dưới hai mã địa điểm: loc_0841 và loc_0863 trùng 449/527 ảnh, loc_0499 và loc_0544 trùng 9 ảnh.
> [scripts/patch_swg16_links.py](../../scripts/patch_swg16_links.py) gộp mỗi cặp vào train, bỏ 13 ảnh và lấy 13 ảnh thay
> (danh sách trong `linked_locations.json`). Số địa điểm sau khi sửa: train 621, val 133, test 134.
> Đã tải đủ 9.600 + 1.363 ảnh, tất cả hợp lệ, **không còn ảnh trùng điểm ảnh nào giữa các tập**.
> Còn 4 cặp ảnh trùng nằm trong cùng một tập và cùng địa điểm (1 cặp ở train, 3 cặp ở val), được giữ lại và báo cáo.
> Phần bảng bên dưới là số của v1; v1_1 chỉ khác 13 ảnh.

Dựng bằng [scripts/split_swg16.py](../../scripts/split_swg16.py) với [configs/split_swg16_v1.json](../../configs/split_swg16_v1.json).
Chạy lại cho ra đúng cùng manifest (SHA-256 bắt đầu bằng `586fd4da81c031b4`).

### 4.1 Cách chia

- **16 loài × 600 ảnh = 9.600 ảnh**, chia 420 / 90 / 90 (70/15/15). Cân bằng tuyệt đối vì thỏ vằn
  chỉ có 602 ảnh đủ điều kiện.
- **Chia lại từ đầu theo địa điểm**, thay cho `comparison_v1`: 888 địa điểm được chia train 619,
  val 134, test 135. Không trùng ảnh, chuỗi hay địa điểm giữa các tập (đã kiểm). Kết quả 16 loài
  không so trực tiếp được với benchmark 8 loài trong README.
- **Thỏ vằn được xếp trước**: val và test mỗi tập lấy 90–92 ảnh thỏ, từ các địa điểm giữ không quá
  25% số ảnh của tập đó, để không camera nào chiếm phần lớn. Thỏ ở test đến từ 15 địa điểm, ở val từ 18.
- Trong mỗi tập, ảnh được lấy xoay vòng qua các địa điểm rồi qua các chuỗi, để trải rộng nhất có thể.
- **Hai nhãn ở mức nhóm** được đưa vào có chủ đích. Luật đặt tên trong `prepare_swg.py` đánh dấu
  chúng "cần xem lại phân loại", không phải lỗi dữ liệu:
  `ferret_badger` (*Melogale* spp.) và `roosevelts_muntjac_group` (phức hợp mang tối Trường Sơn).
  Bài báo phải gọi đúng tên mức nhóm.
- Ngưỡng, nhiệt độ và mọi siêu tham số chỉ chọn trên val. Tập test chỉ dùng để chấm cuối.

### 4.2 Số lượng (ảnh/chuỗi/địa điểm)

| Loài | Train | Val | Test |
| --- | --- | --- | --- |
| Mang lớn | 420/380/201 | 90/84/51 | 90/77/42 |
| Thỏ vằn Trường Sơn | 420/228/55 | 90/47/18 | 90/57/15 |
| Nai | 420/371/174 | 90/79/32 | 90/75/37 |
| Sơn dương | 420/281/154 | 90/62/35 | 90/60/27 |
| Cầy vòi đốm | 420/328/183 | 90/64/35 | 90/77/39 |
| Cầy vòi mốc | 420/336/220 | 90/73/55 | 90/66/47 |
| Gà lôi trắng | 420/308/172 | 90/73/42 | 90/62/32 |
| Lợn rừng | 420/408/382 | 90/89/80 | 90/88/80 |
| Khỉ mặt đỏ | 420/414/398 | 90/90/90 | 90/89/80 |
| Chồn bạc má (*Melogale* spp.) | 420/409/338 | 90/88/76 | 90/87/62 |
| Sóc má đỏ | 420/383/252 | 90/86/54 | 90/84/43 |
| Khỉ đuôi lợn | 420/389/225 | 90/83/56 | 90/80/53 |
| Chồn họng vàng | 420/335/217 | 90/74/51 | 90/67/41 |
| Cầy móc cua | 420/371/217 | 90/68/44 | 90/72/41 |
| Nhóm mang Roosevelt | 420/363/203 | 90/77/49 | 90/75/47 |
| Nhím đuôi chổi | 420/314/114 | 90/64/23 | 90/66/20 |

### 4.3 Loài lạ: SWG-OSR (đã khóa, `data/processed/swg16_osr_v1`)

Dựng bằng [scripts/osr_swg16.py](../../scripts/osr_swg16.py) với [configs/osr_swg16_v1.json](../../configs/osr_swg16_v1.json).
Chỉ lấy ở 135 địa điểm test, không trùng ảnh với SWG-16. Mỗi loài lấy tối đa 150 ảnh (chuột và chim 300).
Tập này chỉ dùng để chấm, không dùng để chọn ngưỡng.

| Mức | Ảnh | Loài | Địa điểm | Loài chính (ảnh/địa điểm) |
| --- | ---: | ---: | ---: | --- |
| Gần: cùng chi hoặc họ | 546 | 11 | 71 | sóc Pallas 131/26, khỉ vàng 105/21, gà so (partridge) 93/16, gà rừng 54/12, gà tiền 48/14, nhím Mã Lai 47/9 |
| Trung bình: khác họ, cùng lớp thú | 438 | 9 | 86 | chuột 300/78, cầy linsang 55/17, đồi 38/15 |
| Xa: chim không thuộc bộ Gà | 379 | 5 | 70 | chim nhỏ 300/65, hoét xanh 55/4 |

Tổng 1.363 ảnh. Báo kết quả theo mức, không theo từng loài. Có 12 nhãn mơ hồ bị loại vì có thể che
một loài đã biết (ví dụ `unidentified_muntjac`, `macaque_not_stump_tailed`, `unidentified_squirrel`).
Nhãn "chim nhỏ" là nhãn thô: giả định chủ yếu là chim sẻ, cần nêu trong phần giới hạn.

## 5. Mô hình 16 loài (đã chạy xong)

| Mô hình | Cách làm | Acc test (ảnh / chuỗi) |
| --- | --- | --- |
| SpeciesNet, lát 16 lớp (zero-shot) | Lấy 16 logit tương ứng từ đầu toàn cầu, không huấn luyện | 92,7% / 94,2% |
| SpeciesNet + MCA | 1 khối Transformer trên các crop cùng ảnh, đầu Google đóng băng; chọn epoch trên val | **94,1% / 94,9%** |
| SpeciesNet + đầu tuyến tính | Hồi quy logistic trên embedding 1.280 chiều; C chọn trên val | 92,9% / 94,2% |
| DINOv3 ViT-S/16 + đầu tuyến tính | Embedding đóng băng | 74,8% / 78,3% |
| BioCLIP 2.5 ViT-H/14 + đầu tuyến tính | Embedding đóng băng | 74,0% / 77,9% |

BioCLIP 2.5 zero-shot qua văn bản (vốn từ tự dựng, 2.495 tên): chỉ đạt 48% trên val, nên không đưa vào bảng chính.
Ghi là kết quả âm ở phần thảo luận hoặc phụ lục.

## 6. Điểm số tập mở

| Nhóm | Điểm số | Đọc vốn từ? |
| --- | --- | --- |
| Dựa trên đầu ra | MSP, MaxLogit, Energy, negative entropy | Không |
| Dựa trên đặc trưng | Mahalanobis++, kNN (cosine, k=10), ViM, NNGuide | Không |
| Dựa trên vốn từ | Global residual = log khối xác suất 2.498 lớp rơi vào 16 lớp đích; tổ hợp "điểm + global residual" (z-score trên val) | **Có**: chấm cả thường lẫn OTR |
| Theo chuỗi | Trung bình điểm các ảnh cùng `seq_id` (không dùng nhãn) | Theo điểm gốc |

Mọi lựa chọn (C, nhiệt độ, epoch MCA, thống kê z-score) chỉ làm trên val. Test đã chấm đúng một lần theo
`reports/osr16/PROTOCOL.json`. OTR, phân tích theo loài và bootstrap ghép cặp là phân tích hậu kiểm trên chính
các điểm đã chấm, không chọn gì trên test.

## 7. Chỉ số

- Tập đóng: accuracy, Macro-F1 (mức ảnh và mức chuỗi).
- Tập mở: AUROC (thường và OTR), FPR@95TPR, OSCR; tách theo mức gần / trung bình / xa và theo từng loài lạ.
- So sánh: bootstrap ghép cặp theo địa điểm, 4.000 lần, seed 43; Holm trong mỗi họ giả thuyết.
- (Nếu còn thời gian) AURC/AUGRC cho dự đoán chọn lọc, ECE trước và sau temperature scaling.

## 8. Cấu trúc bài

1. **Giới thiệu**: mô hình toàn cầu thu về vùng; vì sao loài lạ quan trọng; benchmark tập mở dùng loài trong
   cùng bộ dữ liệu; câu hỏi "mô hình đã biết sẵn các loài lạ chưa?"; đóng góp.
2. **Liên quan**: (a) mô hình toàn cầu cho ảnh bẫy camera và việc thu về vùng; (b) OSR/OOD hậu xử lý và OSR chi tiết
   theo cây phân loại; (c) rò rỉ dữ liệu trong đánh giá (dữ liệu tiền huấn luyện trùng với tập đánh giá) và
   open-vocabulary OOD.
3. **Dữ liệu và giao thức**: SWG-16, SWG-OSR, khoảng cách phân loại học; giao thức chọn trên val và chấm test một lần.
4. **Phương pháp**: các đầu phân loại; các điểm số; global residual như một "đầu dò rò rỉ"; định nghĩa OTR
   (tập bị bỏ, AUROC theo cặp, bootstrap); gộp chuỗi.
5. **Thí nghiệm**:
   (a) tập đóng;
   (b) tập mở theo cách thường: global residual thắng;
   (c) chẩn đoán độ phủ vốn từ (bảng theo loài, nhóm được gọi đúng tên so với không);
   (d) **dưới OTR**: bảng chính, khoảng cách rò rỉ, global residual so với Energy, các tổ hợp;
   (e) gộp chuỗi; (f) loài khó: cùng chi với loài quen.
6. **Thảo luận**: khi nào dùng vốn từ là hợp lý (lạ đã biết) và khi nào không (lạ thật sự); ý nghĩa cho người duyệt ảnh;
   kết quả âm của BioCLIP zero-shot; giới hạn.
7. **Kết luận**.

Hình dự kiến:
- (1) AUROC thường so với OTR theo mức, cho mỗi điểm số;
- (2) biểu đồ chấm theo loài: AUROC đủ vốn từ so với sau OTR, đánh dấu loài cùng chi với loài quen;
- (3) ví dụ ảnh bị "nuốt": mang đỏ thành mang Roosevelt, khỉ assam thành khỉ đuôi lợn.

## 9. Rủi ro cần nêu trong bài

- **OTR không xoá được những gì xương sống đã học**: chỉ bỏ lớp khỏi mẫu số softmax, đặc trưng vẫn mang kiến thức
  về các loài đó. Vì vậy OTR là chặn trên lạc quan của năng lực với loài thật sự mới. Phải nói rõ điều này.
- SpeciesNet có thể đã học trên chính ảnh SWG (SWG công khai trên LILA). Đây là một dạng rò rỉ khác (rò rỉ ảnh);
  có DINOv3 và BioCLIP làm đối chứng.
- Nhãn "chim chưa định danh" có nhóm vốn từ là cả lớp chim (1.356 lớp bị bỏ). Báo riêng mức xa và giải thích.
- Loài lạ gần có ít địa điểm (mang đỏ 20 ảnh, lửng lợn 6 ảnh): khoảng tin cậy theo loài rộng; báo theo mức là chính.
- Nhãn chuột và chim là nhãn thô, có thể gồm nhiều loài.
- Đánh giá dùng box ground truth, chưa chạy đầu–cuối với detector.

## 10. Kế hoạch còn lại (từ 10/12)

| Ngày | Việc | Ra gì |
| --- | --- | --- |
| T5 10/12 | ✅ Chấm test, phân tích theo loài, bootstrap ghép cặp, giao thức OTR; viết lại dàn ý | `reports/osr16/*`, dàn ý mới |
| T6 11/12 | Vẽ 3 hình; viết mục 3–4 (dữ liệu, giao thức, định nghĩa OTR) | hình + bản nháp phương pháp |
| T7 12/12 | Viết mục 5 (thí nghiệm) từ các bảng đã có | bản nháp kết quả |
| CN 13/12 | Viết mục 1, 2, 6, 7; tóm tắt | bản nháp đầy đủ |
| T2 14/12 | Rà mọi con số khớp với file JSON; sửa văn; kiểm tra khuôn mẫu và ẩn danh | bản nộp |
| T3 15/12 | Nộp, dự phòng | — |

## 11. Tài liệu chính (cần đọc toàn văn trước khi trích)

**Bài cạnh tranh gần nhất**
- Inoshita và cộng sự. *SatoyamaCT: A Multi-Axis Night-IR Camera-Trap Benchmark...* arXiv 2609.30278 (2026).
  Đánh giá cùng lúc dịch chuyển miền, loài lạ (AUROC 0,93–0,96; tốt nhất là FT + MC-Dropout) và
  dự đoán chọn lọc (AURC, độ chính xác tại độ phủ 50%).
- Huo, Muthivhi, van Zyl, Gustafsson. *Nearest-Class Mean and Logits Agreement for Wildlife Open-Set
  Recognition.* SACAIR 2025, Springer CCIS 2784. arXiv 2510.17338.

**Tập mở chi tiết**
- Lang và cộng sự. *From Coarse to Fine-Grained Open-Set Recognition.* CVPR 2024 (iNat2021-OSR, chia theo số bước trên cây phân loại).
- *Open-Insect: Benchmarking Open-Set Recognition of Novel Species.* arXiv 2503.01691 (MSP vẫn là baseline mạnh).

**OOD hậu xử lý**
- Wang và cộng sự. *ViM: Out-of-Distribution with Virtual-logit Matching.* CVPR 2022.
- Sun và cộng sự. *Out-of-distribution detection with deep nearest neighbors.* ICML 2022.
- Liu và cộng sự. *Energy-based out-of-distribution detection.* NeurIPS 2020.
- Müller & Hein. *Mahalanobis++: Improving OOD Detection via Feature Normalization* (2025).
- Park và cộng sự. *Nearest Neighbor Guidance for OOD Detection.* ICCV 2023.
- Lu và cộng sự. *OOD Detection: A Task-Oriented Survey.* arXiv 2409.11884.

**Dự đoán chọn lọc và độ tin cậy**
- *From Misclassifications to Outliers: Joint Reliability Assessment in Classification.* arXiv 2603.03903 (DS-AURC, DS-F1; có mã cho DINOv3).
- Traub và cộng sự. *Overcoming Common Flaws in the Evaluation of Selective Classification Systems.* NeurIPS 2024 (AUGRC).
- Dussert, Chamaillé-Jammes, Dray, Miele. *Being confident in confidence scores: calibration in deep learning
  models for camera trap image sequences.* Remote Sensing in Ecology and Conservation 11:88–99 (2025).
- Fabian và cộng sự. *WildMatch: Multimodal Foundation Models for Zero-shot Animal Species Recognition in
  Camera Trap Images.* arXiv 2311.01064 (đường cong độ chính xác theo tỉ lệ chuyển cho người).

**Ảnh bẫy camera và mô hình toàn cầu**
- Rajmohan và cộng sự. *Fine-tuning SpeciesNet outperforms local models.* Sci. Total Environ. 1042:181926 (2026).
- *Standing on Open Shoulders: Regional Fine-Tuning of Open-Weight Camera-Trap Models for UK Wildlife.* arXiv 2610.32573.
- Dussert và cộng sự. *Paying attention to other animal detections improves camera trap classification models* (2026).
- *Lessons and Open Questions from a Unified Study of Camera-Trap Species Recognition Over Time* (STREAMTRAP). arXiv 2603.20509.
- Koh và cộng sự. *WILDS.* ICML 2021 · Beery và cộng sự. *The iWildCam 2021 Competition Dataset.* arXiv 2105.03494.
- Gu và cộng sự. *BioCLIP 2.* NeurIPS 2025 · Vyskočil & Picek. *Towards Zero-Shot Camera Trap Image Categorization.* arXiv 2410.12769.
- SWG (2021). *Northern and Central Annamites Camera Traps 2.0.* LILA BC.
