# TV1 train DINOv3 trên Colab Pro

Ngày 18/11/2026. Đây là đợt chạy mới do bạn vận hành. Không phụ thuộc kết quả TV3 đang giữ. Không ghi đè R0–R8 hoặc số liệu đã báo cáo.

## 1. Chọn thông số trong hộp “Thay đổi loại thời gian chạy”

| Mục trên giao diện | Chọn cho lần đầu |
| --- | --- |
| Loại thời gian chạy | **Python 3** |
| Trình tăng tốc phần cứng | **GPU L4** nếu được cấp; **GPU T4** là phương án thay thế |
| GPU A100 | Có thể dùng nếu tài khoản được cấp và bạn chấp nhận mức tiêu hao compute unit; không bắt buộc cho ViT-S/16 |
| CPU / TPU | Không chọn cho notebook huấn luyện CUDA này |
| RAM cao cấp | **Tắt** ban đầu; dữ liệu được đọc theo batch, không nạp toàn bộ ảnh vào RAM |
| Phiên bản thời gian chạy | **Mới nhất (nên dùng)** |

Bấm **Lưu**, kết nối rồi chạy ô kiểm GPU. RAM cao cấp là RAM hệ thống, không làm tăng VRAM GPU. Loại GPU và thời lượng phiên phụ thuộc tài nguyên/compute unit; Pro không bảo đảm một GPU cố định hoặc chạy vô hạn. L4/A100 nhanh hơn không tự làm tăng accuracy khi giữ cùng bài toán và công thức train. Xem [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## 2. Gói cần upload

Gói được tạo tại `outputs/handoffs/2026-11-18/` trên máy TV1:

- `CameraTrapML_Colab_2026-11-18.zip`: mã train, ba cấu hình, notebook, crop train/val, checkpoint R0 và source DINOv3 đã pin.
- `CameraTrapML_Colab_2026-11-18.zip.sha256`: mã kiểm tra toàn vẹn ZIP.
- `CameraTrapML_Colab_Kit/CameraTrapML_Colab_Train.ipynb`: notebook để mở bằng Colab; bản giống hệt cũng ở `notebooks/CameraTrapML_Colab_Train.ipynb` trong repo.

Tạo thư mục **My Drive/CameraTrapML_Colab** trên Google Drive rồi upload ZIP và file SHA-256 vào đó. Không cần upload hai ZIP ảnh gốc hơn 8 GB của lần bàn giao trước, không cần clone toàn repo, không cần xin link weights Meta thêm vì checkpoint R0 đã có backbone + head.

Mở Colab → **File → Upload notebook** → chọn `CameraTrapML_Colab_Train.ipynb`. Nếu bạn đổi tên/thư mục ZIP trên Drive, sửa ô `DRIVE_HOME`/`ZIP_PATH` trong notebook.

Đây là bản sao dữ liệu và trọng số dùng cho nhóm, theo nguồn SWG/DINOv3. Giữ giấy phép vendor trong gói; không upload công khai gói ảnh/weights lên GitHub.

## 3. Dữ liệu và khởi tạo

| Tập | Ảnh gốc đủ điều kiện | Crop |
| --- | ---: | ---: |
| Train mở rộng | 4.246 | 4.729 |
| Validation giữ nguyên | 600 | 680 |
| Test trong ZIP | 0 | 0 |

Mỗi PNG là vùng RGB cắt từ ảnh gốc theo tọa độ box đã khóa, lưu không mất dữ liệu và giữ nguyên kích thước crop. Packager đối chiếu SHA-256, RGB, split, nhãn, chuỗi và địa điểm. Notebook resize crop về 256 × 256 bằng bilinear, antialias, chuẩn hóa theo mean/std cũ. Không tự chia lại dữ liệu hoặc loại ảnh lỗi âm thầm.

Khởi tạo **backbone và head từ R0/DINOv3_LP** đã kiểm định, SHA-256 `acbe32252af4db420b7d6be4124b5273eadd81fff59620678d1f472413c0fbc3`. Đây là fine-tuning từ checkpoint có sẵn, không phải tiền huấn luyện DINOv3 từ đầu. Mã Meta pin commit `6876159a11b4df116f30f667f8c9888617df0751` và đi kèm license.

## 4. Chạy lần đầu

Chạy các ô theo thứ tự. Notebook kiểm SHA ZIP, giải nén vào **/content** để đọc ảnh nhanh, kiểm hash payload và runtime, sau đó kiểm dữ liệu → smoke GPU → train. Không chạy trực tiếp hàng nghìn crop từ Drive.

Giữ **EXPERIMENT = "C01"**, **RESUME = False**, **ALLOW_RUNTIME_CHANGE = False**. C01 là mốc mới trên Colab, công thức chính gần R6; chưa phải kết quả vượt R6. Đợi preflight và smoke hiện PASS rồi mới chạy ô train. Smoke chỉ dùng vài ảnh train, không mở validation để cập nhật trọng số, không dùng mô hình smoke làm khởi tạo run thật.

| Tham số train | C01 |
| --- | ---: |
| Backbone | DINOv3 ViT-S/16, lấy CLS 384 chiều |
| Phần được học | Hai block cuối + final norm + linear head |
| Epoch tối đa / patience | 20 / 5 |
| Learning rate backbone / head | 0,00001 / 0,0001 |
| AdamW weight decay | 0,01; bias/norm không decay |
| Head dropout / label smoothing | 0 / 0 |
| Batch ảnh cha / crop microbatch | 16 / 8 |
| Eval crop batch | 16 |
| Seed | 43 |
| Precision | FP32 |
| Augmentation | Lật ngang p=0,5; không random crop/vertical flip |

Không tăng batch theo GPU ngay trong lần C01 đầu tiên. Microbatch chia phép tính để giảm VRAM; batch ảnh cha quyết định số ảnh trong một lần cập nhật. Nếu OOM, giữ lại log lỗi rồi tạo **run ID mới**, giảm crop microbatch 8 → 4 và eval batch 16 → 8. Không giảm resolution hoặc đổi split để né lỗi.

Giữ FP32 để làm mốc. BF16/FP16 là tùy chọn đã triển khai nhưng là thay đổi thí nghiệm, cần run ID mới và smoke lại. BF16 chỉ dùng khi `torch.cuda.is_bf16_supported()` trả True; T4 dùng FP32 hoặc FP16. Không tự cài lại torch/torchvision nếu Colab đã có cặp CUDA hoạt động. Runtime và `pip freeze` được lưu cùng kết quả; không cam kết bit-for-bit với máy Windows cũ.

## 5. Chỉnh thông số có kiểm soát

Đầu tiên hoàn thành C01 và xem cả train eval/validation. Các cấu hình có sẵn không tự chạy hàng loạt:

| Cấu hình | Thay đổi so với C01 | Câu hỏi |
| --- | --- | --- |
| C01 | Mốc 2 block, dropout 0 | Kết quả trên Colab và khoảng cách train/validation ra sao? |
| C02 | Chỉ mở **1 block cuối** | Giảm số tham số được học có giúp tổng quát hóa không? |
| C03 | Thêm **head dropout 0,1**, vẫn 2 block | Regularization ở head có cải thiện validation không? |

Chọn C02 hoặc C03 sau C01, không thay cả hai cùng lúc rồi quy kết nguyên nhân cho một tham số. Head dropout hiện tại bằng 0; không thể giảm thấp hơn 0. C03 là **thêm dropout**, không được gọi là “giảm dropout theo thầy”. Trong PyTorch p là tỷ lệ loại bỏ; giảm p giảm regularization. [PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html).

Bạn có thể sửa learning rate/weight decay/patience trong ô cấu hình, nhưng **luôn đặt run ID mới khi đổi config**. Scheduler dựa trên tổng epoch từ lúc bắt đầu; đừng đổi 20 thành 40 khi đang resume. Sau khi chọn công thức có triển vọng, kiểm tra thêm seed 42/44 với ID riêng. Chỉ mở test độc lập sau khi khóa cách chọn mô hình; không dùng test để tìm cấu hình đạt 88%.

Mục tiêu thực tế: cải thiện macro-F1 và accuracy trên cùng validation, xem per-class, độ ổn định qua seed và dữ liệu độc lập. Mốc R6 lịch sử: accuracy **86,50%**, macro-F1 **86,4187%**. 88% accuracy là mục tiêu thử nghiệm, không phải bảo đảm. Validation đã dùng nhiều lần nên điểm tăng nhỏ cần được diễn giải thận trọng.

## 6. Khi Colab ngắt hoặc hết quota chat

Kết quả local nằm ở `/content/CameraTrapML_runs/<run_id>`. Backup nằm ở **My Drive/CameraTrapML_Colab/runs/<run_id>**.

Sau mỗi epoch hoàn tất, trainer lưu trạng thái model, optimizer, scheduler, scaler, RNG, thứ tự lấy mẫu, best checkpoint, patience và lịch sử metric. File backup mới chỉ được đưa vào `latest.json` sau khi copy xong và kiểm SHA; giữ hai snapshot gần nhất. Snapshot đang ghi dở không thay bản hoàn chỉnh trước đó. Nếu bản mới nhất lỗi, restore thử bản trước và báo rõ epoch đã khôi phục.

Khi mở phiên mới:

1. Mở lại **chính notebook**, chọn GPU, mount cùng Drive và chạy lại các ô chuẩn bị.
2. Giữ nguyên EXPERIMENT, run ID và mọi tham số; đặt **RESUME = True**.
3. Chạy lại preflight và smoke của phiên mới, rồi ô train.
4. Nếu GPU hoặc phiên bản thư viện thay đổi, code dừng để báo. Đặt **ALLOW_RUNTIME_CHANGE = True** nếu chấp nhận ghi nhận việc tiếp tục khác runtime; đây không phải tái lập bit-for-bit. Config/data/source vẫn phải khớp.

Epoch chưa hoàn tất sẽ chạy lại từ đầu epoch; số epoch đã hoàn tất và best checkpoint được giữ. Đừng dùng `best_model.pt` thay snapshot để resume optimizer. Không chạy hai notebook cùng run ID; khóa tiến trình chỉ bảo vệ trên cùng máy ảo, không khóa được hai VM Colab khác nhau.

Nếu bạn dừng một ô train bằng nút Stop, đợi tiến trình con đã dừng trước khi chạy lại. Nếu không chắc, disconnect runtime rồi mở lại để restore từ Drive. **SESSION_HOURS = 6** chỉ giới hạn một phiên của notebook mới, không sửa/xóa ngân sách lịch sử R7. Có thể resume các epoch còn lại trong phiên mới.

Quota chat hết không làm mất ZIP/Drive checkpoint. Đọc notebook và tài liệu này để tiếp tục độc lập.

## 7. Kết quả và biểu đồ

Sau mỗi epoch: `plots/loss.png`, `plots/accuracy.png`, `plots/macro_f1.png`, `metrics.csv`, `train_log.json`. Train eval và validation đều đo ở `eval()` không augmentation, bằng FP32, trên toàn bộ train/val cuối epoch. Train online objective là loss trong lúc cập nhật với augmentation, có thể khác train eval; nếu bật label smoothing thì mục tiêu train online còn khác CE đánh giá.

Loss cân bằng theo ảnh cha: trung bình CE của crop trong từng ảnh, rồi trung bình ảnh. Accuracy/macro-F1 tính ở cấp ảnh: trung bình softmax các crop của ảnh rồi lấy lớp có điểm cao nhất. Macro-F1 luôn tính đủ tám lớp. Điểm softmax chưa được hiệu chỉnh.

`validation.json` lưu best validation, confusion matrix, per-class và dự đoán. `best_model.pt` là checkpoint best theo macro-F1, hòa giữ epoch sớm; format **CAMERATRAP_COLAB_V1**, chưa tự thay model mặc định demo.

Sau khi train dừng, chạy ô **Replay** bằng tiến trình mới. PASS khi crop IDs/nhãn trùng, sai lệch logit tối đa ≤ 1e-5. REVIEW_REQUIRED cần xem nguyên nhân, nhất là khi đổi runtime. Đây là tự kiểm trên Colab, không phải kiểm định độc lập của TV2.

Ô cuối tạo ZIP kết quả chứa best checkpoint, config, log/biểu đồ, source và runtime để tải về hoặc chuyển cho thành viên tích hợp. Không gói ảnh train lần nữa. File backup Drive vẫn giữ trạng thái đầy đủ để resume.

## 8. Những bước đã và chưa kiểm tra khi bàn giao

Xem `PACKAGE_QA.json` và `IMPLEMENTATION_QA.json` cạnh ZIP; bản implementation QA và log tám test cũng nằm trong `qa/` bên trong gói. Các kiểm tra cục bộ gồm toàn vẹn dữ liệu/crop, unit test cơ chế checkpoint và resume, notebook syntax, kiến trúc DINO thật và smoke nhỏ trên CPU. FP32 được kiểm tra cục bộ; các tùy chọn mixed precision phải vượt smoke riêng. Không khẳng định đã chạy full train trên Colab hoặc đo được accuracy mới. Colab cần GPU smoke PASS trước khi train chính thức.

Nguồn về checkpoint: [PyTorch Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). Nguồn dữ liệu: [SWG trên LILA](https://lila.science/datasets/swg-camera-traps). Backbone: [Meta DINOv3](https://github.com/facebookresearch/dinov3).
