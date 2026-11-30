![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![torchvision](https://img.shields.io/badge/torchvision-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) ![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square) ![Pillow](https://img.shields.io/badge/Pillow-3776AB?style=flat-square) ![timm](https://img.shields.io/badge/timm-FFD21E?style=flat-square&logo=huggingface&logoColor=black) ![OpenCLIP](https://img.shields.io/badge/OpenCLIP-412991?style=flat-square) ![safetensors](https://img.shields.io/badge/safetensors-FFD21E?style=flat-square&logo=huggingface&logoColor=black) ![MegaDetector](https://img.shields.io/badge/MegaDetector_v5a-2E7D32?style=flat-square) ![DINOv3](https://img.shields.io/badge/DINOv3-0467DF?style=flat-square&logo=meta&logoColor=white) ![SpeciesNet](https://img.shields.io/badge/SpeciesNet-4285F4?style=flat-square&logo=google&logoColor=white) ![JSON Schema](https://img.shields.io/badge/JSON_Schema-000000?style=flat-square&logo=json&logoColor=white) ![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white) ![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white) ![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)

# CameraTrapML — Học Máy Và Ứng Dụng

Đồ án môn Học Máy Và Ứng Dụng tại Trường Đại học Văn Lang: **ứng dụng học máy trong
giám sát và nhận dạng động vật quý hiếm tại khu vực Trường Sơn từ ảnh bẫy camera**.
Nhận dạng 8 loài từ dữ liệu [SWG](https://lila.science/datasets/swg-camera-traps).

- **Thành viên:**

  | Họ và tên | MSSV |
  | --- | --- |
  | Nguyễn Đình Huy | 2474802010140 |
  | Huỳnh Hữu Phúc | 2474802010314 |
  | Đỗ Hoàng Phúc | 2474802010313 |
  | Lê Quyết Tiến | 2474802010386 |

- **Môn:** Học Máy Và Ứng Dụng
- **LHP:** 261_71ITAI41203_01
- **GVHD:** ThS. Nguyễn Thái Anh ([GitHub](https://github.com/AnhNguyenVLU))

## Công cụ và thư viện

| Nhóm | Sử dụng |
| --- | --- |
| Ngôn ngữ | Python 3.12; HTML, CSS, JavaScript cho web demo |
| Học sâu | PyTorch, torchvision, timm, OpenCLIP, safetensors |
| Mô hình nền | MegaDetector v5a (phát hiện động vật), ResNet18 (B1/B2), DINOv3/DINOv2, BioCLIP 2, SigLIP 2, Google SpeciesNet v4.0.3a |
| Xử lý dữ liệu và học máy | NumPy, Pandas, SciPy, scikit-learn, threadpoolctl, Pillow, ijson |
| Trực quan hóa | Matplotlib, Seaborn |
| Kiểm tra và hạ tầng | unittest, JSON Schema (jsonschema), requests, Google Colab (GPU), Git/GitHub |

Nhánh `main` chỉ giữ phần lõi để chạy: dữ liệu đã khóa, mã huấn luyện/đánh giá,
web demo, chuỗi mô hình C24 → C26 và báo cáo kết quả cuối.

Toàn bộ báo cáo kiểm định từng tuần, tài liệu tiến độ, notebook và log cũ được giữ
nguyên ở tag [`archive/pre-cleanup-2026-11-30`](https://github.com/huyryan220806/Camera-Trap-ML/tree/archive/pre-cleanup-2026-11-30).

## Kết quả (8 loài × 75 ảnh; validation 600 ảnh, test 600 ảnh)

Test được chấm **một lần** sau khi khóa giao thức ([kết quả test](reports/benchmark_test/KET_QUA.md)).
Cột test là số chính thức; validation đã được dùng qua nhiều vòng phát triển.

| Mô hình | Val: đúng / 600 | Val Macro-F1 | **Test: đúng / 600** | **Test Macro-F1** | Nguồn |
| --- | ---: | ---: | ---: | ---: | --- |
| B1 · ResNet18 toàn ảnh | – | 56,25% | – | – | [TV2_W3](reports/tv2/TV2_W3.md) |
| B2 · ResNet18 trên crop | – | 74,55% | – | 72,63% | [B2](reports/tv4_w3_continuation/REPORT.md) · [TV2_W4](reports/tv2/TV2_W4_TEST_EVALUATION.md) |
| DINOv3 W6 R6, seed 43 | 519 | 86,42% | – | – | [R6](reports/tv2/TV2_W6_R6_INDEPENDENT_MODEL_REPLAY_2026-11-10.md) |
| C24 · gộp chuỗi (mô hình nhóm) | 560 | 93,27% | 563 | 93,85% | [C24](reports/colab/C24/KET_QUA.md) |
| 01 · SpeciesNet gốc, gộp chuỗi | 562 | 93,66% | 569 | 94,87% | [SpeciesNet](reports/colab/SpeciesNet/) |
| 02 · SpeciesNet tinh chỉnh, gộp chuỗi | 576 | 96,01% | 568 | 94,70% | [SpeciesNet](reports/colab/SpeciesNet/) |
| 03 · SpeciesNet + adapter MCA | 582 | 97,00% | 579 | 96,50% | [Bàn giao benchmark](docs/handoffs/2026-11-29/BENCHMARK_VA_BAN_GIAO_CLAUDE_CODE.md) |
| C25 · 0,25·lõi C24 + 0,75·03 | 582 | 97,00% | **581** | **96,83%** | [C25](reports/colab/C25/KET_QUA.md) |
| C26 · 03 + token khung lân cận | **583** | **97,16%** | 579 | 96,50% | [C26](reports/colab/C26/KET_QUA.md) |

Các số đo bộ phân loại với box ground truth, chưa phải đánh giá đầu–cuối có detector.
KTC 95% lấy từ bootstrap ghép cặp theo địa điểm (4.000 lần, seed 43).

- **Kết luận vững:** 03 tốt hơn C24 và 02 trên cả validation lẫn test. Trên test, KTC 95% của
  ΔMacro-F1 là [−5,18; −0,82] điểm % cho C24 trừ 03, và [+0,38; +4,26] cho 03 trừ 02.
- **C26**, mô hình được chọn từ validation, cho nhãn giống hệt 03 trên cả 600 ảnh test.
  Mức tăng 1 ảnh trên validation là dao động.
- **C25** hơn 03 hai ảnh trên test, không sai thêm ảnh nào, nhưng KTC [−0,03; +0,88] còn chạm 0.
  Chỉ ghi nhận là mức tăng quan sát được, không dùng để đổi mô hình chính.
- **02** hơn 01 trên validation nhưng không hơn trên test (568 so với 569).
- Tập test từng được mở ở tuần 4 để chấm B2, nhưng không dùng để chọn mô hình nào trong chuỗi
  C24–C26. Sau lần chấm này, test không còn độc lập cho thử nghiệm mới.

## Cấu trúc

```text
app/                 Giao diện web demo (HTML/JS)
src/                 Thư viện: dữ liệu, mô hình B0–B2, DINO W6, đánh giá, suy luận demo
scripts/             Lệnh chạy: dữ liệu, train/eval B1/B2/DINO, demo, chuỗi C08–C26
configs/ contracts/  Cấu hình đã khóa và JSON Schema
data/                Manifest/split đã khóa (ảnh tải về data/images/, không có trong Git)
experiments/         Cấu hình và registry thí nghiệm W6
reports/             Kết quả cuối: reports/colab/ (C01–C26, SpeciesNet), reports/benchmark_test/ (test chấm một lần)
tests/               Kiểm thử tự động
outputs/             Trọng số, cache, log cục bộ (không đưa lên Git)
```

## Cài đặt

Python **3.12**.

```powershell
git clone https://github.com/huyryan220806/Camera-Trap-ML.git
cd Camera-Trap-ML
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-tv2.txt -r requirements-tv4.txt -r requirements-data-w6.txt
.venv/Scripts/python.exe scripts/check_environment.py
```

Chuỗi C08–C26 cần thêm `requirements-research.txt` (open_clip, timm, safetensors)
trong môi trường GPU riêng; trên máy nhóm là `outputs/c14_20261122/env`.

## Chạy web demo

```powershell
.venv/Scripts/python.exe scripts/prepare_tv4_demo.py
.venv/Scripts/python.exe scripts/prepare_tv4_classifier.py --model B2 --source "D:/duong-dan/best_model.pt"
.venv/Scripts/python.exe -X utf8 scripts/run_demo.py --port 8765
```

Mở <http://127.0.0.1:8765>. Trọng số được bàn giao ngoài Git và được kiểm SHA khi cài.
Chưa có trọng số thì chọn **Giả lập** để thử giao diện. Bật DINO/R6 bằng
`--dino-package <gói> --dino-repo <checkout kiến trúc>` và `--w6-registry configs/demo_w6_r6.json`.

Trong demo: chọn ảnh hoặc nạp ảnh → **Phân tích ảnh** → xem box, top 3 từng vùng
(điểm < 0,70 chuyển **Cần kiểm tra**) → duyệt, **Lưu duyệt** → xuất JSON/CSV.

## Kiểm tra

```powershell
.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests
```

Kiểm lại bảng benchmark từ các tệp điểm đã lưu (cần `outputs/c24/fusion_full/validation.npz`
cho C24; 01–03 nằm trong `reports/colab/SpeciesNet/`): xem đoạn mã ở mục 3 của
[bàn giao benchmark](docs/handoffs/2026-11-29/BENCHMARK_VA_BAN_GIAO_CLAUDE_CODE.md).
Kỳ vọng 560 / 562 / 576 / 582; `reports/colab/C26/validation_predictions.csv` cho 03 = 582, C26 = 583.

Kết quả test của 6 mô hình nằm ở `reports/benchmark_test/` (`test_metrics.json`, `test_predictions.csv`).
Script `scripts/benchmark_test.py` ghi lại toàn bộ quy trình (prepare → features → check → lock → score).
Bước `score` từ chối chạy lại khi đã có kết quả.

## Chạy lại C25 / C26

Cần checkpoint và đặc trưng cục bộ trong `outputs/` (SHA-256 ghi trong
`reports/colab/C25/manifest.json` và `reports/colab/C26/KET_QUA.md`).

```powershell
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py oof --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py lock --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py deploy --root .
.\outputs\c14_20261122\env\Scripts\python.exe scripts/c26_peer_mca.py evaluate --root .
```

Lệnh C25 và lệnh dự đoán một ảnh (`scripts/predict_c25.py`) ở [C25/KET_QUA.md](reports/colab/C25/KET_QUA.md).

## Dữ liệu và giới hạn

- `comparison_v1`: 4.000 ảnh / 8 lớp (train 2.800, val 600, test 600), tách theo
  địa điểm và chuỗi. W6 thêm `train_expansion_w6_v1` (1.446 ảnh train); val/test không đổi.
- Tải ảnh: `.venv/Scripts/python.exe scripts/resume_tv1_w2.py`.
- MegaDetector MDv5a đã học trên SWG, nên demo trên SWG không phải đánh giá detector độc lập.
  Softmax chưa hiệu chỉnh; ngưỡng 0,70 là quy tắc demo.
- Mức trùng giữa dữ liệu tiền huấn luyện SpeciesNet của Google và ảnh SWG chưa được xác minh.
