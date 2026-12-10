# Tiến độ báo cáo và slide ngày 13 tháng 11

Yêu cầu: báo cáo tiếng Việt tối đa 6 trang, chừa thông tin 4 thành viên và giảng viên; bản giai đoạn 1 gồm ba phần đầu cho 14/11 và bản đầy đủ cho 16/11. Sau báo cáo tạo slide có hình ảnh, bảng biểu. Không mở Word lên giao diện.

## Cập nhật mới nhất: báo cáo đầy đủ 6 trang

Quyết định mới hơn: TV1 tự đảm nhiệm train, không giao TV2/TV3. Đã triển khai runner post_w6 riêng và biểu đồ loss/accuracy/macro-F1, giữ source W5/W6 đã khóa. Hướng dẫn: `docs/TRAIN_R7_TV1.md`; tiến độ và kết quả kiểm thử mới nhất: `docs/progress_post_w6.md`. Config chạy là `configs/post_w6/R7.json`; `experiments/post_w6/R7.plan.json` vẫn là tài liệu kế hoạch. Chưa train R7 chính thức, chưa có điểm số R7; không cập nhật báo cáo/slide bằng số chưa đo. Người dùng sẽ tự tạo môi trường CUDA, smoke rồi train theo hướng dẫn. Audit R6 còn thiếu checkpoint cục bộ. Không tự khởi chạy GPU chỉ vì đã có code.

Sau khi xem đường học, người dùng yêu cầu bàn giao sửa gấp cho TV2/TV3. Đã tạo hai file tại `docs/handoffs/2026-11-13/`: `TV2_KIEM_TRA_GAP_DUONG_HOC_R6.md` và `TV3_RA_SOAT_VA_CAI_TIEN_GAP_R6.md`. Nội dung phân biệt validation bão hòa với kết luận chưa hội tụ; ưu tiên audit phép đo, bổ sung train eval tại checkpoint, rồi mới một thử nghiệm weight decay có giới hạn nếu còn thời gian. Đây mới là kế hoạch bàn giao, chưa chạy thí nghiệm mới, chưa phát hiện lỗi hay thay R6, chưa sửa số trong báo cáo và chưa push các file này.

Theo yêu cầu bổ sung của người dùng, đã tạo `CameraTrapML_BaoCaoDayDu_6Trang_IEEE.docx` và `noi_dung_bao_cao_6_trang.md`. Bản mới đúng **6 trang**, thân bài **hai cột** theo IEEE, giữ thông tin nhóm/giảng viên để tự điền. Bản 5 trang cũ và giai đoạn một không bị ghi đè.

Thêm bốn biểu đồ thật: train/validation cross-entropy, accuracy/macro-F1 validation theo 18 epoch R6, so sánh tám mốc mô hình, precision/recall/F1 từng lớp. Tổng cộng có 7 hình và 4 bảng số liệu. Đối chiếu checkpoint tốt nhất epoch 13 với `validation.json`; nhật ký không có train accuracy nên không tạo đường này. Có phân tích epoch 13 so với epoch 18 và giới hạn của việc so train loss đang cập nhật trọng số với validation loss cuối epoch.

Đã render và xem đủ sáu trang trong `outputs/report_20261113/build/render-6pages-v1/`. Builder mới: `outputs/report_20261113/build/build_report_6pages.py`; tạo biểu đồ: `make_training_figures.py` cùng thư mục. Chạy bằng bundled Python với `PYTHONPATH` tới `outputs/report_20261113/tools/python-libs`. Dữ liệu CSV và hash log nguồn ở `outputs/report_20261113/assets_6pages/`. Receipt mới `build_receipt_6pages.json`, QA `FINAL_QA_6PAGES.json`; không dùng receipt 5 trang để kiểm file mới. Bộ slide giữ nguyên ở lần cập nhật này.

## Bàn giao trước đó: đã hoàn tất

- Kiểm chứng dữ liệu, R6, replay TV2, benchmark TV4 và mốc main bda4eaa.
- Đối chiếu nguồn sơ cấp SWG, ResNet, DINOv3, MegaDetector và nghiên cứu chia theo địa điểm.
- Hai DOCX đã hoàn thành: bản ba phần đầu **3 trang**, bản đầy đủ **5 trang**, gồm cả tài liệu tham khảo. Đã xem đủ tám trang của render v3; hình, bảng và tên tác giả vừa khung. Chừa thông tin nhóm và giảng viên để người dùng điền.
- Hai PPTX đã hoàn thành: **11 slide** giai đoạn một và **17 slide** kết thúc, có Notes và bản Markdown lời thuyết trình. Đã render và kiểm toàn bộ slide, sửa lỗi nhúng ảnh và khoảng cách nhãn biểu đồ. Chữ, bảng, sơ đồ và biểu đồ là đối tượng chỉnh sửa được; hai biểu đồ có workbook dữ liệu nhúng.
- Ảnh train, ma trận nhầm lẫn và ảnh QA demo có nguồn thật. Kết quả R6 ghi đúng là validation GT, không gọi là Test độc lập hoặc SOTA.
- Đã lưu [hướng dẫn sử dụng](HUONG_DAN_SU_DUNG.md), gồm file dùng cho từng buổi, các chỗ tự điền và những ý cần nói chính xác.
- Giữ nguyên dữ liệu và mô hình. Không chạy training, không mở Official Test, không sửa nhãn/split/checkpoint. Không mở Word hoặc PowerPoint trên màn hình. Chưa commit/push bộ tài liệu của lần này.

## File bàn giao

Trong `docs/reports/2026-11-13/`:

- `CameraTrapML_GiaiDoan1_BaPhanDau_IEEE.docx`
- `CameraTrapML_BaoCaoDayDu_IEEE.docx`
- `noi_dung_bao_cao.md`
- `HUONG_DAN_SU_DUNG.md`

Trong `docs/presentations/2026-11-13/`:

- `slides/CameraTrapML_GiaiDoan1_14-11-2026.pptx`
- `slides/CameraTrapML_BaoCaoKetThuc_16-11-2026.pptx`
- `02_loi_thuyet_trinh_giai_doan_1.md`
- `03_loi_thuyet_trinh_ket_thuc.md`
- `README.md`

## Nếu phiên sau cần sửa tiếp

1. Đọc file này và yêu cầu mới trước. Bản bàn giao hiện đã hoàn thành; không cần dựng lại nếu chỉ đang tìm file. Kiểm tra xem người dùng đã sửa trực tiếp DOCX/PPTX chưa, không ghi đè thay đổi của họ bằng builder.
2. Word: nguồn nội dung ở `noi_dung_bao_cao.md`, builder ở `outputs/report_20261113/build/build_reports.py`. Dùng Python bundled runtime và `PYTHONPATH` trỏ `outputs/report_20261113/tools/python-libs` (matplotlib cài riêng cho tác vụ). Không chạy lại đoạn đổi số trích dẫn cũ; thứ tự hiện đã đúng từ [1] tới [7].
3. Slide: builder ở `outputs/report_20261113/build/build_slides.mjs`, dùng Node bundled runtime. Đối số `stage1` hoặc `full` chọn bộ tương ứng. Lệnh không có đối số dựng cả hai. Finalizer không ghi đè final/receipt đã tồn tại; khi chỉnh, lưu bản cũ riêng và dùng tên đầu ra/receipt mới, hoặc di chuyển đúng bản do tác vụ tạo vào thư mục build trước. Không xóa/di chuyển các file khác.
4. Nếu bị gián đoạn giữa build và render, xem final `.pptx` và receipt `.validation.json` trước. Nếu chúng đã khớp SHA-256 thì chỉ import final để render các trang còn thiếu; không cần dựng lại từ đầu. Kiểm tra bố cục sau mọi chỉnh sửa nội dung.
5. Ghi QA riêng dưới `outputs/report_20261113/`, không đưa file tạm hoặc runtime vào bộ bàn giao. Nếu được yêu cầu push, chỉ stage đúng các file của tác vụ; kho còn nhiều file untracked cũ không thuộc lần này.

## Hồ sơ kiểm tra và công cụ cục bộ

- `outputs/report_20261113/build/FINAL_QA.json`: SHA-256 bốn file bàn giao, số trang/slide, số bảng/biểu đồ/ảnh.
- `outputs/report_20261113/build/final_artifact_qa.py`: kiểm hash, số slide/notes/ảnh, giá trị biểu đồ, tổng 600 ảnh và đường chéo 519 của ma trận R6.
- `outputs/report_20261113/build/report_qa.json` và `build_receipt.json`: kiểm báo cáo, template và thứ tự trích dẫn.
- `outputs/report_20261113/build/render-v3-1/` và `render-v3-2/`: render DOCX cuối đã kiểm.
- `outputs/report_20261113/previews/`: toàn bộ PNG slide cuối.
- `outputs/report_20261113/build/*.validation.json`: kiểm package, bố cục, font và dữ liệu biểu đồ của PowerPoint.
- File mẫu Downloads không còn. Mẫu IEEE A4 lấy lại từ IEEE Burkina Faso và lưu ở `outputs/report_20261113/build/conference-template-a4.docx`. Không khẳng định byte-identical với bản Downloads cũ. Kiểu chữ, khổ giấy và hệ cột theo template; style và numbering gốc được giữ.
- LibreOffice giải nén ở `outputs/report_20261113/tools/LibreOffice/` để render nền. Không cài vào hệ thống hay đổi ứng dụng mặc định. Runtime Python/Node/Poppler xác định bằng `load_workspace_dependencies`; bản lần này là `OpenAI.CodexPrimaryRuntime.v26-1112-737-0`.
