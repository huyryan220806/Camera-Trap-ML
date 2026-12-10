# Tiếp tục C01S → C04S — 19/11/2026

> Cập nhật tiếp: C04S đã chạy, gap nhỏ hơn nhưng val kém C01S. Đã audit leakage và triển khai C05A augmentation + epoch0. Đọc `docs/progress_colab_C04S_audit_20261119.md`; không cần chạy lại C01S/C04S.

Yêu cầu hiện tại: người dùng gửi C01S ZIP + SHA, thấy gần như không đổi, yêu cầu thử dropout0,3 và gửi hình tham khảo đường loss/accuracy/F1 sát nhau. Không được điều chỉnh số liệu để bắt chước hình; giải thích pretrained R0 + train-eval + split khác địa điểm.

**Hoàn thành.** C01S audit PASS: ZIP SHA `c20963444cfed7d5687c443f4ff2f38732930a7946560588199df5124faaa9fd`; checkpoint SHA `887ef5eb4fd7d1fb3c9897261b40b59bd26b398106cc7a922c6ef4ac414565da`. Intake `outputs/review_colab_C01S_20261119/intake/COLAB_C01S_seed43`.

C01S: best13, dừng sớm18; val accuracy86,50%, macro-F1 86,4116052471%, CE0,4202151873; train accuracy94,04145%, gap7,54145 điểm %. C01 macro-F1 86,399254618%, chênh+0,01235 điểm %, cùng519/600 đúng. Đổi3dự đoán: sửa1lỗi, thêm1lỗi, 1vẫn sai nhưng lớp khác. Không có LR0 trong epoch đã chạy. Receipt replay Colab PASS delta0. Kiểm toán local là tính lại metric từ logits, tensor/hash/freeze, không forward lại toàn bộ. Test chưa dùng.

Đã tạo `configs/colab/C04S.json`: runID `COLAB_C04S_dropout03_seed43`, chỉ đổi dropout0→0,3 so vớiC01S. Giữ nguyên source trainer SHA `a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6`; R0 khởi tạo, hai block cuối, LR/batch/weight decay/smoothing/seed không đổi. Không cần chạy lạiC01S. Không resume C01S thành C04S.

Notebook mới `notebooks/CameraTrapML_Colab_C04S_Dropout03.ipynb` (61.727 byte), defaultC04S/RESUME=False; dùng ZIP/sha cũ trênDrive, không upload lạiảnh. Chưa push GitHub hoặc full trainC04S.

Đã thêm `scripts/plot_colab_history.py`, vẽ3ô từ log thật, bảnzoom cónhãn + bản0–100%; không sửa/train smooth dữ liệu. Plotter chạy sau train và được nhúng notebook, không thay nguồntrainer. Đã render và xem cả2hìnhC01S trong `reports/colab/C01S_20261119/plots/` — bố cục đạt.

QA PASS: AST10ôcode, sourceSHA/plotterSHA, configchỉ2keykhác, commandkit/trainer đúng; smokeDINOv3 thậtCPU2ảnh/4crop dropout0,3 kiểmgradient/head/freeze/reload PASS. Receipt `reports/colab/C01S_20261119/C04S_QA.json`. Không chạy testset. Không có processtrain/QA nền còn lại.

Báo cáo bàn giao `reports/colab/C01S_20261119/REVIEW_C01S_VA_C04S.md`; `audit.json`, `validation_errors.csv`. Scriptgeneric `scripts/review_colab_result.py`; builder `scripts/build_colab_dropout03_notebook.py`; QA `scripts/qa_colab_dropout03.py`.

Bước sau do người dùng: mởnotebookC04S, L4, chạycheck/smoke/train/plot/replay/export; gửiZIPkếtquảC04S. So vớiC01S chứ không ép biểuđồgầnnhau. Nếu0,3kém, cânnhắcC03S0,1; chưa có kết quả chứng minh mức0,3tốt hơn. Userchưagửi bài đầyđủ, chỉ ảnhthamkhảo; không suy đoán dataset/loạiF1 củaảnh.
