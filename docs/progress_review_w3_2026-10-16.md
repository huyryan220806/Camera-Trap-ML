# Review TV2/TV3 sau ban giao W3

Ngay 16/10/2026. Chi review, khong sua code thanh vien, khong merge/push.

- TV2: `8c0039ecb6e9987904e8a52b405cea4f8ccaac25`, diff tu `8988d28`.
- TV3: `d08eba7fffbfb6ecc813de8522fb4d58cd8ed904`, diff tu `2c3c992`.
- Tai su dung worktree review-tv2-week2 va review-tv3-week2, da kiem tra sach.
- TV1 W3 van local/untracked, khong co branch W3 tren remote. TV2 bao cho
  manifest qua Git la dung. Kiem tra tich hop dung snapshot local da khoa,
  khong sao chep/chinh sua snapshot vao nhanh thanh vien.
- Unit suite hoan tat: TV2 77/77 (44.557s), TV3 76/76 (20.240s), 0 failure/error/skip.
- Probe TV2: gate mac dinh BLOCKED nhu thiet ke; hop dong 1 crop/anh/JPEG artifact
  khong nhan B2 crop specs; B1 projected view khong the so dict nguyen voi source.
- Probe TV3: sai dataset path; gate chi exists; reader nhan duplicate/mixed-label/
  out-of-bounds/hash thieu-sai; drop_last bo 21 crop/19 parent trong sampler probe;
  weighting theo batch khong dam bao theo anh; smoke overwrite/tron log;
  report best_epoch va last checkpoint metrics sai. Xem 6 nhom finding trong report.
- Protocol chung chua thong nhat: B1 50epoch SGD/StepLR vs B2 15epoch AdamW/cosine,
  preprocessing/head khac. Khong tao phieu dong y gia de bat train.
- Snapshot TV1 metadata validate PASS, khong decode lai toan bo anh:
  provenance SHA `d9fd5461e47be8b75cb214b988632405bcf3e629e258e35066115470b84b0a5f`.
- Bang chung va bao cao moi: `reports/review_w3_2026-10-16/`.
- Bao cao gui TV2: `reports/review_TV2_W3_2026-10-16.md`.
- Bao cao gui TV3: `reports/review_TV3_W3_2026-10-16.md`.
- Review hoan tat, khong co train chinh thuc/merge/push; worktree thanh vien sach.

Sau quota: doc file nay, JSON bang chung va git status; khong xoa/sua cac file
TV1 W3 chua commit hay bao cao review cu. Khong train chinh thuc/GPU/test split.
