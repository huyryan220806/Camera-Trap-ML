# Báo cáo CameraTrapML · C24

Tải nguyên tệp ZIP lên Overleaf qua **New Project → Upload Project**. Trong Settings, chọn **Main document → main.tex**, **Compiler → XeLaTeX**, rồi bấm **Recompile**. Gói dùng lớp hội nghị IEEEtran, giấy A4, hai cột. Sửa nội dung trong main.tex và tài liệu tham khảo trong references.tex. Thư mục figures chứa các hình đã dùng. Thư mục fonts chứa phông Liberation Serif và giấy phép đi kèm.

Kết quả chính là 560/600 trên validation với vùng chuẩn khi gộp chuỗi. Thí nghiệm có thêm khung lân cận là một chế độ riêng (565/600). Các số liệu, giao thức và kết quả bootstrap nằm trong thư mục reports/colab/C24 của kho CameraTrapML. Nhật ký theo epoch ở Hình 6 thuộc C23.

Để biên dịch cục bộ với TeX Live, chạy lệnh sau ở thư mục chứa main.tex.

```sh
latexmk -xelatex main.tex
```
