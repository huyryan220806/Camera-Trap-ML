# Giảm loss và kiểm tra độ ổn định của bộ nhận dạng loài

**Kết quả ngày 22/11/2026.** Với ảnh gốc và bounding box, phương án đáp ứng sát nhất mục tiêu là **C12B bước 10, seed 43** (`C12B_1SE_43`). Trên cùng 600 ảnh validation, mô hình đúng 536 ảnh, tăng 2 ảnh so với C10 bước 12. Validation loss giảm từ 0,4129 xuống 0,3835 (7,1%). Khoảng cách loss giữa validation và train giảm từ 0,1219 xuống 0,0982 (19,4%). Mức cải thiện rõ nhất ở loss.

## Quan sát ban đầu

Trục ngang của C10 ghi số lần cập nhật L-BFGS của bộ phân loại. Validation loss giảm từ 0,5359 ở bước 1 xuống 0,4217 ở bước 4. Đến bước 12 và 14, loss lần lượt là 0,4129 và 0,4119. Phần lớn mức giảm diễn ra trong bốn bước đầu, sau đó loss giảm chậm. Năm bước cuối đúng lần lượt 532, 531, 534, 532, 532 ảnh. Bài của Jason Brownlee minh họa quá khớp bằng hiện tượng validation loss giảm rồi tăng trở lại kéo dài trong khi train loss tiếp tục giảm. Việc hai đường C10 cách nhau và chững lại cần được xem cùng kết quả ở các địa điểm độc lập. [Bài tham khảo về đường học LSTM](https://machinelearningmastery.com/diagnose-overfitting-underfitting-lstm-models/)

## Các phương án trên cùng dữ liệu

| Phương án | Loss train / val | Chênh loss | Accuracy train / val | Macro-F1 train / val | Đúng / 600 |
|---|---:|---:|---:|---:|---:|
| C10 bước 12 | 0,2910 / 0,4129 | 0,1219 | 90,79% / 89,00% | 90,81% / 88,90% | 534 |
| C11A cố định | 0,2827 / 0,4083 | 0,1256 | 91,92% / 88,50% | 91,94% / 88,42% | 531 |
| C11B seed 43, bước 26 | 0,2683 / 0,4025 | 0,1342 | 92,16% / 88,17% | 92,19% / 88,07% | 529 |
| C12A, cùng trọng số bước 12 với C10 | 0,2864 / 0,3891 | 0,1027 | 91,36% / 89,00% | 91,38% / 88,87% | 534 |
| C12B seed 43, bước 24 | 0,2589 / 0,3758 | 0,1169 | 92,51% / 89,17% | 92,56% / 89,03% | 535 |
| **C12B seed 43, bước 10** | **0,2853 / 0,3835** | **0,0982** | **91,05% / 89,33%** | **91,11% / 89,20%** | **536** |

C11 thêm hai lượt ảnh của backbone C06A và thử năm head với các nhóm địa điểm train khác nhau. Hai seed C11B còn lại đúng 531 ảnh. C11B có loss thấp hơn C10 nhưng sai nhiều ảnh hơn và khoảng cách loss rộng hơn.

C12 bổ sung thông tin nằm ngoài crop gốc. Mỗi mép box mở rộng thêm 20% kích thước tương ứng, được giới hạn trong khung ảnh rồi đệm về vuông 320 px. C12 dùng lại backbone C05A, tổng cộng tám lượt suy luận gồm sáu lượt trên crop gốc và hai lượt trên vùng mở rộng. C12B kết hợp điểm của C12A với head học từ CLS và trung bình patch. Mỗi trong năm head con bỏ ra một nhóm địa điểm train. Tại mỗi bước, mô hình triển khai dùng trọng số trung bình theo thời gian và trung bình logits qua năm head. Accuracy, macro-F1 và loss trên biểu đồ đều được tính lại từ các dự đoán của trọng số tại bước tương ứng.

## Vì sao có hai checkpoint C12B?

- **Bước 24, seed 43** được chọn bằng CE ngoài fold thấp nhất theo quy tắc ban đầu. Bộ tối ưu chạy đến bước 29. Phương án này có validation loss thấp nhất trong bảng.
- **Bước 10** là một phân tích bổ sung sau khi quan sát khoảng cách accuracy ở bước 24. Chọn bước sớm nhất có CE ngoài fold trong phạm vi một sai số chuẩn của giá trị tốt nhất. Ở seed 43, CE tốt nhất là 0,28980, sai số chuẩn theo cụm địa điểm là 0,01021 và ngưỡng là 0,30002. Bước 10 đạt 0,29838. Nhãn validation không tham gia phép tính ngưỡng. Cả ba seed đều chọn bước 10. Biểu đồ vẫn thể hiện các bước thực tế sau checkpoint đến khi vòng tối ưu kết thúc.

So với C10, bước 10 sửa đúng 9 ảnh và nhận sai thêm 7 ảnh. Chênh accuracy giữa train và validation giảm từ 1,791 xuống 1,717 điểm phần trăm. Chênh macro-F1 gần như giữ nguyên, từ 1,912 xuống 1,907 điểm. Theo loài, cầy vòi hương tăng từ 71/75 lên 73/75 ảnh đúng, mang lớn giữ ở 56/75, còn nai sambar giảm từ 63/75 xuống 62/75.

## Độ ổn định và phạm vi diễn giải

| Seed phân nhóm địa điểm | Bước đã chọn | Accuracy val | Macro-F1 val | Loss val |
|---|---:|---:|---:|---:|
| 43 | 10 | 89,33% | 89,20% | 0,38354 |
| 44 | 10 | 89,33% | 89,20% | 0,38370 |
| 45 | 10 | 89,33% | 89,20% | 0,38358 |

Ba lần học head cho cùng nhãn dự đoán trên 600/600 ảnh, trong đó 536 ảnh đúng. Backbone và tập validation được giữ cố định. Ở năm bước kết thúc tại checkpoint bước 10 của seed 43, biên độ accuracy là 0,50 điểm phần trăm và macro-F1 là 0,48 điểm. Ở năm bước cuối của toàn bộ lượt C12B seed 43, các biên độ là 0,17 và 0,18 điểm, so với 0,50 và 0,49 điểm ở năm bước cuối C10. Hai lượt chạy có độ dài khác nhau. Khi so đúng cùng các bước 10–14, biên độ accuracy bằng nhau (0,50 điểm), còn macro-F1 là 0,55 điểm ở C12B và 0,49 điểm ở C10.

Train gồm 4.246 ảnh và 4.729 crop, validation gồm 600 ảnh và 680 crop tại 102 địa điểm. Hai tập tách biệt theo ảnh, chuỗi, địa điểm và hash ảnh nguồn. Mỗi ảnh có cùng tổng trọng số trong CE theo crop. Accuracy và macro-F1 tính theo ảnh sau khi gộp các crop. Các box lấy từ nhãn gốc. Tập test không được dùng cho huấn luyện hoặc đánh giá trong vòng này.

Khi nạp lại từng checkpoint bước 10 và suy luận trực tiếp từ 680 crop validation, cả ba seed tái lập các chỉ số trên 600 ảnh. Sai lệch điểm lớn nhất ở cấp crop là 2,22 × 10⁻¹⁶. Khi thử riêng một ảnh gốc có hai box trên CPU với checkpoint seed 43, thứ tự ba loài đứng đầu trùng với kết quả tham chiếu và sai lệch điểm lớn nhất dưới 0,000001.

Bootstrap ghép cặp 4.000 lần theo địa điểm cho chênh C12B bước 10 trừ C10. Khoảng percentile 95% là **−0,0519 đến −0,0106** cho loss, **−0,89 đến +1,57 điểm phần trăm** cho accuracy và **−1,21 đến +1,65 điểm** cho macro-F1. Validation đã được dùng ở nhiều vòng phát triển, các khoảng này chưa hiệu chỉnh cho lựa chọn mô hình. Hai ảnh đúng thêm chưa đủ để khẳng định mức tăng accuracy ở địa điểm mới.

## Dùng trên Colab

1. Giữ kit gốc và ZIP C05A ở vị trí cũ. Đặt `CameraTrapML_C12.zip` cùng `.zip.sha256` vào `MyDrive/CameraTrapML_Colab/`. Gói này có source và các head.
2. Để kiểm tra trên validation hoặc train lại, đặt thêm `CameraTrapML_C12_context.zip` cùng `.zip.sha256` cạnh gói mô hình. Gói ngữ cảnh khoảng 717 MB chứa ảnh vùng mở rộng của đúng train và validation. Tệp manifest giữ thứ tự crop và SHA từng ảnh.
3. Mở `CameraTrapML_C12.ipynb`, chọn GPU. Mặc định `METHOD='C12B_1SE_43'`, suy luận bằng checkpoint bước 10. `C12B_43` là checkpoint bước 24. Ô đối chiếu kiểm trực tiếp 680 crop validation. Bật `TRAIN_AGAIN=True` ở ô cuối để học head trên Colab. Các lượt trong báo cáo được chạy trên máy cá nhân.
4. Với ảnh mới, dùng ảnh gốc và tọa độ pixel box `[x1,y1,x2,y2]`. Nếu cung cấp nhiều box trong một lệnh, các box thuộc cùng ảnh và cùng loài. Có thể chạy các ô chuẩn bị và ô thử ảnh riêng mà không cần gói ngữ cảnh. Khi chỉ có crop bị cắt sẵn, tiếp tục dùng C10. Tất cả kết quả ở đây đánh giá bộ phân loại trên box có sẵn.
