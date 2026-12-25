Bạn đúng, tôi đã nhảy quá nhanh vào code mà chưa giải thích logic. Dưới đây tôi trình bày rõ toàn bộ kế hoạch: chúng ta đang làm gì, tại sao làm vậy, cần thu thập gì, và đánh giá thế nào.

---

## 1. Chúng ta đang làm gì với 3 mô hình?

Bạn có 3 file định nghĩa kiến trúc: `MLP`, `SimpleCNN`, `LeNet5Modern`. Các file này **chỉ mô tả cấu trúc mạng**, chưa có trọng số, chưa được huấn luyện. Giống như bạn có 3 bản thiết kế nhà nhưng chưa xây.

Việc cần làm là:

1. **Huấn luyện** từng mô hình trên dữ liệu MNIST để mô hình **học** được trọng số (weights). Sau khi huấn luyện, mỗi mô hình có thể nhận ảnh chữ số và dự đoán đó là số mấy.
2. **Đánh giá** từng mô hình trên tập test (dữ liệu chưa từng thấy) bằng các chỉ số: accuracy, precision, recall, F1, confusion matrix.
3. **So sánh** kết quả giữa 3 mô hình để trả lời câu hỏi nghiên cứu: "CNN có thực sự tốt hơn MLP trên MNIST không? LeNet-5 (ít tham số) có đạt hiệu quả tương đương CNN đơn giản (nhiều tham số) không?"

**Kết quả cuối cùng bạn cần có**:

- Một bảng so sánh 3 mô hình với các cột: Accuracy, Precision, Recall, F1, số tham số, thời gian huấn luyện.
- 3 confusion matrix (mỗi mô hình một cái) để phân tích lỗi.
- 1 biểu đồ learning curve so sánh quá trình hội tụ.
- Nhận xét: mô hình nào tốt nhất, tại sao, mô hình nào nhầm lẫn nhiều nhất ở cặp số nào.

---

## 2. Tại sao chia dataset thành train / validation / test?

MNIST gốc có **60,000 ảnh train** và **10,000 ảnh test**. Nếu chỉ dùng train và test, bạn sẽ gặp vấn đề: **bạn không có dữ liệu nào để biết mô hình đã hội tụ chưa, có bị overfitting không, nên dừng ở epoch nào**.

Cụ thể:

- **Tập train**: mô hình nhìn thấy và học từ nó. Dùng để cập nhật trọng số.
- **Tập test**: chỉ dùng **một lần duy nhất** ở cuối, để báo cáo kết quả cuối cùng. Nếu bạn dùng test set để chọn epoch hay điều chỉnh siêu tham số, kết quả báo cáo sẽ bị **lạc quan giả tạo** (data leakage) — mô hình đã "nhìn thấy" test set gián tiếp qua việc bạn chọn epoch dựa trên nó.
- **Tập validation**: dữ liệu **tách ra từ tập train gốc** (50k train + 10k validation), dùng để:
  - Theo dõi sau mỗi epoch: val_loss có giảm không? val_acc có tăng không?
  - Phát hiện overfitting: nếu train_loss tiếp tục giảm nhưng val_loss bắt đầu tăng, đó là dấu hiệu overfitting.
  - Chọn epoch tốt nhất (epoch có val_acc cao nhất) để lưu model.
  - Điều chỉnh siêu tham số (learning rate, dropout, số epoch) mà không đụng đến test set.

**Tóm lại**: validation set là "bài kiểm tra thử" để bạn điều chỉnh mô hình; test set là "bài kiểm tra chính thức" chỉ chấm một lần. Nếu không có validation, bạn sẽ mù quáng khi huấn luyện.

**Lưu ý**: Trong bài IEEE bạn đọc, họ dùng test set làm validation (gọi là "validation set (test data)") — đây là cách làm **không chuẩn** trong học thuật, dễ gây lạc quan giả. Cách làm chuẩn là tách validation riêng như tôi đề xuất. Bạn có thể ghi trong báo cáo: "Chúng tôi tách 10,000 mẫu từ tập train gốc làm validation set, giữ nguyên 10,000 mẫu test cho đánh giá cuối cùng, nhằm tránh data leakage."

---

## 3. Huấn luyện diễn ra như thế nào?

Với mỗi mô hình, lặp lại 15 epoch (15 lần duyệt qua toàn bộ tập train). Mỗi epoch gồm:

1. **Pha train**: chia tập train thành các batch 64 ảnh. Với mỗi batch:
   - Đưa ảnh qua mạng → được dự đoán (logits 10 chiều).
   - Tính loss (CrossEntropyLoss) giữa dự đoán và nhãn thật.
   - Tính gradient của loss theo trọng số (backpropagation).
   - Cập nhật trọng số bằng optimizer (Adam) để giảm loss.
2. **Pha validation**: đưa toàn bộ tập validation qua mạng (không cập nhật trọng số), tính val_loss và val_acc.

Sau 15 epoch, bạn có **lịch sử huấn luyện**: train_loss, train_acc, val_loss, val_acc cho từng epoch. Đây là dữ liệu để vẽ learning curve và chọn epoch tốt nhất.

**Tại sao cùng optimizer, cùng loss, cùng batch size, cùng epoch cho cả 3 mô hình?** Để **kiểm soát biến số**. Nếu MLP dùng Adam còn CNN dùng SGD, hoặc MLP chạy 10 epoch còn CNN chạy 30 epoch, thì sự khác biệt về kết quả có thể do optimizer/epoch chứ không phải do kiến trúc. Khi giữ mọi thứ khác giống nhau, sự khác biệt chỉ còn do **kiến trúc mô hình** — đó mới là so sánh công bằng.

**Tại sao 15 epoch?** Đây là điểm khởi đầu. MNIST là bài toán dễ, các mô hình thường hội tụ sau 5–15 epoch. Nếu val_acc còn tăng ở epoch 15, có thể tăng lên 20–30. Nếu val_acc đã bão hòa từ epoch 10, 15 là đủ. Bạn có thể xem learning curve để quyết định.

---

## 4. Đánh giá trên test set như thế nào?

Sau khi huấn luyện xong 3 mô hình, bạn load model đã lưu (epoch có val_acc tốt nhất), chạy qua **10,000 ảnh test**, thu được:

- `y_true`: nhãn thật của 10,000 ảnh.
- `y_pred`: nhãn mô hình dự đoán.

Từ hai mảng này, tính các chỉ số:

| Chỉ số                    | Công thức / cách hiểu                         | Ý nghĩa trong đề tài                                                                 |
| ------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------ |
| **Accuracy**              | Số dự đoán đúng / tổng số mẫu                 | Tỷ lệ đúng tổng thể                                                                  |
| **Precision** (cho lớp c) | TP_c / (TP_c + FP_c)                          | Trong số ảnh mô hình nói là "số c", bao nhiêu phần trăm thực sự là số c              |
| **Recall** (cho lớp c)    | TP_c / (TP_c + FN_c)                          | Trong số ảnh thực sự là số c, mô hình tìm ra bao nhiêu phần trăm                     |
| **F1** (cho lớp c)        | 2 × Precision × Recall / (Precision + Recall) | Trung bình điều hòa, cân bằng precision và recall                                    |
| **Macro average**         | Trung bình cộng của 10 lớp                    | Đánh giá công bằng từng lớp, không bị lớp đông áp đảo                                |
| **Confusion matrix**      | Ma trận 10×10                                 | Hàng = nhãn thật, cột = nhãn dự đoán; đường chéo = đúng, ngoài đường chéo = nhầm lẫn |

**Ví dụ đọc confusion matrix**: Nếu ô hàng 4, cột 9 có giá trị 15, nghĩa là có 15 ảnh thực sự là số 4 nhưng mô hình dự đoán là số 9. Đây là cặp nhầm lẫn phổ biến vì 4 và 9 có nét viết tương tự.

**Tại sao dùng macro average thay vì chỉ accuracy?** MNIST có 10 lớp cân bằng (~1000 ảnh mỗi lớp trong test set), nên accuracy và macro average thường gần nhau. Nhưng macro average cho thấy mô hình có công bằng giữa các lớp không — nếu một lớp có precision thấp hơn hẳn, macro average sẽ phản ánh điều đó, còn accuracy tổng thể có thể che giấu.

---

## 5. So sánh và nhận xét thế nào?

Sau khi có kết quả, bạn trả lời các câu hỏi sau:

### Câu hỏi 1: Mô hình nào có accuracy cao nhất?

Xếp hạng 3 mô hình theo accuracy. Kỳ vọng từ tài liệu: CNN và LeNet-5 thường đạt 98–99%, MLP khoảng 97–98%. Nếu kết quả của bạn khác, kiểm tra lại code (đặc biệt là chia dữ liệu, chuẩn hóa, số epoch).

### Câu hỏi 2: Mô hình nào hiệu quả về tham số nhất?

So sánh accuracy với số tham số. LeNet-5 chỉ có ~62K tham số nhưng thường đạt accuracy gần bằng SimpleCNN (~225K tham số). Nếu vậy, kết luận: **LeNet-5 là lựa chọn hiệu quả nhất về chi phí tính toán**, vì đạt hiệu quả tương đương với ít tham số hơn nhiều. Đây là điểm thú vị để thảo luận.

### Câu hỏi 3: Mô hình nào hội tụ nhanh nhất?

Nhìn learning curve: mô hình nào đạt val_acc cao sớm hơn? Thường CNN/LeNet hội tụ nhanh hơn MLP vì có inductive bias phù hợp với ảnh (chia sẻ trọng số, trích xuất đặc trưng cục bộ).

### Câu hỏi 4: Mô hình nào nhầm lẫn nhiều nhất ở cặp nào?

So sánh confusion matrix của 3 mô hình, tập trung vào các cặp off-diagonal lớn nhất (thường là 4↔9, 3↔5, 7↔1). Ví dụ: nếu MLP nhầm 4→9 nhiều hơn CNN, kết luận: CNN học được đặc trưng phân biệt 4 và 9 tốt hơn nhờ tích chập.

### Câu hỏi 5: Có dấu hiệu overfitting không?

Nhìn learning curve: nếu train_loss tiếp tục giảm nhưng val_loss tăng, đó là overfitting. So sánh giữa 3 mô hình: mô hình nào overfit sớm hơn? Thường MLP (nhiều tham số fully connected) dễ overfit hơn CNN.

### Bảng tổng hợp cuối cùng

| Mô hình   | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Số tham số | Thời gian train |
| --------- | -------- | ----------------- | -------------- | ---------- | ---------- | --------------- |
| MLP       | ?        | ?                 | ?              | ?          | ~535K      | ?               |
| SimpleCNN | ?        | ?                 | ?              | ?          | ~225K      | ?               |
| LeNet5    | ?        | ?                 | ?              | ?          | ~62K       | ?               |

Điền số thực tế từ code, sau đó viết nhận xét dựa trên 5 câu hỏi trên.

---

## 6. Tóm tắt toàn bộ quy trình

```
Bước 1: Chuẩn bị dữ liệu
  MNIST 60k train + 10k test
  → tách 50k train + 10k validation từ tập train gốc
  → giữ nguyên 10k test cho đánh giá cuối

Bước 2: Định nghĩa 3 mô hình (đã có: mlp.py, cnn.py, lenet.py)

Bước 3: Huấn luyện
  Với mỗi mô hình:
    - Cùng optimizer Adam, loss CrossEntropy, batch 64, 15 epoch
    - Ghi lại train_loss, train_acc, val_loss, val_acc mỗi epoch
    - Lưu model có val_acc tốt nhất

Bước 4: Đánh giá trên test set
  Với mỗi mô hình:
    - Load model tốt nhất
    - Dự đoán 10k ảnh test
    - Tính accuracy, precision, recall, F1 (macro + weighted), confusion matrix

Bước 5: So sánh và nhận xét
  - Bảng tổng hợp 3 mô hình
  - Learning curve so sánh
  - Confusion matrix so sánh, phân tích cặp nhầm lẫn
  - Trả lời 5 câu hỏi: accuracy, hiệu quả tham số, tốc độ hội tụ, cặp nhầm lẫn, overfitting
```

---

## 7. Bạn cần làm gì ngay bây giờ?

Bạn **chưa cần chạy code**. Trước tiên, hãy xác nhận bạn đã hiểu và đồng ý với:

1. **Chia dữ liệu**: 50k train + 10k validation + 10k test (thay vì chỉ train/test).
2. **Kiểm soát biến số**: cùng optimizer, loss, batch size, epoch cho 3 mô hình.
3. **Đánh giá**: accuracy, precision, recall, F1 (macro), confusion matrix trên test set.
4. **So sánh**: bảng tổng hợp + learning curve + phân tích confusion matrix.

Nếu đồng ý, tôi sẽ giải thích chi tiết từng dòng code trong `train.py` và `evaluate.py` trước khi bạn chạy, để bạn hiểu mình đang làm gì chứ không chạy mù quáng. Nếu có điểm nào bạn muốn điều chỉnh (ví dụ: muốn dùng test set làm validation như bài IEEE, hoặc muốn thêm chỉ số khác), hãy nói để tôi điều chỉnh kế hoạch.
