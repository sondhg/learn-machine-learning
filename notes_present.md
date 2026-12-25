# Notes các cô câu hỏi sau khi các nhóm thuyết trình

- Số thứ tự các nhóm ở các tiêu đề bên dưới không khớp với file excel. Mình chỉ viết theo thứ tự lên thuyết trình
- Báo cáo 15 phút, hỏi đáp 10 phút
- Báo cáo xong nhớ ký tên
- Nên có đồ thị
- cần có report Word/Latex khoảng 20 trang ở buổi cuối, lấy điểm giữa kỳ
- cô bảo buổi cuối các nhóm tối đa 20 slide thôi
- nếu có refer bài báo thì đưa hình vẽ, bảng biểu từ bài báo đó vào. cấm lạm dụng AI làm slide và gen text
- cô bảo buổi 28/12 cô có lớp computer vision dạy bù, nên nếu nhóm nào không bận thì chuyển bớt sang hộ cô

## Nhóm 1

- nếu có pretrain thì dùng code nào để pretrain
- có so sánh với gì không
- hiểu confusion matrix em ghi trong code là gì không? hàng ghi gì, cột ghi gì?
- nếu muốn có thông tin precision thì chia thế nào
- mỗi bạn phân bổ công việc thế nào
- em ước lượng mô hình mobilenet này khoảng bao nhiêu tham số? layer đầu bao nhiêu, layer cuối bao nhiêu tensor?
- có hiểu mô hình không?

## Nhóm 2

- Khi báo cáo, nhóm mở đầu bằng giới thiệu bài báo tham khảo
- Nhóm này nói về bài báo dài lê thê, mãi không đi vào phần họ làm

Cô hỏi:

- Cô bảo "nói dài quá, slide chatgpt tạo ra à? tóm lại các cậu làm gì?"
- Mô hình truyền thống rồi, thế các bạn làm gì với mô hình đấy? Data đâu, của họ hay mình tự tạo?
- Show lại các slide về mô hình. Sao slide mô hình mà toàn chữ thế? AI tạo luôn slide cho em à? Cô chê slide toàn chữ do AI tạo.
- "anchor" (mỏ neo)theo các bạn hiểu nó là gì?
- bạn thử mô tả các dòng code của bạn cho ứng với hình vẽ mô hình của bạn xem?
- "chia sẻ đặc trưng" là gì? từ đâu có cụm từ đó? chia sẻ giữa cái gì với cái gì?
- VGG 16 là "kích thước giảm 16 lần" à? thế VGG 19 là kích thước giảm 19 lần à?
- giảm feature map để làm gì?
- ngoài chia data thì các em có làm gì thêm với tập dữ liệu không?
- github về tập dữ liệu này phổ biến rồi, vậy các em có làm gì ngoài tải code về rồi ấn ấn vài dòng không?
- giải thích các công thức toán trong slide? loss là gì? loss nhỏ nhất khi nào?
- Phần data: các bạn đánh giá kết quả train thế nào?
- các bạn giải thích cho cô 4 hình đồ thị ở slide 21 nghĩa là gì? (cô chỉ mỗi người giải thích 2 hình). Sao loss lại tăng dần lên?
- Cô bảo về chỗ, cuối cùng cô sẽ hỏi lại sau, cô chán quá. Data thì có sẵn rồi, mô hình cũng load lại thì cô đánh giá kiểu gì?

## Nhóm 4 (nhóm thứ 3): Tiến, Giang, Hoàng

Đề tài: Nhận dạng hành động con người qua mobile net v2 và transformer

- báo cáo 4 chương: bộ dữ liệu, mô hình, training, đánh giá
- so sánh mobilenet v2 với IR-ST

Cô góp ý lúc nhóm đang thuyết trình dở:

- các em không cần tua nhanh qua slide IR-ST thế, các em phải nói IR-ST từ bài báo nào, giải thích. sao trên slide chưa giải thích mobilenet v2 mà lại đưa IR-ST vào trước? sao các em trình bày lộn xộn thế?
- làm slide sao lại đưa data lên đầu, rồi lại nói về phương pháp mới hơn, khó hơn trước phương pháp cũ hơn?
- nên: với vấn đề này, có những phương pháp phổ biến nào? ưu điểm, nhược điểm từng cái là gì? rồi mới nói tới phương pháp mình chọn là gì, tại sao?
- IR (inverted residual) thì residual nghĩa là sao? sao lại phải có residual?
- Nhờ cái gì để giảm w và h còn một nửa? (ông bạn trả lời là convolution, rồi bảo là stride, cô bảo sai. cô bảo bật code hoặc bài báo lên)

Cô hỏi sau khi nhóm thuyết trình xong:

Hỏi bạn data:

- raw data của các em là tín hiệu 1D hay 2D? sampling rate bao nhiêu? data này của họ hay của em? họ đặt cảm biến radar ở đâu thế nào? (nhóm trả lời: đây là data tín hiệu trên mạng từ 1 phòng thí nghiệm, đặt cảm biến lên tay, người di chuyển quanh phòng)
- có thao tác nào hay bị nhầm với nhau không? (nhóm trả lời: có, hay bị nhầm thao tác nhặt đồ với uống nước)
- Dùng FFT sao lại dùng bộ lọc thông cao? thế những thằng tần số thấp không có ý nghĩa gì à? sao lại bậc 5?
- em có spectrogram thì trục tung là gì? (nhóm trả lời y là vận tốc, cô hỏi lại có chắc không)
- từ tần số mà ra được vận tốc thì qua công thức gì?

Hỏi bạn mô hình:

- Bật slide 19 (Khối transformer encoder). Theo em hiểu, token là gì? Sao lại chọn số 49? Cô thích số 50 có được không? Em hiểu con số 192x7x7 như nào?
- Vẫn slide đó, giải thích công thức Attention(Q,K,V). Trên hình sơ đồ khối, chỉ cho cô X, Z, Z' ở đâu
- Các con số "FFN 192 -> 384 -> 192" có ý nghĩa thế nào? Mấy cái mũi tên là sao?

## Nhóm 8: Khôi, Đức

Ứng dụng 1D-CNN trong phân loại tín hiệu điện tâm đồ (ECG)

Cô hỏi:

- Bật slide 18. Cô chê sao chữ nhỏ thế, phí không gian slide. Nhìn như chụp ảnh chatgpt cho vào thay vì tự gõ chữ

Cô hỏi bạn làm mô hình:

- Nhóm làm hoàn toàn theo cấu trúc 1 bài báo
- "1 chuyển đạo ECG" nghĩa là gì? Có ECG nhiều chuyển đạo hơn không? Khi tìm hiểu thì cần hiểu về data nữa chứ không nên chỉ code mỗi python
- Cô chê nhóm này phụ thuộc AI quá. Lấy code với lý thuyết từ AI mà không hiểu. Cô bảo github đầy repo về ECG mà không chịu tìm.
- Cô bảo nhóm này buổi cuối cũng cô cũng sẽ phải hỏi lại

## Nhóm phân loại rác y tế

- Cô chê nói lý thuyết lâu quá, giải thích mấy cái cơ bản như ReLU làm gì. cho cô xem thực nghiệm. Phải giải thích dataset từ đâu, đặc thù thế nào, chia train với test thế nào
- Cô bảo "loss bao nhiêu nói làm gì", cô bảo phải nói "nếu đánh giá phương pháp này hơn phương pháp kia thì hơn thế nào? dùng trọng số nhẹ hơn nhưng hiệu quả hơn hay thế nào?"
- Cô bảo giải thích confusion matrix các ông chiếu trên slide. Có những output nào?
- Cô bảo các bảng số liệu nhìn như gen từ AI. Sao không tạo từ code python luôn? Và phải để hình to lên, để bé quá mà cô không đọc được là cô cáu
- Hỏi về mô hình:
- 10 khối Bneck (bottleneck) nghĩa là sao? 10 khối y hệt nhau nối vào nhau hay sao? Em vẽ lên bảng cho cô xem khối thứ nhất trông thế nào, tensor như nào? (Trả lời: dạ không phải 10 khối y hệt nhau, mỗi khối có thay đổi)
- Các cậu đọc bài báo hay nhờ AI tóm tắt? Bật bài báo lên chỉ cô xem
- Sao em biết cái này hơn cái kia? Số em tự có hay em phải tính? Làm sao em đánh giá được.
- Thà em có 1 bài báo 5, 6 trang, em đọc hiểu là được, đừng vẽ lý thuyết dài dòng

## Nhóm mobilenet v2 kết hợp CBAM trong phân loại bệnh trên lá cây

- so sánh với resnet-50

tiêu chí so sánh: số tham số phần trích đặc trưng, khối lượng tính toán

- cô bảo mở cho cô bài báo gốc, đưa hình của bài báo tham khảo vào; sao các cậu lạm dụng AI thế; bài về CBAM mà toàn chữ là chữ, chẳng có hình ảnh gì
- nhóm này còn không mở được bài báo lên, bật chatgpt lên tra trước mặt cô
- cô đuổi về, bảo hôm sau báo cáo lại

## Nhóm TinyML trên ESP32

- tập dữ liệu Sisfall gồm 34 hành vi và té ngã
- chia 3 tập: train, validation, test

Cô hỏi:

- cô nhìn bảng đánh giá mô hình: sao dòng Test Accuracy lại không có giá trị cho 2 cột Precision và Recall
- confusion matrix muốn nói lên cái gì? sao em lại có 2 cái matrix?
- em bảo em có đặt cảm biến, vậy data em dùng có bao nhiêu là data có sẵn, bao nhiêu là data em tự thu thập?
- bài báo tham khảo họ có bảo họ đặt cảm biến ở đâu không? vector gia tốc mấy chiều?
- cửa sổ 1D hoàn toàn là tín hiệu à? các em có lọc không, tần số cắt thế nào?
- 1 segment đo dài bao nhiêu phút (nhóm trả lời là 10s. cô bảo sao ngắn thế, người ta đo để chuẩn bị ngã à?)
- chia train test theo người để học, hay là em chia theo segment
- dữ liệu 1D thì có overlap không? Đúng ra các em cần overlap tối thiểu 25%
- em có nhắc tới vi điều khiển, vậy em có deploy trên esp32 không? có chạy nổi không? nếu có external memory thì có chạy được 2D không?
- slide số 10: đầu vào 128*6, tại sao lại nhân 6? (nhóm trả lời: 6 là 3 trục gia tốc, 3 gì gì đó quay)
- em process 1D thì convolution kernel của em thế nào?
- biểu diễn 64x32 rồi 32x48 nghĩa là sao?

## Nhóm Brain Tumoir: Chẩn đoán, phân loại khối u não

- cô khen thuyết trình ngắn gọn, tốt
- các bạn này bảo "bài báo này không chia tập train với tập validate"
- cô hỏi về architecture:
- slide 14: "external" trong "External attention - EANet" các em hiểu nghĩa là sao?
- cô hỏi về chỗ nào flatten data, chỗ nào khôi phục lại
- slide 18: confusion matrix cho thấy lớp thứ 2 hay bị nhầm sang lớp thứ 3

**nhóm này so sánh các mô hình dùng các tiêu chí: input size, patch size, accuracy (%), precision (%), recall (%), F1-score (%). cô không nói gì, nên học theo**

(ảnh IMG_9001 trong iphone chụp lại bảng đánh giá của nhóm này)

## Nhóm tín hiệu gì đó

- lẽ ra 1 record em dùng cho train, 1 record em dùng cho test thì nó mới không bị data leak. đáng ra phải chia trước spectrogram
- accuracy của các em không thấp, mà là cao quá (CNN hơn 99%. cô bảo đề tài này MLP nó cũng đã 80% rồi). cô không chê, cô chỉ dặn.

## Nhóm phát hiện và phân loại động vật bằng SSD (single shot multibox detector): Nhật Minh, Minh Phương (bạn nữ)

- Cô hỏi slide 11: cái alpha em chọn như thế nào? Thử giá trị khác thì có khác không?
- Sao em lại ghi "alpha là trọng số cân bằng giữa 2 sai số (mặc định đặt alpha = 1)". Các em dịch bằng chatgpt à?
- Cô bảo "alpha là cân bằng của 2 hàm loss". Alpha là 1 hyperparameter

- Cô hỏi slide 13: giải thích cho cô đường màu đỏ trên hình vẽ là gì? (đường này nối từ khối "đầu vào x" sang một khối cộng nối tới đầu ra y). Bạn trả lời đây là đường nối tắt.
- Cô bảo các em lại dùng chatgpt tạo hình ra phải không
