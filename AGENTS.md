(vietnamese)

tôi đang làm project cho môn học machine learning. cô giáo yêu cầu có code python sử dụng thư viện pytorch. chủ đề là "phân loại chữ số viết tay sử dụng neural network sử dụng MNIST dataset" (handwriting digit recognition). cần có confusion matrix. đánh giá bằng input size, accuracy %, precision %, recall %, f1-score %. tôi cần bạn gợi ý hướng làm project này.

project này gồm 2 mục tiêu chính:

- so sánh, đánh giá hiệu quả giữa một neural network CNN (convolutional neural network) ít lớp với một FCNN (fully connected neural network) (dự đoán: CNN hiệu quả hơn vì giữ được đặc trưng ảnh, trong khi fully connected network không có lớp tích chập và chỉ flatten dữ liệu nên sẽ cho kết quả kém hơn do bị mất đặc trưng ảnh)
- so sánh, đánh giá hiệu quả giữa một CNN ít lớp với một CNN nhiều lớp phổ biến, xem liệu nhiều lớp hơn có đem lại hiệu quả cao hơn không, phải đánh đổi những gì.

nói chung là ta phải:

- tạo các model
- train
- test
- tính toán và lưu các chỉ số đánh giá, rồi so sánh, đưa ra nhận xét. phải có các bảng số liệu, và hình vẽ biểu đồ cần thiết
