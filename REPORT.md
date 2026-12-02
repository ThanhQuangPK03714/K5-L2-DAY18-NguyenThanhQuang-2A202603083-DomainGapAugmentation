# Báo cáo Day 18

Mã số: 2A202603083
Sinh viên: Nguyễn Thanh Quang
Repository: https://github.com/ThanhQuangPK03714/K5-L2-DAY18-NguyenThanhQuang-2A202603083-DomainGapAugmentation
Thiết bị: NVIDIA GeForce RTX 3050 Ti Laptop GPU, CUDA:0, 4 GB VRAM; Ultralytics 8.4.214, YOLO26n, seed 0, TRAIN_PROTOCOL 2.

## 1. Dữ liệu và rà nhãn

Từ 320 box ban đầu (143 test, 177 train), giữ 294 box (142 test, 152 train), xóa 26, thêm 1 tại r063.jpg và chỉnh tọa độ/lớp 0; tổng cuối 295 (142 test, 153 train). Việc xóa chủ yếu xử lý các box car nhầm dải phản chiếu dashboard/ca-pô ở mép dưới, ví dụ r030.jpg, r047.jpg và r067.jpg. Đề xuất r063 là xe xa còn nhìn thấy, đối chiếu toàn ảnh và hai đề xuất model; đây là AI-assisted annotation, không ghi nhận là rà thủ công độc lập của sinh viên.

Đã xem toàn ảnh, vùng phóng to và overlay cho 50 box có ít nhất một cạnh dưới 12 px. Cả 50 box có diện tích từ 144 px² trở lên nên được giữ theo bộ lọc MIN_AREA=144 của lab; cạnh ngắn riêng lẻ không phải điều kiện xóa tự động. Hàng đợi r011, r012, r021, r028, r033, r048, r054 và hai đề xuất r068 đã được rà lại bằng hình ảnh và box hiện có. r021 (vật thể dạng cột, không phải người), r028 (nằm trên xe đã có box) và r033 (vật thể dạng thùng ven đường, không phải car) không được thêm. Sáu đề xuất còn lại vẫn chưa đủ bằng chứng về đường bao xe độc lập nên giữ nguyên XML và ghi rõ chưa kết luận trong annotation_review_queue.csv. Giới hạn còn lại là độ phân giải nhỏ, che khuất và thiếu ground truth người độc lập.

## 2. Baseline và domain gap

| Baseline | AP50 thật | AP50 car thật | AP50 person thật | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.6 | 61.5 | 37.8 | 82.2 |
| synth_only | 34.6 | 39.9 | 29.3 | 93.9 |

Domain gap (điểm AP50): 59.3

Domain gap được tính theo AP50 synth_only: 93.9 − 34.6 = 59.3 điểm. Trong results/synth_only_misses.jpg, r028.jpg có nhiều xe nhỏ dọc hàng xe bên trái bị bỏ sót (khung đỏ), dù một số xe lớn hơn ở giữa ảnh có dự đoán. Đây là lỗi trên ảnh test thật của synth_only, không lấy nhầm từ real_only_misses.jpg. AP50 được tính lại từ prediction JSON và XML hiện tại bằng logic chính thức; kết quả trên 24 ảnh công khai chỉ dùng để so cấu hình.

## 3. Quá trình thử nghiệm

Cả bảy lượt train đều dùng TRAIN_PROTOCOL 2, seed 0 và cùng label hash `8493b2aa545f`; không có XML nào thay đổi giữa các lượt.

Giả thuyết của mixed_200 và mixed_100 là thay đổi số ảnh synthetic (200 so với 100) trong khi giữ 30 ảnh thật, 400 iterations, imgsz 480 và freeze 10. `simple_flip` giữ tỷ lệ 30+100 rồi bật fliplr=0.5; AP50 thật đạt 60.2. `advanced_mosaic` giữ cùng tỷ lệ và fliplr, thêm mosaic=0.3; kết quả 58.9, thấp hơn simple_flip 1.3 điểm. Ảnh results/advanced_mosaic_batch.jpg cho thấy các cảnh được ghép; box car và person bám theo phần đối tượng còn thấy trong các ô ảnh, nhưng số ảnh kiểm tra nhỏ nên không suy rộng tính ổn định của box cho mọi phép ghép.

`filtered_synth` giữ cấu hình mixed_100 và thêm duy nhất tiêu chí synth.min_car=1; có ít nhất 100 ảnh đáp ứng. AP50 thật là 58.5 (car 64.7, person 52.3), so với mixed_100 là 57.9 (car 67.2, person 48.6): tổng tăng 0.6, car giảm 2.5, person tăng 3.7 điểm. Kết quả chưa cho thấy lọc này cải thiện car; nó chỉ gợi ý thay đổi thành phần lớp/cảnh có thể tác động khác nhau tới hai lớp. `mixed_200` đạt 59.7; `advanced_mosaic` không vượt `simple_flip`, nên chưa có căn cứ chọn mosaic làm bước tiếp theo. Không dùng test_real để tạo dữ liệu train hay làm nguồn tham chiếu phong cách.

## 4. So sánh và kết luận

| Thử nghiệm | Thật+Synth+Aug | Iterations | imgsz | AP50 thật | car | person | Recall | Precision | AP50 synth | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| real_only | 30+0+0 | 400 | 480 | 49.6 | 61.5 | 37.8 | 52.1 | 74.0 | 82.2 | CUDA:0 |
| synth_only | 0+448+0 | 400 | 480 | 34.6 | 39.9 | 29.3 | 26.1 | 88.1 | 93.9 | CUDA:0 |
| mixed_200 | 30+200+0 | 400 | 480 | 59.7 | 65.4 | 54.0 | 51.4 | 79.3 | 100.0 | CUDA:0 |
| mixed_100 | 30+100+0 | 400 | 480 | 57.9 | 67.2 | 48.6 | 51.4 | 84.9 | 99.8 | CUDA:0 |
| filtered_synth | 30+100+0 | 400 | 480 | 58.5 | 64.7 | 52.3 | 54.2 | 78.6 | 97.3 | CUDA:0 |
| simple_flip | 30+100+0 | 400 | 480 | 60.2 | 66.1 | 54.4 | 55.6 | 76.7 | 99.8 | CUDA:0 |
| advanced_mosaic | 30+100+0 | 400 | 480 | 58.9 | 67.5 | 50.3 | 50.0 | 81.6 | 99.8 | CUDA:0 |

Trong các cấu hình đã chạy, `simple_flip` có AP50 thật cao nhất: 60.2, hơn baseline real_only mới 10.6 điểm; đây là kết quả trên tập công khai 24 ảnh, có nguy cơ selection bias vì cùng tập này được dùng để so cấu hình. Domain gap lớn của synth_only và mức giảm person ở một số cấu hình cho thấy AP tổng hợp không bảo đảm chuyển miền đồng đều. Chưa có đánh giá trên tập riêng của Coach nên không kết luận hiệu suất hoặc điểm rubric trên tập đó.
