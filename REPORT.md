# Báo cáo Day 18 — kiểm định cuối V7

Mã số: 2A202603083

Sinh viên: Nguyễn Thanh Quang

Repository: https://github.com/ThanhQuangPK03714/K5-L2-DAY18-NguyenThanhQuang-2A202603083-DomainGapAugmentation

Môi trường: NVIDIA GeForce RTX 3050 Ti Laptop GPU, CUDA:0 (4 GB VRAM), Ultralytics 8.4.214, YOLO26n.

## 1. Dữ liệu và kiểm định nhãn

Đã rà hình ảnh toàn khung, overlay nhãn, crop phóng lớn, 50 box có ít nhất một cạnh dưới 12 px, 19 cặp box chồng lấp cao, hàng đợi QC và các vùng được mô hình gợi ý trên 54 ảnh thật (24 test, 30 train). Đây là kiểm tra có AI hỗ trợ, không phải xác nhận thủ công độc lập của sinh viên.

So với bản V7 trước khi rà (295 box: 142 test, 153 train), bản hiện tại có 292 box: test_real 141 (108 car, 33 person), real_train 151 (137 car, 14 person). V7 xóa 7 box sai/trùng, thêm 4 người đi bộ bị thiếu và thu gọn 1 box xe phủ hai xe; 287 box còn lại giữ nguyên. Bốn box phản chiếu ca-pô/dashboard bị xóa ở r019, r054, r062, r068; ba box xe trùng/không đúng biên bị xóa ở r058, r077, r028. Ở r028, box SUV được thu gọn để tách khỏi sedan kế bên. Bốn người được thêm tại r015, r058 (hai người), r063. 50 box nhỏ được xem riêng và giữ lại; không dùng kích thước cạnh đơn lẻ làm lý do xóa.

Từ bộ prelabel ban đầu 320 box, tổng thay đổi tích lũy là 33 box xóa, 5 box thêm và 1 box chỉnh; tổng hiện tại là 292. Các trường hợp chưa kết luận vẫn được giữ nguyên và ghi trong `results/annotation_audit_v7.csv`/`results/annotation_edits.csv`: còn 6 trường hợp trong hàng đợi QC ban đầu và 5 gợi ý mô hình có bằng chứng chưa đủ (r025, r026, hai vùng ở r028, r075), cùng một số cặp xe chồng lấp khó xác định ranh giới. Không ép các trường hợp này thành nhãn chắc chắn. Xem [ảnh đối chiếu trước/sau](results/labels_before_after.jpg), [crop kiểm tra](results/annotation_audit_v7_crops.jpg), nhật ký chỉnh sửa và audit CSV.

Label hash dùng chung cho mọi lượt train: `1c144dcef2aa`. SHA-256 XML cuối: test `a169f4ba22bbb696072fa7e3aa13b6b4efd63adc288d8cd2f6d00752aa6bb994`; train `513beb2172a2aa4feea7ecccce43c841b32219da55747c24d4fffcbc590970eb`.

## 2. Baseline và domain gap

| Baseline | AP50 test thật | AP50 car | AP50 person | AP50 test synth |
|---|---:|---:|---:|---:|
| real_only | 51.8 | 64.4 | 39.1 | 77.0 |
| synth_only | 33.9 | 39.4 | 28.4 | 93.9 |

Domain gap (điểm AP50): 60.0

Gap được tính trên `synth_only`: 93.9 − 33.9 = 60.0 điểm AP50. Trong `results/synth_only_misses.jpg`, ảnh thật r028 cho thấy nhiều xe nhỏ dọc lề trái bị bỏ sót dù xe bán tải lớn hơn được phát hiện. Đây là ví dụ lỗi trên test thật của synth_only. Kết quả test synth cao không đồng nghĩa mô hình chuyển tốt sang ảnh thật.

Bộ test thật công khai chỉ có 24 ảnh; điểm số có nhiễu mẫu và việc chọn cấu hình theo chính tập này gây selection bias. Các số liệu phù hợp để so sánh trong lab, không đảm bảo kết quả trên dữ liệu khác.

## 3. Thử nghiệm và quyết định

Cả bảy cấu hình được huấn luyện lại sau khi chốt nhãn, dùng cùng label hash, seed 0, TRAIN_PROTOCOL 2, 400 iterations, imgsz 480, freeze 10, CUDA:0. Mỗi giả thuyết dưới đây chỉ đổi biến nêu trong cấu hình so sánh.

- **mixed_200:** giả thuyết tăng synthetic từ 100 lên 200 ảnh bên cạnh 30 ảnh thật sẽ giúp phủ cảnh đa dạng hơn. AP50 thật 57.8, cao hơn mixed_100 3.3 điểm. Giữ làm đối chứng cho tác động số lượng; lợi ích chưa chứng minh là ổn định ngoài tập test này.
- **mixed_100:** giả thuyết giảm synthetic còn 100 ảnh vẫn giữ lợi ích so với real-only và giảm lượng dữ liệu tổng hợp. AP50 thật 54.5, tăng 2.7 điểm so với real-only nhưng thấp hơn mixed_200. Dùng làm nền cho các phép thử augmentation/lọc.
- **filtered_synth:** giả thuyết chỉ lấy ảnh synthetic có ít nhất một xe sẽ cải thiện lớp xe so với mixed_100. AP50 tổng 58.8 (+4.3), car 63.3 (+2.1), person 54.3 (+6.4) so với mixed_100. Kết quả tăng ở cả hai lớp trên lần chạy này; giữ bộ lọc làm ứng viên.
- **simple_flip:** giả thuyết lật ngang với xác suất 0.5 trên mixed_100 sẽ tăng tính bất biến trái/phải. AP50 58.5 (+4.0), car 63.9 (+2.7), person 53.1 (+5.2) so với mixed_100. Có cải thiện tổng; giữ làm augmentation đơn giản.
- **advanced_mosaic:** giả thuyết thêm mosaic 0.3 lên simple_flip sẽ tăng đa dạng bố cục. AP50 60.0, cao hơn simple_flip 1.5 điểm và là mức cao nhất; car 68.3, person 51.8. Giữ là cấu hình tốt nhất trong các lượt đã chạy, nhưng chênh lệch chưa được xác nhận trên tập độc lập. Batch lưu tại `results/advanced_mosaic_batch.jpg`; rà các ví dụ batch đã lưu không thấy lỗi box rõ ràng, nhưng không đại diện mọi phép biến đổi ngẫu nhiên.

## 4. So sánh cuối và giới hạn kết luận

| Cấu hình | Ảnh thật + synth | Augmentation chính | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| real_only | 30 + 0 | — | 51.8 | 64.4 | 39.1 | 51.8 | 76.8 | 77.0 |
| synth_only | 0 + 448 | — | 33.9 | 39.4 | 28.4 | 25.5 | 85.7 | 93.9 |
| mixed_200 | 30 + 200 | — | 57.8 | 64.7 | 50.9 | 49.6 | 78.7 | 99.8 |
| mixed_100 | 30 + 100 | — | 54.5 | 61.2 | 47.9 | 52.5 | 74.7 | 99.8 |
| filtered_synth | 30 + 100 | synth.min_car=1 | 58.8 | 63.3 | 54.3 | 53.9 | 76.8 | 99.8 |
| simple_flip | 30 + 100 | fliplr=0.5 | 58.5 | 63.9 | 53.1 | 53.9 | 71.0 | 99.8 |
| advanced_mosaic | 30 + 100 | fliplr=0.5, mosaic=0.3 | **60.0** | 68.3 | 51.8 | 53.9 | 71.0 | 99.8 |

`advanced_mosaic` đứng đầu trong các cấu hình đã thử, hơn baseline real_only 8.2 điểm AP50 trên 24 ảnh test thật. Chọn cấu hình này làm kết quả tốt nhất hiện tại; đây chưa phải phép đo độc lập do cùng tập công khai được dùng để so sánh. Chưa có kết quả trên bộ riêng của Coach nên không thể xác nhận rubric/điểm tối đa 5 điểm ở mục đánh giá đó. Các box còn chưa kết luận và giới hạn kích thước tập test cũng cần được tính đến khi đọc kết quả.
