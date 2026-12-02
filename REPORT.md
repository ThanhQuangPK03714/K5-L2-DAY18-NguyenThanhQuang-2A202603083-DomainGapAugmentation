# Báo cáo Day 18

Mã số: 2A202603083
Sinh viên: Nguyễn Thanh Quang
Link fork GitHub: https://github.com/ThanhQuangPK03714/K5-L2L3-Lab-Day18-2A202603083-NguyenThanhQuang-DomainGap-Augmentation
Thiết bị train: NVIDIA GeForce RTX 3050 Ti Laptop GPU, CUDA:0, 4 GB VRAM; Ultralytics 8.4.214, seed 0.

## 1. Dữ liệu và rà nhãn

Đã kiểm tra ảnh, XML và overlay cho 24 ảnh test và 30 ảnh train bằng AI hỗ trợ; không ghi nhận đây là rà nhãn thủ công của sinh viên. Từ 320 box ban đầu, 293 box được giữ nguyên, 26 box bị xóa và 1 box được thêm; không sửa class hoặc tọa độ box hiện hữu. Các box bị xóa là nhãn car nhầm dải táp lô/phản chiếu ở đáy, thấy rõ tại r030.jpg (test), r047.jpg và r067.jpg (train). Đã thêm xe nhỏ nhìn thấy ở r063.jpg sau khi đối chiếu ảnh gốc và hai đề xuất YOLO11n/YOLO11s ở độ phân giải khác nhau. 33 đề xuất còn lại nhỏ dưới 12×12 px; 9 ca đủ kích thước nhưng chưa đủ bằng chứng nên nằm trong [annotation_review_queue.csv](results/annotation_review_queue.csv). Log có box cũ/mới, lý do và nguồn ở [annotation_edits.csv](results/annotation_edits.csv); ảnh trước/sau ở [labels_before_after.jpg](results/labels_before_after.jpg). Chín ca cần xác nhận độc lập, nên chưa tuyên bố nhãn hoàn chỉnh.

## 2. Baseline và domain gap

| Baseline | AP50 thật | AP50 car (thật) | AP50 person (thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.6 | 61.5 | 37.8 | 82.2 |
| synth_only | 47.5 | 48.2 | 46.9 | 100.0 |

Domain gap (điểm AP50): 52.5

Baseline synthetic đạt AP50 100.0 trên miền synthetic nhưng 47.5 trên miền thật, cho gap dương 52.5. Ảnh lỗi r011.jpg, r020.jpg và r028.jpg trong [real_only_misses.jpg](results/real_only_misses.jpg) cho thấy phương tiện nhỏ hoặc bị che và người ở gần xe là các trường hợp khó; taxonomy loại rider và ngưỡng 12×12 px cũng giới hạn phần được gán nhãn. Các ví dụ này thuộc tập công khai 24 ảnh dùng để so cấu hình, không phải tập Coach.

## 3. Quá trình thử nghiệm

Sau khi hoàn thiện XML, cả sáu lượt đã chạy lại tuần tự với YOLO26n, seed 0, 400 bước cấu hình, imgsz 480 và freeze 10. Manifest, hash nhãn 8493b2aa545f, prediction JSON, batch/misses image và metrics đều khớp. mixed_200 (200 ảnh synthetic) đạt AP50 thật 62.6, còn mixed_100 (100 ảnh) đạt 57.7. Với 100 ảnh, simple_flip đạt 62.8; advanced_mosaic giữ lật ngang và thêm mosaic 0.3, đạt 66.0. Đây hỗ trợ thử thêm augment hình học, nhưng chọn trên cùng 24 ảnh có nguy cơ selection bias. Ảnh *_batch.jpg minh họa đầu vào augment lúc train; không sử dụng offline augmentation. Các lượt chạy trên CUDA:0, không song song và không gặp OOM.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | AP50 thật | car | person | Recall | Precision | AP50 synth | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 49.6 | 61.5 | 37.8 | 52.1 | 74.0 | 82.2 | 0 |
| synth_only | 0+448+0 | 400 | 480 | 47.5 | 48.2 | 46.9 | 34.5 | 86.0 | 100.0 | 0 |
| mixed_200 | 30+200+0 | 400 | 480 | 62.6 | 66.9 | 58.3 | 54.2 | 78.6 | 100.0 | 0 |
| mixed_100 | 30+100+0 | 400 | 480 | 57.7 | 65.4 | 49.9 | 52.1 | 80.4 | 100.0 | 0 |
| simple_flip | 30+100+0 | 400 | 480 | 62.8 | 68.8 | 56.7 | 54.9 | 76.5 | 100.0 | 0 |
| advanced_mosaic | 30+100+0 | 400 | 480 | 66.0 | 70.3 | 61.7 | 57.7 | 82.0 | 99.7 | 0 |

Trong sáu lượt, advanced_mosaic cao nhất: AP50 thật 66.0, hơn real_only 16.4 điểm; car tăng 8.8 điểm và person tăng 23.9 điểm. Mục tiêu thử nghiệm +15 điểm đạt trên tập so cấu hình công khai này, nhưng chưa xác nhận tổng quát hóa. Synthetic-only đạt 100.0 trên test_synth mà chỉ 47.5 trên test_real, còn trộn synthetic tăng kết quả thật. Chưa có tập Coach, nên không kết luận điểm riêng hay điểm rubric; 9 ca nhãn đang chờ xác nhận vẫn là giới hạn của bằng chứng.
