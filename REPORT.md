# Báo cáo Day 18 — kiểm định cuối V8

Mã số: 2A202603083

Sinh viên: Nguyễn Thanh Quang

Repository: https://github.com/ThanhQuangPK03714/K5-L2-DAY18-NguyenThanhQuang-2A202603083-DomainGapAugmentation

Môi trường: NVIDIA GeForce RTX 3050 Ti Laptop GPU, CUDA:0 (4 GB VRAM), Ultralytics 8.4.214, YOLO26n.

## 1. Dữ liệu và kiểm định nhãn

Đã rà hình ảnh toàn khung, overlay nhãn, crop phóng lớn, 52 box có ít nhất một cạnh dưới 12 px, các cặp box chồng lấp được liệt kê trong audit V7, hàng đợi QC và các vùng được mô hình gợi ý trên 54 ảnh thật (24 test, 30 train). Cả 52 box cạnh ngắn đều có diện tích từ 144 px² trở lên; không dùng riêng cạnh ngắn làm lý do xóa.

So với bản V7 trước khi rà (295 box: 142 test, 153 train), bản hiện tại có 292 box: test_real 141 (108 car, 33 person), real_train 151 (137 car, 14 person). V7 xóa 7 box sai/trùng, thêm 4 người đi bộ bị thiếu và thu gọn 1 box xe phủ hai xe; 287 box còn lại giữ nguyên. Bốn box phản chiếu ca-pô/dashboard bị xóa ở r019, r054, r062, r068; ba box xe trùng/không đúng biên bị xóa ở r058, r077, r028. Ở r028, box SUV được thu gọn để tách khỏi sedan kế bên. Bốn người được thêm tại r015, r058 (hai người), r063.

Trong rà soát V8, ảnh gốc và overlay của 54/54 khung cùng crop của 292/292 box đã được kiểm tra bằng thị giác AI; từng ảnh và số box được ghi trong [audit V8](results/annotation_audit_v8.csv). Đây không phải bằng chứng sinh viên đã tự rà bằng mắt theo RULES.md. Không sửa XML trong lượt V8. Hai vùng cần người xác nhận thêm là box person tại r014 `[58,153,68,172]` (không thấy rõ hình người ở crop) và r034 `[117,144,128,175]` (không phân biệt chắc người đi bộ với người đang đi xe đạp ở độ phân giải này). Giữ nguyên, không ép nhãn; chưa có văn bản xác nhận phạm vi AI riêng từ Mentor trong repository.

Từ bộ prelabel ban đầu 320 box, nhật ký thao tác ghi 33 box xóa, 5 box thêm và 1 box chỉnh; bộ nhãn cuối có 292 box. Thống kê chính thức từ `python scripts/lab.py labels` là 286 giữ nguyên, 0 chỉnh, 6 thêm và 34 xóa. Hai cách đếm khác nhau vì script ghép box cùng lớp thành một lần chỉnh chỉ khi IoU từ 0.5 trở lên. Ở r028, box SUV được thu gọn từ `[252,148,326,176]` thành `[252,148,287,176]`; IoU là 0.473. Nhật ký thao tác ghi đây là một lần chỉnh kích thước, còn phép đối chiếu chính thức tính box cũ là xóa và box mới là thêm. Vì thế số chỉnh giảm 1, số thêm tăng 1 và số xóa tăng 1 so với nhật ký; đây là khác biệt cách đếm, không phải thay đổi XML để khớp thống kê. 286 box giữ nguyên cộng 6 box thêm thành 292 box cuối.

Các trường hợp chưa kết luận vẫn được giữ nguyên và ghi trong `results/annotation_review_queue.csv`, `results/annotation_audit_v7.csv` và `results/annotation_edits.csv`: còn 6 ứng viên QC chưa xác định và 5 gợi ý người đi bộ có bằng chứng chưa đủ (r025, r026, hai vùng ở r028, r075), cùng một số cặp xe chồng lấp khó xác định ranh giới. Đã xem lại crop và khung hình gốc; các vùng này vẫn chưa cho thấy bằng chứng trực quan đủ mạnh để đổi nhãn. Không ép các trường hợp này thành nhãn chắc chắn. Xem [ảnh đối chiếu trước/sau](results/labels_before_after.jpg), [crop kiểm tra](results/annotation_audit_v7_crops.jpg), nhật ký chỉnh sửa và audit CSV.

Label hash dùng chung cho mọi lượt train: `1c144dcef2aa`. SHA-256 XML cuối sau chuẩn hóa line ending về LF (ổn định giữa các checkout): test `ce39c4bd567a3b362c057cb57c802929af07574aaa998cc57a62c2be70c8485a`; train `f166d8f6ae2cdcf9cffbb8ebceeff95cd17e9862794514a0f72189557a1db1e6`.

## 2. Baseline và domain gap

| Baseline | AP50 test thật | AP50 car | AP50 person | AP50 test synth |
|---|---:|---:|---:|---:|
| real_only | 51.8 | 64.4 | 39.1 | 77.0 |
| synth_only | 33.9 | 39.4 | 28.4 | 93.9 |

Domain gap (điểm AP50): 60.0

Gap được tính trên `synth_only`: 93.9 − 33.9 = 60.0 điểm AP50. Trong `results/synth_only_misses.jpg`, ảnh thật r028 cho thấy nhiều xe nhỏ dọc lề trái bị bỏ sót dù xe bán tải lớn hơn được phát hiện. Đây là ví dụ lỗi trên test thật của synth_only. Kết quả test synth cao không đồng nghĩa mô hình chuyển tốt sang ảnh thật.

Bộ test thật công khai chỉ có 24 ảnh; điểm số có nhiễu mẫu và việc chọn cấu hình theo chính tập này gây selection bias. Các số liệu phù hợp để so sánh trong lab, không đảm bảo kết quả trên dữ liệu khác.

Đối chiếu các ảnh mẫu [r019](data/images/test_real/r019.jpg), [r024](data/images/test_real/r024.jpg), [r054](data/images/real_train/r054.jpg) với CARLA [m001](data/images/synth/m001.jpg), [m004](data/images/synth/m004.jpg), [m013](data/images/synth/m013.jpg): ở các ảnh thật đã xem, ánh sáng và bóng tự nhiên thay đổi theo cảnh, mặt đường và tán cây có texture không đều, mật độ xe/người khác nhau; r019 và r054 còn có phản chiếu ca-pô ở tiền cảnh. Các mẫu CARLA m001/m013 tối và có phong cách đồ họa đồng đều hơn, với bố cục bus và một người đi bộ lặp lại; m004 có mặt đường ướt với phản xạ sáng mạnh và người đứng cạnh bus. Những mẫu này gợi ý khác biệt về ánh sáng, texture, phản xạ, mật độ và bố cục che khuất; đây là quan sát trên sáu ảnh minh họa, không khái quát toàn bộ hai miền. Bus không thuộc taxonomy của lab nên không được gán nhãn `car`.

## 3. Thử nghiệm và quyết định

Cả bảy cấu hình được huấn luyện lại sau khi chốt nhãn, dùng cùng label hash, seed 0, TRAIN_PROTOCOL 2, 400 iterations, imgsz 480, freeze 10, CUDA:0. Mỗi giả thuyết dưới đây chỉ đổi biến nêu trong cấu hình so sánh.

- **mixed_200:** giả thuyết tăng synthetic từ 100 lên 200 ảnh bên cạnh 30 ảnh thật sẽ giúp phủ cảnh đa dạng hơn. AP50 thật 57.8, cao hơn mixed_100 3.3 điểm. Giữ làm đối chứng cho tác động số lượng; lợi ích chưa chứng minh là ổn định ngoài tập test này.
- **mixed_100:** giả thuyết giảm synthetic còn 100 ảnh vẫn giữ lợi ích so với real-only và giảm lượng dữ liệu tổng hợp. AP50 thật 54.5, tăng 2.7 điểm so với real-only nhưng thấp hơn mixed_200. Dùng làm nền cho các phép thử augmentation/lọc.
- **filtered_synth:** giả thuyết chỉ lấy ảnh synthetic có ít nhất một xe sẽ cải thiện lớp xe so với mixed_100. AP50 tổng 58.8 (+4.3), car 63.3 (+2.1), person 54.3 (+6.4) so với mixed_100. Kết quả tăng ở cả hai lớp trên lần chạy này; giữ bộ lọc làm ứng viên.
- **simple_flip:** giả thuyết lật ngang với xác suất 0.5 trên mixed_100 sẽ tăng tính bất biến trái/phải. AP50 58.5 (+4.0), car 63.9 (+2.7), person 53.1 (+5.2) so với mixed_100. Có cải thiện tổng; giữ làm augmentation đơn giản.
- **advanced_mosaic:** giả thuyết thêm mosaic 0.3 lên simple_flip sẽ tăng đa dạng bố cục. AP50 60.0, cao hơn simple_flip 1.5 điểm và là mức cao nhất; car 68.3, person 51.8. Với 130 ảnh train, protocol chạy 24 epoch và đặt `close_mosaic=5`; `results/advanced_mosaic_batch.jpg` có batch mosaic thực tế, phù hợp với phép biến đổi đã bật trong 19 epoch đầu. Giữ là cấu hình tốt nhất trong các lượt đã chạy, nhưng chênh lệch chưa được xác nhận trên tập độc lập. Rà các ví dụ batch đã lưu không thấy lỗi box rõ ràng, nhưng không đại diện mọi phép biến đổi ngẫu nhiên.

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

### Đối chiếu rubric (không tự chấm điểm)

| Hạng mục rubric | Bằng chứng và trạng thái | Điểm còn chưa xác nhận / bước tiếp theo |
|---|---|---|
| 15 — nhãn 24 ảnh test thật | XML, overlay, nhật ký và rà soát AI hỗ trợ được lưu; 141 box hiện tại. | Còn các trường hợp khó nêu ở mục 1; chưa có kiểm định độc lập của sinh viên. |
| 10 — nhãn 30 ảnh train thật | XML, overlay, nhật ký và rà soát AI hỗ trợ được lưu; 151 box hiện tại. | Còn các trường hợp khó nêu ở mục 1; chưa có kiểm định độc lập của sinh viên. |
| 10 — baseline, domain gap và lỗi bỏ sót | Hai baseline, gap 60.0 và lỗi xe nhỏ bị bỏ sót trong synth_only được dẫn ở mục 2. | Điểm dựa trên tập test công khai 24 ảnh. |
| 20 — augmentation và kiểm tra ảnh | Có simple_flip, advanced_mosaic và ảnh batch; các batch đã lưu được xem để kiểm tra box. | Quan sát các ví dụ lưu không bao quát mọi phép biến đổi ngẫu nhiên. |
| 15 — lọc và trộn synthetic | Có mixed_100, mixed_200, điều kiện filtered_synth `min_car=1`; manifest đã kiểm tra không chứa ảnh test. | Chưa đánh giá trên tập miền thật độc lập. |
| 15 — quy trình thử nghiệm | Năm thử nghiệm có giả thuyết, thay đổi, kết quả và quyết định ở mục 3; protocol, seed và label hash thống nhất. | Chưa đo độ biến thiên qua nhiều seed. |
| 10 — kết luận và giới hạn | Mục 4 báo cấu hình đứng đầu, mức hơn real_only 8.2 AP50 và giới hạn chọn cấu hình trên cùng tập. | Không suy rộng mức tăng này ra dữ liệu riêng của Coach. |
| 5 — tập chấm riêng của Coach | Chưa có prediction/ground truth từ tập riêng trong repository. | Chưa thể xác nhận; rubric yêu cầu cải thiện AP50 ít nhất 15 điểm trên tập này để đạt đủ 5 điểm. |

Bảng này liệt kê bằng chứng và phần còn thiếu, không tự gán tổng điểm. Coach là người xác nhận kết quả trên tập chấm riêng.
