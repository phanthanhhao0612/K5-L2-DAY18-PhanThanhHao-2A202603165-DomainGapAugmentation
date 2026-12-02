# Báo cáo Day 18

Mã số: 2A202603165
Link fork GitHub: https://github.com/phanthanhhao0612/K5-L2-DAY18-PhanThanhHao-2A202603165-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU Tesla T4)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà thủ công toàn bộ 24 ảnh `test_real` và 30 ảnh `real_train` rồi chạy `python scripts/lab.py labels`, thống kê thu được như sau:
- Tập `test_real` (`results/test_labels.xml`, ảnh soát `results/test_labels.jpg`): **105 car, 24 person** — so với nhãn gán sẵn của YOLO26x: **giữ nguyên 127, chỉnh 1, thêm 1, xóa 15**.
- Tập `real_train` (`results/train_labels.xml`, ảnh soát `results/train_labels.jpg`): **156 car, 14 person** — so với nhãn gán sẵn: **giữ nguyên 165, chỉnh 1, thêm 4, xóa 11**.

Các lỗi phổ biến của nhãn gán sẵn YOLO26x gồm: (1) gán nhầm người đang đi xe đạp trên lề đường thành `person`, phải xóa bỏ theo quy tắc (ví dụ ở `r011.jpg`, `r018.jpg`, `r029.jpg`, `r033.jpg`, `r034.jpg`); (2) gán nhầm phần phản chiếu/viền bảng táp-lô phía dưới kính lái thành `car` như ở `r019.jpg`; (3) bỏ sót người đi bộ ở vỉa hè hoặc trong bóng râm như ở `r021.jpg` (thêm 1 `person`) và `r058.jpg` (thêm 3 `person`); và (4) gán thừa các box vật thể quá nhỏ hoặc bị che khuất nặng ở xa như ở `r064.jpg`, `r066.jpg`.

Một trường hợp khó quyết định khi rà nhãn là các xe đỗ xa hoặc bị thân xe phía trước che gần hết ở `r028.jpg` và `r032.jpg`: phần nhìn thấy rất nhỏ, tiệm cận ngưỡng 12×12 pixel (144 px²). Mình xử lý nhất quán bằng cách phóng to để kiểm tra kích thước phần nhìn thấy thực tế và chỉ giữ các box rõ ràng, còn vật quá mờ hoặc nhỏ hơn ngưỡng thì xóa bỏ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 59.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.0 | 61.7 | 28.4 | 81.5 |
| synth_only | 40.2 | 52.1 | 28.4 | 100.0 |

Model `synth_only` (train trên toàn bộ 448 ảnh CARLA) đạt AP50 tuyệt đối **100.0** trên `test_synth` nhưng tụt mạnh xuống **40.2** trên `test_real`, tạo ra **domain gap lên tới 59.8 điểm AP50**. Đáng chú ý là Recall trên ảnh thật của `synth_only` chỉ đạt **35.7%** dù Precision cao (**83.6%**), cho thấy model quá bảo thủ khi gặp ảnh ngoài đời thực. Trong khi đó, `real_only` chỉ có 30 ảnh train (và chỉ 14 nhãn `person`) nên `AP50 person` cũng rất thấp (**28.4**).

Quan sát ảnh `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` model bỏ sót hàng loạt xe đỗ nối tiếp ở xa phía bên trái cùng người đi bộ đi ngang trong vùng tối dưới bóng cây; tương tự ở `r020.jpg` (ngã tư E Charleston), các xe con đỗ dọc hai bên đường ở khoảng cách xa đều bị bỏ sót (khung đỏ). Nguyên nhân chính đến từ khác biệt rõ rệt giữa hai miền dữ liệu: ảnh mô phỏng CARLA có bề mặt/ánh sáng đồ họa sạch, độ tương phản đồng đều, mật độ vật thể thưa hơn và chứa tới 50% ảnh ban đêm (224/448) cùng 25% ảnh sương mù (112/448), trong khi toàn bộ ảnh đường thật trong `test_real` đều là ảnh ban ngày có bóng cây gắt, ánh sáng ngược, lóa kính lái camera hành trình và nhiều xe đỗ san sát che khuất nhau.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm gồm 10 lượt ngoài 2 baseline, thay đổi có kiểm soát từng yếu tố một:

1. **`thu1` (`real: 1`, `synth.count: 200`, không augment, 400 bước, `imgsz=480`):** Giả thuyết là thêm 200 ảnh mô phỏng sẽ bổ sung đa dạng `person` và `car` cho 30 ảnh thật ít ỏi. Kết quả: AP50 thật tăng mạnh từ **45.0 → 56.4** (`+11.4`), đặc biệt `person` tăng từ `28.4 → 45.8`. Quyết định: thử giảm số lượng synthetic để kiểm tra tỉ lệ trộn.
2. **`thu2_mix100` (`real: 1`, `synth.count: 100`):** Giả thuyết là giảm synth xuống 100 sẽ giảm lấn át của domain mô phỏng. Kết quả: AP50 thật đạt **51.4** (thấp hơn `thu1` `56.4`, dù Recall tăng từ `56.6% → 60.5%`). Quyết định: vấn đề không chỉ là số lượng mà là chất lượng miền ảnh synth (lẫn 50% đêm và 25% sương mù) và tỉ lệ ảnh thật quá ít (`30` vs `100`).
3. **`thu3_day_filter` (`real: 3`, `synth: {count: 100, night: 0, fog: 0}`):** Giả thuyết là lọc bỏ ảnh ban đêm và sương mù từ `data/synth.csv` (chỉ giữ ảnh ban ngày không sương mù, chọn 100/224 ảnh hợp lệ) kết hợp lặp `real=3` (90 lượt ảnh thật) để cân bằng ~1:1 sẽ kéo phân bố train sát ảnh thật hơn. Kết quả: AP50 thật nhảy vọt lên **61.0** (`+16.0` so với `real_only`), riêng `person` đạt **57.6**. Quyết định: giữ cách lọc ban ngày này và thử thêm augmentation đơn giản.
4. **`thu4_simple_aug` (`real: 3`, `synth: 100` lọc ban ngày, chỉ bật augmentation đơn giản online: `fliplr=0.5, scale=0.5, translate=0.1, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4`, 400 bước):** Giả thuyết là biến đổi hình học và ánh sáng cơ bản giúp model bền vững hơn với bóng râm/ngược sáng. Kết quả: `car` tăng lên **68.2** (+3.7 so với `thu3`), nhưng `person` giảm xuống `36.8` khiến tổng AP50 là **52.5**. Kiểm tra log train thấy `box_loss` cuối epoch 17 vẫn ở mức cao (`1.16` so với `0.41` ở `thu3`), cho thấy model bị *underfitting* khi bật augmentation ở 400 bước. Soát `results/thu4_simple_aug_batch.jpg` cho thấy ảnh và box vẫn đúng vị trí, không bị lệch nhãn. Quyết định: thử thêm augmentation nâng cao `mosaic` để tăng mật độ vật nhỏ.
5. **`thu5_adv_mosaic` (từ `thu4_simple_aug`, bật thêm `mosaic=0.8`, 400 bước):** Giả thuyết là ghép 4 ảnh tạo thêm nhiều vật thể cỡ nhỏ/bị che ở biên. Kết quả: AP50 phục hồi lên **58.5** và `car` tăng vọt lên **71.2** (cao nhất tới thời điểm đó), nhưng `box_loss` cuối vẫn là `1.15` do chỉ có 17 epoch (400 bước). Quyết định: thử thêm nhánh augmentation nâng cao offline (đổi phong cách + dán vật thể) và tăng số bước train để giải quyết *underfitting*.
6. **`thu6_offline_fda_paste` (`real: 3`, `synth: 100` lọc ban ngày, `offline: {copies: 1, apply_to: "synth", style: "fda", paste_car: 3, paste_person: 2, brightness: 0.2, contrast: 0.2}`, `fliplr=0.5`, 800 bước):** Giả thuyết là chuyển phổ màu FDA từ `real_train` sang ảnh synth và dán thêm vật thể cỡ nhỏ sẽ giảm domain gap. Kết quả: AP50 thật đạt **58.5** (`car=65.9`, `person=51.1`). Khi soát `results/thu6_offline_fda_paste_augmented.jpg` (trái gốc, phải biến đổi), ta thấy FDA tạo ra các quầng sáng/loang màu khá mạnh ở nền trời và mặt đường, đồng thời một số xe dán (`paste_car`) bị đặt hơi sát thân xe buýt CARLA trông thiếu tự nhiên, làm hạn chế mức tăng AP50. Quyết định: ưu tiên hướng `mosaic` + tăng mạnh `iterations` và nâng độ phân giải `imgsz=640`.
7. **`thu7_mosaic_1200` (`real: 4` = 120 lượt, `synth: {count: 150, night: 0, fog: 0}`, `augment: {fliplr: 0.5, scale: 0.4, translate: 0.1, hsv_h: 0.015, hsv_s: 0.4, hsv_v: 0.3, mosaic: 0.8}`, `iterations=1200`, `imgsz=640`, `freeze=10`):** Giả thuyết là tăng lên 1200 bước (36 epoch) sẽ chấm dứt tình trạng *underfitting* của `thu5_adv_mosaic`, đồng thời `imgsz=640` giúp nhìn rõ xe/người nhỏ ở xa. Kết quả: AP50 thật đạt đỉnh **65.1** (`car=77.3`, `person=52.9`, Recall tăng lên **66.7%**). Soát `results/thu7_mosaic_1200_batch.jpg` thấy các khung ghép mosaic ở độ phân giải 640 rất rõ nét, box bám sát cả `car` và `person` không bị vỡ; đối chiếu `results/thu7_mosaic_1200_misses.jpg` với `synth_only_misses.jpg` thấy phần lớn xe/người bị bỏ sót trước đó ở `r020.jpg` đã được phát hiện đúng (khung xanh). Quyết định: thử kết hợp thêm FDA + copy-paste và giảm `freeze=5` để xem có cải thiện thêm không.
8. **`thu8_best_combo` (`real: 4`, `synth: 150` lọc ban ngày, thêm `offline: {copies: 1, apply_to: "synth", style: "fda", paste_car: 2, paste_person: 2}`, `mosaic=0.6`, `iterations=1200`, `imgsz=640`, `freeze=5`):** Giả thuyết là mở khóa thêm backbone (`freeze=5`) và kết hợp cả offline lẫn online sẽ tăng khả năng thích nghi miền. Kết quả: đạt **63.5** AP50 thật — dù `car` (`77.6`) và Precision (`81.1%`) cao nhất toàn bảng, nhưng `person` giảm nhẹ xuống `49.5` do tổng số ảnh tăng lên 420 khiến tỉ lệ ảnh synth/augmented áp đảo ảnh thật (300 vs 120) và số epoch giảm còn 23. Quyết định: thử lọc bỏ luôn cả ảnh mưa (`rain=0`) và tăng lên 1600 bước.
9. **`thu9_clear_1600` (`real: 5` = 150 lượt, `synth: {count: 112, night: 0, rain: 0, fog: 0}`, `mosaic=0.8`, `iterations=1600`, `imgsz=640`, `freeze=10`):** Giả thuyết là lọc sạch cả ảnh mưa (chỉ giữ đúng 112 ảnh ban ngày trời quang) và tăng `iterations=1600` sẽ tăng thêm độ chính xác. Kết quả: Recall đạt mức cao nhất toàn bộ thử nghiệm (**67.4%**) và Precision đạt **78.4%**, nhưng tổng AP50 thật chỉ đạt **59.0** (`person=45.0`). Nguyên nhân là khi bỏ hết ảnh mưa ban ngày (vốn mang ánh sáng âm u/bóng râm tương tự một số khung hình thật) và lặp `real=5` ở 1600 bước, model dễ *overfit* trên 14 mẫu `person` của `real_train`. Quyết định: thử dán trực tiếp thêm `person` lên nền ảnh thật (`apply_to: "real"`) và mở khóa toàn bộ backbone (`freeze=0`).
10. **`thu11_real_paste_unfreeze` (`real: 4`, `synth: 112` trời quang, `offline: {copies: 2, apply_to: "real", paste_person: 3, paste_car: 1}`, `mosaic=0.8`, `iterations=1600`, `imgsz=640`, `freeze=0`):** Giả thuyết là dán thêm vật thể `person` trực tiếp lên nền đường thật (không dùng FDA để tránh quầng màu) sẽ bổ sung đa dạng `person` trong đúng bối cảnh ánh sáng thật. Soát ảnh `results/thu11_real_paste_unfreeze_augmented.jpg` thấy các đối tượng `person` và `car` dán lên lề đường thật khá tự nhiên và đúng tỉ lệ phối cảnh. Kết quả: AP50 thật bật tăng mạnh **+5.2 điểm** so với `thu9_clear_1600` lên **64.2** (`car=75.6`, `person=52.9`, Precision **78.6%**), đứng thứ hai toàn bảng nhưng vẫn thấp hơn nhẹ so với `thu7_mosaic_1200` (`65.1`). Vì vậy chốt chọn `thu7_mosaic_1200` làm cấu hình cuối cùng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.0 | 61.7 | 28.4 | 55.8 | 70.6 | 81.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.2 | 52.1 | 28.4 | 35.7 | 83.6 | 100.0 |
| thu7_mosaic_1200 | 120+150+0 | 1200 | 640 | 10 | 65.1 | 77.3 | 52.9 | 66.7 | 74.1 | 99.9 |
| thu11_real_paste_unfreeze | 120+112+60 | 1600 | 640 | 0 | 64.2 | 75.6 | 52.9 | 62.8 | 78.6 | 100.0 |
| thu8_best_combo | 120+150+150 | 1200 | 640 | 5 | 63.5 | 77.6 | 49.5 | 66.7 | 81.1 | 99.9 |
| thu3_day_filter | 90+100+0 | 400 | 480 | 10 | 61.0 | 64.5 | 57.6 | 57.4 | 77.1 | 95.8 |
| thu9_clear_1600 | 150+112+0 | 1600 | 640 | 10 | 59.0 | 72.9 | 45.0 | 67.4 | 78.4 | 100.0 |
| thu5_adv_mosaic | 90+100+0 | 400 | 480 | 10 | 58.5 | 71.2 | 45.9 | 56.6 | 77.7 | 100.0 |
| thu6_offline_fda_paste | 90+100+100 | 800 | 480 | 10 | 58.5 | 65.9 | 51.1 | 60.5 | 69.6 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.4 | 67.1 | 45.8 | 56.6 | 68.2 | 100.0 |
| thu4_simple_aug | 90+100+0 | 400 | 480 | 10 | 52.5 | 68.2 | 36.8 | 60.5 | 72.9 | 100.0 |
| thu2_mix100 | 30+100+0 | 400 | 480 | 10 | 51.4 | 65.9 | 36.9 | 60.5 | 65.5 | 99.8 |

**Cấu hình được chọn:** `thu7_mosaic_1200` (120 lượt ảnh thật + 150 ảnh mô phỏng lọc ban ngày không sương mù `night=0, fog=0`, kết hợp augmentation online `fliplr=0.5, scale=0.4, translate=0.1, hsv_h=0.015, hsv_s=0.4, hsv_v=0.3, mosaic=0.8`, train `1200` bước ở `imgsz=640`, `freeze=10`). Cấu hình này đạt **65.1 AP50** trên 24 ảnh thật, cải thiện **+20.1 điểm AP50** so với baseline `real_only` (`45.0`), trong đó `car` tăng **+15.6** (`61.7 → 77.3`), `person` tăng **+24.5** (`28.4 → 52.9`) và Recall tăng từ `55.8%` lên `66.7%`.

**Giới hạn của bằng chứng:** Toàn bộ quá trình so sánh và chọn cấu hình được thực hiện lặp đi lặp lại trên cùng một tập `test_real` rất nhỏ (chỉ 24 ảnh với 105 `car` và 24 `person`). Do cỡ mẫu nhỏ — đặc biệt lớp `person` chỉ có 24 nhãn nên một vài dự đoán thay đổi cũng có thể làm AP50 dao động vài điểm — việc chọn mô hình tốt nhất trên chính tập này dễ dẫn tới *overfitting* vào tập so cấu hình (chọn trúng cấu hình hợp với 24 ảnh và seed `0` cụ thể). Vì vậy, chênh lệch `+20.1` điểm là tín hiệu tích cực nhưng cần được kiểm chứng độc lập trên tập ảnh chấm riêng chưa từng xuất hiện trong quá trình tinh chỉnh.
