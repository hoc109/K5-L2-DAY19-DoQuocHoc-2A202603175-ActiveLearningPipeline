# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng cho baseline và làm điểm khởi tạo chung cho mỗi vòng. Chạy `tools/train.py` trên RTX 4050 ở máy local với Python 3.14.7, PyTorch 2.14.1+cu130 và Ultralytics 8.4.215. Giữ cấu hình của đề ở cả ba vòng, gồm 50 epoch, `imgsz=640` và `freeze=23`.
- **Bộ test** 30 ảnh từ R04, R05 và R06, có 100 box gồm 86 `car`, 7 `truck` và 7 `pedestrian`. Test được gán trực tiếp trên ảnh và chốt trước khi chạy baseline. Cả bốn phép đo dùng cùng nhãn test và mã SHA-256.
- **Chọn 20 ảnh vòng 0** Dùng `al.py init --seed 42` để lấy ảnh từ cả bảy đoạn ghi trong pool, với khoảng cách tối thiểu ba giây trong cùng đoạn. Thay `d19_047.jpg` (R07, 40,00 s) bằng `d19_286.jpg` (R07, 28,25 s) vì ảnh 047 lặp cảnh chờ đèn với ảnh 007. Ảnh 286 bổ sung một người đi bộ và một pickup đỗ trong bóng râm. Vòng 0 có 35 box `car`, 3 `truck` và 7 `pedestrian`.
- **Quy ước khi gán nhãn** Dùng lưới pixel trên ảnh 480 × 300 để ước lượng bốn cạnh theo phần vật nhìn thấy. Áp dụng ngưỡng cao 16 px và các lớp theo guideline. Ví dụ, ở `d19_037.jpg`, box `car` bao phần pickup nguyên bản và dừng trước rơ-moóc. Ở `d19_007.jpg`, rơ-moóc có khung lưới che gần hết xe kéo nên bỏ cả cụm khi không nhận ra phần xe kéo.

## 2. Kết quả từng phase

AP50 đo chất lượng phát hiện theo từng lớp ở IoU 0,50. mAP50 lấy trung bình trên ba lớp có nhãn test. Precision, recall và F1 trong bảng dùng các dự đoán có confidence từ 0,25. AP50 còn tính các dự đoán dưới ngưỡng này.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.735 | 0.796 | 0.780 | 0.788 | 0.802 | 0.465 | 0.937 |
| round0 | 20 | 0.758 | 0.871 | 0.810 | 0.839 | 0.874 | 0.629 | 0.772 |
| round1 | 35 | 0.812 | 0.847 | 0.830 | 0.838 | 0.890 | 0.714 | 0.831 |
| round2 | 50 | 0.819 | 0.778 | 0.840 | 0.808 | 0.884 | 0.733 | 0.840 |

## 3. Từng vòng active learning

Thống kê lấy từ `labels/round1.edits.json` và `labels/round2.edits.json`. Mẫu số là số ảnh trong danh sách do model chọn.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 1 / 0 / 9 / 10 | `d19_086.jpg`, điểm 0,9328. Nhiều xe nhỏ đỗ sát nhau bên trái ảnh. Xe sáng cạnh xe đỏ có thể khó tách vì mép chồng nhau và ánh nắng chiếu xiên. |
| round2 | 15 / 15 | 40 / 0 / 0 / 7 / 4 | `d19_173.jpg`, điểm 0,6195. Model gợi ý cả `truck` và `car` trên cùng một xe thùng trắng nhìn ngang trong vùng ngược sáng. Sau khi rà, giữ box `truck` và xóa box `car` trùng. |

Hai ảnh `d19_057.jpg` và `d19_061.jpg` của vòng 2 có điểm 0,5000 và 0 box ở ngưỡng chấm bất định. Sau khi xem toàn ảnh, cả hai được duyệt với 0 box hợp lệ.

## 4. Phân tích

- **So với baseline COCO**, mAP50 tăng từ 0,735 lên 0,819. `truck` cải thiện nhiều nhất, từ 0,465 lên 0,733, có thể do nhãn train bổ sung các kiểu xe giao hàng và xe chuyên dụng theo định nghĩa của lab. `car` tăng từ 0,802 lên 0,884. `pedestrian` giảm từ 0,937 còn 0,840, dù đã phục hồi từ 0,772 ở vòng 0. Đây là lớp suy giảm nhiều nhất so với baseline. Các nhãn người đi bộ ít hơn nhãn xe và những người đứng gần nhau hoặc bị che ở `d19_266.jpg` vẫn dễ bị bỏ sót. `truck` có AP50 cuối thấp nhất (0,733).
- **Thay đổi từ vòng 1 sang vòng 2.** mAP50 tăng nhẹ từ 0,812 lên 0,819 và recall tăng từ 0,830 lên 0,840. Ở ngưỡng confidence 0,25, precision giảm từ 0,847 còn 0,778 và F1 giảm từ 0,838 còn 0,808. Với mục tiêu giảm báo động sai ở ngưỡng này, vòng 2 có sự đánh đổi dù mAP50 cao hơn.
- **Bỏ sót ở `d19_123.jpg`.** Vòng 2 thiếu box cho chiếc xe tối màu ở lề phải, gần tọa độ `(228,153)–(252,172)`, trong `test_predictions.csv`. Xe cao khoảng 19 px và có nền bóng râm phía sau. Kích thước nhỏ và độ tương phản thấp là hai giả thuyết cho dự đoán bị bỏ sót ở ngưỡng 0,25.
- **Nhận nhầm ở `d19_037.jpg`.** Vòng 2 dự đoán `truck` với confidence 0,5726 trên pickup trắng mà nhãn test ghi là `car` theo guideline. Góc nhìn ngang làm thùng xe và phần nối rơ-moóc nổi rõ, có thể khiến model nghiêng sang lớp xe chở hàng.
- **Ảnh được chọn.** Vòng 0 rải 20 ảnh qua bảy đoạn ghi. Vòng 1 chọn 6/15 ảnh từ R07, còn vòng 2 chọn 5/15 ảnh từ R08. Model tập trung vào cảnh cụ thể như xe xếp sát nhau, xe nhìn trong vùng ngược sáng và vật ở mép khung. Hai vòng đã tìm ra nhãn còn thiếu và box thừa, đồng thời cho thấy cách chọn theo độ bất định có thể dồn ngân sách vào một số đoạn ghi.

## 5. Giới hạn

- Bộ test gồm 30 ảnh từ ba đoạn ghi. Cảnh và vật thể có thể lặp trong cùng đoạn. Với chỉ 7 nhãn test cho mỗi lớp `truck` và `pedestrian`, một vài trường hợp che khuất hoặc phân loại chưa nhất quán có thể làm AP50 thay đổi rõ rệt. Tọa độ nhãn được ước lượng trực quan, nhất là các vật gần ngưỡng 16 px.
- Các vòng huấn luyện dùng cùng tập test, trọng số khởi tạo và cấu hình. Để đo riêng tác dụng của cách chọn theo độ bất định, cần thêm một lần chạy đối chứng chọn ảnh ngẫu nhiên với cùng ngân sách gán nhãn. Kết quả hiện tại mô tả thay đổi trên bộ test này khi tăng dần tập train.
- Dừng ở vòng 2 theo phạm vi bắt buộc của bài. Danh sách và nhãn gợi ý vòng 3 được lưu cùng kết quả vòng 2. Nếu có thêm hai giờ, ưu tiên chạy đối chứng ngẫu nhiên cho cùng số ảnh và dành một tập đánh giá độc lập theo đoạn ghi, có thêm ví dụ xe tải và người đi bộ.
