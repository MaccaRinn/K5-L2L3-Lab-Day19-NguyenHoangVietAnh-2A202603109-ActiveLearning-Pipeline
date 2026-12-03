# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho mọi vòng; 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (R04, R05, R06 mỗi đoạn 10 ảnh), 82 box: car 68, truck 8, pedestrian 6.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`: chọn xoay vòng theo đoạn ghi, phủ cả 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 2 ảnh), hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: tập train đầu có nhiều bối cảnh (đường, ánh sáng, mật độ xe) thay vì dồn vào 4 đoạn dài R01/R03/R07/R08, và tránh các ảnh gần trùng nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài guideline. Ở d19_090 và d19_093 (vòng 1) có một box `car` chồng nhiều lên một box `truck`: tôi giữ cả hai vì đó là hai xe thật, xe con đứng trước xe tải. Ở d19_211 (vòng 2) tôi xóa một xe ở xa chỉ cao 13 px vì thấp hơn ngưỡng 16 px.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Ảnh train theo vòng (số box): round0 20 ảnh (car 18, truck 5, pedestrian 1); round1 +15 ảnh (car 54, truck 3, pedestrian 1); round2 +15 ảnh (car 31, truck 3, pedestrian 3).

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.507 | 0.673 | 0.805 | 0.733 | 0.786 | 0.440 | 0.296 |
| round0 | 20 | 0.486 | 0.703 | 0.634 | 0.667 | 0.810 | 0.369 | 0.278 |
| round1 | 35 | 0.529 | 0.744 | 0.817 | 0.779 | 0.864 | 0.343 | 0.381 |
| round2 | 50 | 0.502 | 0.747 | 0.793 | 0.769 | 0.846 | 0.421 | 0.240 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 53 / 1 / 0 / 4 / 2 | d19_093 (0,918): xe buýt lớn ở giữa ảnh (lớp bị bỏ, nhưng hình dạng giống `truck`) cùng nhiều xe nhỏ ở xa. d19_143 (0,907): dãy xe đỗ chồng lên nhau ở mép phải, xe ở xa rất nhỏ. d19_243 (0,850): nhiều xe nhỏ ở xa. Model mới train trên 20 ảnh nên chưa chắc chắn với xe nhỏ, xe bị che và vật giống xe. |
| round2 | 15 / 15 | 28 / 3 / 1 / 5 / 5 | d19_091 (0,743): ngược sáng, bóng cây đậm, xe ở xa tối và nhỏ. d19_191 (0,730): ở giữa có một xe khung hở lạ (không rõ là car hay truck), phía sau là xe buýt/xe tải nhỏ dưới bóng râm. d19_288 (0,715): xe ở xa và xe cắt ở mép ảnh. Điểm bất định cao nhất giảm từ 0,918 (vòng 1) xuống 0,743 (vòng 2), cho thấy model đã tự tin hơn. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh) có mAP50 0,502, gần bằng baseline 0,507 (−0,005). Car tăng từ 0,786 lên 0,846. Truck giảm nhẹ từ 0,440 xuống 0,421. Pedestrian giảm từ 0,296 xuống 0,240. Precision tăng từ 0,673 lên 0,747, recall giảm từ 0,805 xuống 0,793. Model tốt nhất là round1 (mAP50 0,529, car 0,864, pedestrian 0,381). Round0 kém baseline (0,486) vì recall rơi xuống 0,634: car bỏ sót 21 xe, pedestrian 0/6.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Car cải thiện nhiều nhất (+0,06 AP50 so với baseline; FN giảm từ 10 xuống 7) vì chiếm 103/119 box train. Pedestrian kém nhất (0,240, chỉ 1/6 TP) vì tập train chỉ có 5 box pedestrian và bộ test có 6 box, nên đúng hay sai một box cũng làm AP dao động mạnh (0,278 → 0,381 → 0,240). Truck cũng yếu (11 box train) và còn bị ảnh hưởng bởi nhãn test sai lớp (xem mục lỗi dưới đây).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Số liệu theo model round2, ngưỡng độ tin cậy 0,25.
  - **Bỏ sót:** d19_266, model sót cả 4 người (cao 39–46 px) đứng cạnh xe đang dỡ vali; chỉ phát hiện 1 người với độ tin cậy 0,47. Giả thuyết: người đứng sát nhau, lẫn với xe và hành lý, trong khi tập train gần như không có cảnh tương tự (5 box pedestrian). Ví dụ khác: d19_168 sót xe tải thùng bị SUV trắng che một phần.
  - **Nhận nhầm:** d19_253, model dự đoán 3 `pedestrian` (0,61–0,73) ở vạch qua đường mà nhãn test không có. Khi xem lại ảnh, ở đó có người thật cao khoảng 29–34 px, tức là tôi đã sót họ khi gán test, nên một phần FP ở đây là lỗi nhãn chứ không phải lỗi model. Tương tự, d19_024 có `car` 0,88 ở mép phải (x 407–480) là một xe thật mà nhãn test bỏ sót.
  - **Nhãn test sai lớp:** d19_037 và d19_220 có xe thể thao màu trắng và xe pickup có giá nóc được gán `truck`; theo guideline cả hai là `car`. d19_253 có một sedan gán `truck`. d19_084 có xe buýt gán `pedestrian` và một xe con gán `pedestrian`. Model dự đoán `car` trùng IoU 0,80–0,91 với các box này và bị tính vừa FN vừa FP. Tôi giữ nguyên bộ test đã chốt, nhưng AP50 truck và pedestrian thực tế bị đánh giá thấp hơn so với chất lượng model.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 chọn đều theo đoạn ghi để phủ nhiều bối cảnh. Ảnh model chọn đông xe hơn (round1 có trung bình 3,9 box/ảnh so với 1,2 box/ảnh ở round0), nhiều xe nhỏ ở xa, xe đỗ chồng nhau, ngược sáng và vật dễ nhầm (xe buýt, xe lạ). Nhờ đó số box car tăng nhanh và recall car tăng. Nhược điểm là active learning theo độ bất định ít chọn ảnh có truck hoặc người (round1 thêm 3 truck và 1 pedestrian), nên không sửa được điểm yếu của các lớp hiếm. Vòng 2 còn chọn 2 ảnh 0 box (d19_048, d19_061).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 82 box, trong đó 8 truck và 6 pedestrian, và đến từ ba đoạn ghi (R04–R06) không có trong pool. Một box đúng hoặc sai làm AP của lớp hiếm thay đổi hàng chục điểm phần trăm, nên chênh lệch mAP50 giữa các vòng (0,486–0,529) nhỏ hơn độ nhiễu của phép đo. Ngoài ra nhãn test có lỗi sai lớp và sót vật (mục 4), nên số liệu truck và pedestrian chỉ nên đọc như xu hướng. Mỗi vòng chỉ train một lần (một seed), nên không tách được ảnh hưởng của dữ liệu với dao động ngẫu nhiên khi train.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng sau round2 (đủ yêu cầu rubric). Model đã chọn sẵn 15 ảnh cho round3 (`selections/round3.txt`), vòng này là tùy chọn. Nếu có thêm hai giờ: (1) làm round3; (2) chủ động thêm ảnh có truck và pedestrian từ pool, vì chọn theo độ bất định ít lấy được các lớp hiếm; (3) rà lại guideline car/truck cho pickup và xe thể thao để gán nhất quán hơn ở bộ test mới; (4) train mỗi vòng với nhiều seed để ước lượng độ dao động của mAP50.
