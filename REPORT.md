# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số tiền huấn luyện trên COCO, giữ nguyên cho `baseline` và tất cả các vòng `round0`, `round1`, `round2` cùng cấu hình `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test (lấy từ 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng cộng 97 box gồm `car`: 78 box, `truck`: 7 box, `pedestrian`: 12 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `python tools/al.py init --seed 42` để chọn ngẫu nhiên có phân tầng đều trên cả 7 đoạn ghi trong `pool` (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo khoảng cách giữa hai ảnh cùng đoạn ghi ít nhất 3 giây. Lý do là giúp tập huấn luyện khởi đầu bao phủ đa dạng bối cảnh đường phố, điều kiện ánh sáng và mật độ giao thông thay vì tập trung vào một đoạn video duy nhất, giảm hiện tượng học trùng khung hình. Tập vòng 0 sau khi gán gồm 35 `car`, 8 `truck` và 5 `pedestrian`.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt chẽ [docs/GUIDELINE.md](docs/GUIDELINE.md) trên cả bộ test và 3 vòng train (ngưỡng chiều cao ≥ 16 px, bỏ rơ-moóc, bỏ nắp capo xe ghi hình và bóng phản chiếu). Với các trường hợp biên: (1) xe bán tải (pickup) có khung giá chở đồ như ở `d19_037.jpg` được gán nhất quán là `car` (không tính phần rơ-moóc kéo phía sau); (2) các xe ở rất xa sát ngưỡng 16 px dưới tán cây tối như ở `d19_123.jpg` chỉ gán khi vẫn nhận rõ hình khối xe và đạt đủ ≥ 16 px; (3) khi dãy xe đỗ chồng nhau phía xa, chỉ tách box cho từng xe phân biệt rõ và đạt ngưỡng chiều cao.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` sau khi chạy `python tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.525 | 0.735 | 0.742 | 0.738 | 0.831 | 0.216 | 0.528 |
| round0 | 20 | 0.478 | 0.761 | 0.691 | 0.724 | 0.863 | 0.141 | 0.431 |
| round1 | 35 | 0.480 | 0.758 | 0.742 | 0.750 | 0.871 | 0.155 | 0.415 |
| round2 | 50 | 0.472 | 0.730 | 0.753 | 0.741 | 0.883 | 0.126 | 0.406 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 41 / 9 / 1 / 14 / 15 | `d19_117.jpg` (`uncertainty = 0.9526`, đoạn `R08`): giao lộ có nhiều xe kích thước nhỏ ở xa; model gán chồng cả `car` lẫn `truck` lên cùng một xe SUV ở giữa đường, đồng thời bỏ sót một xe con và một người đi bộ gần cột đèn. |
| round2 | 15 / 15 | 28 / 12 / 0 / 7 / 8 | `d19_207.jpg` (`uncertainty = 0.8609`, đoạn `R03`): khung cảnh chiều ngược sáng, bóng cây đổ dài, có xe bị cắt sát mép trái ảnh và dãy xe đỗ bên phải bị cột đèn/tán cây che một phần, khiến model vẽ thừa box ở lề đường và bỏ sót xe đỗ bên cạnh. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Về tổng thể, `mAP50` giảm từ `0.525` (`baseline`) xuống `0.478` (`round0`), nhích lên `0.480` (`round1`) rồi `0.472` (`round2`), nhưng **Recall** tổng thể tăng đều qua các vòng (`0.691` → `0.742` → `0.753`, vượt `baseline` `0.742`) và **F1** ở `round1` (`0.750`) và `round2` (`0.741`) đều cao hơn `baseline` (`0.738`).
  - Xét theo từng lớp, **AP50 `car`** cải thiện rõ rệt và liên tục qua mọi vòng: `0.831` (`baseline`) → `0.863` (`round0`) → `0.871` (`round1`) → `0.883` (`round2`, tăng `+0.052`, TP tăng từ `63/78` lên `67/78`).
  - Ngược lại, **AP50 `truck`** giảm từ `0.216` (`baseline`) xuống `0.126` (`round2`, chỉ đạt `TP = 2/7`, `FP = 10`, `FN = 5`) và **AP50 `pedestrian`** giảm từ `0.528` (`baseline`) xuống `0.406` (`round2`, `TP = 4/12`, `FP = 2`, `FN = 8`). Vì `mAP50` tính trung bình đều cho cả 3 lớp nên sự sụt giảm ở hai lớp thiểu số (`truck` và `pedestrian`) kéo `mAP50` chung đi xuống dù lớp chiếm đa số (`car`) cải thiện mạnh.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `car` (`+0.052` AP50 so với `baseline`). Nguyên nhân là `car` chiếm tỷ trọng áp đảo trong dữ liệu huấn luyện (tổng 130 box qua 3 vòng: 35 ở `round0`, 56 ở `round1`, 39 ở `round2`), đủ để đầu phát hiện (`freeze=23`) thích nghi tốt với góc camera hành trình và quy ước ngưỡng 16 px của lab.
  - **Kém nhất:** `truck` (`AP50 = 0.126` ở `round2`, giảm `-0.090` so với `baseline`, Precision chỉ `0.167`). Nguyên nhân chính là: (1) mất cân bằng lớp nghiêm trọng — toàn bộ 50 ảnh train chỉ có 19 box `truck` (8 + 6 + 5) và 11 box `pedestrian` (5 + 3 + 3), nên khi fine-tune 50 epoch từ trọng số COCO với `freeze=23`, đầu phân loại bị quên đặc trưng COCO ở hai lớp ít mẫu; (2) xung đột định nghĩa giữa COCO và [docs/GUIDELINE.md](docs/GUIDELINE.md) ở nhóm xe bán tải (pickup) và xe van (COCO thường gán pickup là `truck`, trong khi lab quy ước pickup là `car`), làm phát sinh nhiều FP `truck` trên các xe `car` cỡ lớn.
- **Lỗi theo ID ảnh (trên kết quả `round2`, ngưỡng `conf ≥ 0.25`):**
  - **Ví dụ bỏ sót (FN) — `d19_123.jpg` (`R04`):** Trong ảnh test có một xe con màu tối đỗ bên lề phải ở xa (tọa độ `(228, 154, 251, 170)`, chiều cao đúng `16 px`), model `round2` bỏ sót hoàn toàn (không sinh dự đoán khớp nào trong `test_predictions.csv`). *Giả thuyết:* xe có kích thước nhỏ sát ngưỡng 16 px, độ tương phản thấp do nằm trong bóng râm dưới tán cây, nên đặc trưng của xe bị hòa vào nền tối ở độ phân giải đầu vào.
  - **Ví dụ nhận nhầm (FP) — `d19_037.jpg` (`R06`):** Model dự đoán chiếc pickup trắng có khung giá chở đồ ở giữa ảnh thành `truck` với `conf = 0.54` (tọa độ `(158, 125, 410, 209)`, `IoU = 0.88` với ground truth `car` tại `(157, 118, 406, 212)`). *Giả thuyết:* theo quy ước COCO gốc, xe bán tải cỡ lớn thường được phân loại là `truck`; do tập train có rất ít mẫu pickup và `truck`, đồng thời backbone bị đóng băng (`freeze=23`), model chưa học đủ ranh giới giữa pickup (`car`) và xe tải (`truck`) theo guideline của lab.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở `round0`, 20 ảnh được chọn trải đều trên cả 7 đoạn ghi nên có nhiều khung cảnh thoáng, ít vật thể (trung bình `2.4` box/ảnh).
  - Sang `round1` và `round2`, cơ chế chọn theo độ bất định (`1 − |2c − 1|`) tập trung mạnh vào các đoạn đường đông và phức tạp hơn như `R07`, `R08`, `R03` (mật độ cao hơn hẳn: `4.3` box/ảnh ở `round1` và `3.1` box/ảnh ở `round2`), nhiều tình huống khó như xe xa nhỏ, bị che khuất bởi cột đèn/tán cây, xe cắt mép ảnh, ngược sáng và các xe dễ nhầm giữa `car` và `truck`. Qua thống kê `edits.json`, số box phải thêm/xóa giảm rõ rệt từ `round1` (thêm 14, xóa 15) xuống `round2` (thêm 7, xóa 8), cho thấy chất lượng pre-label cho các tình huống quen thuộc đã tốt lên đáng kể.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - Kích thước mẫu rất nhỏ, đặc biệt ở hai lớp thiểu số (`truck` chỉ có 7 ground truth box, `pedestrian` chỉ có 12 box). Chỉ cần model dự đoán đúng hoặc sai thêm 1–2 box ở hai lớp này cũng làm `AP50` dao động `0.10–0.15` và kéo `mAP50` thay đổi mạnh, nên khó kết luận chắc chắn về sự chênh lệch nhỏ giữa các vòng.
  - Cả 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`) đều quay ban ngày trong điều kiện thời tiết khô ráo; vì vậy kết quả chưa phản ánh khả năng tổng quát hóa sang ban đêm, trời mưa, đường cao tốc hay các khu vực đông người đi bộ khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2** (tổng cộng 50 ảnh train) vì đã hoàn thành đủ các vòng yêu cầu của bài lab, `AP50 car` đã tăng ổn định lên `0.883`, và số liệu cho thấy việc chỉ tăng thêm 15 ảnh bất định nói chung với `freeze=23` chưa khắc phục được tình trạng thiếu mẫu `truck` và `pedestrian`.
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp `round3` và ưu tiên bổ sung có chọn lọc các ảnh trong `pool` có chứa `truck`, `pedestrian` và xe `pickup` để cân bằng phân bố lớp; (2) rà soát lại độ nhất quán nhãn `car`/`truck` trên toàn bộ tập train đã gán; (3) thử nghiệm riêng (tách biệt khỏi bảng so sánh chính) việc giảm `freeze` hoặc tăng tỷ lệ lấy mẫu cho lớp thiểu số để giảm hiện tượng quên đặc trưng COCO ở `truck` và `pedestrian`.
