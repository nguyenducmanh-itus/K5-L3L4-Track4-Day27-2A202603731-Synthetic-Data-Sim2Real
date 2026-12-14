# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603731
- **Họ và tên:** Nguyen Duc Manh
- **Lớp (L3/L4):** L4

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall night_rain sẽ cao hơn giả tạo vì các khung cùng cảnh rất giống nhau có thể rơi cả vào train và validation, gây rò rỉ scene. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall night_rain có thể tăng nhưng precision và F1 có nguy cơ giảm vì nhãn ảo giác; dữ liệu nhiễu cũng có thể làm giảm hiệu năng day_clear. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Các bản sao tương quan không tương đương mẫu độc lập; ESS sẽ thấp hơn nhiều so với 360. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Targeted DR khớp thống kê log đêm mưa (kể cả dropout) có khả năng tốt hơn wide DR vì nhiễu rộng làm sai lệch đặc trưng. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | day_clear F1 và Recall (cùng precision) trên validation thật sẽ cảnh báo quên nhóm cũ; cần theo dõi cả nhóm bảo vệ, không chỉ night_rain Recall. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0,9556**, đêm mưa `night_rain` = **0,5500**, `macro_recall` = **0,8597**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0,7273**, độ thổi phồng `optimism_gap` = **+0,1773** (17,73 điểm phần trăm).
- Bản chia sai để 432/432 khung validation (216 cảnh) trùng scene với train; các khung tương quan trong cùng cảnh khiến Recall night_rain tăng giả từ 0,550 lên 0,727. Điểm tổng honest Recall 0,879 cũng cao hơn nhiều Recall night_rain vì các lát cắt dễ và đông mẫu chi phối chỉ số micro; macro Recall 0,860 và biểu đồ theo lát cắt làm lộ rõ ca hiếm.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** | Bộ lọc nhãn giữ 425 (66,4%); loại 215 mẫu. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | **215**: thiếu 71, lệch hộp 71, ghost 73 | Precision mẫu sạch trong audit = **1,00**; dirty rejection recall = **1,00** (36 mẫu audit được giữ). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | **129**: rò rỉ 25, gần trùng 104; còn 296 | Phễu còn 140 mẫu sau chọn ngân sách thông tin. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215,27** | So với 852 lượt danh nghĩa, ESS chỉ bằng khoảng 25,3%; các bản sao không mang thông tin độc lập tương đương. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0,2152**, khoảng cách chuẩn L2 `mean_l2_gap` = **10,0759**.
- `real_only`: Recall đêm mưa **0,550**, day_clear **0,956**; `raw_sim`: **0,417 / 0,494**; `wide_dr`: **0,717 / 0,961**; `targeted_dr`: **0,967 / 0,961** (NR / DC). Sim thô làm lệch mạnh thang đo; wide DR cải thiện nhưng nhiễu rộng vẫn chưa mô phỏng đúng gap. Targeted DR khớp mean/std từng kênh và dropout log thật, tăng Recall đêm mưa mà giữ day_clear gần baseline.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,30**; `α=0,65` và `0,85` bị loại do F1 day_clear giảm quá ngưỡng 4 điểm %. `α=0,45` còn hợp lệ nhưng không cải thiện Recall night_rain hơn `α=0,30`.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,55** (FPR ban ngày = **0,0389**), sai số hiệu chuẩn `ECE` = **0,03763**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0,550**, F1 ban ngày = **0,9690**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0,433**, F1 ban ngày = **0,8081**.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0,9667** (Recall; F1 = **0,9831**), F1 ban ngày = **0,9582**.
- Đường `corrupted_synth_test_recall` tăng đến khoảng 0,975 ở α cao vì metric bị lẫn ảnh sinh và phản ánh miền/nhãn tổng hợp mà mô hình vừa được tối ưu. Nó không đo hiệu năng trên cảnh thật độc lập, đồng thời α cao làm day_clear F1 suy giảm rõ (tại α=0,85 còn 0,844). Chọn α theo đường này có thể nhầm cải thiện trên dữ liệu tổng hợp với độ an toàn thực địa.
- `B1` trong `optimism_gap` đảo dấu nên báo độ lạc quan thành âm; `B2` trong `box_area` cho hộp đảo tọa độ diện tích dương, làm IoU sai; `B3` trong `channel_mean_std` gộp các chiều thành thống kê toàn cục, phá hiệu chỉnh từng kênh; `B4` trong ECE lấy trung bình đều các bin, khiến bin thưa có trọng lượng quá lớn. Đã sửa và cả bốn mục đạt kiểm tra public.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Dự đoán 1 đúng: chia theo frame làm Recall đêm mưa cao giả **0,1773**. Dự đoán 2 đúng: trộn raw α=0,30 làm Recall NR còn **0,433** và day_clear F1 còn **0,808**. Dự đoán 3 đúng về hướng: ESS **215,27** thấp xa 852 lượt danh nghĩa (dù số oversample thực tế theo pipeline là 852 lượt). Dự đoán 4 đúng: targeted DR đạt NR Recall **0,967**, vượt wide DR **0,717** và raw sim **0,417**. Dự đoán 5 đúng: day_clear F1 là chỉ số bảo vệ quan trọng; ở α=0,85 giảm còn **0,844** so với baseline **0,969**.
- Ở Buổi 13, chạy candidate qua phát lại nhật ký và kiểm thử vòng kín trên các cảnh đêm mưa thật chưa dùng khi chọn α/ngưỡng; kiểm tra false positive, độ trễ và các tình huống dropout theo từng scene. Chỉ mở cổng phát hành nếu Recall night_rain cải thiện đồng thời day_clear F1/FPR và các giới hạn vận hành vẫn đạt.
