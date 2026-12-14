# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng: trợ lý OpenAI Codex.
- Mục đích sử dụng: hỗ trợ triển khai và rà soát các hàm NumPy CP1–CP5, đọc yêu cầu lab, diễn giải kết quả thực nghiệm và soạn dự thảo báo cáo. Tôi đã chạy bộ đánh giá công khai để tự kiểm chứng các hàm và xem số liệu được sinh từ MSHV của mình.

## 2. Kiểm chứng độc lập

- Chạy `python evaluate.py`: các kiểm tra CP1–CP5 và B1–B4 đạt trên fixture công khai (điểm preview 68,95/70; thử thách mở 13,9/15). Chạy `python run.py all` trên gói dữ liệu MSHV 2A202603731: CP1–CP5 đều `ok`; số liệu trong báo cáo lấy từ JSON do pipeline tạo. Tôi cũng đối chiếu `optimism_gap = 0,727273 - 0,55 = 0,177273` và xác nhận ESS oversample 15× là 215,27, thấp hơn 852 lượt danh nghĩa.
