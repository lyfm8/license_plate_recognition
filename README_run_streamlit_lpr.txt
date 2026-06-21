HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY DỰ ÁN TRÊN MÁY TÍNH MỚI
=================================================

Dự án này sử dụng Streamlit để tạo giao diện nhận diện biển số xe (Detection + OCR). 
Do các file model weight (dung lượng lớn) không được lưu trữ trên Github, bạn cần thực hiện theo các bước sau để máy tính mới có thể chạy được code.

BƯỚC 1: LẤY MÃ NGUỒN TỪ GITHUB
-------------------------------------------------
Mở terminal (hoặc Command Prompt) và clone code về máy:
    git clone https://github.com/lyfm8/license_plate_recognition.git
    cd license_plate_recognition

BƯỚC 2: CÀI ĐẶT MÔI TRƯỜNG PYTHON
-------------------------------------------------
Cần đảm bảo máy tính đã cài đặt Python (khuyên dùng Python 3.9 - 3.11).
Nên tạo một môi trường ảo (virtual environment) để tránh xung đột thư viện:

    # Khởi tạo môi trường ảo
    python -m venv .venv
    
    # Kích hoạt môi trường ảo (Windows)
    .venv\Scripts\activate
    
    # Cài đặt các thư viện yêu cầu
    pip install -r requirements_streamlit_lpr.txt

BƯỚC 3: TẢI VÀ ĐẶT MODEL WEIGHTS VÀO ĐÚNG VỊ TRÍ
-------------------------------------------------
Các file model nặng (có đuôi .pt, .pth, .safetensors, .ckpt) không có sẵn trong code tải về. Bạn cần:
1. Xin file nén chứa Models từ chủ dự án (thường được gửi qua Google Drive, OneDrive).
2. Tải về và giải nén.
3. Chép đè toàn bộ các thư mục vừa giải nén (bao gồm: dkhoa, duy, pkhoa, van) vào thẳng thư mục gốc của dự án này.

Cấu trúc thư mục sau khi chép xong PHẢI TRÔNG NHƯ SAU:
license_plate_recognition/
  |-- streamlit_lpr_app.py
  |-- models_extra.py
  |-- requirements_streamlit_lpr.txt
  |-- dkhoa/
  |     |-- best_model_faster_rcnn.pth
  |     |-- best_sar.pth
  |-- duy/
  |     |-- YOLOv8m-Detection.pt
  |     |-- parseq_best_original.ckpt
  |-- pkhoa/
  |     |-- ...
  |-- van/
        |-- ...

BƯỚC 4: CHẠY ỨNG DỤNG
-------------------------------------------------
Sau khi hoàn tất cài đặt thư viện và chuẩn bị file model, hãy chạy lệnh sau:

    streamlit run streamlit_lpr_app.py

Trình duyệt sẽ tự động mở lên giao diện sử dụng ứng dụng. Chúc bạn thành công!
