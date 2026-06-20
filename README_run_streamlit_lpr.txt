HƯỚNG DẪN CHẠY DEMO STREAMLIT NHẬN DIỆN BIỂN SỐ

1) Đặt các file cùng một thư mục:
   - streamlit_lpr_app.py
   - model_best.pth.tar
   - abinet_ocr_best_clean.pth
   - requirements_streamlit_lpr.txt

2) Cài thư viện:
   pip install -r requirements_streamlit_lpr.txt

   Nếu môi trường bạn đã train ABINet/MMOCR trên Kaggle thì thường đã có:
   mmocr==1.0.1, mmengine==0.10.7, mmcv==2.1.0, mmdet==3.3.0.

3) Chạy app:
   streamlit run streamlit_lpr_app.py

4) Upload ảnh xe trên giao diện.

Pipeline trong app:
Ảnh gốc -> XLAS trước detect -> EfficientDet-D0 -> crop biển số -> XLAS crop -> resize 128x32 -> ABINet/MMOCR -> text biển số.

Nếu app báo không thấy checkpoint:
- Sửa đường dẫn ở sidebar, hoặc
- Đặt model_best.pth.tar và abinet_ocr_best_clean.pth cùng thư mục với streamlit_lpr_app.py.

Nếu detect không ra bbox:
- Thử giảm ngưỡng confidence detect xuống 0.20 hoặc 0.15.

Nếu OCR sai nhiều:
- Thử đổi resize crop cho OCR giữa direct_resize_128x32 và letterbox_pad_128x32.
