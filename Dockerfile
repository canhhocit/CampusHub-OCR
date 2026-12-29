# Sử dụng Python 3.11-slim ổn định và tối ưu dung lượng
FROM python:3.11-slim

# Thiết lập biến môi trường chuẩn
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OCR_ENVIRONMENT=production \
    PORT=7860 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Cài đặt các gói hệ thống cần thiết cho OpenCV và PaddlePaddle
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Tạo người dùng non-root (theo tiêu chuẩn bảo mật UID 1000 của Hugging Face Spaces)
RUN useradd -m -u 1000 user

USER user
WORKDIR $HOME/app

# Cài đặt Python dependencies
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# The runtime network is internal. Fetch all three Vietnamese OCR models
# during the build and verify that the packaged weights work offline.
RUN python -c "import cv2; from paddleocr import PaddleOCR; PaddleOCR(lang='vi', use_angle_cls=True, use_gpu=False, show_log=False)"
RUN --network=none python -c "import cv2, numpy as np; from paddleocr import PaddleOCR; PaddleOCR(lang='vi', use_angle_cls=True, use_gpu=False, show_log=False).ocr(np.full((128, 256, 3), 255, dtype=np.uint8), cls=True)"

# Sao chép toàn bộ mã nguồn
COPY --chown=user:user . .

# Đảm bảo toàn bộ 4 tệp mô hình ONNX luôn có sẵn và kiểm tra tính toàn vẹn trong image Docker
RUN mkdir -p models/face && \
    python download_models.py

# Khai báo cổng
EXPOSE 7860 8000 8001 10000

# Khởi chạy FastAPI qua Uvicorn (nhận cổng tự động từ Render hoặc 7860 mặc định)
CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
