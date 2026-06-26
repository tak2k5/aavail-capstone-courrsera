# ─────────────────────────────────────────────────────────
#  AAVAIL Revenue Prediction API  –  Dockerfile
#  IBM AI Enterprise Workflow Capstone
# ─────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL description="AAVAIL Revenue Prediction API"

# Không tạo file .pyc, xuất log ngay lập tức
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Cài đặt thư viện hệ thống
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc curl \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt thư viện Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Sao chép mã nguồn
COPY src/     ./src/
COPY tests/   ./tests/
COPY data/    ./data/
COPY run_app.py   .
COPY run_tests.py .

# Tạo file __init__.py để Python nhận ra package
RUN touch src/__init__.py tests/__init__.py

# Tạo thư mục cần thiết
RUN mkdir -p data/input data/trained_models data/logs data/test_logs

# Tạo dữ liệu mẫu khi build
RUN python -c "from src.ingest import _generate_sample_data; _generate_sample_data()" || true

# Mở cổng 80
EXPOSE 80

# Kiểm tra API còn sống không
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:80/ || exit 1

# Lệnh khởi động (gunicorn cho production)
CMD ["gunicorn", "--bind", "0.0.0.0:80", "--workers", "2", \
     "--timeout", "120", "src.app:app"]
