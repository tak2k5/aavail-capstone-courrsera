"""
log.py  –  Ghi log cho hệ thống AAVAIL (dự đoán, huấn luyện, lỗi)
===================================================================
Tính năng quan trọng:
  - Ghi log dự đoán → data/logs/predict-log.csv
  - Ghi log huấn luyện → data/logs/train-log.csv
  - Ghi log lỗi → data/logs/error-log.json
  - Tham số test=True → ghi vào data/TEST_LOGS/ (KHÔNG đụng production)

Cách chạy thử:
  python src/log.py
"""

import os
import csv
import json
import logging
from datetime import datetime

# Thư mục log sản xuất (production)
LOG_DIR      = os.path.join(os.path.dirname(__file__), "..", "data", "logs")
# Thư mục log dùng khi chạy unit test  (hoàn toàn tách biệt)
TEST_LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "test_logs")

os.makedirs(LOG_DIR,      exist_ok=True)
os.makedirs(TEST_LOG_DIR, exist_ok=True)

PREDICT_FILE = "predict-log.csv"
TRAIN_FILE   = "train-log.csv"
ERROR_FILE   = "error-log.json"


# ════════════════════════════════════════════════════════
#  Logger tiêu chuẩn
# ════════════════════════════════════════════════════════

def get_logger(name="aavail", log_to_file=True):
    """Tạo logger in ra console (và tùy chọn ra file)."""
    logger = logging.getLogger(name)
    if logger.handlers:          # tránh thêm handler trùng
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_to_file:
        fh = logging.FileHandler(os.path.join(LOG_DIR, f"{name}.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ════════════════════════════════════════════════════════
#  Ghi log dự đoán
# ════════════════════════════════════════════════════════

def log_prediction(country, date, duration, model_name,
                   predicted_revenue, response_time_ms, test=False):
    """
    Ghi một lần dự đoán vào CSV.

    test=True  → ghi vào TEST_LOG_DIR (dùng trong unit test)
    test=False → ghi vào LOG_DIR      (production)
    """
    folder = TEST_LOG_DIR if test else LOG_DIR
    path   = os.path.join(folder, PREDICT_FILE)
    row = {
        "timestamp":          datetime.now().isoformat(),
        "country":            country,
        "date":               date,
        "duration":           duration,
        "model":              model_name,
        "predicted_revenue":  round(predicted_revenue, 2),
        "response_time_ms":   round(response_time_ms, 2),
    }
    _append_csv(path, row)
    return row


def read_predict_log(test=False):
    """Đọc file log dự đoán, trả về DataFrame."""
    import pandas as pd
    folder = TEST_LOG_DIR if test else LOG_DIR
    path   = os.path.join(folder, PREDICT_FILE)
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


# ════════════════════════════════════════════════════════
#  Ghi log huấn luyện
# ════════════════════════════════════════════════════════

def log_training(country, model_name, mae, rmse, mape, train_time_s, test=False):
    """Ghi một lần huấn luyện vào CSV."""
    folder = TEST_LOG_DIR if test else LOG_DIR
    path   = os.path.join(folder, TRAIN_FILE)
    row = {
        "timestamp":     datetime.now().isoformat(),
        "country":       country,
        "model":         model_name,
        "mae":           mae,
        "rmse":          rmse,
        "mape":          mape,
        "train_time_s":  round(train_time_s, 3),
    }
    _append_csv(path, row)
    return row


def read_train_log(test=False):
    """Đọc file log huấn luyện, trả về DataFrame."""
    import pandas as pd
    folder = TEST_LOG_DIR if test else LOG_DIR
    path   = os.path.join(folder, TRAIN_FILE)
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


# ════════════════════════════════════════════════════════
#  Ghi log lỗi
# ════════════════════════════════════════════════════════

def log_error(endpoint, message, test=False):
    """Ghi lỗi vào JSON (tích lũy, không ghi đè)."""
    folder = TEST_LOG_DIR if test else LOG_DIR
    path   = os.path.join(folder, ERROR_FILE)
    entry  = {"timestamp": datetime.now().isoformat(),
               "endpoint": endpoint, "error": str(message)}
    # Đọc danh sách cũ rồi thêm vào
    entries = []
    if os.path.exists(path):
        try:
            with open(path) as f:
                entries = json.load(f)
        except json.JSONDecodeError:
            entries = []
    entries.append(entry)
    with open(path, "w") as f:
        json.dump(entries, f, indent=2)
    return entry


# ════════════════════════════════════════════════════════
#  Hàm nội bộ
# ════════════════════════════════════════════════════════

def _append_csv(path, row):
    """Thêm một hàng vào CSV; tự tạo header nếu file chưa tồn tại."""
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ── Chạy thử trực tiếp ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Kiểm tra log.py (dùng test_logs, không ảnh hưởng production) ===")
    log_prediction("all",       "2019-01-01", 30, "ARIMA", 12345.0, 88.5,  test=True)
    log_prediction("Australia", "2019-01-01",  7, "SARIMA", 1500.0, 42.1,  test=True)
    log_training("all", "ARIMA", 500.0, 720.0, 7.2, 4.5,  test=True)
    log_error("/predict", "Test lỗi giả lập",  test=True)
    print("✓ Đã ghi vào data/test_logs/")

    df = read_predict_log(test=True)
    print(f"\nPredict log ({len(df)} dòng):")
    print(df.to_string())
