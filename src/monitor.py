"""
monitor.py  –  Theo dõi hiệu suất mô hình trên môi trường production
======================================================================
Phương pháp: Wasserstein Distance (khoảng cách giữa hai phân phối)
  - So sánh phân phối dự đoán gần đây với phân phối lịch sử
  - Khoảng cách lớn = mô hình có thể bị trôi dạt (drift)

Cách chạy thử:
  python src/monitor.py
"""

import os
import json
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import wasserstein_distance


def compute_wasserstein(dist_old, dist_new):
    """
    Tính Wasserstein Distance giữa hai phân phối.
    Càng gần 0 → hai phân phối càng giống nhau → mô hình ổn định.
    """
    return float(wasserstein_distance(
        np.array(dist_old, dtype=float),
        np.array(dist_new, dtype=float)
    ))


def check_drift(country="all", recent_days=30, baseline_days=90, threshold=0.15):
    """
    Kiểm tra xem mô hình có bị drift không.

    Quy trình:
      1. Đọc log dự đoán từ file CSV
      2. Lấy 'baseline_days' ngày cũ làm tham chiếu
      3. Lấy 'recent_days' ngày gần nhất
      4. Tính Wasserstein Distance giữa hai nhóm
      5. Nếu distance > threshold → cảnh báo drift

    Trả về dict với kết quả phân tích.
    """
    from src.log import read_predict_log
    import pandas as pd

    df = read_predict_log(test=False)

    # Chưa có dữ liệu log
    if df.empty:
        return {"status": "no_data",
                "message": "Chưa có log dự đoán để theo dõi.",
                "timestamp": datetime.now().isoformat()}

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Lọc theo quốc gia
    if country != "all":
        df = df[df["country"] == country]

    if df.empty:
        return {"status": "no_data",
                "message": f"Không có log cho quốc gia: {country}",
                "timestamp": datetime.now().isoformat()}

    # Tách thành hai nhóm
    now = df["timestamp"].max()
    recent_mask   = df["timestamp"] >= (now - timedelta(days=recent_days))
    baseline_mask = (df["timestamp"] >= (now - timedelta(days=recent_days + baseline_days))) & \
                    (df["timestamp"] <  (now - timedelta(days=recent_days)))

    recent_vals   = df[recent_mask]["predicted_revenue"].values
    baseline_vals = df[baseline_mask]["predicted_revenue"].values

    # Không đủ dữ liệu để so sánh
    if len(recent_vals) < 2 or len(baseline_vals) < 2:
        return {"status": "insufficient_data",
                "recent_count":   int(len(recent_vals)),
                "baseline_count": int(len(baseline_vals)),
                "timestamp": datetime.now().isoformat()}

    # Tính khoảng cách
    wd = compute_wasserstein(baseline_vals, recent_vals)
    baseline_mean = float(np.mean(baseline_vals))
    normalized_wd = wd / (baseline_mean + 1e-8)
    is_drift = normalized_wd > threshold

    return {
        "status":               "drift_detected" if is_drift else "stable",
        "country":              country,
        "drift_detected":       is_drift,
        "wasserstein_distance": round(wd, 4),
        "normalized_distance":  round(normalized_wd, 4),
        "threshold":            threshold,
        "baseline_mean":        round(baseline_mean, 2),
        "recent_mean":          round(float(np.mean(recent_vals)), 2),
        "timestamp":            datetime.now().isoformat(),
    }


def performance_summary(test=False):
    """Tóm tắt nhanh tình trạng log dự đoán và huấn luyện."""
    from src.log import read_predict_log, read_train_log

    pred_df  = read_predict_log(test=test)
    train_df = read_train_log(test=test)

    result = {"timestamp": datetime.now().isoformat()}

    if not pred_df.empty:
        result["predictions"] = {
            "total":       len(pred_df),
            "avg_rev_ms":  round(pred_df["response_time_ms"].mean(), 1),
            "avg_revenue": round(pred_df["predicted_revenue"].mean(), 2),
        }
    else:
        result["predictions"] = {"total": 0}

    if not train_df.empty:
        result["training"] = {
            "runs":     len(train_df),
            "avg_mae":  round(train_df["mae"].mean(), 2),
            "avg_mape": round(train_df["mape"].mean(), 2),
        }
    else:
        result["training"] = {"runs": 0}

    return result


# ── Chạy thử trực tiếp ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Kiểm tra monitor.py ===")
    report = check_drift(country="all")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    summary = performance_summary(test=False)
    print("\n=== Tóm tắt hiệu suất ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
