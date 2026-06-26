"""
app.py  –  Flask API phục vụ dự báo doanh thu AAVAIL
======================================================
Các endpoint:
  GET  /            → kiểm tra API còn sống không
  GET  /countries   → danh sách quốc gia
  POST /predict     → dự báo doanh thu
  POST /logs        → xem log
  GET  /monitor     → báo cáo drift
  POST /train       → huấn luyện lại mô hình

Cách chạy:
  python run_app.py
"""

import os
import sys
import time
from datetime import datetime

from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.ingest  import ingest_data, get_countries
from src.model   import train_models, load_model
from src.log     import (log_prediction, log_error, log_training,
                          read_predict_log, read_train_log, get_logger)
from src.monitor import check_drift, performance_summary

app    = Flask(__name__)
logger = get_logger("aavail-api")


# ════════════════════════════════════════════════════════
#  GET /  – Kiểm tra sức khoẻ API
# ════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status":    "ok",
        "service":   "AAVAIL Revenue Prediction API",
        "timestamp": datetime.now().isoformat(),
    }), 200


# ════════════════════════════════════════════════════════
#  GET /countries  – Danh sách quốc gia
# ════════════════════════════════════════════════════════

@app.route("/countries", methods=["GET"])
def countries():
    try:
        lst = get_countries()
        return jsonify({"countries": lst, "count": len(lst)}), 200
    except Exception as e:
        log_error("/countries", str(e))
        return jsonify({"error": str(e)}), 500


# ════════════════════════════════════════════════════════
#  POST /predict  – Dự báo doanh thu
# ════════════════════════════════════════════════════════

@app.route("/predict", methods=["POST"])
def predict():
    """
    Tham số (query string):
      date     : YYYY-MM-DD  (mặc định: hôm nay)
      duration : số ngày dự báo (mặc định: 30)
      country  : tên quốc gia hoặc 'all' (mặc định: all)
    """
    t0 = time.time()

    date     = request.args.get("date",     datetime.today().strftime("%Y-%m-%d"))
    duration = request.args.get("duration", 30,  type=int)
    country  = request.args.get("country",  "all")

    logger.info(f"Predict | country={country} | date={date} | duration={duration}")

    # Kiểm tra ngày
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": f"Ngày không hợp lệ: '{date}'. Dùng định dạng YYYY-MM-DD."}), 400

    # Kiểm tra duration
    if duration < 1 or duration > 365:
        return jsonify({"error": "duration phải từ 1 đến 365."}), 400

    try:
        # Tải dữ liệu
        df     = ingest_data(country=country if country != "all" else None)
        series = df["revenue"]

        # Tải hoặc huấn luyện mô hình
        model = load_model(country)
        if model is None:
            logger.info(f"Chưa có mô hình cho '{country}' → huấn luyện mới...")
            result = train_models(series, test_size=30, country=country)
            model  = result["best_model"]

        # Dự báo
        import numpy as np
        import pandas as pd
        preds        = model.predict(duration)
        future_dates = pd.date_range(start=date, periods=duration, freq="D")
        predictions  = {str(d.date()): round(float(v), 2)
                        for d, v in zip(future_dates, preds)}
        total        = round(float(np.sum(preds)), 2)

        elapsed_ms = (time.time() - t0) * 1000
        log_prediction(country, date, duration, model.name(), total, elapsed_ms)

        return jsonify({
            "country":                country,
            "model":                  model.name(),
            "date":                   date,
            "duration":               duration,
            "predictions":            predictions,
            "total_predicted_revenue": total,
            "response_time_ms":       round(elapsed_ms, 1),
        }), 200

    except Exception as e:
        log_error("/predict", str(e))
        logger.error(f"Lỗi predict: {e}")
        return jsonify({"error": str(e)}), 500


# ════════════════════════════════════════════════════════
#  POST /logs  – Xem log
# ════════════════════════════════════════════════════════

@app.route("/logs", methods=["POST"])
def logs():
    """
    Tham số:  type = 'predict' (mặc định) hoặc 'training'
    """
    log_type = request.args.get("type", "predict")
    try:
        if log_type == "predict":
            df = read_predict_log(test=False)
        elif log_type == "training":
            df = read_train_log(test=False)
        else:
            return jsonify({"error": f"type không hợp lệ: '{log_type}'"}), 400

        records = [] if df.empty else df.tail(100).to_dict(orient="records")
        return jsonify({"type": log_type, "count": len(records), "logs": records}), 200
    except Exception as e:
        log_error("/logs", str(e))
        return jsonify({"error": str(e)}), 500


# ════════════════════════════════════════════════════════
#  GET /monitor  – Giám sát hiệu suất
# ════════════════════════════════════════════════════════

@app.route("/monitor", methods=["GET"])
def monitor():
    country = request.args.get("country", "all")
    try:
        return jsonify({
            "drift_report":  check_drift(country=country),
            "summary":       performance_summary(test=False),
        }), 200
    except Exception as e:
        log_error("/monitor", str(e))
        return jsonify({"error": str(e)}), 500


# ════════════════════════════════════════════════════════
#  POST /train  – Huấn luyện lại mô hình
# ════════════════════════════════════════════════════════

@app.route("/train", methods=["POST"])
def train():
    """Tham số:  country = tên quốc gia hoặc 'all'"""
    country = request.args.get("country", "all")
    t0 = time.time()
    try:
        df     = ingest_data(country=country if country != "all" else None)
        result = train_models(df["revenue"], test_size=30, country=country)
        elapsed = round(time.time() - t0, 2)

        best_key = [k for k in result["metrics"] if k != "Baseline"][0] \
                   if len(result["metrics"]) > 1 else "Baseline"
        m = result["metrics"].get(best_key, {})
        log_training(country, result["best_model"].name(),
                     m.get("mae", 0), m.get("rmse", 0), m.get("mape", 0), elapsed)

        return jsonify({
            "status":         "success",
            "country":        country,
            "best_model":     result["best_model"].name(),
            "metrics":        result["metrics"],
            "train_time_s":   elapsed,
        }), 200
    except Exception as e:
        log_error("/train", str(e))
        return jsonify({"error": str(e)}), 500


# ── Chạy trực tiếp ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
