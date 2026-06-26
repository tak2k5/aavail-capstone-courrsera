"""
model.py  –  Huấn luyện và so sánh các mô hình dự báo doanh thu
=================================================================
Ba mô hình được so sánh:
  1. Baseline   – Trung bình động 30 ngày (đơn giản nhất)
  2. ARIMA      – Bắt xu hướng ngắn hạn
  3. SARIMA     – Bắt xu hướng + mùa vụ năm

Cách chạy thử:
  python src/model.py
"""

import os
import pickle
import warnings
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "trained_models")

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


# ════════════════════════════════════════════════════════
#  MÔ HÌNH 1: Baseline (Trung bình động)
# ════════════════════════════════════════════════════════

class BaselineModel:
    """Mô hình đơn giản: dự báo = trung bình 30 ngày gần nhất."""

    def __init__(self, window=30):
        self.window = window
        self.mean_value = None

    def fit(self, series):
        # Chỉ cần lấy trung bình của window ngày cuối
        self.mean_value = float(series.values[-self.window:].mean())
        return self

    def predict(self, steps):
        if self.mean_value is None:
            raise RuntimeError("Mô hình chưa được huấn luyện (chưa gọi fit).")
        return np.full(steps, self.mean_value)

    def name(self):
        return "Baseline (Moving Average)"


# ════════════════════════════════════════════════════════
#  MÔ HÌNH 2: ARIMA
# ════════════════════════════════════════════════════════

class ARIMAModel:
    """ARIMA(2,1,2) – bắt xu hướng và tự tương quan ngắn hạn."""

    def __init__(self, order=(2, 1, 2)):
        self.order = order
        self.result = None

    def fit(self, series):
        if not HAS_STATSMODELS:
            raise ImportError("Cần cài statsmodels: pip install statsmodels")
        model = ARIMA(series, order=self.order)
        self.result = model.fit()
        return self

    def predict(self, steps):
        if self.result is None:
            raise RuntimeError("Mô hình chưa được huấn luyện.")
        fc = self.result.forecast(steps=steps)
        return np.maximum(fc.values, 0)   # không để âm

    def aic(self):
        return round(self.result.aic, 2) if self.result else None

    def name(self):
        return f"ARIMA{self.order}"


# ════════════════════════════════════════════════════════
#  MÔ HÌNH 3: SARIMA
# ════════════════════════════════════════════════════════

class SARIMAModel:
    """SARIMA(1,1,1)(1,1,1,12) – thêm mùa vụ theo tháng."""

    def __init__(self):
        self.result = None
        self._monthly = None

    def fit(self, series):
        if not HAS_STATSMODELS:
            raise ImportError("Cần cài statsmodels: pip install statsmodels")
        # Gộp về tháng cho seasonal_period=12
        monthly = series.resample("ME").sum()
        self._monthly = monthly
        model = SARIMAX(monthly, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                        enforce_stationarity=False, enforce_invertibility=False)
        self.result = model.fit(disp=False, maxiter=200)
        return self

    def predict(self, steps):
        if self.result is None:
            raise RuntimeError("Mô hình chưa được huấn luyện.")
        months_needed = max(1, int(np.ceil(steps / 30)))
        fc = self.result.forecast(steps=months_needed)
        # Trải đều từ tháng → ngày
        daily = np.repeat(np.maximum(fc.values, 0) / 30, 30)[:steps]
        if len(daily) < steps:
            daily = np.pad(daily, (0, steps - len(daily)), mode="edge")
        return daily

    def aic(self):
        return round(self.result.aic, 2) if self.result else None

    def name(self):
        return "SARIMA(1,1,1)(1,1,1,12)"


# ════════════════════════════════════════════════════════
#  Đánh giá mô hình
# ════════════════════════════════════════════════════════

def evaluate(model, test_series):
    """Tính MAE, RMSE, MAPE trên tập kiểm tra."""
    preds = model.predict(len(test_series))
    actual = test_series.values
    mae  = mean_absolute_error(actual, preds)
    rmse = float(np.sqrt(mean_squared_error(actual, preds)))
    mape = float(np.mean(np.abs((actual - preds) / (actual + 1e-8))) * 100)
    return {"model": model.name(), "mae": round(mae, 2),
            "rmse": round(rmse, 2), "mape": round(mape, 2)}


# ════════════════════════════════════════════════════════
#  Huấn luyện + So sánh tất cả mô hình
# ════════════════════════════════════════════════════════

def train_models(series, test_size=30, country="all"):
    """
    Huấn luyện 3 mô hình, chọn mô hình tốt nhất (MAE thấp nhất),
    lưu vào file .pkl và trả về kết quả.
    """
    train = series.iloc[:-test_size]
    test  = series.iloc[-test_size:]

    results = {}
    trained = {}

    # ── Baseline ───────────────────────────────────────
    b = BaselineModel()
    b.fit(train)
    results["Baseline"] = evaluate(b, test)
    trained["Baseline"] = b

    # ── ARIMA ──────────────────────────────────────────
    if HAS_STATSMODELS:
        try:
            a = ARIMAModel()
            a.fit(train)
            results["ARIMA"] = evaluate(a, test)
            trained["ARIMA"] = a
            print(f"  ARIMA   → AIC={a.aic()}  MAE={results['ARIMA']['mae']}")
        except Exception as e:
            print(f"  ARIMA thất bại: {e}")

        try:
            s = SARIMAModel()
            s.fit(train)
            results["SARIMA"] = evaluate(s, test)
            trained["SARIMA"] = s
            print(f"  SARIMA  → AIC={s.aic()}  MAE={results['SARIMA']['mae']}")
        except Exception as e:
            print(f"  SARIMA thất bại: {e}")

    # ── Chọn mô hình tốt nhất ──────────────────────────
    candidates = {k: v for k, v in results.items() if k != "Baseline"}
    best_key = min(candidates, key=lambda k: candidates[k]["mae"]) if candidates else "Baseline"
    best_model = trained[best_key]
    print(f"  ✓ Mô hình tốt nhất: {best_model.name()}  (MAE={results[best_key]['mae']})")

    # ── Lưu mô hình ────────────────────────────────────
    _save(best_model, country)

    return {"best_model": best_model, "metrics": results, "train": train, "test": test}


def _save(model, country="all"):
    """Lưu mô hình ra file .pkl."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"model_{country.replace(' ', '_').lower()}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(country="all"):
    """Tải mô hình từ file .pkl (trả về None nếu chưa có)."""
    path = os.path.join(MODEL_DIR, f"model_{country.replace(' ', '_').lower()}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Chạy thử trực tiếp ──────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.ingest import ingest_data
    print("=== Huấn luyện mô hình (tất cả quốc gia) ===")
    df = ingest_data()
    result = train_models(df["revenue"], test_size=30, country="all")
    print("\n=== Kết quả so sánh ===")
    for name, m in result["metrics"].items():
        print(f"  {name:10s}  MAE={m['mae']:8.1f}  RMSE={m['rmse']:8.1f}  MAPE={m['mape']:.1f}%")
