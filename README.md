# AAVAIL Revenue Prediction — AI in Production Capstone

**IBM AI Enterprise Workflow Specialization — Capstone**

Hệ thống AI dự báo doanh thu hàng ngày của công ty streaming AAVAIL.

---

## Cấu trúc project

```
capstone/
├── src/
│   ├── ingest.py     ← Nạp dữ liệu
│   ├── model.py      ← Baseline / ARIMA / SARIMA
│   ├── log.py        ← Ghi log (có tách biệt test/production)
│   ├── monitor.py    ← Giám sát drift (Wasserstein Distance)
│   └── app.py        ← Flask API
├── tests/
│   ├── app_test.py   ← 28 unit tests cho API
│   ├── model_test.py ← 28 unit tests cho mô hình
│   └── log_test.py   ← 25 unit tests cho log
├── nb/
│   ├── analysis.ipynb  ← EDA (khám phá dữ liệu)
│   └── results.ipynb   ← So sánh mô hình
├── run_app.py          ← Khởi động server
├── run_tests.py        ← Chạy toàn bộ 81 tests
└── Dockerfile
```

---

## Cài đặt & chạy nhanh

```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Chạy tất cả unit tests (81 tests)
python run_tests.py

# 3. Khởi động API
python run_app.py
```

---

## Các endpoint API

| Method | URL | Mô tả |
|--------|-----|--------|
| GET | `/` | Health check |
| GET | `/countries` | Danh sách quốc gia |
| POST | `/predict?date=2019-01-01` | Dự báo tất cả quốc gia |
| POST | `/predict?date=2019-01-01&country=Australia` | Dự báo 1 quốc gia |
| POST | `/logs?type=predict` | Xem log dự đoán |
| GET | `/monitor` | Giám sát hiệu suất |
| POST | `/train?country=all` | Huấn luyện lại mô hình |

---

## Docker

```bash
docker build -t aavail-api .
docker run -it --rm -p 3000:80 aavail-api
```

---

## Đáp ứng tiêu chí Peer Review

| Tiêu chí | Trạng thái | Vị trí |
|----------|-----------|--------|
| Unit tests cho API | ✅ 28 tests | `tests/app_test.py` |
| Unit tests cho Model | ✅ 28 tests | `tests/model_test.py` |
| Unit tests cho Logging | ✅ 25 tests | `tests/log_test.py` |
| 1 script chạy tất cả tests | ✅ 81 tests pass | `python run_tests.py` |
| Giám sát hiệu suất | ✅ Wasserstein Distance | `src/monitor.py` |
| Tách biệt test/production logs | ✅ `test=True` flag | `src/log.py` |
| API dự báo theo quốc gia + tổng | ✅ | `/predict?country=Australia` |
| Data ingestion dạng function | ✅ `ingest_data()` | `src/ingest.py` |
| So sánh nhiều mô hình | ✅ Baseline + ARIMA + SARIMA | `src/model.py` |
| EDA có visualizations | ✅ STL, ACF/PACF, seasonality | `nb/analysis.ipynb` |
| Containerized Docker | ✅ | `Dockerfile` |
| Biểu đồ so sánh mô hình | ✅ Bar chart + forecast | `nb/results.ipynb` |

---

## Hướng dẫn chi tiết

- Xem `HUONG_DAN_SU_DUNG.txt` để biết cách sử dụng project
- Xem `HUONG_DAN_GITHUB_A_DEN_Z.txt` để biết cách upload lên GitHub
