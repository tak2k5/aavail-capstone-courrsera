"""
ingest.py  –  Nạp dữ liệu doanh thu của công ty AAVAIL
==========================================================
Chức năng:
  - Đọc file CSV chứa dữ liệu doanh thu hàng ngày
  - Lọc theo quốc gia (tuỳ chọn)
  - Trả về chuỗi thời gian đã được tổng hợp theo ngày

Cách chạy thử:
  python src/ingest.py
"""

import os
import numpy as np
import pandas as pd

# Đường dẫn tới file dữ liệu
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "input", "aavail-target.csv")


def load_data():
    """Đọc file CSV và trả về DataFrame thô."""
    if not os.path.exists(DATA_PATH):
        print("[ingest] Chưa có file dữ liệu → tạo dữ liệu mẫu...")
        _generate_sample_data()
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return df


def ingest_data(country=None):
    """
    Nạp và tổng hợp dữ liệu doanh thu theo ngày.

    Tham số
    -------
    country : str hoặc None
        Tên quốc gia cần lọc.
        Nếu None hoặc "all" → tổng hợp tất cả quốc gia.

    Trả về
    ------
    pd.DataFrame  (index là ngày, cột 'revenue')
    """
    df = load_data()

    # Lọc theo quốc gia nếu có yêu cầu
    if country and country.lower() != "all":
        df = df[df["country"] == country]

    # Tổng hợp doanh thu theo ngày
    daily = (
        df.groupby("date")["revenue"]
        .sum()
        .reset_index()
        .sort_values("date")
        .set_index("date")
    )
    return daily


def get_countries():
    """Trả về danh sách quốc gia có trong dữ liệu."""
    df = load_data()
    return sorted(df["country"].unique().tolist())


def _generate_sample_data():
    """Tạo dữ liệu mẫu nếu chưa có file thật."""
    np.random.seed(42)
    countries = ["United Kingdom", "Germany", "France", "Australia", "Spain",
                 "Netherlands", "Belgium", "Switzerland", "EIRE", "Portugal"]
    dates = pd.date_range("2017-11-01", "2019-12-31", freq="D")
    rows = []
    for c in countries:
        base = np.random.uniform(500, 5000)
        for i, d in enumerate(dates):
            trend = base * (1 + 0.002 * i)
            season = trend * 0.2 * np.sin(2 * np.pi * d.month / 12)
            noise = np.random.normal(0, trend * 0.05)
            rows.append({"date": d.strftime("%Y-%m-%d"), "country": c,
                         "revenue": max(0, round(trend + season + noise, 2))})
    pd.DataFrame(rows).to_csv(DATA_PATH, index=False)
    print(f"[ingest] Đã tạo {len(rows)} dòng dữ liệu mẫu → {DATA_PATH}")


# ── Chạy thử trực tiếp ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Kiểm tra ingest.py ===")
    df_all = ingest_data()
    print(f"Tất cả quốc gia: {len(df_all)} ngày")
    print(df_all.head())

    df_au = ingest_data(country="Australia")
    print(f"\nAustralia: {len(df_au)} ngày")
    print(f"Các quốc gia: {get_countries()}")
