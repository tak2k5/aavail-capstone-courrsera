"""
run_app.py  –  Khởi động Flask API server
==========================================
Sử dụng:
    python run_app.py
    python run_app.py --port 8080

Sau khi chạy, mở trình duyệt hoặc dùng curl:
    http://localhost:5000/
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="AAVAIL Revenue Prediction API")
    parser.add_argument("--port", type=int, default=5000,
                        help="Cổng lắng nghe (mặc định: 5000)")
    args = parser.parse_args()

    print()
    print("=" * 56)
    print("  AAVAIL Revenue Prediction API")
    print("  IBM AI Enterprise Workflow — Capstone")
    print("=" * 56)

    # Tạo dữ liệu mẫu nếu chưa có
    data_path = os.path.join(os.path.dirname(__file__),
                             "data", "input", "aavail-target.csv")
    if not os.path.exists(data_path):
        print("\n[SETUP] Chưa có dữ liệu → đang tạo dữ liệu mẫu...")
        from src.ingest import _generate_sample_data
        _generate_sample_data()
    else:
        print(f"\n[SETUP] Dữ liệu sẵn sàng: {data_path}")

    print(f"\n[API]  Server đang chạy tại http://localhost:{args.port}")
    print()
    print("  Các endpoint:")
    print(f"    GET  http://localhost:{args.port}/")
    print(f"    GET  http://localhost:{args.port}/countries")
    print(f"    POST http://localhost:{args.port}/predict?date=2019-01-01")
    print(f"    POST http://localhost:{args.port}/predict?date=2019-01-01&country=Australia")
    print(f"    POST http://localhost:{args.port}/logs?type=predict")
    print(f"    GET  http://localhost:{args.port}/monitor")
    print(f"    POST http://localhost:{args.port}/train?country=all")
    print()
    print("  Nhấn Ctrl+C để dừng server.")
    print()

    from src.app import app
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
