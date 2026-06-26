"""
log_test.py  –  Unit tests cho module log.py
=============================================
Tất cả tests dùng test=True → ghi vào data/test_logs/
KHÔNG bao giờ đụng vào data/logs/ (production)

Chạy: python run_tests.py
"""

import os, sys, json, shutil, unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.log import (log_prediction, log_training, log_error,
                     read_predict_log, read_train_log,
                     get_logger, TEST_LOG_DIR, LOG_DIR,
                     PREDICT_FILE, TRAIN_FILE, ERROR_FILE)


def clean_test_logs():
    """Xoá toàn bộ file trong test_logs trước mỗi test."""
    if os.path.exists(TEST_LOG_DIR):
        shutil.rmtree(TEST_LOG_DIR)
    os.makedirs(TEST_LOG_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════
#  Cô lập: test=True không đụng production
# ════════════════════════════════════════════════════════

class TestIsolation(unittest.TestCase):

    def setUp(self):
        clean_test_logs()

    def test_predict_writes_to_test_dir(self):
        log_prediction("all", "2019-01-01", 30, "ARIMA", 10000.0, 50.0, test=True)
        self.assertTrue(os.path.exists(os.path.join(TEST_LOG_DIR, PREDICT_FILE)))

    def test_predict_does_not_touch_prod(self):
        """test=True không được tạo file trong LOG_DIR."""
        prod_path = os.path.join(LOG_DIR, PREDICT_FILE)
        existed_before = os.path.exists(prod_path)
        log_prediction("all", "2019-01-01", 30, "ARIMA", 10000.0, 50.0, test=True)
        if not existed_before:
            self.assertFalse(os.path.exists(prod_path))

    def test_training_writes_to_test_dir(self):
        log_training("all", "ARIMA", 100.0, 140.0, 7.0, 3.5, test=True)
        self.assertTrue(os.path.exists(os.path.join(TEST_LOG_DIR, TRAIN_FILE)))

    def test_error_writes_to_test_dir(self):
        log_error("/predict", "Lỗi giả lập", test=True)
        self.assertTrue(os.path.exists(os.path.join(TEST_LOG_DIR, ERROR_FILE)))


# ════════════════════════════════════════════════════════
#  Log dự đoán
# ════════════════════════════════════════════════════════

class TestPredictionLog(unittest.TestCase):

    def setUp(self):
        clean_test_logs()

    def test_returns_dict(self):
        row = log_prediction("all", "2019-01-01", 30, "ARIMA", 5000.0, 60.0, test=True)
        self.assertIsInstance(row, dict)

    def test_has_all_required_fields(self):
        row = log_prediction("Germany", "2019-06-01", 14, "SARIMA", 2000.0, 42.0, test=True)
        for field in ["timestamp", "country", "date", "duration",
                      "model", "predicted_revenue", "response_time_ms"]:
            self.assertIn(field, row)

    def test_country_stored_correctly(self):
        row = log_prediction("France", "2019-01-01", 30, "ARIMA", 1000.0, 30.0, test=True)
        self.assertEqual(row["country"], "France")

    def test_revenue_stored_correctly(self):
        row = log_prediction("all", "2019-01-01", 30, "ARIMA", 99999.99, 30.0, test=True)
        self.assertAlmostEqual(row["predicted_revenue"], 99999.99, places=1)

    def test_csv_is_readable(self):
        log_prediction("all", "2019-01-01", 30, "ARIMA", 5000.0, 50.0, test=True)
        df = read_predict_log(test=True)
        self.assertFalse(df.empty)

    def test_multiple_rows_appended(self):
        log_prediction("all",       "2019-01-01", 30, "ARIMA",    1000.0, 50.0, test=True)
        log_prediction("Australia", "2019-01-02",  7, "Baseline", 2000.0, 30.0, test=True)
        log_prediction("France",    "2019-01-03", 14, "SARIMA",   3000.0, 40.0, test=True)
        df = read_predict_log(test=True)
        self.assertEqual(len(df), 3)

    def test_empty_df_when_no_file(self):
        df = read_predict_log(test=True)   # file chưa tồn tại
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)


# ════════════════════════════════════════════════════════
#  Log huấn luyện
# ════════════════════════════════════════════════════════

class TestTrainingLog(unittest.TestCase):

    def setUp(self):
        clean_test_logs()

    def test_returns_dict(self):
        row = log_training("all", "ARIMA", 100.0, 140.0, 7.0, 3.5, test=True)
        self.assertIsInstance(row, dict)

    def test_has_all_required_fields(self):
        row = log_training("UK", "SARIMA", 90.0, 130.0, 6.0, 5.0, test=True)
        for field in ["timestamp", "country", "model",
                      "mae", "rmse", "mape", "train_time_s"]:
            self.assertIn(field, row)

    def test_metrics_stored_correctly(self):
        row = log_training("all", "ARIMA", 55.3, 77.1, 4.2, 3.14, test=True)
        self.assertAlmostEqual(row["mae"],  55.3, places=1)
        self.assertAlmostEqual(row["rmse"], 77.1, places=1)
        self.assertAlmostEqual(row["mape"],  4.2, places=1)

    def test_csv_is_readable(self):
        log_training("all", "ARIMA", 100.0, 140.0, 7.0, 3.5, test=True)
        df = read_train_log(test=True)
        self.assertFalse(df.empty)

    def test_empty_df_when_no_file(self):
        df = read_train_log(test=True)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)


# ════════════════════════════════════════════════════════
#  Log lỗi
# ════════════════════════════════════════════════════════

class TestErrorLog(unittest.TestCase):

    def setUp(self):
        clean_test_logs()

    def test_returns_dict(self):
        entry = log_error("/predict", "Lỗi gì đó", test=True)
        self.assertIsInstance(entry, dict)

    def test_has_required_fields(self):
        entry = log_error("/train", "Huấn luyện thất bại", test=True)
        for field in ["timestamp", "endpoint", "error"]:
            self.assertIn(field, entry)

    def test_endpoint_stored(self):
        entry = log_error("/predict", "msg", test=True)
        self.assertEqual(entry["endpoint"], "/predict")

    def test_message_stored(self):
        entry = log_error("/predict", "Lỗi cụ thể ABC", test=True)
        self.assertEqual(entry["error"], "Lỗi cụ thể ABC")

    def test_creates_valid_json(self):
        log_error("/a", "err1", test=True)
        log_error("/b", "err2", test=True)
        path = os.path.join(TEST_LOG_DIR, ERROR_FILE)
        with open(path) as f:
            data = json.load(f)
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 2)

    def test_multiple_errors_accumulate(self):
        for i in range(4):
            log_error(f"/ep{i}", f"err{i}", test=True)
        path = os.path.join(TEST_LOG_DIR, ERROR_FILE)
        with open(path) as f:
            data = json.load(f)
        self.assertEqual(len(data), 4)


# ════════════════════════════════════════════════════════
#  Logger
# ════════════════════════════════════════════════════════

class TestGetLogger(unittest.TestCase):

    def test_returns_logger(self):
        import logging
        logger = get_logger("test-simple", log_to_file=False)
        self.assertIsInstance(logger, logging.Logger)

    def test_has_handler(self):
        logger = get_logger("test-handler-check", log_to_file=False)
        self.assertGreater(len(logger.handlers), 0)

    def test_can_log_all_levels(self):
        logger = get_logger("test-all-levels", log_to_file=False)
        # Không được ném exception
        try:
            logger.debug("debug")
            logger.info("info")
            logger.warning("warning")
            logger.error("error")
        except Exception as e:
            self.fail(f"Logging ném exception: {e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
