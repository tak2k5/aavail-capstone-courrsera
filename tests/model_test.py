"""
model_test.py  –  Unit tests cho module model.py
=================================================
Chạy: python run_tests.py
"""

import os, sys, pickle, unittest, tempfile
import numpy as np
import pandas as pd
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.model import (BaselineModel, ARIMAModel, SARIMAModel,
                       evaluate, train_models, load_model, _save)


def make_series(n=150, seed=42):
    """Tạo chuỗi thời gian doanh thu giả lập."""
    np.random.seed(seed)
    idx  = pd.date_range("2018-01-01", periods=n, freq="D")
    vals = np.linspace(1000, 1500, n) + 200*np.sin(np.linspace(0, 6, n)) \
           + np.random.normal(0, 50, n)
    return pd.Series(np.maximum(vals, 0), index=idx, name="revenue")


# ════════════════════════════════════════════════════════
#  Baseline Model
# ════════════════════════════════════════════════════════

class TestBaseline(unittest.TestCase):

    def setUp(self):
        self.series = make_series()
        self.model  = BaselineModel(window=30)
        self.model.fit(self.series)

    def test_fit_sets_mean(self):
        self.assertIsNotNone(self.model.mean_value)

    def test_predict_correct_length(self):
        for n in [1, 7, 30]:
            self.assertEqual(len(self.model.predict(n)), n)

    def test_predict_returns_ndarray(self):
        self.assertIsInstance(self.model.predict(10), np.ndarray)

    def test_predict_all_same_value(self):
        preds = self.model.predict(10)
        # Tất cả giá trị phải bằng nhau (moving average)
        self.assertTrue(np.allclose(preds, preds[0]))

    def test_predict_positive(self):
        self.assertTrue(np.all(self.model.predict(20) >= 0))

    def test_predict_before_fit_raises(self):
        m = BaselineModel()
        with self.assertRaises(RuntimeError):
            m.predict(5)

    def test_name_returns_string(self):
        self.assertIsInstance(self.model.name(), str)
        self.assertGreater(len(self.model.name()), 0)


# ════════════════════════════════════════════════════════
#  ARIMA Model
# ════════════════════════════════════════════════════════

class TestARIMA(unittest.TestCase):

    def setUp(self):
        self.series = make_series(n=200)
        self.model  = ARIMAModel(order=(1, 1, 1))
        self.model.fit(self.series)

    def test_fit_stores_result(self):
        self.assertIsNotNone(self.model.result)

    def test_predict_correct_length(self):
        for n in [1, 7, 30]:
            self.assertEqual(len(self.model.predict(n)), n)

    def test_predict_non_negative(self):
        self.assertTrue(np.all(self.model.predict(30) >= 0))

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            ARIMAModel().predict(5)

    def test_aic_is_float(self):
        self.assertIsInstance(self.model.aic(), float)

    def test_name_contains_arima(self):
        self.assertIn("ARIMA", self.model.name())


# ════════════════════════════════════════════════════════
#  Evaluate function
# ════════════════════════════════════════════════════════

class TestEvaluate(unittest.TestCase):

    def setUp(self):
        series     = make_series(n=100)
        self.train = series.iloc[:70]
        self.test  = series.iloc[70:]
        self.model = BaselineModel()
        self.model.fit(self.train)

    def test_returns_dict(self):
        self.assertIsInstance(evaluate(self.model, self.test), dict)

    def test_has_required_keys(self):
        r = evaluate(self.model, self.test)
        for k in ["model", "mae", "rmse", "mape"]:
            self.assertIn(k, r)

    def test_mae_non_negative(self):
        self.assertGreaterEqual(evaluate(self.model, self.test)["mae"], 0)

    def test_rmse_gte_mae(self):
        r = evaluate(self.model, self.test)
        self.assertGreaterEqual(r["rmse"], r["mae"])

    def test_mape_non_negative(self):
        self.assertGreaterEqual(evaluate(self.model, self.test)["mape"], 0)


# ════════════════════════════════════════════════════════
#  train_models function
# ════════════════════════════════════════════════════════

class TestTrainModels(unittest.TestCase):

    def setUp(self):
        self.series = make_series(n=200)

    def test_returns_dict(self):
        r = train_models(self.series, test_size=30, country="test_tm")
        self.assertIsInstance(r, dict)

    def test_has_best_model(self):
        r = train_models(self.series, test_size=30, country="test_tm")
        self.assertIn("best_model", r)

    def test_has_metrics(self):
        r = train_models(self.series, test_size=30, country="test_tm")
        self.assertIn("metrics", r)
        self.assertGreater(len(r["metrics"]), 0)

    def test_baseline_always_present(self):
        r = train_models(self.series, test_size=30, country="test_tm")
        self.assertIn("Baseline", r["metrics"])

    def test_best_model_can_predict(self):
        r = train_models(self.series, test_size=30, country="test_tm")
        preds = r["best_model"].predict(7)
        self.assertEqual(len(preds), 7)

    def test_train_test_split_sizes(self):
        r = train_models(self.series, test_size=30, country="test_tm")
        self.assertEqual(len(r["test"]),  30)
        self.assertEqual(len(r["train"]), len(self.series) - 30)


# ════════════════════════════════════════════════════════
#  Model Persistence (save / load)  –  cô lập hoàn toàn
# ════════════════════════════════════════════════════════

class TestModelPersistence(unittest.TestCase):

    def setUp(self):
        self.series  = make_series(n=100)
        self.tmp_dir = tempfile.mkdtemp()

    def test_save_creates_pkl(self):
        m = BaselineModel()
        m.fit(self.series)
        with patch("src.model.MODEL_DIR", self.tmp_dir):
            _save(m, country="unittest_country")
        files = os.listdir(self.tmp_dir)
        self.assertTrue(any(f.endswith(".pkl") for f in files))

    def test_load_returns_model(self):
        m = BaselineModel(window=15)
        m.fit(self.series)
        with patch("src.model.MODEL_DIR", self.tmp_dir):
            _save(m, country="unittest_load")
            loaded = load_model(country="unittest_load")
        self.assertIsNotNone(loaded)

    def test_load_nonexistent_returns_none(self):
        with patch("src.model.MODEL_DIR", self.tmp_dir):
            result = load_model(country="no_such_country_xyz")
        self.assertIsNone(result)

    def test_loaded_model_gives_same_predictions(self):
        m = BaselineModel(window=20)
        m.fit(self.series)
        with patch("src.model.MODEL_DIR", self.tmp_dir):
            _save(m, country="unittest_same")
            loaded = load_model(country="unittest_same")
        np.testing.assert_array_almost_equal(
            m.predict(10), loaded.predict(10)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
