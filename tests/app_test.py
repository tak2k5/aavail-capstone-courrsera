"""
app_test.py  –  Unit tests cho Flask API
=========================================
Chạy: python run_tests.py
"""

import os, sys, json, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.app import app

app.config["TESTING"] = True


class TestHealthCheck(unittest.TestCase):
    """Kiểm tra endpoint GET /"""

    def setUp(self):
        self.client = app.test_client()

    def test_returns_200(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)

    def test_status_is_ok(self):
        data = json.loads(self.client.get("/").data)
        self.assertEqual(data["status"], "ok")

    def test_has_service_field(self):
        data = json.loads(self.client.get("/").data)
        self.assertIn("service", data)

    def test_has_timestamp(self):
        data = json.loads(self.client.get("/").data)
        self.assertIn("timestamp", data)


class TestCountries(unittest.TestCase):
    """Kiểm tra endpoint GET /countries"""

    def setUp(self):
        self.client = app.test_client()

    def test_returns_200(self):
        self.assertEqual(self.client.get("/countries").status_code, 200)

    def test_returns_list(self):
        data = json.loads(self.client.get("/countries").data)
        self.assertIsInstance(data["countries"], list)

    def test_not_empty(self):
        data = json.loads(self.client.get("/countries").data)
        self.assertGreater(len(data["countries"]), 0)

    def test_count_matches_list(self):
        data = json.loads(self.client.get("/countries").data)
        self.assertEqual(data["count"], len(data["countries"]))


class TestPredict(unittest.TestCase):
    """Kiểm tra endpoint POST /predict"""

    def setUp(self):
        self.client = app.test_client()

    def test_all_countries_returns_200(self):
        r = self.client.post("/predict?date=2019-01-01")
        self.assertEqual(r.status_code, 200)

    def test_specific_country_returns_200(self):
        r = self.client.post("/predict?date=2019-01-01&country=Australia")
        self.assertEqual(r.status_code, 200)

    def test_specific_country_in_response(self):
        r = self.client.post("/predict?date=2019-01-01&country=Australia")
        data = json.loads(r.data)
        self.assertEqual(data["country"], "Australia")

    def test_all_country_in_response(self):
        r = self.client.post("/predict?date=2019-01-01&country=all")
        data = json.loads(r.data)
        self.assertEqual(data["country"], "all")

    def test_has_predictions_field(self):
        data = json.loads(self.client.post("/predict?date=2019-01-01").data)
        self.assertIn("predictions", data)

    def test_has_total_revenue(self):
        data = json.loads(self.client.post("/predict?date=2019-01-01").data)
        self.assertIn("total_predicted_revenue", data)

    def test_total_revenue_positive(self):
        data = json.loads(self.client.post("/predict?date=2019-01-01").data)
        self.assertGreater(data["total_predicted_revenue"], 0)

    def test_duration_7_gives_7_predictions(self):
        data = json.loads(self.client.post("/predict?date=2019-01-01&duration=7").data)
        self.assertEqual(len(data["predictions"]), 7)

    def test_has_model_name(self):
        data = json.loads(self.client.post("/predict?date=2019-01-01").data)
        self.assertIsInstance(data["model"], str)

    def test_invalid_date_returns_400(self):
        r = self.client.post("/predict?date=khong-phai-ngay")
        self.assertEqual(r.status_code, 400)

    def test_duration_zero_returns_400(self):
        r = self.client.post("/predict?date=2019-01-01&duration=0")
        self.assertEqual(r.status_code, 400)

    def test_duration_too_large_returns_400(self):
        r = self.client.post("/predict?date=2019-01-01&duration=999")
        self.assertEqual(r.status_code, 400)


class TestLogs(unittest.TestCase):
    """Kiểm tra endpoint POST /logs"""

    def setUp(self):
        self.client = app.test_client()

    def test_predict_log_200(self):
        self.assertEqual(self.client.post("/logs?type=predict").status_code, 200)

    def test_training_log_200(self):
        self.assertEqual(self.client.post("/logs?type=training").status_code, 200)

    def test_invalid_type_400(self):
        self.assertEqual(self.client.post("/logs?type=unknown").status_code, 400)

    def test_response_has_count(self):
        data = json.loads(self.client.post("/logs?type=predict").data)
        self.assertIn("count", data)

    def test_response_has_type(self):
        data = json.loads(self.client.post("/logs?type=predict").data)
        self.assertIn("type", data)


class TestMonitor(unittest.TestCase):
    """Kiểm tra endpoint GET /monitor"""

    def setUp(self):
        self.client = app.test_client()

    def test_returns_200(self):
        self.assertEqual(self.client.get("/monitor").status_code, 200)

    def test_has_drift_report(self):
        data = json.loads(self.client.get("/monitor").data)
        self.assertIn("drift_report", data)

    def test_has_summary(self):
        data = json.loads(self.client.get("/monitor").data)
        self.assertIn("summary", data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
