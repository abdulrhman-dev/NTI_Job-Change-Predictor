"""Smoke test — runs after `python train.py` produces the bundle.

Run from the deploy/ root:  python tests/test_smoke.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.main import app


def test_endpoints():
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok"
        assert h["model_loaded"] is True

        s = c.get("/schema").json()
        assert "STEM" in s["onehot_categories"]["major_discipline"]

        r = c.post("/predict", json={
            "city": "city_103", "city_development_index": 0.92, "gender": "Male",
            "relevent_experience": "Has relevent experience",
            "enrolled_university": "no_enrollment", "education_level": "Graduate",
            "major_discipline": "STEM", "experience": ">20",
            "company_size": None, "company_type": None, "last_new_job": "1",
            "training_hours": 36,
        }).json()
        assert r["prediction"] in (0, 1)
        assert 0.0 <= r["probability_looking_for_job_change"] <= 1.0

        b = c.post("/predict_batch", json={"items": [
            {"city_development_index": 0.624, "relevent_experience": "No relevent experience",
             "enrolled_university": "Full time course", "education_level": "Graduate",
             "major_discipline": "STEM", "experience": "5", "last_new_job": "never",
             "training_hours": 83},
            {"city_development_index": 0.767, "relevent_experience": "No relevent experience",
             "education_level": "Graduate", "major_discipline": "Business Degree",
             "experience": "<1", "company_type": "Pvt Ltd", "last_new_job": "never",
             "training_hours": 52},
        ]}).json()
        assert b["count"] == 2


if __name__ == "__main__":
    test_endpoints()
    print("smoke OK")
