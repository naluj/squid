"""Tests for the Jev/System One compatible FastAPI server."""
from __future__ import annotations

from fastapi.testclient import TestClient

from decisions.metrics import TemperatureCalibrator
from decisions.server import create_app


def test_systemone_choice_noul_score_endpoints() -> None:
    def dummy_scorer(ex):
        if ex.decision_type == "noul":
            return [-1.5, 2.0]  # favors yes
        if ex.decision_type == "score":
            return [-2.0, 0.2, 1.8, -0.5]  # favors 2
        return [0.1, 2.4, -0.3]  # favors index 1

    app = create_app(
        scorer=dummy_scorer,
        calibrator=TemperatureCalibrator({"default": 1.2, "noul": 1.0, "choice": 1.5, "score": 1.1}),
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    resp = client.post(
        "/v1/systemone",
        json={
            "state": "Customer purchased 10 days ago with receipt.",
            "questions": {
                "approve": {"type": "noul", "instructions": "Approve refund?"},
                "queue": {
                    "type": "choice",
                    "instructions": "Route ticket",
                    "criteria": {"billing": "Charges", "refund": "Returns", "tech": "Bugs"},
                },
                "severity": {
                    "type": "score",
                    "instructions": "Urgency level",
                    "criteria": ["Low", "Med", "High", "Critical"],
                },
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decisions"]["approve"]["answer"] is True
    assert body["decisions"]["queue"]["answer"] == "refund"
    assert body["decisions"]["severity"]["answer"] == 2
    assert body["decisions"]["severity"]["expected_score"] is not None
    assert abs(sum(body["decisions"]["queue"]["probabilities"].values()) - 1.0) < 1e-4
