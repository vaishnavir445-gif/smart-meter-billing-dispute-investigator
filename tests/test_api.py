import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:            # runs the startup (simulation + ML fit) once
        yield c


def test_health_and_index(client):
    assert client.get("/health").json() == {"status": "ok", "ready": True}
    assert "Smart Meter" in client.get("/").text


def test_summary_matches_pipeline(client):
    s = client.get("/api/summary").json()
    assert s["bills"] == 1350 and s["flagged"] > 0
    assert sum(r["count"] for r in s["reason_codes"]) >= s["flagged"] - 1


def test_bill_list_filters(client):
    r = client.get("/api/bills", params={"flagged": True, "limit": 5}).json()
    assert len(r["items"]) == 5 and all(i["codes"] for i in r["items"])
    one = client.get("/api/bills", params={"q": r["items"][0]["bill_id"]}).json()
    assert one["total"] == 1


def test_bill_detail_and_404(client):
    flagged = client.get("/api/bills", params={"flagged": True, "limit": 1}).json()["items"][0]["bill_id"]
    d = client.get(f"/api/bills/{flagged}").json()
    assert d["verdict"] == "NEEDS_VERIFICATION" and d["explanation"] and len(d["history"]) == 9
    assert client.get("/api/bills/NOPE").status_code == 404


def test_anomalies_respect_budget_and_skip_rule_flags(client):
    a = client.get("/api/anomalies", params={"budget": 0.03}).json()
    flagged_ids = {i["bill_id"] for i in client.get("/api/bills", params={"flagged": True, "limit": 500}).json()["items"]}
    assert a["ml_flagged"] > 0 and not ({i["bill_id"] for i in a["items"]} & flagged_ids)
    assert client.get("/api/anomalies", params={"budget": 0.5}).status_code == 422


def test_check_endpoint_matches_known_values(client):
    r = client.post("/api/check", json={"category": "Residential", "units": 250, "period_start": "2026-01-15",
                                        "period_end": "2026-02-14", "billed_amount": 1560})
    assert r.json()["recalculated"] == pytest.approx(1560.0) and r.json()["verdict"] == "WITHIN_TOLERANCE"
    bad = client.post("/api/check", json={"category": "Residential", "units": 250, "period_start": "2026-01-15",
                                          "period_end": "2026-06-14", "billed_amount": 1})
    assert bad.status_code == 422


def test_evaluation_endpoint(client):
    e = client.get("/api/evaluation").json()
    assert any(d["detector"] == "Rules + ML (hybrid)" for d in e["detectors"])
