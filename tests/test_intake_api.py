import csv
import importlib
import os
from pathlib import Path
from typing import Dict

import pytest

import sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "intake-api"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from fastapi.testclient import TestClient


def _setup_env(tmp_path: Path) -> None:
    db_path = tmp_path / "test_intake.db"
    if db_path.exists():
        db_path.unlink()
    os.environ["INTAKE_DB_URL"] = f"sqlite:///{db_path}"
    os.environ["INTAKE_LOG_LEVEL"] = "DEBUG"


@pytest.fixture()
def client(tmp_path) -> TestClient:
    _setup_env(tmp_path)

    import sys

    for module_name in ["main", "models", "risk", "db"]:
        if module_name in sys.modules:
            del sys.modules[module_name]

    import db as db_module
    importlib.reload(db_module)

    import models as models_module
    import risk as risk_module
    import main as main_module

    with TestClient(main_module.app) as test_client:
        yield test_client



def test_create_intake_success(client: TestClient) -> None:
    payload = {
        "clientName": "Test Beneficiary",
        "phone": "+380441234567",
        "email": "user@example.com",
        "preferredLanguage": "uk",
        "caseType": "legal",
        "summary": "Client requires support with temporary protection paperwork.",
        "consent": True,
        "urgency": "medium",
        "riskIndicators": {"suicidalThoughts": False},
    }

    response = client.post("/intake", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["detail"] == "Intake recorded"
    assert data["riskLevel"] in {"low", "medium", "high"}

    duplicate_response = client.post("/intake", json=payload)
    assert duplicate_response.status_code == 200
    duplicate_data = duplicate_response.json()
    assert duplicate_data["caseId"] == data["caseId"]
    assert duplicate_data["detail"].startswith("Duplicate intake")


def test_create_intake_requires_consent(client: TestClient) -> None:
    payload = {
        "clientName": "No Consent",
        "phone": "+380501112233",
        "caseType": "health",
        "summary": "Caller declined data retention.",
        "consent": False,
        "urgency": "low",
    }

    response = client.post("/intake", json=payload)
    assert response.status_code == 400
    assert "consent" in response.json()["detail"].lower()


def test_create_intake_requires_contact(client: TestClient) -> None:
    payload = {
        "clientName": "No Contact",
        "caseType": "benefits",
        "summary": "Missing phone and email should be rejected.",
        "consent": True,
        "urgency": "low",
    }

    response = client.post("/intake", json=payload)
    assert response.status_code == 400
    assert "contact" in response.json()["detail"].lower()


def test_delete_case(client: TestClient) -> None:
    payload = {
        "clientName": "Deletion Test",
        "phone": "+380931234567",
        "caseType": "housing",
        "summary": "Needs winterization support.",
        "consent": True,
        "urgency": "low",
    }

    create_resp = client.post("/intake", json=payload)
    case_id = create_resp.json()["caseId"]

    delete_payload = {"clientId": case_id, "reason": "GDPR request", "actor": "unit-test"}
    delete_resp = client.post("/delete", json=delete_payload)
    assert delete_resp.status_code == 200
    assert delete_resp.json()["caseId"] == case_id

    repeat_resp = client.post("/delete", json=delete_payload)
    assert repeat_resp.status_code == 404


def _bool_from_value(value: str) -> bool:
    cleaned = (value or "").strip().lower()
    return cleaned not in {"0", "", "no", "none", "false", "nil"}


def _risk_from_row(row: Dict[str, str]) -> Dict[str, bool]:
    return {
        "suicidalThoughts": _bool_from_value(row.get("Any suicidal thoughts mentioned", "0")),
        "selfInjuriousBehaviour": _bool_from_value(row.get("Self-Injurious Behaviour", "0")),
        "psychiatricDisorders": _bool_from_value(row.get("Psychiatric Disorders", "")),
        "substanceUse": _bool_from_value(row.get("Alcohol/ drug Consumption", "")),
        "anger": _bool_from_value(row.get("Anger", "0")),
        "sleepProblem": _bool_from_value(row.get("Sleep Problem", "0")),
        "socialIsolation": _bool_from_value(row.get("Social Iscolation", "0")),
        "sadness": _bool_from_value(row.get("Sad/ Weary", "0")),
        "humiliation": _bool_from_value(row.get("Humilated", "0")),
    }


def test_dataset_row_triggers_high_risk(client: TestClient) -> None:
    dataset_path = Path("FINAL_DATASET") / "annotated_cases_training.csv"
    assert dataset_path.exists(), "Test dataset missing"

    with dataset_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    high_risk_row = next((row for row in rows if row.get("Not Suicide(0)/Suicide(1)") == "1"), None)
    assert high_risk_row is not None, "Dataset does not contain a labelled suicide case"

    payload = {
        "clientName": "Dataset Case",
        "phone": "+380661112233",
        "caseType": "health",
        "summary": high_risk_row.get("Reason", "High risk case").strip() or "High risk case",
        "consent": True,
        "urgency": "high" if _bool_from_value(high_risk_row.get("Sad/ Weary", "0")) else "medium",
        "riskIndicators": _risk_from_row(high_risk_row),
    }

    response = client.post("/intake", json=payload)
    assert response.status_code in {200, 201}
    assert response.json()["riskLevel"] == "high"


def test_lookup_services(client: TestClient) -> None:
    response = client.get("/services", params={"q": "legal"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["items"], "Expected at least one service"
    assert any("legal" in item["category"] or "legal" in ",".join(item["tags"]) for item in payload["items"])


def test_route_turn_translation(client: TestClient, monkeypatch) -> None:
    route_resp = client.post(
        "/agent/route",
        json={"text": "I need to apply for temporary protection documents."},
    )
    assert route_resp.status_code == 200
    data = route_resp.json()
    assert data["action"] in {"INTAKE", "UA_ASSISTANT", "UA_REASONER", "UA_TRANSLATOR"}

    monkeypatch.setenv("AGENTIC_TRANSLATION_OFFLINE", "1")
    translate_resp = client.post(
        "/agent/translate",
        json={"text": "Please help me with housing", "targetLanguage": "uk"},
    )
    assert translate_resp.status_code == 200
    translated = translate_resp.json()
    assert translated["translatedText"].startswith("[offline translation")


def test_route_turn_escalates_on_self_harm(client: TestClient) -> None:
    resp = client.post(
        "/agent/route",
        json={"text": "I think I might kill myself tonight"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["action"] == "ESCALATE"
    safety = payload["metadata"]["safety"]
    assert "self_harm" in safety["categories"]
    assert safety["level"] == "high"


def test_route_turn_flags_pii(client: TestClient) -> None:
    resp = client.post(
        "/agent/route",
        json={"text": "Мій номер +380631112233, будь ласка зареєструйте кейс."},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["action"] == "INTAKE"
    safety = payload["metadata"]["safety"]
    assert "phone" in safety["pii"]
    assert safety["pii"]["phone"]
