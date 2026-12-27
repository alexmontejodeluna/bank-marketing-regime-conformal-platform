"""Tests for 15-endpoint FastAPI service and bank-ops CLI."""

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from bank_regime_ai.api.app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_read_endpoints_ok() -> None:
    for ep in (
        "/health", "/dataset/summary", "/dataset/assertions", "/leakage/summary",
        "/models/benchmark", "/models/backtest", "/models/shift-2010", "/conformal/summary",
        "/economics/roi", "/equity/age-band", "/equity/channel",
        "/explain/global", "/explain/case", "/ledger/verify",
    ):
        r = client.get(ep)
        assert r.status_code == 200, f"{ep} -> {r.status_code}"


def test_predict_lead_endpoint() -> None:
    sample = json.loads((ROOT / "examples" / "sample_lead.json").read_text(encoding="utf-8"))
    r = client.post("/predict/lead", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["subscription_prob"] <= 1.0
    assert body["action"] in {"HITL_SUPERVISOR_TRIAGE", "CALL_PRIORITY", "SKIP_LOW_EV"}


def test_predict_lead_empty_422() -> None:
    r = client.post("/predict/lead", json={"lead_id": "BAD", "features": {}})
    assert r.status_code == 422


def test_cli_verify_saved() -> None:
    cp = subprocess.run([sys.executable, "-m", "bank_regime_ai.cli.main", "verify-saved"], cwd=ROOT, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    assert json.loads(cp.stdout)["verified"] is True


def test_cli_score_sample() -> None:
    cp = subprocess.run(
        [sys.executable, "-m", "bank_regime_ai.cli.main", "score", "examples/sample_lead.json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert cp.returncode == 0, cp.stderr
    assert 0.0 <= json.loads(cp.stdout)["subscription_prob"] <= 1.0
