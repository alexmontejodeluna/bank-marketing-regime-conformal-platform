"""Tests for SHA-256 ledger, charts, offline Studio & Spanish docs."""

import json
from pathlib import Path

from bank_regime_ai.governance.ledger import AuditLedger

ROOT = Path(__file__).resolve().parents[1]


def test_ledger_valid_and_dense() -> None:
    res = AuditLedger(ROOT / "results" / "audit_ledger.sqlite").verify()
    assert res["valid"] is True and res["rows"] >= 60


def test_charts_studio_and_dossier_exist() -> None:
    m = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["charts"]) == 3
    for ch in m["charts"]:
        assert (ROOT / "assets" / ch).stat().st_size > 20_000
    assert (ROOT / "docs" / "index.html").stat().st_size > 5_000
    assert (ROOT / "results" / "bank_marketing_governance_dossier.md").exists()
    assert (ROOT / "examples" / "sample_lead.json").exists()
    assert (ROOT / "examples" / "sample_uci222_slice.csv").exists()


def test_docs_complete() -> None:
    for fn in ("arquitectura_bank_regime.md", "guia_docente_16h.md", "rubrica_marketing_ia.md"):
        txt = (ROOT / "docs" / fn).read_text(encoding="utf-8")
        assert len(txt) > 500 and "TODO" not in txt
