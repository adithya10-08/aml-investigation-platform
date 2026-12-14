"""End-to-end smoke test on the synthetic sample. Needs Postgres (runs in CI).

Skipped automatically when no database is reachable.
"""

import os
import subprocess
import sys

import pytest
from sqlalchemy import text


def _db_ok() -> bool:
    try:
        from aml.db.session import get_engine

        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _db_ok(), reason="Postgres not available")


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    env = {**os.environ, "EMBED_MODEL": "hash"}
    subprocess.run([sys.executable, "-m", "aml.pipeline", "--sample", "--tune", "0"],
                   check=True, env=env)


def test_api_end_to_end(pipeline, monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "hash")
    from aml.rag import embed

    embed.get_embedder.cache_clear()
    monkeypatch.setattr(embed.settings, "embed_model", "hash")
    from fastapi.testclient import TestClient

    from api.main import app

    c = TestClient(app)
    assert c.get("/stats").json()["alerts"] > 0
    alert = c.get("/alerts?limit=1").json()[0]
    assert alert["reasons"], "alerts must carry SHAP reasons"
    acct = alert["from_account"]
    assert c.get(f"/accounts/{acct}").status_code == 200
    assert c.get(f"/accounts/{acct}/network").json()["edges"]
    case = c.post("/cases", json={"title": "smoke", "account_id": acct,
                                  "alert_ids": [alert["alert_id"]]}).json()
    assert c.patch(f"/cases/{case['case_id']}", json={"status": "escalated"}).status_code == 200
    # assistant without an LLM falls back to listing evidence, never inventing it
    r = c.post("/assistant", json={"question": "Why was this flagged?",
                                   "alert_id": alert["alert_id"]}).json()
    types = {e["source_type"] for e in r["evidence"]}
    assert {"RECORD", "PREDICTION"} <= types
    report = c.get(f"/cases/{case['case_id']}/report?ai_summary=false").text
    assert "SYNTHETIC" in report and acct in report
