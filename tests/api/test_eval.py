"""Unit and integration tests for GET /api/eval routes.

Governed by docs/SPECIFICATION.md Section 7.2.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


def test_get_latest_eval_summary(client: TestClient) -> None:
    """Test GET /api/eval/latest returns EvalSummary from results.json."""
    mock_results = Path("eval/results.json")
    if mock_results.is_file():
        res = client.get("/api/eval/latest")
        assert res.status_code == 200
        data = res.json()
        assert "run_id" in data
        assert "mode" in data
        assert "systems" in data
        assert "metrics" in data
        assert isinstance(data["metrics"], dict)
        assert "scenarios" in data
        assert "questions" in data


def test_get_latest_eval_not_found(client: TestClient) -> None:
    """Test GET /api/eval/latest returns 404 when results file is missing."""
    with patch(
        "memorymesh.api.routers.eval.get_results_path",
        return_value=Path("nonexistent.json"),
    ):
        res = client.get("/api/eval/latest")
        assert res.status_code == 404
        assert res.json()["error"]["code"] == "not_found"


def test_get_latest_eval_report(client: TestClient) -> None:
    """Test GET /api/eval/latest/report returns Markdown content."""
    mock_report = Path("eval/report.md")
    if mock_report.is_file():
        res = client.get("/api/eval/latest/report")
        assert res.status_code == 200
        assert "text/markdown" in res.headers["content-type"]
        assert len(res.text) > 0


def test_get_latest_eval_report_not_found(client: TestClient) -> None:
    """Test GET /api/eval/latest/report returns 404 when report file is missing."""
    with patch("memorymesh.api.routers.eval.get_report_path", return_value=Path("nonexistent.md")):
        res = client.get("/api/eval/latest/report")
        assert res.status_code == 404
        assert res.json()["error"]["code"] == "not_found"


def test_get_latest_eval_malformed_json(client: TestClient, tmp_path: Path) -> None:
    """Test GET /api/eval/latest returns 500 when results file is malformed JSON."""
    bad_file = tmp_path / "bad_results.json"
    bad_file.write_text("{ this is not valid json }", encoding="utf-8")
    with patch("memorymesh.api.routers.eval.get_results_path", return_value=bad_file):
        res = client.get("/api/eval/latest")
        assert res.status_code == 500
        data = res.json()
        assert data["error"]["code"] == "internal"
        # Ensure no filesystem path leaked
        assert str(bad_file) not in data["error"]["message"]


def test_get_latest_eval_report_unreadable(client: TestClient, tmp_path: Path) -> None:
    """Test GET /api/eval/latest/report returns 500 when report file read fails."""
    report_file = tmp_path / "report.md"
    report_file.write_text("Valid markdown", encoding="utf-8")
    with (
        patch("memorymesh.api.routers.eval.get_report_path", return_value=report_file),
        patch.object(Path, "read_text", side_effect=OSError("Disk I/O error")),
    ):
        res = client.get("/api/eval/latest/report")
        assert res.status_code == 500
        data = res.json()
        assert data["error"]["code"] == "internal"


def test_get_latest_eval_systems_distinct_and_metrics_not_overwritten(
    client: TestClient,
) -> None:
    """Verify all four canonical evaluation systems remain distinct without overwriting."""
    mock_results = Path("eval/results.json")
    if not mock_results.is_file():
        pytest.skip("eval/results.json not present on disk")

    res = client.get("/api/eval/latest")
    assert res.status_code == 200
    data = res.json()

    # All four distinct systems must be present
    expected_systems = [
        "B0 (naive RAG)",
        "MM (structured)",
        "MM (engine-only)",
        "MM (e2e)",
    ]
    for sys_name in expected_systems:
        assert sys_name in data["systems"], f"System {sys_name} missing from systems list"

    assert len(data["systems"]) == 4, f"Expected 4 systems, got: {data['systems']}"

    # Metric values must not overwrite each other
    metrics = data["metrics"]
    assert "current_accuracy" in metrics
    curr = metrics["current_accuracy"]
    assert curr["B0 (naive RAG)"] == pytest.approx(0.5849, abs=0.01)
    assert curr["MM (structured)"] == pytest.approx(1.0, abs=0.01)
    assert curr["MM (engine-only)"] == pytest.approx(1.0, abs=0.01)
    assert curr["MM (e2e)"] == pytest.approx(0.8490, abs=0.01)

    # Prove MM (structured) != MM (e2e) were not collapsed into single value
    assert curr["MM (structured)"] != curr["MM (e2e)"]


def test_get_latest_eval_collision_avoidance_with_synthetic_fixture(
    client: TestClient, tmp_path: Path
) -> None:
    """Verify synthetic systems sharing system_id do not collide or overwrite metrics."""
    import json

    synthetic = {
        "run_id": "test_run_synth",
        "timestamp": "20261121_120000",
        "mode": "all",
        "scenario_count": 10,
        "question_count": 20,
        "metrics": {
            "Sys A (Variant 1)": {
                "system_id": "SHARED_ID",
                "system_name": "Variant 1",
                "current_accuracy": 0.95,
                "latency_ms": 15.0,
            },
            "Sys B (Variant 2)": {
                "system_id": "SHARED_ID",
                "system_name": "Variant 2",
                "current_accuracy": 0.65,
                "latency_ms": 42.0,
            },
        },
    }
    synth_file = tmp_path / "synthetic_results.json"
    synth_file.write_text(json.dumps(synthetic), encoding="utf-8")

    with patch("memorymesh.api.routers.eval.get_results_path", return_value=synth_file):
        res = client.get("/api/eval/latest")
        assert res.status_code == 200
        data = res.json()

        assert len(data["systems"]) == 2
        assert "Sys A (Variant 1)" in data["systems"]
        assert "Sys B (Variant 2)" in data["systems"]

        curr = data["metrics"]["current_accuracy"]
        assert curr["Sys A (Variant 1)"] == pytest.approx(0.95)
        assert curr["Sys B (Variant 2)"] == pytest.approx(0.65)
        assert curr["Sys A (Variant 1)"] != curr["Sys B (Variant 2)"]
