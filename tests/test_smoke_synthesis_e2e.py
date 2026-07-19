from scripts.smoke_synthesis_e2e import run_smoke


def test_disposable_synthesis_smoke_path() -> None:
    result = run_smoke("mock")

    assert result["paper_id"] == result["retrieved_paper_id"]
    assert result["search_run_id"]
    assert result["evidence_package_id"]
    assert result["provenance_persisted"] is True
    assert result["verification_status"] == "verified"
