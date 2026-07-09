from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import scripts.download_beir as download_beir_module
import scripts.profile_index_memory as profile_index_memory_module
import scripts.run_self_consistency as run_self_consistency_module

from sciquery.retrieval.base import BaseRetriever, RetrievalMode, RetrievedItem


class FakeRetriever(BaseRetriever):
    def __init__(self, scripted: dict[str, list[str]]) -> None:
        self.scripted = scripted

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int = 10,
        filters: dict | None = None,
        max_hops: int = 2,
    ) -> list[RetrievedItem]:
        del mode, filters, max_hops
        return [
            RetrievedItem(paper_id=paper_id, text=paper_id, score=1.0 / (index + 1))
            for index, paper_id in enumerate(self.scripted.get(query, [])[:top_k])
        ]


class _FakeSessionCtx:
    def __init__(self, papers: list[SimpleNamespace]) -> None:
        self._papers = papers

    def __enter__(self) -> _FakeSessionCtx:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def scalars(self, _stmt: object) -> SimpleNamespace:
        return SimpleNamespace(all=lambda: self._papers)


# --- run_self_consistency.py -------------------------------------------------


def test_run_self_consistency_cli_writes_report_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    papers = [
        SimpleNamespace(paper_id="p1", title="One", abstract="Neural retrieval search."),
        SimpleNamespace(paper_id="p2", title="Two", abstract="Citation graph search."),
    ]
    fake_state = SimpleNamespace(
        session_factory=lambda: _FakeSessionCtx(papers),
        retriever=FakeRetriever({"neural retrieval search": ["p1"]}),
        llm_provider=None,
    )
    monkeypatch.setattr(run_self_consistency_module, "AppState", lambda: fake_state)

    reports_dir = tmp_path / "reports"
    output_path = run_self_consistency_module.run_self_consistency_cli(
        sample_size=2,
        mode=RetrievalMode.hybrid,
        k=2,
        seed=1,
        use_llm=False,
        reports_dir=reports_dir,
    )

    assert output_path == reports_dir / f"self_consistency_{RetrievalMode.hybrid}.md"
    content = output_path.read_text(encoding="utf-8")
    assert "self_consistency" in content
    assert "```json" in content


def test_run_self_consistency_cli_uses_llm_provider_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    real_run_self_consistency = run_self_consistency_module.run_self_consistency

    def _spy(*args: object, **kwargs: object) -> dict:
        captured["llm_provider"] = kwargs.get("llm_provider")
        return real_run_self_consistency(*args, **kwargs)

    monkeypatch.setattr(run_self_consistency_module, "run_self_consistency", _spy)
    sentinel_provider = object()
    fake_state = SimpleNamespace(
        session_factory=lambda: _FakeSessionCtx([]),
        retriever=FakeRetriever({}),
        llm_provider=sentinel_provider,
    )
    monkeypatch.setattr(run_self_consistency_module, "AppState", lambda: fake_state)

    run_self_consistency_module.run_self_consistency_cli(
        sample_size=1,
        mode=RetrievalMode.hybrid,
        k=1,
        seed=1,
        use_llm=True,
        reports_dir=tmp_path / "reports",
    )

    assert captured["llm_provider"] is sentinel_provider


def test_run_self_consistency_main_parses_args_and_defaults(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured: dict[str, object] = {}

    def _fake_cli(**kwargs: object) -> Path:
        captured.update(kwargs)
        return Path("reports/out.md")

    monkeypatch.setattr(run_self_consistency_module, "run_self_consistency_cli", _fake_cli)
    monkeypatch.setattr(sys, "argv", ["run_self_consistency.py"])

    run_self_consistency_module.main()

    assert captured["sample_size"] == 50
    assert captured["mode"] == RetrievalMode.hybrid
    assert captured["k"] == 10
    assert captured["seed"] == 13
    assert captured["use_llm"] is False
    assert captured["reports_dir"] == Path("reports")
    assert "reports/out.md" in capsys.readouterr().out


def test_run_self_consistency_main_rejects_invalid_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["run_self_consistency.py", "--mode", "not-a-mode"])
    with pytest.raises(SystemExit) as exc_info:
        run_self_consistency_module.main()
    assert exc_info.value.code == 2


# --- profile_index_memory.py -------------------------------------------------


def test_profile_index_memory_main_threads_args_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured: dict[str, object] = {}

    def _fake_profile(*, dim: int, seed: int) -> list[dict[str, float | int]]:
        captured["dim"] = dim
        captured["seed"] = seed
        return [
            {
                "docs": 1,
                "dim": dim,
                "index_count": 1,
                "index_capacity": 1,
                "rss_before_mb": 0.0,
                "rss_after_mb": 0.0,
                "rss_delta_mb": 0.0,
            }
        ]

    monkeypatch.setattr(profile_index_memory_module, "profile_index_memory", _fake_profile)
    monkeypatch.setattr(
        sys,
        "argv",
        ["profile_index_memory.py", "--dim", "16", "--seed", "5", "--reports-dir", str(tmp_path)],
    )

    profile_index_memory_module.main()

    assert captured == {"dim": 16, "seed": 5}
    out_path = tmp_path / "index_memory_profile.md"
    assert out_path.exists()
    assert "| docs | dim |" in out_path.read_text(encoding="utf-8")
    assert str(out_path) in capsys.readouterr().out


def test_profile_index_memory_main_defaults_dim_to_768(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def _fake_profile(*, dim: int, seed: int) -> list[dict[str, float | int]]:
        captured["dim"] = dim
        return []

    monkeypatch.setattr(profile_index_memory_module, "profile_index_memory", _fake_profile)
    monkeypatch.setattr(
        sys, "argv", ["profile_index_memory.py", "--reports-dir", str(tmp_path)]
    )

    profile_index_memory_module.main()

    assert captured["dim"] == 768


def test_rss_mb_non_darwin_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_index_memory_module, "platform", "linux")
    value = profile_index_memory_module.rss_mb()
    assert value >= 0.0


# --- download_beir.py --------------------------------------------------------


def test_validate_name_rejects_unknown_dataset() -> None:
    with pytest.raises(ValueError, match="dataset must be one of"):
        download_beir_module.dataset_url("not-a-real-dataset")


def test_download_dataset_zip_streams_response_to_destination(tmp_path: Path) -> None:
    class _FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self):
            yield b"chunk-1"
            yield b"chunk-2"

    class _FakeStreamCtx:
        def __enter__(self) -> _FakeResponse:
            return _FakeResponse()

        def __exit__(self, *exc_info: object) -> bool:
            return False

    class _FakeClient:
        def __init__(self) -> None:
            self.requested_url: str | None = None
            self.closed = False

        def stream(self, method: str, url: str) -> _FakeStreamCtx:
            assert method == "GET"
            self.requested_url = url
            return _FakeStreamCtx()

        def close(self) -> None:
            self.closed = True

    client = _FakeClient()
    destination = tmp_path / "out" / "scifact.zip"

    result = download_beir_module.download_dataset_zip("scifact", destination, client=client)

    assert result == destination
    assert destination.read_bytes() == b"chunk-1chunk-2"
    assert client.requested_url == download_beir_module.dataset_url("scifact")
    # An externally supplied client is left open for the caller to manage.
    assert client.closed is False


@pytest.mark.xfail(
    reason=(
        "genuine bug: when a dataset zip extracts flat (no nested "
        "'<name>/' directory), extract_zip returns the shared benchmarks "
        "root itself as `extracted`. download_beir_dataset then tries "
        "extracted.rename(directory) where directory is a subdirectory of "
        "extracted, which raises OSError('Invalid argument') on POSIX "
        "because you cannot rename a directory into its own descendant."
    ),
    strict=True,
)
def test_download_beir_dataset_renames_flat_extraction_into_target_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_download(name: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("corpus.jsonl", "{}\n")
        return destination

    monkeypatch.setattr(download_beir_module, "download_dataset_zip", _fake_download)

    root = tmp_path / "benchmarks"
    result = download_beir_module.download_beir_dataset("scifact", root)

    assert result == root / "scifact"
    assert (result / "corpus.jsonl").exists()


def test_download_beir_main_invokes_download_and_prints_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured: dict[str, object] = {}

    def _fake_download(name: str, root: Path) -> Path:
        captured["name"] = name
        captured["root"] = root
        return root / name

    monkeypatch.setattr(download_beir_module, "download_beir_dataset", _fake_download)
    monkeypatch.setattr(sys, "argv", ["download_beir.py", "scifact"])

    download_beir_module.main()

    assert captured["name"] == "scifact"
    assert captured["root"] == Path("data/benchmarks")
    assert "scifact" in capsys.readouterr().out


def test_download_beir_main_rejects_unknown_dataset_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["download_beir.py", "not-a-real-dataset"])
    with pytest.raises(SystemExit) as exc_info:
        download_beir_module.main()
    assert exc_info.value.code == 2
