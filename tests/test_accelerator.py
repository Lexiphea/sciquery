from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from sciquery.accelerator import resolve_device
from sciquery.api.container import AppState
from sciquery.config import Settings


def _torch(*, cuda: bool, mps: bool) -> SimpleNamespace:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


def test_resolve_device_prefers_cuda(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=True, mps=True))

    assert resolve_device() == "cuda"


def test_resolve_device_uses_mps_without_cuda(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=True))

    assert resolve_device("auto") == "mps"


def test_resolve_device_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=False))

    assert resolve_device() == "cpu"


def test_resolve_device_honors_explicit_override() -> None:
    assert resolve_device("cuda:1") == "cuda:1"


def test_app_state_propagates_global_and_reranker_devices(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=str(tmp_path),
        index_dir=str(tmp_path / "index"),
        model_device="mps",
        cross_encoder_device="cuda:1",
    )
    state = AppState(settings=settings)

    assert state.embedder.device == "mps"
    assert state.general_embedder.device == "mps"
    assert state.reranker.device == "cuda:1"
