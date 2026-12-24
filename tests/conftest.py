import pytest


@pytest.fixture(autouse=True)
def memoria_de_sobra(monkeypatch):
    """Los tests no dependen de la memoria libre que haya: con poca, los pasos del análisis no arrancan (a propósito)."""
    from padel import pipeline

    monkeypatch.setattr(pipeline, "free_memory_mb", lambda: 6000)
