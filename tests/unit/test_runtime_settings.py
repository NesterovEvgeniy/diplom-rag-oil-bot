from src.settings import Settings


def test_settings_reads_safe_defaults_without_env_file(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    monkeypatch.delenv("SOURCE_VIEWER_BASE_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.telegram_bot_token == ""
    assert settings.qdrant_collection == "aroma_chunks"
    assert settings.source_viewer_base_url == "http://127.0.0.1:8000"


def test_settings_reads_explicit_runtime_env(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION", "aroma_chunks_bge_m3_extended_v1")
    monkeypatch.setenv("SOURCE_VIEWER_BASE_URL", "http://127.0.0.1:8000")

    settings = Settings(_env_file=None)

    assert settings.qdrant_collection == "aroma_chunks_bge_m3_extended_v1"
    assert settings.source_viewer_base_url == "http://127.0.0.1:8000"
