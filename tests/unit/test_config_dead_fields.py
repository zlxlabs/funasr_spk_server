import json

from src.core.config import Config


def test_transcription_config_uses_processing_watchdog_not_dead_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("FUNASR_NOTIFICATION_ENABLED", "false")
    monkeypatch.setenv("FUNASR_AUTH_ENABLED", "false")
    monkeypatch.setattr("src.core.config.load_dotenv", lambda *args, **kwargs: None)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"transcription": {"task_max_processing_seconds": 123}}))

    config = Config.load_from_file(config_path)

    assert config.transcription.task_max_processing_seconds == 123
    assert not hasattr(config.transcription, "task_timeout_minutes")
