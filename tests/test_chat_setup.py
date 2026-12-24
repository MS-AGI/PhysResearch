"""Tests for the optional local chat model consent and acquisition flow."""

from pathlib import Path

from physresearch import chat_setup


def _use_temp_config(monkeypatch, tmp_path):
    monkeypatch.setattr(chat_setup, "_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(chat_setup, "_CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(chat_setup, "_MODELS_DIR", tmp_path / "models")


def test_chat_config_round_trip_preserves_other_keys(monkeypatch, tmp_path):
    _use_temp_config(monkeypatch, tmp_path)
    chat_setup._save_config({"solver_notice_enabled": False})
    chat_setup.set_chat_enabled(True)
    assert chat_setup._load_config()["chat_enabled"] is True
    assert chat_setup._load_config()["solver_notice_enabled"] is False
    chat_setup.reset_chat_consent()
    assert chat_setup._load_config() == {"solver_notice_enabled": False}


def test_explicit_override_and_environment_override(monkeypatch, tmp_path):
    _use_temp_config(monkeypatch, tmp_path)
    monkeypatch.setattr(chat_setup, "get_chat_model_path", lambda: Path("existing.gguf"))
    monkeypatch.setenv("PHYSRESEARCH_ENABLE_CHAT", "no")
    assert chat_setup.ensure_chat_consent(enable=True)
    assert chat_setup.ensure_chat_consent(enable=False, persist=True) is False
    assert chat_setup._load_config()["chat_enabled"] is False
    assert chat_setup.ensure_chat_consent() is False


def test_noninteractive_defaults_off_without_prompt(monkeypatch, capsys):
    monkeypatch.delenv("PHYSRESEARCH_ENABLE_CHAT", raising=False)
    monkeypatch.setenv("PHYSRESEARCH_NO_PROMPT", "1")
    monkeypatch.setattr(chat_setup, "_load_config", lambda: {})
    assert chat_setup.ensure_chat_consent(quiet=True) is False
    assert capsys.readouterr().out == ""


def test_existing_user_model_path_skips_download(monkeypatch, tmp_path):
    model = tmp_path / "user-model.gguf"
    model.write_bytes(b"model")
    monkeypatch.setenv("PHYSRESEARCH_CHAT_MODEL_PATH", str(model))
    assert chat_setup.get_chat_model_path() == model


def test_failed_model_download_disables_chat_without_erasing_consent(monkeypatch, tmp_path):
    _use_temp_config(monkeypatch, tmp_path)
    monkeypatch.setattr(chat_setup, "get_chat_model_path", lambda: None)
    assert chat_setup.ensure_chat_consent(enable=True) is False
