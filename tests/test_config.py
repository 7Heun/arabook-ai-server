"""환경 설정 테스트.

설정 오류는 시작 시점에 변수 이름과 함께 드러나야 한다(요청마다 500이 아니라).
"""

from __future__ import annotations

import pytest

from app.core.config import Settings, get_settings, reset_settings_cache
from app.core.errors import ConfigurationError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """설정을 읽기 전에 관련 환경 변수를 모두 지운다(테스트 간 간섭 방지)."""
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_CHAT_MODEL",
        "OPENAI_EMBEDDING_MODEL",
        "OPENAI_TIMEOUT_SECONDS",
        "OPENAI_MAX_RETRIES",
        "ALADIN_TTBKEY",
        "CHROMA_PERSIST_DIRECTORY",
        "CHROMA_COLLECTION_NAME",
        "CATEGORIES_PATH",
        "HTTP_TIMEOUT_SECONDS",
        "HTTP_RETRY_TOTAL",
        "DB_CONNECT_TIMEOUT_SECONDS",
        "DB_READ_TIMEOUT_SECONDS",
        "LOG_LEVEL",
        "RECOMMEND_POOL_SIZE",
        "RECOMMEND_CATEGORY_WEIGHT",
        "RECOMMEND_MMR_LAMBDA",
        "RECOMMEND_EXCLUDE_RECENT_DAYS",
        "SSH_TUNNEL_HOST_ADDRESS",
        "SSH_TUNNEL_HOST_PORT",
        "SSH_USERNAME",
        "SSH_PRIVATE_KEY",
        "MYSQL_SERVER_HOST",
        "DB_USERNAME",
        "DB_PASSWORD",
        "DB_DATABASE_NAME",
    ):
        monkeypatch.delenv(name, raising=False)
    reset_settings_cache()
    yield
    reset_settings_cache()


def test_defaults_match_documented_values():
    settings = Settings.from_env()
    assert settings.recommend_pool_size == 20
    assert settings.recommend_category_weight == 0.15
    assert settings.recommend_mmr_lambda == 0.85
    assert settings.recommend_exclude_recent_days == 30
    assert settings.openai_timeout_seconds == 20.0
    assert settings.openai_max_retries == 2
    assert settings.http_timeout_seconds == 10.0


def test_empty_string_means_unset_not_zero(monkeypatch):
    """`RECOMMEND_EXCLUDE_RECENT_DAYS=`(빈 값)는 '제외 끔(0)'이 아니라 기본값이어야 한다."""
    monkeypatch.setenv("RECOMMEND_EXCLUDE_RECENT_DAYS", "")
    monkeypatch.setenv("RECOMMEND_POOL_SIZE", "   ")
    settings = Settings.from_env()
    assert settings.recommend_exclude_recent_days == 30
    assert settings.recommend_pool_size == 20


def test_zero_disables_exclusion_explicitly(monkeypatch):
    monkeypatch.setenv("RECOMMEND_EXCLUDE_RECENT_DAYS", "0")
    assert Settings.from_env().recommend_exclude_recent_days == 0


@pytest.mark.parametrize(
    "name, value",
    [
        ("RECOMMEND_POOL_SIZE", "스무개"),
        ("OPENAI_TIMEOUT_SECONDS", "20s"),
        ("HTTP_TIMEOUT_SECONDS", "십초"),
    ],
)
def test_non_numeric_value_names_the_variable(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as caught:
        Settings.from_env()
    assert name in str(caught.value)


@pytest.mark.parametrize(
    "name, value",
    [
        ("RECOMMEND_POOL_SIZE", "0"),
        ("RECOMMEND_CATEGORY_WEIGHT", "1.5"),
        ("RECOMMEND_CATEGORY_WEIGHT", "-0.1"),
        ("RECOMMEND_MMR_LAMBDA", "0"),
        ("RECOMMEND_MMR_LAMBDA", "1.2"),
        ("RECOMMEND_EXCLUDE_RECENT_DAYS", "-1"),
        ("OPENAI_TIMEOUT_SECONDS", "0"),
        ("OPENAI_MAX_RETRIES", "-1"),
        ("HTTP_TIMEOUT_SECONDS", "0"),
    ],
)
def test_out_of_range_value_is_rejected_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as caught:
        Settings.from_env()
    assert name in str(caught.value)


def test_bool_env_parsing(monkeypatch):
    monkeypatch.setenv("SCHEDULER_ENABLED", "FALSE")
    assert Settings.from_env().scheduler_enabled is False
    monkeypatch.setenv("SCHEDULER_ENABLED", "yes")
    assert Settings.from_env().scheduler_enabled is True
    monkeypatch.setenv("SCHEDULER_ENABLED", "아마도")
    assert Settings.from_env().scheduler_enabled is False


def test_blank_openai_key_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    settings = Settings.from_env()
    assert settings.openai_api_key is None
    with pytest.raises(ConfigurationError):
        settings.require_openai_key()


def test_database_configured_requires_every_field(monkeypatch):
    assert Settings.from_env().database.configured is False
    for name, value in (
        ("SSH_TUNNEL_HOST_ADDRESS", "bastion.example.com"),
        ("SSH_USERNAME", "deploy"),
        ("SSH_PRIVATE_KEY", "/keys/id_rsa"),
        ("MYSQL_SERVER_HOST", "10.0.0.5"),
        ("DB_USERNAME", "arabook"),
        ("DB_DATABASE_NAME", "arabook"),
    ):
        monkeypatch.setenv(name, value)
    assert Settings.from_env().database.configured is True
    # 비밀번호는 '설정 여부' 판단에 넣지 않는다(빈 비밀번호 계정도 있음).
    assert Settings.from_env().database.password is None


def test_settings_are_cached_until_reset(monkeypatch):
    first = get_settings()
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    assert get_settings() is first
    reset_settings_cache()
    assert get_settings().openai_chat_model == "gpt-4o-mini"


def test_http_retry_and_db_timeouts_have_defaults():
    settings = Settings.from_env()
    assert settings.http_retry_total == 2
    assert settings.database.connect_timeout == 10
    assert settings.database.read_timeout == 30


def test_http_retry_and_db_timeouts_can_be_overridden(monkeypatch):
    monkeypatch.setenv("HTTP_RETRY_TOTAL", "0")
    monkeypatch.setenv("DB_CONNECT_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("DB_READ_TIMEOUT_SECONDS", "5")
    settings = Settings.from_env()
    assert settings.http_retry_total == 0
    assert settings.database.connect_timeout == 3
    assert settings.database.read_timeout == 5


@pytest.mark.parametrize(
    "name, value",
    [
        ("HTTP_RETRY_TOTAL", "-1"),
        ("HTTP_RETRY_TOTAL", "11"),
        ("DB_CONNECT_TIMEOUT_SECONDS", "0"),
        ("DB_CONNECT_TIMEOUT_SECONDS", "61"),
        ("DB_READ_TIMEOUT_SECONDS", "0"),
        ("DB_READ_TIMEOUT_SECONDS", "601"),
    ],
)
def test_new_numeric_settings_are_validated(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as caught:
        Settings.from_env()
    assert name in str(caught.value)
