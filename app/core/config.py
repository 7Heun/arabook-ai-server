"""환경 설정.

기존 코드는 모듈을 import하는 순간 `os.getenv`를 읽고 OpenAI 클라이언트를 만들어
API 키가 없으면 import 자체가 실패했다. 여기서는 설정을 한 곳에서 **호출 시점에**
읽어, 테스트나 문서 생성처럼 외부 연결이 필요 없는 작업이 키 없이도 돌게 한다.

값 검증은 설정을 읽는 시점에 한다. 숫자 환경 변수에 오타가 있으면 기존에는
`ValueError: invalid literal for int()`만 남아 어느 변수인지 알 수 없었고,
재정렬 가중치가 범위를 벗어나면 **요청마다** 500이 났다. 지금은 시작 시점에
변수 이름과 함께 `ConfigurationError`로 실패한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import overload

from dotenv import load_dotenv

from app.core.errors import ConfigurationError

# .env 파일이 있으면 로드한다 (없으면 조용히 넘어간다).
load_dotenv()


@overload
def _env_str(name: str, default: str) -> str: ...


@overload
def _env_str(name: str, default: None = None) -> str | None: ...


def _env_str(name: str, default: str | None = None) -> str | None:
    """문자열 환경 변수. 빈 값/공백만 있는 값은 '설정하지 않음'으로 본다.

    기본값을 문자열로 주면 반환값도 항상 문자열이다(오버로드). 이렇게 두어야
    `from_env()`가 기본값 있는 설정 필드에 `None`을 넣지 않는다는 것을 타입으로
    확인할 수 있다.
    """
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_bool(name: str, default: bool) -> bool:
    value = _env_str(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_number(
    name: str,
    default: float | int,
    cast,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | int:
    """숫자 환경 변수를 읽고 범위까지 확인한다(오타는 변수 이름과 함께 실패)."""
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"환경 변수 {name} 값을 숫자로 읽을 수 없습니다: {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"환경 변수 {name}는 {minimum} 이상이어야 합니다: {value}")
    if maximum is not None and value > maximum:
        raise ConfigurationError(f"환경 변수 {name}는 {maximum} 이하여야 합니다: {value}")
    return value


@dataclass(frozen=True)
class DatabaseSettings:
    ssh_host: str | None
    ssh_port: int
    ssh_username: str | None
    ssh_private_key: str | None
    mysql_host: str | None
    username: str | None
    password: str | None
    database: str | None
    #: 접속/쿼리 타임아웃(초). 없으면 pymysql 기본값(무한 대기)을 쓴다.
    connect_timeout: int = 10
    read_timeout: int = 30

    @property
    def configured(self) -> bool:
        return all(
            [
                self.ssh_host,
                self.ssh_username,
                self.ssh_private_key,
                self.mysql_host,
                self.username,
                self.database,
            ]
        )


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None = None
    openai_chat_model: str = "gpt-4"
    openai_embedding_model: str = "text-embedding-ada-002"
    # OpenAI 호출 상한. 기존에는 SDK 기본값(600초)이라, OpenAI가 응답하지 않는 동안
    # 워커 하나가 10분씩 묶였다. 재시도는 SDK가 429/5xx에서만 한다.
    openai_timeout_seconds: float = 20.0
    openai_max_retries: int = 2
    aladin_ttbkey: str | None = None
    chroma_persist_directory: str = "./chroma_db"
    chroma_collection_name: str = "books"
    categories_path: str = "categories.txt"
    http_timeout_seconds: float = 10.0
    #: 외부 GET 재시도 횟수(최초 시도 제외). 0이면 재시도하지 않는다.
    http_retry_total: int = 2
    scheduler_enabled: bool = True
    log_level: str = "INFO"
    # 추천 재정렬 (app/services/reranking.py). 기본값은 사전 고정값이며,
    # 평가셋으로 튜닝한 값이 아니다. 바꾸면 추천 결과가 달라진다.
    recommend_pool_size: int = 20
    recommend_category_weight: float = 0.15
    recommend_mmr_lambda: float = 0.85
    # 이미 추천한 책을 후보에서 빼는 기간(일). 0이면 제외하지 않는다.
    recommend_exclude_recent_days: int = 30
    database: DatabaseSettings = DatabaseSettings(None, 22, None, None, None, None, None, None)

    def __post_init__(self) -> None:
        """교차 검증. 재정렬 값은 요청마다 쓰이므로 시작 시점에 막는다."""
        if self.recommend_pool_size < 1:
            raise ConfigurationError(
                f"환경 변수 RECOMMEND_POOL_SIZE는 1 이상이어야 합니다: {self.recommend_pool_size}"
            )
        if not 0.0 <= self.recommend_category_weight <= 1.0:
            raise ConfigurationError(
                "환경 변수 RECOMMEND_CATEGORY_WEIGHT는 0~1이어야 합니다: "
                f"{self.recommend_category_weight}"
            )
        if not 0.0 < self.recommend_mmr_lambda <= 1.0:
            raise ConfigurationError(
                "환경 변수 RECOMMEND_MMR_LAMBDA는 0보다 크고 1 이하여야 합니다: "
                f"{self.recommend_mmr_lambda}"
            )
        if self.recommend_exclude_recent_days < 0:
            raise ConfigurationError(
                "환경 변수 RECOMMEND_EXCLUDE_RECENT_DAYS는 0 이상이어야 합니다: "
                f"{self.recommend_exclude_recent_days}"
            )
        if self.openai_timeout_seconds <= 0:
            raise ConfigurationError(
                "환경 변수 OPENAI_TIMEOUT_SECONDS는 0보다 커야 합니다: "
                f"{self.openai_timeout_seconds}"
            )
        if self.openai_max_retries < 0:
            raise ConfigurationError(
                "환경 변수 OPENAI_MAX_RETRIES는 0 이상이어야 합니다: " f"{self.openai_max_retries}"
            )
        if self.http_timeout_seconds <= 0:
            raise ConfigurationError(
                "환경 변수 HTTP_TIMEOUT_SECONDS는 0보다 커야 합니다: "
                f"{self.http_timeout_seconds}"
            )
        if self.http_retry_total < 0:
            raise ConfigurationError(
                f"환경 변수 HTTP_RETRY_TOTAL은 0 이상이어야 합니다: {self.http_retry_total}"
            )

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            openai_api_key=_env_str("OPENAI_API_KEY"),
            openai_chat_model=_env_str("OPENAI_CHAT_MODEL", "gpt-4"),
            openai_embedding_model=_env_str("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002"),
            openai_timeout_seconds=float(
                _env_number("OPENAI_TIMEOUT_SECONDS", 20.0, float, minimum=0.1)
            ),
            openai_max_retries=int(
                _env_number("OPENAI_MAX_RETRIES", 2, int, minimum=0, maximum=10)
            ),
            aladin_ttbkey=_env_str("ALADIN_TTBKEY"),
            chroma_persist_directory=_env_str("CHROMA_PERSIST_DIRECTORY", "./chroma_db"),
            chroma_collection_name=_env_str("CHROMA_COLLECTION_NAME", "books"),
            categories_path=_env_str("CATEGORIES_PATH", "categories.txt"),
            http_timeout_seconds=float(
                _env_number("HTTP_TIMEOUT_SECONDS", 10.0, float, minimum=0.1)
            ),
            http_retry_total=int(_env_number("HTTP_RETRY_TOTAL", 2, int, minimum=0, maximum=10)),
            scheduler_enabled=_env_bool("SCHEDULER_ENABLED", True),
            log_level=_env_str("LOG_LEVEL", "INFO").upper(),
            recommend_pool_size=int(_env_number("RECOMMEND_POOL_SIZE", 20, int, minimum=1)),
            recommend_category_weight=float(
                _env_number("RECOMMEND_CATEGORY_WEIGHT", 0.15, float, minimum=0.0, maximum=1.0)
            ),
            recommend_mmr_lambda=float(
                _env_number("RECOMMEND_MMR_LAMBDA", 0.85, float, minimum=0.0, maximum=1.0)
            ),
            recommend_exclude_recent_days=int(
                _env_number("RECOMMEND_EXCLUDE_RECENT_DAYS", 30, int, minimum=0)
            ),
            database=DatabaseSettings(
                ssh_host=_env_str("SSH_TUNNEL_HOST_ADDRESS"),
                ssh_port=int(
                    _env_number("SSH_TUNNEL_HOST_PORT", 22, int, minimum=1, maximum=65535)
                ),
                ssh_username=_env_str("SSH_USERNAME"),
                ssh_private_key=_env_str("SSH_PRIVATE_KEY"),
                mysql_host=_env_str("MYSQL_SERVER_HOST"),
                username=_env_str("DB_USERNAME"),
                password=os.getenv("DB_PASSWORD"),
                database=_env_str("DB_DATABASE_NAME"),
                connect_timeout=int(
                    _env_number("DB_CONNECT_TIMEOUT_SECONDS", 10, int, minimum=1, maximum=60)
                ),
                read_timeout=int(
                    _env_number("DB_READ_TIMEOUT_SECONDS", 30, int, minimum=1, maximum=600)
                ),
            ),
        )

    @property
    def categories_file(self) -> Path:
        return Path(self.categories_path)

    def require_openai_key(self) -> str:
        if not self.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
        return self.openai_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def reset_settings_cache() -> None:
    """테스트에서 환경 변수를 바꾼 뒤 설정을 다시 읽기 위한 헬퍼."""
    get_settings.cache_clear()
