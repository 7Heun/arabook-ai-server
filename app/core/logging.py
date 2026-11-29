"""로깅 설정.

모든 로그 줄에 요청 ID(`app.core.context`)를 붙인다. 요청 밖에서 난 로그
(스케줄러, 스크립트)는 `-`로 찍힌다.
"""

from __future__ import annotations

import logging

from app.core.context import NO_REQUEST_ID, get_request_id

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] [req=%(request_id)s] %(message)s"


class RequestIdFilter(logging.Filter):
    """레코드마다 `request_id` 필드를 채운다.

    포맷 문자열이 `%(request_id)s`를 요구하므로, 이 필터가 없는 레코드는 로그를
    찍는 순간 예외가 난다. 그래서 값이 없으면 `-`를 넣고 항상 통과시킨다.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id() or NO_REQUEST_ID
        return True


def _attach_filter() -> None:
    """root 핸들러에 요청 ID 필터를 한 번만 붙인다.

    `basicConfig`는 이미 핸들러가 있으면 아무 일도 하지 않으므로(재호출 시),
    핸들러는 root에서 찾아 필터만 보강한다.
    """
    for handler in logging.getLogger().handlers:
        if not any(isinstance(item, RequestIdFilter) for item in handler.filters):
            handler.addFilter(RequestIdFilter())


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=LOG_FORMAT,
    )
    _attach_filter()
    # chromadb/httpx는 기본이 INFO라 요청마다 로그가 쏟아진다.
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    # chromadb 0.5.x는 anonymized_telemetry=False 여도 posthog capture를 시도해
    # ERROR("capture() takes 1 positional argument but 3 were given")를 남긴다.
    # 네트워크 호출도 없고 동작에 영향이 없는 라이브러리 내부 오류라, 이 로거만
    # 올려서 진짜 경고가 묻히지 않게 한다.
    logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
