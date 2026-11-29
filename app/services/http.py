"""외부 HTTP 세션 (알라딘·교보문고).

기존에는 `requests.Session()`을 그대로 썼다. 그러면 429/5xx나 순간적인 연결 끊김에서
**그 요청은 곧바로 실패**하고, 스케줄러는 다음 주기(내일/다음 달)까지 기다려야 했다.

여기서는 urllib3의 `Retry`를 GET에만 붙인다(조회는 멱등이라 재시도가 안전하다).
재시도해도 실패하면 응답이 그대로 올라오고, 호출부가 `raise_for_status()`로 502를 만든다.
"""

from __future__ import annotations

import logging

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger("arabook.http")

#: 기본 재시도 횟수(최초 시도 제외).
DEFAULT_RETRIES = 2
#: 재시도 간격의 기준(초). urllib3는 0.3s, 0.6s처럼 지수 백오프한다.
DEFAULT_BACKOFF_FACTOR = 0.3
#: 재시도할 HTTP 상태. 4xx 중 429(요청 과다)만 다시 보낸다.
RETRY_STATUS_CODES = (429, 500, 502, 503, 504)


def build_session(
    retries: int = DEFAULT_RETRIES,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    session: requests.Session | None = None,
) -> requests.Session:
    """GET 재시도/백오프가 붙은 `requests.Session`.

    `retries`가 0이면 재시도 없이 만든다(테스트·디버깅용).
    """
    session = session or requests.Session()
    if retries <= 0:
        return session
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=RETRY_STATUS_CODES,
        allowed_methods=frozenset({"GET"}),
        # 재시도 후에도 실패하면 응답을 돌려주고, 상태 코드 판단은 호출부에 맡긴다.
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    logger.debug("외부 HTTP 세션: GET 재시도 %d회, backoff %.1fs", retries, backoff_factor)
    return session
