"""요청 단위 컨텍스트(요청 ID).

로그를 한 요청 안에서 이어 붙일 수 있으려면 요청마다 같은 식별자가 필요한데,
서비스·리포지토리 함수 시그니처에 request_id를 하나씩 넘기면 호출부가 전부
바뀐다. 대신 `contextvars`에 담아 두고 로깅 필터가 레코드에 붙인다
(`app.core.logging.RequestIdFilter`).

`asyncio.to_thread`로 넘긴 함수도 컨텍스트를 복사해 가므로(= contextvars가
스레드로 전파) DB/Chroma 경로의 로그에도 같은 요청 ID가 찍힌다.
"""

from __future__ import annotations

import re
from contextvars import ContextVar

#: 컨텍스트에 없을 때 로그에 찍히는 값.
NO_REQUEST_ID = "-"

#: 요청 헤더로 받는 식별자. 프록시/API 게이트웨이가 이미 정한 값이 있으면 그대로 잇는다.
REQUEST_ID_HEADER = "X-Request-ID"
#: 로그/응답에 넣어도 안전한 문자만 남긴다(로그 인젝션·헤더 깨짐 방지).
_SAFE_REQUEST_ID = re.compile(r"[^A-Za-z0-9._:-]")
#: 받아들이는 식별자 최대 길이. 넘으면 잘라 쓴다.
MAX_REQUEST_ID_LENGTH = 64

_request_id: ContextVar[str] = ContextVar("request_id", default=NO_REQUEST_ID)


def get_request_id() -> str:
    """현재 요청의 식별자(요청 밖에서는 `"-"`)."""
    return _request_id.get()


def set_request_id(value: str) -> ContextVar[str]:
    """요청 식별자를 컨텍스트에 심고 토큰을 돌려준다(미들웨어가 되돌릴 때 쓴다)."""
    return _request_id.set(value)


def reset_request_id(token) -> None:  # noqa: ANN001 - ContextVar 토큰 타입은 버전마다 다르다
    _request_id.reset(token)


def clean_request_id(raw: str | None) -> str | None:
    """밖에서 들어온 요청 ID를 로그에 써도 되는 형태로 정리한다.

    비었거나 정리 후 남는 문자가 없으면 `None`(= 새로 만든다). 개행·공백·제어문자는
    지우고 64자로 자른다. 정상적인 UUID/hex/trace ID는 그대로 통과한다.
    """
    if not raw:
        return None
    cleaned = _SAFE_REQUEST_ID.sub("", str(raw).strip())[:MAX_REQUEST_ID_LENGTH]
    return cleaned or None
