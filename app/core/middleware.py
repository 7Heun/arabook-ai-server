"""요청 컨텍스트 미들웨어 (요청 ID + 접근 로그).

기존에는 요청마다 남는 로그가 없어, 500이 났을 때 어느 요청이었는지·얼마나
걸렸는지를 서버 로그만으로 알 수 없었다. 여기서 요청마다

1. `X-Request-ID`를 정한다. 클라이언트/프록시가 보낸 값이 안전하면 그대로 쓰고,
   없으면 새로 만든다.
2. 그 값을 컨텍스트(`app.core.context`)에 심어 이후 로그에 자동으로 붙게 한다.
3. 응답 헤더에도 같은 값을 돌려줘, 사용자가 문의할 때 요청을 특정할 수 있게 한다.
4. 응답이 끝나면 `METHOD path -> status (소요 ms)`를 한 줄 남긴다.

순수 ASGI 미들웨어로 구현했다(요청 본문을 읽지 않으므로 스트리밍 응답도 그대로).
"""

from __future__ import annotations

import logging
import time
import uuid

from app.core.context import (
    REQUEST_ID_HEADER,
    clean_request_id,
    reset_request_id,
    set_request_id,
)

logger = logging.getLogger("arabook.access")

_HEADER_KEY = REQUEST_ID_HEADER.lower().encode("latin-1")
#: 쿼리 스트링은 로그에 남기지 않는다(검색어·회원 식별자가 섞일 수 있다).
_MAX_PATH_LENGTH = 200


def _header_value(scope: dict, name: bytes) -> str | None:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _clean_path(raw: str) -> str:
    """ASGI scope의 path 문자열을 로그 한 줄에 안전한 형태로 만든다."""
    path = str(raw or "")
    if len(path) > _MAX_PATH_LENGTH:
        path = path[:_MAX_PATH_LENGTH] + "…"
    # 개행이 섞여도 로그 한 줄이 깨지지 않게 남은 제어문자를 지운다.
    return "".join(char for char in path if char.isprintable())


class RequestContextMiddleware:
    """요청 ID 부여 + 접근 로그. `app.add_middleware(RequestContextMiddleware)`."""

    def __init__(self, app) -> None:  # noqa: ANN001 - ASGI 앱
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = clean_request_id(_header_value(scope, _HEADER_KEY)) or uuid.uuid4().hex[:16]
        token = set_request_id(request_id)
        started_at = time.perf_counter()
        # 응답이 시작되기 전에 예외가 나면 500으로 간주한다(Starlette 기본 동작과 같다).
        status_code = 500

        async def send_with_request_id(message) -> None:  # noqa: ANN001
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = [
                    (key, value)
                    for key, value in (message.get("headers") or [])
                    if key.lower() != _HEADER_KEY
                ]
                headers.append((_HEADER_KEY, request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            try:
                logger.info(
                    "%s %s -> %d (%.1fms)",
                    scope.get("method", "-"),
                    _clean_path(scope.get("path") or ""),
                    status_code,
                    elapsed_ms,
                )
            except Exception:  # pragma: no cover - 로깅 실패가 응답을 깨지 않게
                logger.exception("접근 로그를 남기지 못했습니다.")
            reset_request_id(token)
