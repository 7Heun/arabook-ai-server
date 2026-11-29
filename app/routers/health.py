"""헬스체크.

- `/health`: 기존 경로. liveness와 같은 의미로 유지한다(기존 모니터링 호환).
- `/health/live`: 프로세스가 살아 있는지만 본다. 외부 의존성을 건드리지 않으므로
  재시작 판단(liveness probe)에 쓴다.
- `/health/ready`: 실제로 응답할 수 있는 상태인지 본다. 지금은 벡터 저장소를
  읽을 수 있는지 확인하고(추천 API의 필수 의존성), DB 설정 여부는 참고 정보로만
  보고한다. DB까지 필수로 두면 DB가 잠깐 느려질 때 컨테이너가 통째로 트래픽에서
  빠지므로, 준비 상태의 판정은 벡터 저장소로 좁혔다.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, Response

from app.core.config import Settings
from app.deps import provide_settings, provide_vector_store
from app.schemas import HealthResponse, ProblemResponse, ReadinessResponse
from app.services.vector_store import BookVectorStore

logger = logging.getLogger("arabook.health")

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="서버 상태 확인 (liveness)")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get(
    "/health/live",
    response_model=HealthResponse,
    summary="liveness: 프로세스 생존 확인 (외부 의존성 미확인)",
)
async def live() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ProblemResponse, "description": "의존성 사용 불가"}},
    summary="readiness: 벡터 저장소를 읽을 수 있는지 확인",
)
async def ready(
    response: Response,
    store: BookVectorStore = Depends(provide_vector_store),
    settings: Settings = Depends(provide_settings),
) -> ReadinessResponse:
    checks: dict[str, str] = {}
    is_ready = True

    try:
        count = await asyncio.to_thread(lambda: store.collection.count())
        checks["vector_store"] = f"ok ({count} documents)"
    except Exception as exc:
        # 내부 예외 문자열(경로·접속 정보)은 응답에 넣지 않고 로그에만 남긴다.
        logger.warning("readiness: 벡터 저장소 확인 실패: %s", exc)
        checks["vector_store"] = "unavailable"
        is_ready = False

    checks["database"] = (
        "configured" if settings.database.configured else "not_configured"
    )

    if not is_ready:
        response.status_code = 503
        return ReadinessResponse(status="not_ready", checks=checks)
    return ReadinessResponse(status="ready", checks=checks)
