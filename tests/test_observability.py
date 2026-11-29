"""요청 ID·접근 로그 미들웨어와 헬스체크 테스트.

- 모든 응답에 `X-Request-ID`가 붙고, 클라이언트가 보낸 값이 안전하면 그대로 이어지는지
- 로그 레코드에도 같은 식별자가 붙는지
- liveness는 절대 실패하지 않고, readiness는 벡터 저장소 상태를 반영하는지
"""

from __future__ import annotations

import logging

import pytest

from app.core.context import (
    MAX_REQUEST_ID_LENGTH,
    NO_REQUEST_ID,
    clean_request_id,
    get_request_id,
)
from app.core.logging import RequestIdFilter, configure_logging
from app.deps import provide_vector_store


class FakeCollection:
    def __init__(self, count: int = 30, error: Exception | None = None):
        self._count = count
        self._error = error

    def count(self) -> int:
        if self._error:
            raise self._error
        return self._count


class ReadyStore:
    def __init__(self, count: int = 30, error: Exception | None = None):
        self.collection = FakeCollection(count=count, error=error)


class TestRequestId:
    def test_response_carries_generated_request_id(self, client):
        response = client.get("/health/live")
        request_id = response.headers["x-request-id"]
        assert len(request_id) == 16
        assert request_id.isalnum()

    def test_incoming_request_id_is_propagated(self, client):
        response = client.get("/health", headers={"X-Request-ID": "abc-123_DEF.9"})
        assert response.headers["x-request-id"] == "abc-123_DEF.9"

    def test_unsafe_characters_are_stripped(self, client):
        response = client.get("/health", headers={"X-Request-ID": "a b\tc"})
        assert response.headers["x-request-id"] == "abc"

    def test_too_long_request_id_is_truncated(self, client):
        response = client.get("/health", headers={"X-Request-ID": "x" * 200})
        assert response.headers["x-request-id"] == "x" * MAX_REQUEST_ID_LENGTH

    def test_blank_request_id_is_replaced(self, client):
        response = client.get("/health", headers={"X-Request-ID": "   "})
        assert response.headers["x-request-id"] != "   "
        assert len(response.headers["x-request-id"]) == 16

    def test_clean_request_id_helpers(self):
        assert clean_request_id(None) is None
        assert clean_request_id("") is None
        assert clean_request_id(" !! ") is None
        assert clean_request_id(" ok ") == "ok"
        assert get_request_id() == NO_REQUEST_ID


class TestAccessLog:
    def test_access_log_line_has_request_id(self, client, caplog):
        with caplog.at_level(logging.INFO, logger="arabook.access"):
            response = client.get("/health/live", headers={"X-Request-ID": "trace-1"})
        assert response.status_code == 200
        records = [record for record in caplog.records if record.name == "arabook.access"]
        assert records, "접근 로그가 남지 않았습니다"
        assert records[0].request_id == "trace-1"
        message = records[0].getMessage()
        assert "GET /health/live -> 200" in message
        assert "ms)" in message

    def test_error_log_line_shares_request_id(self, client, override, caplog):
        from app.core.errors import BookNotFoundError

        class MissingStore:
            async def get_book(self, isbn: str) -> dict:
                raise BookNotFoundError("존재하지 않는 책 정보입니다.")

        override(provide_vector_store, MissingStore())
        with caplog.at_level(logging.INFO, logger="arabook.errors"):
            response = client.get(
                "/get-book", params={"isbn": "없음"}, headers={"X-Request-ID": "err-7"}
            )
        assert response.status_code == 404
        records = [record for record in caplog.records if record.name == "arabook.errors"]
        assert records, "예외 로그가 남지 않았습니다"
        assert all(record.request_id == "err-7" for record in records)

    def test_filter_fills_missing_request_id(self):
        record = logging.LogRecord("t", logging.INFO, __file__, 1, "msg", None, None)
        assert RequestIdFilter().filter(record) is True
        assert record.request_id == NO_REQUEST_ID

    def test_configure_logging_is_idempotent(self):
        logging.getLogger().handlers = [logging.StreamHandler()]
        configure_logging("INFO")
        configure_logging("INFO")
        filters = [
            item
            for handler in logging.getLogger().handlers
            for item in handler.filters
            if isinstance(item, RequestIdFilter)
        ]
        assert len(filters) == 1


class TestHealth:
    def test_health_and_live_do_not_touch_dependencies(self, client, override):
        class ExplodingStore:
            @property
            def collection(self):
                raise AssertionError("liveness는 벡터 저장소를 건드리면 안 됩니다")

        override(provide_vector_store, ExplodingStore())
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/health/live").json() == {"status": "ok"}

    def test_ready_reports_vector_store_count(self, client, override):
        override(provide_vector_store, ReadyStore(count=30))
        response = client.get("/health/ready")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ready"
        assert body["checks"]["vector_store"].startswith("ok")
        assert "30" in body["checks"]["vector_store"]
        assert body["checks"]["database"] in {"configured", "not_configured"}

    def test_ready_is_503_and_hides_internal_detail(self, client, override):
        override(
            provide_vector_store,
            ReadyStore(error=RuntimeError("password=hunter2 /var/lib/secret")),
        )
        response = client.get("/health/ready")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "not_ready"
        assert body["checks"]["vector_store"] == "unavailable"
        assert "hunter2" not in response.text
        assert "secret" not in response.text

    def test_readiness_response_matches_schema(self, client, override):
        override(provide_vector_store, ReadyStore())
        schema = client.get("/openapi.json").json()
        properties = schema["components"]["schemas"]["ReadinessResponse"]["properties"]
        assert set(properties) == {"status", "checks"}


@pytest.mark.parametrize("path", ["/health", "/health/live", "/health/ready"])
def test_health_paths_are_documented(client, path):
    paths = client.get("/openapi.json").json()["paths"]
    assert path in paths


def test_long_paths_are_truncated_in_access_log():
    from app.core.middleware import _clean_path

    path = "/" + "a" * 300
    cleaned = _clean_path(path)
    assert len(cleaned) == 201
    assert cleaned.endswith("…")
    assert _clean_path("/a\nb\tc") == "/abc"


def test_chromadb_telemetry_noise_is_silenced():
    """chromadb 0.5.x의 posthog 오류 로그가 다른 경고를 묻지 않게 한다."""
    configure_logging("INFO")
    assert logging.getLogger("chromadb.telemetry").level >= logging.WARNING
    assert logging.getLogger("chromadb").level == logging.WARNING
