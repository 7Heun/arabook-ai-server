"""외부 HTTP 세션 재시도 설정 테스트.

실제 알라딘/교보에 요청을 보내지 않고, urllib3 `Retry` 설정이 의도대로 붙는지만 확인한다
(재시도 동작 자체는 urllib3의 책임이고, 여기서는 "붙였는가"를 고정한다).
"""

from __future__ import annotations

import pytest
import requests

from app.core.config import reset_settings_cache
from app.services.http import DEFAULT_RETRIES, RETRY_STATUS_CODES, build_session


class TestBuildSession:
    def test_retry_policy_is_attached_to_both_schemes(self):
        session = build_session()
        for url in ("https://www.aladin.co.kr/x", "http://www.aladin.co.kr/x"):
            retry = session.get_adapter(url).max_retries
            assert retry.total == DEFAULT_RETRIES
            assert retry.backoff_factor == pytest.approx(0.3)
            assert retry.status_forcelist == RETRY_STATUS_CODES
            assert retry.allowed_methods == frozenset({"GET"})
            # 재시도 후에도 실패하면 예외 대신 응답을 돌려주고, 상태 판단은 호출부가 한다.
            assert retry.raise_on_status is False

    def test_zero_retries_leaves_plain_session(self):
        session = build_session(retries=0)
        retry = session.get_adapter("https://example.com").max_retries
        assert retry.total == 0

    def test_given_session_is_used_as_is(self):
        provided = requests.Session()
        assert build_session(session=provided) is provided

    def test_retry_only_applies_to_get(self):
        session = build_session(retries=3)
        retry = session.get_adapter("https://example.com").max_retries
        assert "GET" in retry.allowed_methods
        assert "POST" not in retry.allowed_methods


class TestClientsUseRetryingSession:
    def test_aladin_default_session_retries(self):
        from app.services.aladin import AladinClient

        client = AladinClient("ttbkey")
        assert client._session.get_adapter("https://x").max_retries.total == DEFAULT_RETRIES

    def test_kyobo_default_session_retries(self, tmp_path):
        from app.services.kyobo import KyoboHashtagCrawler

        crawler = KyoboHashtagCrawler(tmp_path / "categories.txt")
        assert crawler._session.get_adapter("https://x").max_retries.total == DEFAULT_RETRIES

    def test_explicit_session_wins(self):
        from app.services.aladin import AladinClient

        class FakeSession:
            pass

        fake = FakeSession()
        assert AladinClient("key", session=fake)._session is fake

    def test_retries_come_from_settings(self, monkeypatch):
        from app import deps

        monkeypatch.setenv("HTTP_RETRY_TOTAL", "5")
        reset_settings_cache()
        try:
            deps.reset_singletons()
            adapter = deps._aladin()._session.get_adapter("https://x")
            assert adapter.max_retries.total == 5
        finally:
            deps.reset_singletons()
            monkeypatch.delenv("HTTP_RETRY_TOTAL")
            reset_settings_cache()
