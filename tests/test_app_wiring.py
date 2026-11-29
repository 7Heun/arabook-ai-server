"""앱 조립(lifespan)·의존성 주입·추천 서비스의 남은 경로 테스트.

여기서 고정하는 것
- `SCHEDULER_ENABLED`에 따른 스케줄러 시작/종료, 실패해도 앱은 뜨는지
- 환경 변수 → `RankingWeights` 매핑과 잘못된 값의 조기 실패
- 저장소가 일괄 조회를 지원하지 않을 때의 폴백 경로
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings, reset_settings_cache
from app.core.errors import ConfigurationError, ServiceUnavailableError


class FakeScheduler:
    def __init__(self):
        self.started = False
        self.shutdown_called = False

    def start(self):
        self.started = True

    def shutdown(self, wait=True):
        self.shutdown_called = True


class TestLifespan:
    def _app(self, monkeypatch, enabled: bool):
        from app.main import create_app

        monkeypatch.setenv("SCHEDULER_ENABLED", "true" if enabled else "false")
        reset_settings_cache()
        return create_app()

    def test_scheduler_starts_and_shuts_down(self, monkeypatch):
        import app.deps as deps
        import app.main as main_module

        scheduler = FakeScheduler()
        monkeypatch.setattr(deps, "build_scheduler_jobs", lambda: object())
        monkeypatch.setattr(main_module, "build_scheduler", lambda jobs: scheduler)

        application = self._app(monkeypatch, enabled=True)
        with TestClient(application):
            assert scheduler.started is True
            assert application.state.scheduler is scheduler
        assert scheduler.shutdown_called is True

    def test_scheduler_failure_does_not_block_startup(self, monkeypatch):
        import app.deps as deps

        def boom():
            raise RuntimeError("스케줄러 작업 조립 실패")

        monkeypatch.setattr(deps, "build_scheduler_jobs", boom)
        application = self._app(monkeypatch, enabled=True)
        with TestClient(application) as client:
            assert client.get("/health/live").status_code == 200
            assert not hasattr(application.state, "scheduler")

    def test_disabled_scheduler_is_not_started(self, monkeypatch):
        import app.main as main_module

        def unexpected(jobs):
            raise AssertionError("SCHEDULER_ENABLED=false인데 스케줄러를 만들었습니다")

        monkeypatch.setattr(main_module, "build_scheduler", unexpected)
        application = self._app(monkeypatch, enabled=False)
        with TestClient(application) as client:
            assert client.get("/health/live").status_code == 200


class TestDependencyWiring:
    def test_providers_return_singletons(self):
        from app import deps

        deps.reset_singletons()
        try:
            assert deps.provide_settings() is get_settings()
            assert deps.provide_llm() is deps.provide_llm()
            assert deps.provide_repository() is deps.provide_repository()
            assert deps.provide_vector_store() is deps.provide_vector_store()
        finally:
            deps.reset_singletons()

    def test_ranking_weights_come_from_settings(self, monkeypatch):
        from app import deps

        monkeypatch.setenv("RECOMMEND_POOL_SIZE", "12")
        monkeypatch.setenv("RECOMMEND_CATEGORY_WEIGHT", "0.25")
        monkeypatch.setenv("RECOMMEND_MMR_LAMBDA", "0.7")
        reset_settings_cache()
        try:
            weights = deps.build_ranking_weights()
            assert weights.pool_size == 12
            assert weights.category_weight == 0.25
            assert weights.mmr_lambda == 0.7
        finally:
            monkeypatch.delenv("RECOMMEND_POOL_SIZE")
            monkeypatch.delenv("RECOMMEND_CATEGORY_WEIGHT")
            monkeypatch.delenv("RECOMMEND_MMR_LAMBDA")
            reset_settings_cache()

    def test_invalid_ranking_weights_fail_fast(self, monkeypatch):
        from app import deps

        monkeypatch.setenv("RECOMMEND_POOL_SIZE", "0")
        reset_settings_cache()
        try:
            with pytest.raises(ConfigurationError):
                deps.build_ranking_weights()
        finally:
            monkeypatch.delenv("RECOMMEND_POOL_SIZE")
            reset_settings_cache()

    def test_scheduler_jobs_bundle_is_built(self):
        from app import deps

        deps.reset_singletons()
        try:
            assert deps.build_scheduler_jobs() is not None
        finally:
            deps.reset_singletons()

    def test_recommendation_service_uses_settings(self):
        from app import deps

        service = deps.provide_recommendation_service(
            store=object(), repository=object(), embedder=object()
        )
        assert service.weights is not None
        assert service.exclude_recent_days == get_settings().recommend_exclude_recent_days


class Books:
    """추천 서비스용 최소 저장소 대역(일괄 조회 지원 여부를 고른다)."""

    def __init__(self, batch_error: Exception | None = None, book_id=1):
        self.batch_error = batch_error
        self.book_id = book_id
        self.lookups: list[str] = []

    def get_member_preferences(self, member_id):
        return ["추리/스릴러"]

    def get_recent_recommended_isbns(self, member_id, days):
        return []

    def get_book_id_by_isbn(self, isbn):
        self.lookups.append(isbn)
        return self.book_id

    def get_book_ids_by_isbns(self, isbns):
        if self.batch_error:
            raise self.batch_error
        return {isbn: 7 for isbn in isbns}


class Store:
    async def find_candidates(self, embedding, n_results=1):
        return [
            {
                "metadata": {"isbn": f"isbn-{index}", "title": f"책 {index}", "subCategory": "SF"},
                "distance": 0.1,
                "embedding": None,
            }
            for index in range(3)
        ]


class Embedder:
    async def embed_query(self, text):
        return [0.1]


class TestRecommendationFallbacks:
    async def test_rank_from_preferences_skips_member_lookup(self):
        from app.services.recommendation import RecommendationService

        service = RecommendationService(Store(), Books(), Embedder(), exclude_recent_days=0)
        candidates = await service.rank_from_preferences(["SF"], limit=2)
        assert [candidate.isbn for candidate in candidates] == ["isbn-0", "isbn-1"]

    async def test_batch_lookup_failure_falls_back_to_single_queries(self):
        from app.services.recommendation import RecommendationService

        books = Books(batch_error=RuntimeError("연결 끊김"))
        service = RecommendationService(Store(), books, Embedder(), exclude_recent_days=0)
        result = await service.recommend_many(1, limit=3)
        assert len(result.items) == 3
        assert all(item.book_id == 1 for item in result.items)
        assert books.lookups == ["isbn-0", "isbn-1", "isbn-2"]

    async def test_repository_without_batch_method_falls_back(self):
        from app.services.recommendation import RecommendationService

        class NoBatch(Books):
            get_book_ids_by_isbns = None  # type: ignore[assignment]

        service = RecommendationService(Store(), NoBatch(), Embedder(), exclude_recent_days=0)
        result = await service.recommend_many(1, limit=2)
        assert [item.book_id for item in result.items] == [1, 1]

    async def test_app_error_during_batch_lookup_is_not_swallowed(self):
        from app.services.recommendation import RecommendationService

        books = Books(batch_error=ServiceUnavailableError("DB 연결 실패"))
        service = RecommendationService(Store(), books, Embedder(), exclude_recent_days=0)
        with pytest.raises(ServiceUnavailableError):
            await service.recommend_many(1, limit=2)


class TestEmptyCatalogPath:
    async def test_empty_candidates_returns_no_book(self):
        from app.services.recommendation import NO_BOOK, RecommendationService

        class EmptyStore:
            async def find_candidates(self, embedding, n_results=1):
                return []

        service = RecommendationService(EmptyStore(), Books(), Embedder(), exclude_recent_days=0)
        result = await service.recommend_many(1, limit=3)
        assert result.items == []
        assert result.message == NO_BOOK
        # 후보가 없으면 book_id 조회를 하지 않는다.
        assert await service._book_ids([]) == {}
