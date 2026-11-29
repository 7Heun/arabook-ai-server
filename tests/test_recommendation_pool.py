"""후보 풀 크기와 요청 권수의 관계 테스트.

`RECOMMEND_POOL_SIZE`(후보 풀)가 요청 권수보다 작으면, 재정렬할 후보가 모자라
요청한 권수를 채우지 못한다. `limit`이 풀 크기보다 크면 그만큼은 가져와야 한다.
"""

from __future__ import annotations

from app.services.recommendation import MAX_RECOMMEND_LIMIT, RecommendationService
from app.services.reranking import RankingWeights


class RecordingStore:
    def __init__(self, count: int = 30):
        self.count = count
        self.requested: list[int] = []

    async def find_candidates(self, embedding, n_results: int = 1):
        self.requested.append(n_results)
        return [
            {
                "metadata": {
                    "isbn": f"isbn-{index:02d}",
                    "title": f"책 {index}",
                    "subCategory": "추리/스릴러" if index % 2 else "SF",
                    "mainCategory": "소설",
                },
                "distance": 0.1 + index / 1000,
                "embedding": None,
            }
            for index in range(min(self.count, n_results))
        ]


class Repository:
    def __init__(self):
        self.book_ids = {}

    def get_member_preferences(self, member_id):
        return ["추리/스릴러"]

    def get_recent_recommended_isbns(self, member_id, days):
        return []

    def get_book_id_by_isbn(self, isbn):
        return self.book_ids.get(isbn)

    def get_book_ids_by_isbns(self, isbns):
        return {isbn: self.book_ids.get(isbn) for isbn in isbns if isbn in self.book_ids}

    def save_recommendation(self, member_id, book_id, date):
        return None


class Embedder:
    async def embed_query(self, text):
        return [0.1, 0.2]


def _service(store: RecordingStore, pool_size: int) -> RecommendationService:
    return RecommendationService(
        store,
        Repository(),
        Embedder(),
        weights=RankingWeights(pool_size=pool_size),
        exclude_recent_days=0,
    )


class TestCandidatePool:
    async def test_limit_larger_than_pool_requests_enough_candidates(self):
        store = RecordingStore(count=30)
        service = _service(store, pool_size=5)
        result = await service.recommend_many(1, limit=12)
        assert store.requested == [12]
        assert len(result.items) == 12
        assert [item.rank for item in result.items] == list(range(1, 13))

    async def test_small_limit_still_uses_full_pool_for_reranking(self):
        store = RecordingStore(count=30)
        service = _service(store, pool_size=20)
        result = await service.recommend_many(1, limit=3)
        assert store.requested == [20]
        assert len(result.items) == 3

    async def test_no_limit_uses_pool_size(self):
        store = RecordingStore(count=30)
        service = _service(store, pool_size=7)
        candidates = await service.rank(1)
        assert store.requested == [7]
        assert len(candidates) == 7

    async def test_single_recommendation_uses_pool_not_one(self):
        store = RecordingStore(count=30)
        service = _service(store, pool_size=20)
        message = await service.recommend(1)
        assert store.requested == [20]
        assert message.startswith("Recommended book ID") or "book ID" in message

    async def test_limit_zero_is_clamped_to_one(self):
        store = RecordingStore(count=30)
        service = _service(store, pool_size=5)
        result = await service.recommend_many(1, limit=0)
        assert result.limit == 1
        assert len(result.items) == 1

    async def test_limit_above_maximum_is_clamped(self):
        store = RecordingStore(count=30)
        service = _service(store, pool_size=5)
        result = await service.recommend_many(1, limit=MAX_RECOMMEND_LIMIT + 5)
        assert result.limit == MAX_RECOMMEND_LIMIT
        assert store.requested == [MAX_RECOMMEND_LIMIT]

    async def test_short_catalog_returns_what_exists(self):
        store = RecordingStore(count=4)
        service = _service(store, pool_size=20)
        result = await service.recommend_many(1, limit=10)
        assert len(result.items) == 4
