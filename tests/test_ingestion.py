"""도서 적재 파이프라인과 스케줄러 테스트.

`/add-book`과 월간 베스트셀러 갱신이 같은 파이프라인을 쓰므로, 호출 순서와
실패 시 이후 단계를 건너뛰는지를 여기서 고정한다.
"""

from __future__ import annotations

import pytest

from app.core.errors import BookNotFoundError, UpstreamServiceError
from app.domain import BestSeller, Book
from app.services.library import BookIngestionService
from app.services.scheduler import ScheduledJobs, build_scheduler
from app.services.vector_store import ADDED_MESSAGE

BOOK = Book(
    isbn="9791131963746",
    title="유토피아",
    author="김유진",
    publisher="민음사",
    publish_year="2022",
    cover_url="https://example.com/c.jpg",
    description="설명",
)

OTHER_BOOK = Book(
    isbn="isbn-2",
    title="둘",
    author="저자",
    publisher="출판",
    publish_year="2021",
    cover_url="https://example.com/d.jpg",
    description="다른 설명",
)


class Recorder:
    """호출 순서를 한 리스트에 모으는 공통 대역."""

    def __init__(self, calls: list[str], name: str):
        self.calls = calls
        self.name = name


class Aladin(Recorder):
    def __init__(self, calls, book=BOOK, error: Exception | None = None, best_sellers=None):
        super().__init__(calls, "aladin")
        self.book = book
        self.error = error
        self.best_sellers = best_sellers or []

    def get_book_by_isbn(self, isbn):
        self.calls.append("aladin")
        if self.error:
            raise self.error
        return self.book

    def get_best_sellers(self, max_results=18):
        self.calls.append("aladin:best")
        if self.error:
            raise self.error
        return self.best_sellers


class Crawler(Recorder):
    def __init__(self, calls, hashtags=None, error: Exception | None = None):
        super().__init__(calls, "crawler")
        self.hashtags = hashtags or ["스릴러"]
        self.error = error

    def fetch_hashtags(self, isbn):
        self.calls.append("crawler")
        if self.error:
            raise self.error
        return self.hashtags


class Classifier(Recorder):
    def __init__(self, calls, result=("소설", ["추리/스릴러"]), error: Exception | None = None):
        super().__init__(calls, "classifier")
        self.result = result
        self.error = error
        self.payload = None

    async def classify(self, **kwargs):
        self.calls.append("classifier")
        self.payload = kwargs
        if self.error:
            raise self.error
        return self.result


class Repository(Recorder):
    def __init__(self, calls, known=(), book_id=42, error: Exception | None = None):
        super().__init__(calls, "repository")
        self.known = set(known)
        self.book_id = book_id
        self.error = error
        self.inserted = []
        self.best_seller_rows = []

    def insert_book_info(self, book, categories, hashtags):
        self.calls.append("repository:insert")
        if self.error:
            raise self.error
        self.inserted.append((book.isbn, list(categories), list(hashtags)))
        return self.book_id

    def get_book_id_by_isbn(self, isbn):
        self.calls.append("repository:lookup")
        return 1 if isbn in self.known else None

    def get_all_member_ids(self):
        return [1, 2, 3]

    def insert_best_sellers(self, rows):
        self.calls.append("repository:best_sellers")
        self.best_seller_rows.append(rows)


class Store(Recorder):
    def __init__(self, calls, message=ADDED_MESSAGE, error: Exception | None = None):
        super().__init__(calls, "store")
        self.message = message
        self.error = error

    async def add_book(self, book, main_category, sub_category, hashtags):
        self.calls.append("store")
        if self.error:
            raise self.error
        return self.message


def _ingestion(calls, **kwargs):
    return BookIngestionService(
        kwargs.get("aladin") or Aladin(calls),
        kwargs.get("crawler") or Crawler(calls),
        kwargs.get("classifier") or Classifier(calls),
        kwargs.get("repository") or Repository(calls),
        kwargs.get("store") or Store(calls),
    )


class TestIngestion:
    async def test_pipeline_order_and_arguments(self):
        calls: list[str] = []
        crawler = Crawler(calls, hashtags=["스릴러", "장편소설"])
        classifier = Classifier(calls)
        repository = Repository(calls)
        service = _ingestion(calls, crawler=crawler, classifier=classifier, repository=repository)

        message = await service.ensure_book(BOOK.isbn)

        assert message == ADDED_MESSAGE
        assert calls == ["aladin", "crawler", "classifier", "repository:insert", "store"]
        assert classifier.payload["hashtags"] == ["스릴러", "장편소설"]
        assert classifier.payload["isbn"] == BOOK.isbn
        assert repository.inserted[0] == (BOOK.isbn, ["추리/스릴러"], ["스릴러", "장편소설"])

    async def test_aladin_failure_skips_other_steps(self):
        calls: list[str] = []
        service = _ingestion(calls, aladin=Aladin(calls, error=BookNotFoundError("없음")))
        with pytest.raises(BookNotFoundError):
            await service.ensure_book("없는책")
        assert calls == ["aladin"]

    async def test_classification_failure_does_not_write(self):
        calls: list[str] = []
        service = _ingestion(calls, classifier=Classifier(calls, error=UpstreamServiceError("llm")))
        with pytest.raises(UpstreamServiceError):
            await service.ensure_book(BOOK.isbn)
        assert "repository:insert" not in calls
        assert "store" not in calls

    async def test_store_failure_is_raised_after_mysql_write(self):
        calls: list[str] = []
        store = Store(calls, error=UpstreamServiceError("chroma"))
        service = _ingestion(calls, store=store)
        with pytest.raises(UpstreamServiceError):
            await service.ensure_book(BOOK.isbn)
        # DB에는 이미 들어갔고, 벡터 저장만 실패한 상태다(재시도 시 upsert).
        assert "repository:insert" in calls


class _Recommendation:
    def __init__(self, calls):
        self.calls = calls

    async def recommend(self, member_id):
        self.calls.append(f"recommend:{member_id}")
        return "ok"


class TestUpdateBestSellers:
    async def test_known_books_are_skipped_and_rows_still_written(self):
        calls: list[str] = []
        best_sellers = [
            BestSeller(book=BOOK, best_rank=1),
            BestSeller(book=OTHER_BOOK, best_rank=2),
        ]
        repository = Repository(calls, known={BOOK.isbn})
        jobs = ScheduledJobs(
            repository,
            _Recommendation(calls),
            _ingestion(calls),
            Aladin(calls, best_sellers=best_sellers),
        )

        await jobs.update_best_sellers()

        assert repository.best_seller_rows == [
            [{"isbn": BOOK.isbn, "best_rank": 1}, {"isbn": OTHER_BOOK.isbn, "best_rank": 2}]
        ]
        # 아는 책은 적재를 건너뛰고, 모르는 책만 파이프라인을 탄다.
        assert calls.count("store") == 1

    async def test_one_failed_book_does_not_stop_the_batch(self):
        calls: list[str] = []
        best_sellers = [
            BestSeller(book=BOOK, best_rank=1),
            BestSeller(book=OTHER_BOOK, best_rank=2),
        ]

        class FlakyAladin(Aladin):
            def get_book_by_isbn(self, isbn):
                self.calls.append("aladin")
                raise BookNotFoundError("없음")

        ingestion = _ingestion(calls, aladin=FlakyAladin(calls))
        repository = Repository(calls)
        jobs = ScheduledJobs(
            repository,
            _Recommendation(calls),
            ingestion,
            Aladin(calls, best_sellers=best_sellers),
        )

        await jobs.update_best_sellers()

        rows = repository.best_seller_rows[0]
        assert [row["best_rank"] for row in rows] == [1, 2]

    async def test_aladin_failure_leaves_table_untouched(self):
        calls: list[str] = []
        repository = Repository(calls)
        jobs = ScheduledJobs(
            repository,
            _Recommendation(calls),
            _ingestion(calls),
            Aladin(calls, error=UpstreamServiceError("알라딘")),
        )
        with pytest.raises(UpstreamServiceError):
            await jobs.update_best_sellers()
        assert repository.best_seller_rows == []


class TestRecommendForAllMembers:
    async def test_every_member_is_visited(self):
        calls: list[str] = []
        jobs = ScheduledJobs(
            Repository(calls), _Recommendation(calls), _ingestion(calls), Aladin(calls)
        )
        await jobs.recommend_for_all_members()
        assert calls == ["recommend:1", "recommend:2", "recommend:3"]


class TestSchedulerWiring:
    def test_jobs_are_registered_with_guards(self):
        calls: list[str] = []
        jobs = ScheduledJobs(
            Repository(calls), _Recommendation(calls), _ingestion(calls), Aladin(calls)
        )
        scheduler = build_scheduler(jobs)
        jobs_by_id = {job.id: job for job in scheduler.get_jobs()}
        assert set(jobs_by_id) == {"daily_recommendations", "monthly_best_sellers"}
        for job in jobs_by_id.values():
            assert job.max_instances == 1
            assert job.coalesce is True
            assert job.misfire_grace_time == 3600
        daily = str(jobs_by_id["daily_recommendations"].trigger)
        assert "hour='0'" in daily and "minute='1'" in daily
        monthly = str(jobs_by_id["monthly_best_sellers"].trigger)
        assert "day='1'" in monthly and "hour='0'" in monthly
