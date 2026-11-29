"""async 엔드포인트가 동기 I/O를 이벤트 루프에서 직접 부르지 않는지 확인한다.

Chroma·MySQL(pymysql)·requests는 모두 동기 라이브러리다. 서비스가 이 호출을
`asyncio.to_thread`로 넘기지 않으면 단일 워커가 요청 하나에 묶여 다른 요청이
멈춘다. 여기서는 "다른 스레드에서 실행됐는가"와 "그 동안 이벤트 루프가 계속
돌았는가"를 함께 본다(시간 임계값에 의존하지 않는 방식).
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from app.core.errors import BookNotFoundError
from app.domain import Book
from app.services.library import BookIngestionService
from app.services.recommendation import RecommendationService
from app.services.vector_store import BookVectorStore

BOOK = Book(
    isbn="9791131963746",
    title="유토피아",
    author="김유진",
    publisher="민음사",
    publish_year="2022",
    cover_url="https://example.com/c.jpg",
    description="설명",
)


class Ticker:
    """이벤트 루프가 살아 있는 동안 카운터를 올린다."""

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.count = 0
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval)
            self.count += 1

    def __enter__(self) -> "Ticker":
        self._task = asyncio.get_running_loop().create_task(self._run())
        return self

    def __exit__(self, *exc) -> None:
        if self._task is not None:
            self._task.cancel()


class SlowCollection:
    def __init__(self, seconds: float = 0.15):
        self.seconds = seconds
        self.threads: list[int] = []

    def get(self, ids=None):
        self.threads.append(threading.get_ident())
        time.sleep(self.seconds)
        return {"ids": [], "metadatas": [], "documents": [], "embeddings": []}


class FakeEmbedder:
    async def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2]

    async def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]


class SlowRepository:
    """pymysql처럼 동기로 도는 저장소 대역."""

    def __init__(self, seconds: float = 0.15):
        self.seconds = seconds
        self.threads: list[int] = []

    def _record(self):
        self.threads.append(threading.get_ident())
        time.sleep(self.seconds)

    def get_member_preferences(self, member_id):
        self._record()
        return ["소설"]

    def get_recent_recommended_isbns(self, member_id, days=30):
        self._record()
        return []

    def get_book_id_by_isbn(self, isbn):
        self._record()
        return 1

    def save_recommendation(self, member_id, book_id, date):
        self._record()

    def insert_book_info(self, book, categories, hashtags):
        self._record()
        return 10


class SlowStore:
    async def find_candidates(self, embedding, n_results=1):
        return [
            {
                "metadata": {"isbn": "a", "title": "A", "subCategory": "소설"},
                "distance": 0.1,
                "embedding": None,
            }
        ]


@pytest.mark.asyncio
async def test_vector_store_get_book_does_not_block_loop():
    collection = SlowCollection()
    store = BookVectorStore("", "", FakeEmbedder(), collection=collection)

    with Ticker() as ticker, pytest.raises(BookNotFoundError):
        # 없는 책이므로 BookNotFoundError가 난다 — 여기서는 실행 스레드만 본다.
        await store.get_book("없는책")

    assert collection.threads and collection.threads[0] != threading.get_ident()
    assert ticker.count >= 3


@pytest.mark.asyncio
async def test_recommendation_repository_calls_do_not_block_loop():
    repository = SlowRepository()
    service = RecommendationService(SlowStore(), repository, FakeEmbedder(), exclude_recent_days=30)

    with Ticker() as ticker:
        await service.rank(1, limit=3)

    assert repository.threads
    assert all(thread != threading.get_ident() for thread in repository.threads)
    # DB 왕복(0.15s × 여러 번) 동안 루프가 계속 돌았다.
    assert ticker.count >= 3


@pytest.mark.asyncio
async def test_ingestion_offloads_aladin_and_crawler():
    class SlowAladin:
        def __init__(self):
            self.threads: list[int] = []

        def get_book_by_isbn(self, isbn):
            self.threads.append(threading.get_ident())
            time.sleep(0.1)
            return BOOK

    class SlowCrawler:
        def __init__(self):
            self.threads: list[int] = []

        def fetch_hashtags(self, isbn):
            self.threads.append(threading.get_ident())
            time.sleep(0.1)
            return ["태그"]

    class ImmediateClassifier:
        async def classify(self, **kwargs):
            return "소설", ["추리"]

    class CapturingStore:
        async def add_book(self, *args):
            return "ok"

    aladin = SlowAladin()
    crawler = SlowCrawler()
    service = BookIngestionService(
        aladin, crawler, ImmediateClassifier(), SlowRepository(), CapturingStore()
    )

    with Ticker() as ticker:
        await service.ensure_book(BOOK.isbn)

    assert aladin.threads[0] != threading.get_ident()
    assert crawler.threads[0] != threading.get_ident()
    assert ticker.count >= 3


@pytest.mark.asyncio
async def test_concurrent_reads_use_the_thread_pool():
    collection = SlowCollection(seconds=0.05)
    store = BookVectorStore("", "", FakeEmbedder(), collection=collection)

    async def one_call():
        with pytest.raises(BookNotFoundError):
            await store.get_book("없는책")

    await asyncio.gather(*(one_call() for _ in range(6)))

    assert len(collection.threads) == 6
    # 한 스레드에 직렬로 묶이지 않았다면(=루프 위에서 돌지 않았다면) 여러 워커가 쓰인다.
    assert len(set(collection.threads)) > 1
