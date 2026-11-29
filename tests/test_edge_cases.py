"""남은 엣지 케이스 모음.

각 모듈의 \"거의 일어나지 않는 분기\"(잘못된 설정, 깨진 응답, 빈 입력)를 한곳에 모아
두었다. 실패했을 때 500이 아니라 의도한 예외/상태로 끝나는지가 목적이다.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings, _env_bool
from app.core.errors import (
    BookNotFoundError,
    LanguageModelError,
    ServiceUnavailableError,
    UpstreamServiceError,
)
from app.domain import Book
from app.services.classifier import CategoryClassifier
from app.services.reranking import (
    Candidate,
    RankingWeights,
    similarity_from_l2_distance,
    split_categories,
)

BOOK = Book(
    isbn="9791131963746",
    title="유토피아",
    author="김유진",
    publisher="민음사",
    publish_year="2022",
    cover_url="https://example.com/c.jpg",
    description="설명",
)


class TestSettingsValidationWithoutEnv:
    """환경 변수를 거치지 않고 직접 만든 Settings도 같은 규칙으로 검증된다."""

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"recommend_pool_size": 0}, "RECOMMEND_POOL_SIZE"),
            ({"recommend_category_weight": 1.5}, "RECOMMEND_CATEGORY_WEIGHT"),
            ({"recommend_mmr_lambda": 0.0}, "RECOMMEND_MMR_LAMBDA"),
            ({"recommend_exclude_recent_days": -1}, "RECOMMEND_EXCLUDE_RECENT_DAYS"),
            ({"openai_timeout_seconds": 0.0}, "OPENAI_TIMEOUT_SECONDS"),
            ({"openai_max_retries": -1}, "OPENAI_MAX_RETRIES"),
            ({"http_timeout_seconds": 0.0}, "HTTP_TIMEOUT_SECONDS"),
            ({"http_retry_total": -1}, "HTTP_RETRY_TOTAL"),
        ],
    )
    def test_invalid_direct_settings(self, kwargs, message):
        from app.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError) as caught:
            Settings(**kwargs)
        assert message in str(caught.value)

    def test_env_bool_default_when_unset(self):
        assert _env_bool("ARABOOK_NOT_A_REAL_VARIABLE", True) is True
        assert _env_bool("ARABOOK_NOT_A_REAL_VARIABLE", False) is False

    def test_require_openai_key_returns_key(self):
        assert Settings(openai_api_key="sk-x").require_openai_key() == "sk-x"


class TestRankingEdgeCases:
    def test_candidate_without_isbn_is_rejected(self):
        with pytest.raises(ValueError):
            Candidate(isbn="", title="", sub_categories=frozenset(), similarity=0.0, metadata={})

    def test_invalid_weights_are_rejected(self):
        with pytest.raises(ValueError):
            RankingWeights(category_weight=-0.1)
        with pytest.raises(ValueError):
            RankingWeights(mmr_lambda=0.0)
        with pytest.raises(ValueError):
            RankingWeights(pool_size=0)

    def test_split_categories_accepts_strings_and_iterables(self):
        assert split_categories("추리/스릴러, SF") == frozenset({"추리/스릴러", "SF"})
        assert split_categories(["가", " 나 "]) == frozenset({"가", "나"})
        assert split_categories(None) == frozenset()
        assert split_categories("") == frozenset()
        assert split_categories(123) == frozenset({"123"})

    def test_l2_to_cosine_is_clamped(self):
        assert similarity_from_l2_distance(None) == 0.0
        assert similarity_from_l2_distance(0.0) == 1.0
        assert similarity_from_l2_distance(2.0) == 0.0
        # 음수(=단위 벡터가 아닌 임베딩에서 생길 수 있음)는 1.0으로 자른다.
        assert similarity_from_l2_distance(-0.5) == 1.0


class FakeLLM:
    def __init__(self, text: str):
        self.text = text

    async def generate(self, prompt: str, model: str | None = None, max_tokens: int = 100) -> str:
        return self.text


class TestClassifierEdgeCases:
    async def test_blank_llm_response_is_an_error(self):
        classifier = CategoryClassifier(FakeLLM("   "))
        with pytest.raises(LanguageModelError):
            await classifier.classify(title="t", author="a", isbn="i", description="", hashtags=[])

    def test_single_line_answer_with_label_is_rejected(self):
        with pytest.raises(ValueError):
            CategoryClassifier.parse("대분류 - 소설")

    def test_empty_main_category_is_rejected(self):
        with pytest.raises(ValueError):
            CategoryClassifier.parse("대분류 - \n소분류 - 추리/스릴러")

    async def test_missing_separator_is_wrapped_by_classify(self):
        # parse는 ValueError를 던지고 classify가 LanguageModelError로 감싼다.
        classifier = CategoryClassifier(FakeLLM("소설 추리/스릴러"))
        with pytest.raises(LanguageModelError):
            await classifier.classify(title="t", author="a", isbn="i", description="", hashtags=[])


class TestAladinEdgeCases:
    def _client(self, response):
        from app.services.aladin import AladinClient

        class Session:
            def get(self, url, params=None, timeout=None):
                return response

        return AladinClient("ttbkey", session=Session())

    def test_non_json_body_is_upstream_error(self):
        class Response:
            def raise_for_status(self):
                return None

            @property
            def text(self):
                return "not json"

            def json(self):
                raise ValueError("Expecting value")

        with pytest.raises(UpstreamServiceError):
            self._client(Response()).get_book_by_isbn("i")

    def test_unexpected_payload_shape_is_not_found(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return ["not", "a", "dict"]

        with pytest.raises(BookNotFoundError):
            self._client(Response()).get_book_by_isbn("i")


class TestKyoboEdgeCases:
    def test_categories_are_cached_after_first_read(self, tmp_path):
        from app.services.kyobo import KyoboHashtagCrawler

        path = tmp_path / "categories.txt"
        path.write_text("소설\nSF\n", encoding="utf-8")
        crawler = KyoboHashtagCrawler(path)
        assert crawler.load_categories() == ["소설", "SF"]
        path.unlink()  # 두 번째 호출은 파일을 다시 읽지 않는다
        assert crawler.load_categories() == ["소설", "SF"]


class TestDatabaseWriteEdgeCases:
    def _repository(self, cursor, connection):
        from contextlib import contextmanager

        from app.core.config import DatabaseSettings
        from app.services.database import BookRepository

        repository = BookRepository(DatabaseSettings(None, 22, None, None, None, None, None, None))

        @contextmanager
        def fake_connection():
            yield connection

        repository._connection = fake_connection  # type: ignore[method-assign]
        return repository

    def test_tunnel_is_closed_when_mysql_connect_fails(self, monkeypatch):
        from app.services import database as module

        closed = []

        class Tunnel:
            local_bind_port = 1234

            def start(self):
                pass

            def close(self):
                closed.append("tunnel")

        monkeypatch.setattr(module, "SSHTunnelForwarder", lambda *a, **k: Tunnel())
        repository = module.BookRepository(
            module.DatabaseSettings("h", 22, "u", "/k", "10.0.0.1", "u", "p", "db")
        )

        def boom(**kwargs):
            raise OSError("connect refused")

        monkeypatch.setattr(module.pymysql, "connect", boom)
        with pytest.raises(ServiceUnavailableError):
            with repository.connection():
                pass
        assert closed == ["tunnel"]

    def test_missing_hashtag_row_is_skipped(self):
        from tests.test_repository import FakeConnection, FakeCursor

        class ScriptedCursor(FakeCursor):
            def __init__(self):
                super().__init__([])
                self.answers = [{"book_id": 5}, None]

            def fetchone(self):
                return self.answers.pop(0) if self.answers else None

        cursor = ScriptedCursor()
        repository = self._repository(cursor, FakeConnection(cursor))
        assert repository.insert_book_info(BOOK, [], ["없는해시태그"]) == 5
        sqls = [sql for sql, _ in cursor.executed]
        assert not any("book_hashtag_mappings" in sql for sql in sqls)

    def test_best_seller_write_failure_is_wrapped(self):
        from tests.test_repository import FakeConnection, FakeCursor

        class ExplodingCursor(FakeCursor):
            def execute(self, sql, params=None):
                raise RuntimeError("lock wait timeout")

        cursor = ExplodingCursor()
        connection = FakeConnection(cursor)
        repository = self._repository(cursor, connection)
        with pytest.raises(ServiceUnavailableError):
            repository.insert_best_sellers([{"isbn": "a", "best_rank": 1}])
        assert connection.rolled_back
