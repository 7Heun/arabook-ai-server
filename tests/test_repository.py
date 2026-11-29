"""`BookRepository` 조회 SQL 테스트 (실제 DB 없이).

새로 추가한 두 조회(최근 추천 ISBN, 여러 ISBN의 book_id)는 SQL과 바인딩 값이
곧 계약이다. SSH 터널을 열지 않고 `_connection`만 대역으로 바꿔 확인한다.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from app.core.config import DatabaseSettings
from app.domain import Book
from app.services.database import BookRepository

BOOK = Book(
    isbn="9791131963746",
    title="유토피아",
    author="김유진",
    publisher="민음사",
    publish_year="2022",
    cover_url="https://example.com/c.jpg",
    description="설명",
)


class FakeCursor:
    def __init__(self, rows=None):
        self.rows = list(rows or [])
        self.executed: list[tuple] = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConnection:
    def __init__(self, cursor: FakeCursor):
        self._cursor = cursor
        self.closed = False
        self.committed = False
        self.rolled_back = False

    def cursor(self):
        return self._cursor

    def close(self):
        self.closed = True

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True


def _repository(cursor: FakeCursor) -> tuple[BookRepository, FakeConnection]:
    settings = DatabaseSettings(
        ssh_host=None,
        ssh_port=22,
        ssh_username=None,
        ssh_private_key=None,
        mysql_host=None,
        username=None,
        password=None,
        database=None,
    )
    repository = BookRepository(settings)
    connection = FakeConnection(cursor)

    @contextmanager
    def fake_connection():
        yield connection

    repository._connection = fake_connection  # type: ignore[method-assign]
    return repository, connection


class TestRecentRecommendedIsbns:
    def test_queries_recommendation_history_for_member_and_window(self):
        cursor = FakeCursor([{"isbn": "9791131963746"}, {"isbn": "9791158790745"}])
        repository, _ = _repository(cursor)

        assert repository.get_recent_recommended_isbns(7, days=30) == [
            "9791131963746",
            "9791158790745",
        ]
        sql, params = cursor.executed[0]
        assert "daily_book_id_recommendations" in sql
        assert "JOIN books" in sql
        assert "recommendation_date" in sql
        assert params == (7, 30)

    def test_rows_without_isbn_are_dropped(self):
        cursor = FakeCursor([{"isbn": "a"}, {"isbn": None}, {"isbn": "b"}])
        repository, _ = _repository(cursor)
        assert repository.get_recent_recommended_isbns(1) == ["a", "b"]

    def test_non_positive_days_skips_query(self):
        cursor = FakeCursor([{"isbn": "a"}])
        repository, _ = _repository(cursor)
        assert repository.get_recent_recommended_isbns(1, days=0) == []
        assert cursor.executed == []

    def test_no_history_returns_empty(self):
        repository, _ = _repository(FakeCursor([]))
        assert repository.get_recent_recommended_isbns(1) == []


class TestBookIdsByIsbns:
    def test_batches_into_single_in_query(self):
        cursor = FakeCursor([{"book_id": 11, "isbn": "a"}, {"book_id": 22, "isbn": "b"}])
        repository, _ = _repository(cursor)

        assert repository.get_book_ids_by_isbns(["a", "b"]) == {"a": 11, "b": 22}
        sql, params = cursor.executed[0]
        assert sql.count("%s") == 2
        assert "IN (%s, %s)" in sql
        assert params == ("a", "b")

    def test_missing_isbns_are_absent_from_mapping(self):
        repository, _ = _repository(FakeCursor([{"book_id": 11, "isbn": "a"}]))
        assert repository.get_book_ids_by_isbns(["a", "없는책"]) == {"a": 11}

    def test_blank_duplicates_are_removed(self):
        cursor = FakeCursor([])
        repository, _ = _repository(cursor)
        assert repository.get_book_ids_by_isbns([" a ", "a", "", "b"]) == {}
        _, params = cursor.executed[0]
        assert params == ("a", "b")

    def test_empty_input_skips_query(self):
        cursor = FakeCursor([])
        repository, _ = _repository(cursor)
        assert repository.get_book_ids_by_isbns([]) == {}
        assert cursor.executed == []


class TestMemberQueries:
    def test_get_member_preferences_returns_sub_category_names(self):
        cursor = FakeCursor([{"sub_category_name": "추리/스릴러"}, {"sub_category_name": "SF"}])
        repository, _ = _repository(cursor)
        assert repository.get_member_preferences(7) == ["추리/스릴러", "SF"]
        sql, params = cursor.executed[0]
        assert "member_sub_category_selections" in sql
        assert params == (7,)

    def test_get_all_member_ids(self):
        repository, _ = _repository(FakeCursor([{"member_id": 1}, {"member_id": 2}]))
        assert repository.get_all_member_ids() == [1, 2]

    def test_get_book_id_by_isbn_returns_none_when_missing(self):
        repository, _ = _repository(FakeCursor([]))
        assert repository.get_book_id_by_isbn("없는책") is None

    def test_get_sub_category_id_returns_none_when_missing(self):
        repository, _ = _repository(FakeCursor([]))
        assert repository.get_sub_category_id("없는분류") is None


class TestInsertBookInfo:
    def test_reuses_book_id_looked_up_after_upsert(self):
        """이미 있는 책(ON DUPLICATE KEY)에서도 lastrowid가 아니라 ISBN 조회값을 쓴다."""
        cursor = TestInsertBookInfo.scripted(
            [{"book_id": 42}, {"hashtag_id": 1}, {"sub_category_id": 5}]
        )
        repository, connection = _repository(cursor)

        book_id = repository.insert_book_info(BOOK, ["추리/스릴러"], ["스릴러"])

        assert book_id == 42
        sqls = [sql for sql, _ in cursor.executed]
        assert any("INSERT INTO books" in sql for sql in sqls)
        assert any("SELECT book_id FROM books WHERE isbn" in sql for sql in sqls)
        # 핵심: 해시태그/카테고리 매핑이 lastrowid(0)가 아니라 조회한 book_id로 들어간다.
        mapping_params = [
            params
            for sql, params in cursor.executed
            if "book_hashtag_mappings" in sql or "book_sub_category_mappings" in sql
        ]
        assert mapping_params == [(42, 1), (42, 5)]
        assert connection.committed

    @staticmethod
    def scripted(answers):
        class ScriptedCursor(FakeCursor):
            def fetchone(self):
                return answers.pop(0) if answers else None

        return ScriptedCursor()

    def test_stringified_category_list_is_parsed(self):
        cursor = self.scripted([{"book_id": 7}, {"sub_category_id": 3}])
        repository, _ = _repository(cursor)
        repository.insert_book_info(BOOK, "['추리/스릴러']", [])
        sqls = [sql for sql, _ in cursor.executed]
        assert any("book_sub_category_mappings" in sql for sql in sqls)
        assert cursor.executed[-1][1] == (7, 3)

    def test_unknown_sub_category_is_skipped(self):
        cursor = self.scripted([{"book_id": 9}, None])
        repository, _ = _repository(cursor)
        assert repository.insert_book_info(BOOK, ["없는분류"], []) == 9
        sqls = [sql for sql, _ in cursor.executed]
        assert not any("book_sub_category_mappings" in sql for sql in sqls)

    def test_missing_book_id_after_upsert_rolls_back(self):
        from app.core.errors import ServiceUnavailableError

        cursor = FakeCursor([])
        repository, connection = _repository(cursor)
        with pytest.raises(ServiceUnavailableError):
            repository.insert_book_info(BOOK, [], [])
        assert connection.rolled_back

    def test_query_error_is_wrapped_and_rolled_back(self):
        from app.core.errors import ServiceUnavailableError

        class ExplodingCursor(FakeCursor):
            def execute(self, sql, params=None):
                raise RuntimeError("duplicate column")

        repository, connection = _repository(ExplodingCursor())
        with pytest.raises(ServiceUnavailableError) as caught:
            repository.insert_book_info(BOOK, [], [])
        assert "책 정보 저장에 실패했습니다" in str(caught.value)
        assert connection.rolled_back


class TestWritePaths:
    def test_save_recommendation_commits(self):
        cursor = FakeCursor([])
        repository, connection = _repository(cursor)
        repository.save_recommendation(7, 42, "2026-11-30")
        sql, params = cursor.executed[0]
        assert "daily_book_id_recommendations" in sql
        assert params == (7, 42, "2026-11-30")
        assert connection.committed

    def test_save_recommendation_error_is_wrapped(self):
        from app.core.errors import ServiceUnavailableError

        class ExplodingCursor(FakeCursor):
            def execute(self, sql, params=None):
                raise RuntimeError("disk full")

        repository, connection = _repository(ExplodingCursor())
        with pytest.raises(ServiceUnavailableError):
            repository.save_recommendation(7, 42, "2026-11-30")
        assert connection.rolled_back

    def test_insert_best_sellers_clears_then_inserts(self):
        class Cursor(FakeCursor):
            def __init__(self):
                super().__init__([])
                self.many = []

            def executemany(self, sql, rows):
                self.many.append((sql, list(rows)))

        cursor = Cursor()
        repository, connection = _repository(cursor)
        repository.insert_best_sellers(
            [{"isbn": "a", "best_rank": 1}, {"isbn": "b", "best_rank": 2}]
        )
        assert "DELETE FROM monthly_best_sellers" in cursor.executed[0][0]
        assert cursor.many[0][1] == [("a", 1), ("b", 2)]
        assert connection.committed


class TestConnectionLifecycle:
    def test_unconfigured_settings_raise_configuration_error(self):
        from app.core.config import DatabaseSettings
        from app.core.errors import ConfigurationError

        repository = BookRepository(DatabaseSettings(None, 22, None, None, None, None, None, None))
        with pytest.raises(ConfigurationError):
            with repository.connection():
                pass

    def test_tunnel_start_failure_is_wrapped(self, monkeypatch):
        from app.core.errors import ServiceUnavailableError
        from app.services import database as database_module

        class BrokenTunnel:
            def __init__(self, *args, **kwargs):
                raise OSError("connection refused")

        monkeypatch.setattr(database_module, "SSHTunnelForwarder", BrokenTunnel)
        repository = BookRepository(
            DatabaseSettings("host", 22, "user", "/key", "10.0.0.1", "user", "pw", "db")
        )
        with pytest.raises(ServiceUnavailableError):
            with repository.connection():
                pass

    def test_connection_is_closed_after_use(self, monkeypatch):
        from app.services import database as database_module

        closed = []
        connect_kwargs = {}

        class Tunnel:
            local_bind_port = 1234

            def start(self):
                pass

            def close(self):
                closed.append("tunnel")

        class Connection:
            def close(self):
                closed.append("connection")

        def connect(**kwargs):
            connect_kwargs.update(kwargs)
            return Connection()

        monkeypatch.setattr(database_module, "SSHTunnelForwarder", lambda *a, **k: Tunnel())
        monkeypatch.setattr(database_module.pymysql, "connect", connect)
        repository = BookRepository(
            DatabaseSettings("host", 22, "user", "/key", "10.0.0.1", "user", "pw", "db")
        )
        with repository.connection() as connection:
            assert isinstance(connection, Connection)
        assert closed == ["connection", "tunnel"]
        # DB가 응답하지 않을 때 무한 대기하지 않도록 타임아웃이 항상 전달된다.
        assert connect_kwargs["connect_timeout"] == 10
        assert connect_kwargs["read_timeout"] == 30
        assert connect_kwargs["write_timeout"] == 30
