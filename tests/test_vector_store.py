"""`BookVectorStore` 나머지 경로 테스트 (실제 Chroma 없이).

기존 테스트는 add/get의 정상 경로만 봤다. 여기서는 삭제, 검색 레코드 변환,
그리고 저장소 오류가 503(ServiceUnavailableError)으로 매핑되는지를 확인한다.
"""

from __future__ import annotations

import pytest

from app.core.errors import (
    BookNotFoundError,
    InvalidInputError,
    ServiceUnavailableError,
)
from app.domain import Book
from app.services.vector_store import (
    ALREADY_EXISTS_MESSAGE,
    DELETED_MESSAGE,
    NOT_FOUND_MESSAGE,
    BookVectorStore,
)

BOOK = Book(
    isbn="9791131963746",
    title="유토피아",
    author="김유진 (지은이)",
    publisher="민음사",
    publish_year="2022",
    cover_url="https://example.com/c.jpg",
    description="설명",
)


class Collection:
    def __init__(self, records=None, fail_on: str | None = None, query_result=None):
        self.records = dict(records or {})
        self.fail_on = fail_on
        self.query_result = query_result
        self.query_kwargs = None
        self.added = None

    def _maybe_fail(self, action: str) -> None:
        if self.fail_on == action:
            raise RuntimeError(f"{action} 실패")

    def get(self, ids):
        self._maybe_fail("get")
        return {
            "ids": [isbn for isbn in ids if isbn in self.records],
            "metadatas": [self.records[isbn] for isbn in ids if isbn in self.records],
            "documents": ["설명" for isbn in ids if isbn in self.records],
        }

    def add(self, documents, metadatas, embeddings, ids):
        self._maybe_fail("add")
        self.added = {"documents": documents, "metadatas": metadatas, "ids": ids}
        self.records[ids[0]] = metadatas[0]

    def delete(self, ids):
        self._maybe_fail("delete")
        for isbn in ids:
            self.records.pop(isbn, None)

    def query(self, query_embeddings, n_results, include=None):
        self._maybe_fail("query")
        self.query_kwargs = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
            "include": include,
        }
        if self.query_result is not None:
            return self.query_result
        return {
            "metadatas": [[{"isbn": "a", "title": "A"}, {"isbn": "b", "title": "B"}]],
            "distances": [[0.1, 0.2]],
            "embeddings": [[[1.0, 0.0], [0.0, 1.0]]],
        }


class Embedder:
    def __init__(self, error: Exception | None = None):
        self.error = error

    async def embed_documents(self, texts):
        if self.error:
            raise self.error
        return [[0.1, 0.2] for _ in texts]

    async def embed_query(self, text):
        return [0.5, 0.5]


def _store(collection: Collection, embedder=None) -> BookVectorStore:
    return BookVectorStore("unused", "books", embedder or Embedder(), collection=collection)


class TestAddBookValidation:
    @pytest.mark.parametrize(
        "main, sub, hashtags",
        [
            (None, [], []),
            ("", [], []),
            ("소설", None, []),
            ("소설", "추리/스릴러", []),  # 리스트가 아닌 문자열
            ("소설", [], None),
            ("소설", [], "스릴러"),
        ],
    )
    async def test_invalid_inputs_raise_422(self, main, sub, hashtags):
        store = _store(Collection())
        with pytest.raises(InvalidInputError):
            await store.add_book(BOOK, main, sub, hashtags)

    async def test_empty_lists_are_accepted(self):
        collection = Collection()
        store = _store(collection)
        assert await store.add_book(BOOK, "소설", [], []) != ALREADY_EXISTS_MESSAGE
        assert collection.added["metadatas"][0]["subCategory"] == ""
        assert collection.added["metadatas"][0]["hashtags"] == ""

    async def test_embedding_is_passed_to_collection(self):
        collection = Collection()
        store = _store(collection)
        await store.add_book(BOOK, "소설", ["추리/스릴러"], ["스릴러"])
        assert collection.added["ids"] == [BOOK.isbn]
        assert collection.added["documents"] == [BOOK.description]

    async def test_collection_failure_is_503(self):
        store = _store(Collection(fail_on="add"))
        with pytest.raises(ServiceUnavailableError):
            await store.add_book(BOOK, "소설", [], [])


class TestDeleteAndGet:
    async def test_delete_existing_returns_deleted_message(self):
        collection = Collection({BOOK.isbn: {"title": BOOK.title}})
        store = _store(collection)
        assert await store.delete_book(BOOK.isbn) == DELETED_MESSAGE
        assert BOOK.isbn not in collection.records

    async def test_delete_missing_returns_not_found_message(self):
        store = _store(Collection())
        assert await store.delete_book("없는책") == NOT_FOUND_MESSAGE

    async def test_delete_failure_is_503(self):
        store = _store(Collection({BOOK.isbn: {}}, fail_on="delete"))
        with pytest.raises(ServiceUnavailableError):
            await store.delete_book(BOOK.isbn)

    async def test_get_book_maps_metadata_to_legacy_shape(self):
        metadata = {
            "title": BOOK.title,
            "author": BOOK.author,
            "isbn": BOOK.isbn,
            "hashtags": "스릴러, 장편소설",
            "mainCategory": "소설",
            "subCategory": "추리/스릴러",
        }
        store = _store(Collection({BOOK.isbn: metadata}))
        book = await store.get_book(BOOK.isbn)
        assert book == {
            "title": BOOK.title,
            "author": BOOK.author,
            "isbn": BOOK.isbn,
            "description": "설명",
            "hashtags": "스릴러, 장편소설",
            "mainCategory": "소설",
            "subCategory": "추리/스릴러",
        }

    async def test_get_missing_raises_404(self):
        store = _store(Collection())
        with pytest.raises(BookNotFoundError):
            await store.get_book("없는책")


class TestFindCandidates:
    async def test_requests_metadata_distances_and_embeddings(self):
        collection = Collection()
        store = _store(collection)
        records = await store.find_candidates([0.1, 0.2], n_results=5)
        assert collection.query_kwargs["n_results"] == 5
        assert set(collection.query_kwargs["include"]) == {"metadatas", "distances", "embeddings"}
        assert [record["metadata"]["isbn"] for record in records] == ["a", "b"]
        assert records[0]["distance"] == pytest.approx(0.1)
        assert records[0]["embedding"] == [1.0, 0.0]

    async def test_missing_distances_and_embeddings_become_none(self):
        result = {"metadatas": [[{"isbn": "a"}]], "distances": [[]], "embeddings": None}
        store = _store(Collection(query_result=result))
        records = await store.find_candidates([0.1], n_results=1)
        assert records == [{"metadata": {"isbn": "a"}, "distance": None, "embedding": None}]

    async def test_empty_metadatas_returns_empty_list(self):
        result = {"metadatas": [[]], "distances": [[]], "embeddings": [[]]}
        store = _store(Collection(query_result=result))
        assert await store.find_candidates([0.1], n_results=1) == []

    async def test_query_failure_is_503(self):
        store = _store(Collection(fail_on="query"))
        with pytest.raises(ServiceUnavailableError):
            await store.find_candidates([0.1], n_results=1)

    async def test_find_nearest_returns_first_metadata(self):
        store = _store(Collection())
        assert (await store.find_nearest([0.1]))["isbn"] == "a"
        store_empty = _store(Collection(query_result={"metadatas": [[]], "distances": [[]]}))
        assert await store_empty.find_nearest([0.1]) is None


class TestCollectionBootstrap:
    def test_missing_collection_is_created(self, monkeypatch):
        """새 clone 환경(빈 chroma_db)에서도 첫 요청이 죽지 않아야 한다."""
        from app.services import vector_store as module

        calls = {}

        class Client:
            def get_collection(self, name):
                calls["get"] = name
                raise ValueError("does not exist")

            def get_or_create_collection(self, name):
                calls["created"] = name
                return "collection"

        monkeypatch.setattr(module.chromadb, "PersistentClient", lambda **kwargs: Client())
        store = BookVectorStore("unused", "books", Embedder())
        assert store.collection == "collection"
        assert calls == {"get": "books", "created": "books"}

    def test_unopenable_store_raises_503(self, monkeypatch):
        from app.services import vector_store as module

        def boom(**kwargs):
            raise RuntimeError("permission denied")

        monkeypatch.setattr(module.chromadb, "PersistentClient", boom)
        store = BookVectorStore("unused", "books", Embedder())
        with pytest.raises(ServiceUnavailableError):
            _ = store.collection
