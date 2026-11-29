"""평가용 카탈로그 로딩(`eval/catalog.py`) 테스트.

Chroma 폴더를 **복사한 뒤** 여는 기본 동작(원본 보존)과, 읽을 수 없을 때의 오류
메시지를 확인한다. 실제 Chroma가 필요 없는 경로(JSON 로딩, 통계)는 sqlite 없이
돈다.
"""

from __future__ import annotations

import json

import pytest

from eval.catalog import (
    Catalog,
    CatalogError,
    CatalogItem,
    catalog_statistics,
    load_catalog_from_chroma,
    load_catalog_from_json,
)


def _item(isbn: str = "1", subs: tuple[str, ...] = ("소설",), embedding=None) -> CatalogItem:
    return CatalogItem(
        isbn=isbn,
        title=f"책 {isbn}",
        author="저자",
        main_category="소설",
        sub_categories=subs,
        hashtags=("태그",),
        description="설명",
        embedding=embedding,
    )


class TestCatalogItem:
    def test_from_metadata_splits_csv_and_strips(self):
        item = CatalogItem.from_metadata(
            "isbn-fallback",
            {
                "isbn": "9788954682152",
                "title": "작별하지 않는다",
                "author": "한강",
                "mainCategory": "소설",
                "subCategory": " 사랑, 한국 근현대사 ,, ",
                "hashtags": "노벨문학상,소설",
            },
            document="설명",
            embedding=(0.1, 0.2),
        )
        assert item.isbn == "9788954682152"
        assert item.sub_categories == ("사랑", "한국 근현대사")
        assert item.hashtags == ("노벨문학상", "소설")
        assert item.description == "설명"
        assert item.embedding == (0.1, 0.2)

    def test_from_metadata_falls_back_to_id_and_empty_fields(self):
        item = CatalogItem.from_metadata("id-1", {})
        assert item.isbn == "id-1"
        assert item.title == ""
        assert item.main_category == ""
        assert item.sub_categories == ()
        assert item.hashtags == ()
        assert item.description == ""
        assert item.embedding is None


class TestCatalog:
    def test_lookup_helpers(self):
        catalog = Catalog(items=[_item("a", ("소설",)), _item("b", ("역사",))], source="test")

        assert catalog.isbns == ["a", "b"]
        assert catalog.get("a") is not None
        assert catalog.get("없음") is None
        assert catalog.categories_by_isbn() == {"a": ("소설",), "b": ("역사",)}
        assert catalog.has_embeddings is False

    def test_empty_catalog_has_no_embeddings(self):
        assert Catalog(items=[], source="test").has_embeddings is False

    def test_embedding_matrix_requires_embeddings(self):
        catalog = Catalog(items=[_item("a", embedding=(1.0, 0.0))], source="test")
        assert catalog.has_embeddings is True
        matrix = catalog.embedding_matrix()
        assert matrix.shape == (1, 2)

    def test_embedding_matrix_without_embeddings_raises(self):
        with pytest.raises(CatalogError) as caught:
            Catalog(items=[_item("a")], source="test").embedding_matrix()
        assert "임베딩이 없습니다" in str(caught.value)

    def test_to_json_omits_embeddings_by_default(self):
        catalog = Catalog(
            items=[_item("a", embedding=(0.5, 0.5))], source="test", collection="books", dimension=2
        )
        payload = catalog.to_json()
        assert payload["meta"]["n_items"] == 1
        assert payload["meta"]["includes_embeddings"] is False
        assert payload["meta"]["dimension"] == 2
        assert "embedding" not in payload["items"][0]
        assert payload["items"][0]["sub_categories"] == ["소설"]

    def test_to_json_includes_embeddings_when_asked(self):
        catalog = Catalog(items=[_item("a", embedding=(0.5, 0.5)), _item("b")], source="test")
        payload = catalog.to_json(include_embeddings=True)
        assert payload["meta"]["includes_embeddings"] is True
        assert payload["items"][0]["embedding"] == [0.5, 0.5]
        # 임베딩이 없는 항목에는 키를 만들지 않는다
        assert "embedding" not in payload["items"][1]


class TestLoadFromJson:
    def test_missing_file(self, tmp_path):
        with pytest.raises(CatalogError) as caught:
            load_catalog_from_json(tmp_path / "nope.json")
        assert "카탈로그 파일이 없습니다" in str(caught.value)

    def test_empty_items(self, tmp_path):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"items": []}), encoding="utf-8")
        with pytest.raises(CatalogError) as caught:
            load_catalog_from_json(path)
        assert "카탈로그에 항목이 없습니다" in str(caught.value)

    def test_round_trip(self, tmp_path):
        original = Catalog(
            items=[_item("a", ("소설", "역사"), embedding=(0.1, 0.9)), _item("b")],
            source="test",
            collection="books",
            dimension=2,
        )
        path = tmp_path / "c.json"
        path.write_text(
            json.dumps(original.to_json(include_embeddings=True), ensure_ascii=False),
            encoding="utf-8",
        )

        loaded = load_catalog_from_json(path)

        assert loaded.source == str(path)
        assert loaded.collection == "books"
        assert loaded.dimension == 2
        assert loaded.isbns == ["a", "b"]
        assert loaded.get("a").embedding == (0.1, 0.9)
        assert loaded.get("a").sub_categories == ("소설", "역사")
        assert loaded.get("b").embedding is None

    def test_tolerates_missing_optional_fields(self, tmp_path):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"items": [{"isbn": 123}]}), encoding="utf-8")
        loaded = load_catalog_from_json(path)
        assert loaded.isbns == ["123"]
        assert loaded.get("123").sub_categories == ()


class TestLoadFromChromaErrors:
    def test_missing_folder(self, tmp_path):
        with pytest.raises(CatalogError) as caught:
            load_catalog_from_chroma(tmp_path / "nope")
        assert "Chroma 폴더가 없습니다" in str(caught.value)

    def test_folder_without_sqlite(self, tmp_path):
        folder = tmp_path / "chroma"
        folder.mkdir()
        with pytest.raises(CatalogError) as caught:
            load_catalog_from_chroma(folder)
        assert "chroma.sqlite3가 없습니다" in str(caught.value)


pytest.importorskip("chromadb")


@pytest.fixture
def chroma_source(tmp_path):
    import chromadb

    path = tmp_path / "source"
    client = chromadb.PersistentClient(path=str(path))
    collection = client.create_collection("books")
    collection.add(
        ids=["9788954682152", "9788936434120"],
        documents=["설명1", ""],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[
            {
                "isbn": "9788954682152",
                "title": "작별하지 않는다",
                "author": "한강",
                "mainCategory": "소설",
                "subCategory": "사랑, 한국 근현대사",
                "hashtags": "노벨문학상",
            },
            {
                "isbn": "9788936434120",
                "title": "소년이 온다",
                "author": "한강",
                "mainCategory": "소설",
                "subCategory": "한국 근현대사",
                "hashtags": "노벨문학상, 소설",
            },
        ],
    )
    del client
    return path


def test_load_from_chroma_reads_metadata_documents_and_embeddings(chroma_source):
    catalog = load_catalog_from_chroma(chroma_source)

    assert catalog.source == f"chroma:{chroma_source}"
    assert catalog.collection == "books"
    assert catalog.dimension == 2
    assert catalog.isbns == ["9788954682152", "9788936434120"]
    first = catalog.get("9788954682152")
    assert first.title == "작별하지 않는다"
    assert first.description == "설명1"
    assert first.embedding == (1.0, 0.0)
    assert catalog.get("9788936434120").description == ""
    assert catalog.has_embeddings is True


def test_load_from_chroma_does_not_touch_source(chroma_source):
    before = sorted(p.name for p in chroma_source.iterdir())
    load_catalog_from_chroma(chroma_source)
    after = sorted(p.name for p in chroma_source.iterdir())
    assert before == after


def test_load_from_chroma_can_open_in_place(chroma_source):
    catalog = load_catalog_from_chroma(chroma_source, copy_before_open=False)
    assert len(catalog.items) == 2


def test_load_from_chroma_missing_collection(chroma_source):
    with pytest.raises(CatalogError) as caught:
        load_catalog_from_chroma(chroma_source, collection_name="없는컬렉션")
    assert "찾을 수 없습니다" in str(caught.value)


def test_load_from_chroma_empty_collection(tmp_path):
    import chromadb

    path = tmp_path / "empty"
    client = chromadb.PersistentClient(path=str(path))
    client.create_collection("books")
    del client

    with pytest.raises(CatalogError) as caught:
        load_catalog_from_chroma(path)
    assert "비어 있습니다" in str(caught.value)


class _FakeCollection:
    def __init__(self, payload):
        self.payload = payload
        self.includes = None

    def get(self, include):
        self.includes = include
        return self.payload


class _FakeClient:
    def __init__(self, collection):
        self.collection = collection
        self.requested = []

    def get_collection(self, name):
        self.requested.append(name)
        return self.collection


def test_load_from_chroma_without_embeddings(chroma_source, monkeypatch):
    """임베딩을 함께 받아 오지 못한 경우: dimension은 None, has_embeddings는 False."""
    import chromadb

    collection = _FakeCollection(
        {
            "ids": ["a"],
            "metadatas": [{"isbn": "a", "title": "제목"}],
            "documents": [None],
            "embeddings": None,
        }
    )
    monkeypatch.setattr(chromadb, "PersistentClient", lambda path: _FakeClient(collection))

    catalog = load_catalog_from_chroma(chroma_source)

    assert catalog.dimension is None
    assert catalog.has_embeddings is False
    assert catalog.get("a").description == ""
    # include는 문자열이 아니라 chroma의 IncludeEnum으로 넘긴다
    assert [str(value) for value in collection.includes] == [
        "IncludeEnum.metadatas",
        "IncludeEnum.documents",
        "IncludeEnum.embeddings",
    ]


def test_load_from_chroma_tolerates_ragged_payload(chroma_source, monkeypatch):
    """메타데이터/문서/임베딩 길이가 ids보다 짧아도 인덱스 오류 없이 읽는다."""
    import chromadb

    collection = _FakeCollection(
        {
            "ids": ["a", "b"],
            "metadatas": [{"isbn": "a"}],
            "documents": [],
            "embeddings": [[0.25, 0.75]],
        }
    )
    monkeypatch.setattr(chromadb, "PersistentClient", lambda path: _FakeClient(collection))

    catalog = load_catalog_from_chroma(chroma_source)

    assert catalog.isbns == ["a", "b"]
    assert catalog.dimension == 2
    assert catalog.get("a").embedding == (0.25, 0.75)
    assert catalog.get("b").embedding is None
    assert catalog.has_embeddings is False


class TestCatalogStatistics:
    def test_counts_and_quality_flags(self):
        catalog = Catalog(
            items=[
                _item("a", ("소설", "역사")),
                _item("b", ("소설",)),
                CatalogItem(
                    isbn="c",
                    title="",
                    author="",
                    main_category="소설, 역사",
                    sub_categories=(),
                    hashtags=(),
                    description="   ",
                ),
                _item("a"),
            ],
            source="test",
            dimension=None,
        )

        stats = catalog_statistics(catalog)

        assert stats["n_items"] == 4
        assert stats["has_embeddings"] is False
        assert stats["n_main_category_labels"] == 2
        assert stats["multi_valued_main_category"] == ["c"]
        assert stats["no_sub_category"] == ["c"]
        assert stats["no_description"] == ["c"]
        assert stats["duplicate_isbns"] == ["a"]
        assert stats["n_sub_category_labels"] == 2
        assert stats["top_sub_categories"][0] == ("소설", 3)
        assert stats["n_hashtags"] == 1
        assert stats["sub_categories_per_book_mean"] == pytest.approx(1.0)  # (2+1+0+1)/4

    def test_empty_catalog_mean_is_zero(self):
        stats = catalog_statistics(Catalog(items=[], source="test"))
        assert stats["n_items"] == 0
        assert stats["sub_categories_per_book_mean"] == 0.0
