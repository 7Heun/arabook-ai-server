"""데모 데이터 내보내기(`scripts/export_demo_data.py`) 테스트.

실제 chroma_db/네트워크 없이, 가짜 카탈로그(임베딩 포함)와 작은 베스트셀러
스냅샷으로 카테고리 매핑·TF-IDF·임베딩 진단·조립 결과를 검증한다.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_demo_data.py"
_spec = importlib.util.spec_from_file_location("export_demo_data", _SCRIPT)
assert _spec and _spec.loader
export_demo_data = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = export_demo_data
_spec.loader.exec_module(export_demo_data)

from eval.catalog import Catalog, CatalogItem  # noqa: E402


def _fake_catalog() -> Catalog:
    def unit(index: int, dim: int = 8) -> tuple[float, ...]:
        vector = [0.0] * dim
        vector[index] = 1.0
        return tuple(vector)

    return Catalog(
        items=[
            CatalogItem(
                isbn="9780000000001",
                title="작별하지 않는다",
                author="한강",
                main_category="소설, 역사",
                sub_categories=("사랑", "한국 근현대사"),
                hashtags=("제주4·3", "삶"),
                description="제주 이야기",
                embedding=unit(0),
            ),
            CatalogItem(
                isbn="9780000000002",
                title="역행자",
                author="자청",
                main_category="자기계발",
                sub_categories=("습관",),
                hashtags=("자기관리",),
                description="인생 공략집. 사랑과 습관 이야기",
                embedding=unit(1),
            ),
        ],
        source="test:chroma",
        collection="books",
        dimension=8,
    )


def _snapshot_item(**overrides):
    base = {
        "isbn": "9791176833387",
        "rank": 1,
        "source": "yes24_bestseller",
        "url": "https://www.yes24.com/product/goods/111",
        "title": "새로 나온 추리 소설",
        "author": "홍길동",
        "publisher": "가나출판",
        "pub_date": "2026년 12월",
        "cover_url": "",
        "category_paths": [["소설/시/희곡", "한국소설", "한국 장편소설"]],
        "description": "연쇄 살인 사건을 추적하는 탐정의 이야기. 사랑과 배신.",
    }
    base.update(overrides)
    return base


class TestCategoryMapping:
    def test_novel_path_gets_store_tags_and_keyword_tags(self):
        main, subs = export_demo_data.map_store_categories(
            [["소설/시/희곡", "한국소설", "한국 장편소설"]],
            "새로 나온 추리 소설",
            "탐정이 살인 사건 수사를 한다",
        )
        assert main == "소설"
        assert subs[0] == "한국 장편소설"
        assert "한국소설" in subs
        assert "추리/스릴러" in subs
        assert len(subs) <= export_demo_data.MAX_SUB_CATEGORIES

    def test_poetry_path_maps_to_essay_main(self):
        main, _ = export_demo_data.map_store_categories([["소설/시/희곡", "시/희곡"]], "시집", "")
        assert main == "시/에세이"

    def test_pseudo_category_root_is_ignored_for_main(self):
        paths = [
            ["미디어 추천", "한겨레"],
            ["자연과학", "천문학"],
        ]
        main, subs = export_demo_data.map_store_categories(paths, "우주 이야기", "은하와 태양계")
        assert main == "과학"
        assert "천문학" in subs
        assert "한겨레" not in subs

    def test_empty_paths_fall_back_to_other_and_keywords(self):
        main, subs = export_demo_data.map_store_categories([], "건강한 수면", "수면과 건강")
        assert main == "기타"
        assert "건강" in subs

    def test_subcategories_are_deduped_and_capped(self):
        paths = [["소설/시/희곡", "한국소설", "한국 장편소설"]]
        title = "사랑 연애 로맨스 추리 스릴러 역사 철학 과학"
        main, subs = export_demo_data.map_store_categories(paths, title, "")
        assert main == "소설"
        assert len(subs) == export_demo_data.MAX_SUB_CATEGORIES
        assert len(set(subs)) == len(subs)


class TestTfidf:
    def test_tokenize_emits_word_and_char_ngrams(self):
        tokens = export_demo_data.tokenize("작별하지 않는다, A")
        assert "w:작별하지" in tokens
        assert "c2:작별" in tokens
        assert "c3:작별하" in tokens
        assert "w:않는다" in tokens
        assert all(not token.endswith(":a") for token in tokens)  # 1글자 단어는 버린다

    def test_build_tfidf_normalizes_and_is_deterministic(self):
        books = [
            {
                "title": "추리 소설 하나",
                "mainCategory": "소설",
                "subCategories": ["추리/스릴러"],
                "hashtags": [],
                "description": "탐정이 사건을 해결한다. 탐정의 추리.",
            },
            {
                "title": "추리 소설 둘",
                "mainCategory": "소설",
                "subCategories": ["추리/스릴러"],
                "hashtags": [],
                "description": "탐정이 또 다른 사건을 해결한다.",
            },
            {
                "title": "완전히 다른 과학 책",
                "mainCategory": "과학",
                "subCategories": ["천문학"],
                "hashtags": [],
                "description": "은하와 태양계의 이야기.",
            },
        ]
        vocab, vectors = export_demo_data.build_tfidf(books, min_df=2, max_terms=500)
        vocab2, vectors2 = export_demo_data.build_tfidf(books, min_df=2, max_terms=500)
        assert vocab == vocab2
        assert vectors == vectors2
        assert all(pair[0] in range(len(vocab)) for vector in vectors for pair in vector)
        for vector in vectors:
            norm = math.sqrt(sum(weight * weight for _, weight in vector))
            assert norm == pytest.approx(1.0, abs=1e-3)
        # 두 문서 이상에 나온 토큰만 남는다 (세 번째 책에만 있는 "은하" 관련 토큰 제외)
        assert all("은하" not in term for term in vocab)
        # 인덱스 오름차순
        assert all(vector == sorted(vector) for vector in vectors)

    def test_build_tfidf_empty(self):
        assert export_demo_data.build_tfidf([]) == ([], [])


def _sparse_cosine(left, right):
    li = {index: weight for index, weight in left}
    ri = {index: weight for index, weight in right}
    dot = sum(weight * ri[index] for index, weight in li.items() if index in ri)
    left_norm = math.sqrt(sum(w * w for _, w in left))
    right_norm = math.sqrt(sum(w * w for _, w in right))
    return dot / (left_norm * right_norm)


class TestEmbeddingDiagnostics:
    def test_identical_embeddings_cluster_and_share_categories(self):
        unit = [1.0, 0.0, 0.0, 0.0]
        books = [
            {"isbn": "A", "title": "A", "subCategories": ["사랑"], "embedding": unit},
            {
                "isbn": "B",
                "title": "B",
                "subCategories": ["사랑"],
                "embedding": [0.99, 0.01, 0.0, 0.0],
            },
            {
                "isbn": "C",
                "title": "C",
                "subCategories": ["과학"],
                "embedding": [0.0, 1.0, 0.0, 0.0],
            },
        ]
        diag = export_demo_data.chroma_embedding_diagnostics(books)
        assert diag["nItems"] == 3
        assert diag["dimension"] == 4
        assert diag["nearestSimilarity"]["max"] == pytest.approx(1.0, abs=1e-3)
        # A↔B는 같은 사랑, C의 최근접도 B(사랑)라서 3권 중 2권이 최근접과 카테고리를 공유한다.
        assert diag["shareAt1"] == pytest.approx(2 / 3, abs=1e-3)
        assert diag["hub"][0]["isbn"] == "B"
        assert export_demo_data.chroma_embedding_diagnostics([]) == {}


class TestAssembly:
    def test_crawled_books_skip_chroma_duplicates_and_record_rank(self):
        crawled, overlap = export_demo_data.crawled_books_from_snapshot(
            [
                _snapshot_item(isbn="9780000000001", rank=7),
                _snapshot_item(isbn="9791176833387", rank=1),
            ],
            {"9780000000001"},
        )
        assert overlap == {"9780000000001": 7}
        assert [book["isbn"] for book in crawled] == ["9791176833387"]
        assert crawled[0]["hasEmbedding"] is False
        assert crawled[0]["bestsellerRank"] == 1
        assert crawled[0]["hashtags"] == []

    def test_export_demo_data_end_to_end(self, tmp_path, monkeypatch):
        snapshot = {
            "meta": {
                "source_name": "YES24 국내도서 종합 베스트",
                "source_url": "https://www.yes24.com/Product/Category/BestSeller",
                "period": "2026.12.18 ~ 2026.12.24 기준",
                "collected_at": "2026-12-25T15:26:53+09:00",
            },
            "items": [
                _snapshot_item(isbn="9780000000001", rank=3),
                _snapshot_item(isbn="9791176833387", rank=1),
            ],
        }
        snapshot_path = tmp_path / "snapshot.json"
        snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(
            export_demo_data, "load_catalog_from_chroma", lambda path: _fake_catalog()
        )

        payload = export_demo_data.export_demo_data(tmp_path / "chroma_db", snapshot_path)
        meta = payload["meta"]
        assert meta["chromaCount"] == 2
        assert meta["bestsellerCount"] == 1
        assert meta["total"] == 3
        assert meta["rerank"] == {
            "categoryWeight": 0.15,
            "mmrLambda": 0.85,
            "poolSize": 20,
            "excludeRecentDays": 30,
        }
        assert meta["bestseller"]["duplicatesWithChroma"] == 1
        assert meta["diagnostics"]["chroma"]["nItems"] == 2
        books = payload["books"]
        assert [book["id"] for book in books] == [0, 1, 2]
        chroma_books = [book for book in books if book["source"] == "chroma_db"]
        assert all(book["hasEmbedding"] and len(book["embedding"]) == 8 for book in chroma_books)
        assert [book["bestsellerRank"] for book in chroma_books] == [3, None]
        crawled = [book for book in books if book["source"] == "yes24_bestseller"]
        assert len(crawled) == 1 and crawled[0]["hasEmbedding"] is False
        assert "embedding" not in crawled[0]
        assert all(book["tfidf"] for book in books)
        assert payload["vocabulary"]

        # 같은 질의 책(1)과 다른 책(2) 사이 TF-IDF 코사인이 0~1 범위이고,
        # 임베딩 코사인은 직교(0)에 가깝다 (충분히 다른 책).
        tfidf_cos = _sparse_cosine(books[0]["tfidf"], books[1]["tfidf"])
        assert 0.0 <= tfidf_cos <= 1.0001

    def test_write_and_main(self, tmp_path, monkeypatch):
        fake_payload = {
            "meta": {"total": 2, "chromaCount": 1, "bestsellerCount": 1, "tfidf": {"nTerms": 3}},
            "vocabulary": ["a"],
            "books": [],
        }
        out = tmp_path / "books.json"
        export_demo_data.write_demo_data(out, fake_payload)
        assert json.loads(out.read_text(encoding="utf-8"))["meta"]["total"] == 2

        monkeypatch.setattr(
            export_demo_data, "export_demo_data", lambda chroma, bestsellers: fake_payload
        )
        code = export_demo_data.main(
            [
                "--chroma",
                str(tmp_path / "chroma"),
                "--bestsellers",
                str(tmp_path / "snapshot.json"),
                "--out",
                str(out),
            ]
        )
        assert code == 0
